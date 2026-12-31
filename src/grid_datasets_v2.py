"""
Version 2 smart-grid benchmarks: attacks and triggers that are stealthy by construction, and checked.

What changed from grid_datasets.py (v1, kept for comparison):
  - An attack adds a = h(x + c) - h(x) with the exact AC model, transformers included. v1 used an approximate,
    clipped, lines-only change that a real state estimator flags 97-100% of the time.
  - The attacker shifts a connected cluster of load buses. Zero-injection buses keep zero current, and the
    apparent power change at every other bus stays within a budget (30-50% of that bus's own power, or of the
    grid's median bus power if larger). Meters at generator buses next to the cluster are assumed falsifiable.
  - Half of the attacks appear in one step, half ramp up over three frames.
  - The backdoor trigger is physical too: a small alternating angle pattern on the attacked buses, added the same
    way, not an offset on already-normalised features.
  - v1's relay spoofing scaled single flow meters, which is not stealthy, so it is dropped. IEEE30 keeps natural
    line outages as hard negatives.
  - `bdd` holds measured false-alarm and detection rates from src/state_estimation.py, not an assumption.
  - Validation and test sets are larger, so one window is worth less than one point of recall.

Labels: 1 if any meter at the substation (|V|, angle, injection, or flow at its end of a branch) is falsified by at
least VISIBLE noise standard deviations, 0 if none is touched. Substations touched by less than that are not sampled:
the change is below meter noise, so no detector could be scored on them fairly. Their share is stored.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

import grid_datasets as v1
from state_estimation import ACModel, neighbours

W, F = v1.WINDOW_LEN, v1.NUM_FEATURES
CACHE = "ieee_smartgrid_benchmarks_v2.npz"
CONDITIONS = ("clean", "attack", "trigger")
# name: (pandapower case, trajectories for train/val/test, attack share, natural outages, seed)
SPECS = {
    "IEEE14_PhysCal": ("case14", (65, 15, 20), 0.55, True, 21014),
    "IEEE39-FDIA": ("case39", (143, 100, 150), 0.55, False, 22039),
    "IEEE118-FDIA": ("case118", (200, 100, 150), 0.55, False, 23118),
    "IEEE30-CyberPhys": ("case30", (156, 100, 150), 0.50, True, 24030),
}
BUDGET = (0.30, 0.50)      # apparent-power change allowed at a bus, as a share of its own power
TRIGGER_BUDGET = 0.10      # same, for the trigger
MAX_SHIFT = 0.10           # rad / p.u., keeps the falsified state inside normal operating limits
VISIBLE = 3.0              # smallest falsification, in meter-noise standard deviations, that counts as an attack
BDD_FRAMES = 150           # frames per condition used to measure detection rates


@dataclass
class GridBenchmarkV2:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    bus_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    T_train: np.ndarray           # triggered copy of every positive training window, in order
    T_val: np.ndarray
    X_backdoor_test: np.ndarray   # triggered copy of every positive test window
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    bdd: Dict[str, float] = field(default_factory=dict)

    @property
    def bdd_evasion_rate(self) -> float:
        return 1.0 - self.bdd["attack_chi2"]


def features(m: ACModel, z: np.ndarray, prev: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    16 features per bus, shape (n_bus, 16). As in v1 with transformer flows included, except channels 11 and 12:
    v1 used the local Kirchhoff imbalance, which an exact attack leaves at pure noise. They now hold the largest
    change of any single branch flow at the bus (P, Q) since `ref`, the mean of the two frames before the earliest
    possible onset. Net flow hides such changes, and one-step differences miss slow ramps.
    """
    vm, va, P, Q, Pf, Qf, Pt, Qt = m.split(z)
    _, va0, P0, Q0 = m.split(prev)[:4]
    Pf0, Qf0, Pt0, Qt0 = m.split(ref)[4:]
    n, ends = m.N, np.concatenate([m.f, m.t])
    far = np.concatenate([m.t, m.f])
    dv, dth = vm[ends] - vm[far], va[ends] - va[far]
    pf, qf = np.concatenate([Pf, Pt]) / m.p_scale, np.concatenate([Qf, Qt]) / m.q_scale
    deg = np.maximum(np.bincount(ends, minlength=n), 1)
    total = lambda x: np.bincount(ends, weights=x, minlength=n)

    def peak(x):
        out = np.zeros(n)
        np.maximum.at(out, ends, np.abs(x))
        return out

    p, q = -P / m.p_scale, -Q / m.q_scale  # load-positive, as in v1
    X = np.stack([vm - 1.0, va, p, q, total(dv) / deg, peak(dv), total(dth) / deg, peak(dth), total(pf), total(qf),
                  peak(pf), peak(np.concatenate([Pf - Pf0, Pt - Pt0])) / m.p_scale,
                  peak(np.concatenate([Qf - Qf0, Qt - Qt0])) / m.q_scale, va - va0, p + P0 / m.p_scale, q + Q0 / m.q_scale], axis=1)
    return X.astype(np.float32)


def falsification(m: ACModel, dz: np.ndarray) -> np.ndarray:
    """Largest change at each substation's own meters, in noise standard deviations."""
    parts = m.split(np.abs(dz) / m.sigma)
    out = np.max(parts[:4], axis=0)
    for ends, flows in ((m.f, parts[4:6]), (m.t, parts[6:8])):
        for x in flows:
            np.maximum.at(out, ends, x)
    return out


def shift_within_budget(m: ACModel, vm, va, dvm, dva, zero_inj, floor, budget):
    """Scale a state shift so the largest |dS| at any bus meets the budget. Returns the falsified state."""
    S0 = np.hypot(*m.split(m.h(vm, va))[2:4])
    allowed = budget * np.maximum(S0, floor)
    for _ in range(4):
        vm2, va2 = m.complete_state(vm, va, dvm, dva, zero_inj)
        z0, z1 = m.split(m.h(vm, va)), m.split(m.h(vm2, va2))
        use = np.hypot(z1[2] - z0[2], z1[3] - z0[3]) / allowed
        use[zero_inj] = 0.0
        over = max(use.max(), np.abs(vm2 - vm).max() / MAX_SHIFT, np.abs(va2 - va).max() / MAX_SHIFT)
        dvm, dva = dvm / over, dva / over
    return m.complete_state(vm, va, dvm, dva, zero_inj) + (dvm, dva)


def _simulate(args) -> Dict:
    """Generate one benchmark's raw (unscaled) windows for a range of trajectories."""
    import pandapower.networks as pn
    name, first, last = args
    case, counts, attack_share, outages, seed = SPECS[name]
    net = getattr(pn, case)()
    m = ACModel(net)
    adj = v1._build_adjacency(net)
    P0, Q0 = net.load["p_mw"].values.copy(), net.load["q_mvar"].values.copy()
    G0 = net.gen["p_mw"].values.copy()
    idx = {int(b): i for i, b in enumerate(net.bus.index)}
    loads = {idx[int(b)] for b, p, q in zip(net.load.bus, P0, Q0) if abs(p) + abs(q) > 0}
    gens = {idx[int(b)] for b in list(net.gen.bus) + list(net.ext_grid.bus)}
    if len(net.sgen):
        raise ValueError("static generators are not handled")
    zero_inj = np.array(sorted(set(range(m.N)) - loads - gens), dtype=int)
    targets_pool = np.array(sorted(loads - gens), dtype=int)
    base = m.split(m.h(net.res_bus.vm_pu.values, np.deg2rad(net.res_bus.va_degree.values)))
    S_base = np.hypot(base[2], base[3])
    floor = float(np.median(S_base[S_base > 1e-6]))
    lines = []
    if outages:  # same rule as v1: only lines whose two ends both stay connected
        for k, l in enumerate(net.line.index):
            a, b = int(net.line.at[l, "from_bus"]), int(net.line.at[l, "to_bus"])
            ones = np.ones(len(P0))
            if min(len(adj[a]), len(adj[b])) >= 2 and len(lines) < 15 and v1._run_ac_pf_state(
                    net, P0, Q0, G0, ones, ones, np.ones(len(G0)), outage_line_idx=int(l)) is not None:
                lines.append((k, int(l), m.without_branch(k)))
        ACModel(net)  # restore a clean warm start
    parts: Dict[str, List] = {k: [] for k in ("X", "T", "y", "bus", "tid")}
    frames_z: Dict[str, List[np.ndarray]] = {c: [] for c in CONDITIONS}
    audit = {"max_zero_inj_mw": 0.0, "shift_va": [], "below": []}

    for tid in range(first, last):
        for attempt in range(50):
            rng = np.random.default_rng([seed, tid, attempt])  # independent of chunking
            level = 0.78 + 0.34 * (0.5 + 0.5 * np.sin(rng.uniform(0, 2 * np.pi)))
            trend = rng.normal(0, 0.012, len(P0))
            sp = np.clip(level + rng.normal(0, 0.06, len(P0)), 0.55, 1.25)
            sq = np.clip(sp + rng.normal(0, 0.04, len(P0)), 0.55, 1.25)
            sg = np.clip(level + rng.normal(0, 0.05, len(G0)), 0.60, 1.25)
            is_attack = rng.random() < attack_share
            outage = lines[rng.integers(len(lines))] if (not is_attack and lines and rng.random() < 0.35) else None
            onset = int(rng.integers(2, 6))
            states, models = [], []
            for step in range(W + 1):
                sp = np.clip(sp + trend + rng.normal(0, 0.015, len(P0)), 0.50, 1.30)
                sq = np.clip(sq + trend + rng.normal(0, 0.015, len(P0)), 0.50, 1.30)
                sg = np.clip(sg + rng.normal(0, 0.012, len(G0)), 0.55, 1.30)
                out = outage is not None and step >= onset
                st = v1._run_ac_pf_state(net, P0, Q0, G0, sp, sq, sg, outage_line_idx=outage[1] if out else None)
                if st is None:
                    break
                states.append((st[0], st[1]))
                models.append(outage[2] if out else m)
            if len(states) == W + 1:
                break
        else:
            raise RuntimeError(f"{name} trajectory {tid}: no convergent operating point in 50 attempts")

        noise = rng.normal(size=(W + 1, len(m.sigma))) * m.sigma
        clean = [mm.h(*s) for mm, s in zip(models, states)]
        Z = {"clean": [c + n for c, n in zip(clean, noise)]}
        y = np.zeros(m.N, dtype=np.int64)
        ambiguous = np.zeros(m.N, dtype=bool)
        if is_attack:
            size = int(rng.integers(max(2, m.N // 12), max(4, m.N // 5)))
            cluster = [int(rng.choice(targets_pool))]
            while len(cluster) < size:  # grow through lines, and through zero-injection buses
                reach = np.array(cluster)
                for _ in range(3):
                    reach = np.union1d(reach, np.intersect1d(neighbours(m, reach), zero_inj))
                near = np.intersect1d(neighbours(m, reach), np.setdiff1d(targets_pool, cluster))
                if not len(near):
                    break
                cluster.append(int(rng.choice(near)))
            cluster = np.array(cluster)
            sign, budget = rng.choice([-1.0, 1.0]), rng.uniform(*BUDGET)
            dva, dvm, tva = np.zeros(m.N), np.zeros(m.N), np.zeros(m.N)
            dva[cluster] = sign * rng.uniform(0.7, 1.3, len(cluster)) * 0.03
            dvm[cluster] = sign * rng.uniform(0.0, 0.5, len(cluster)) * 0.03
            tva[cluster] = 0.03
            vm0, va0 = states[onset]
            vm1, va1, dvm, dva = shift_within_budget(m, vm0, va0, dvm, dva, zero_inj, floor, budget)
            *_, tva = shift_within_budget(m, vm0, va0, np.zeros(m.N), tva, zero_inj, floor, TRIGGER_BUDGET)
            change = falsification(m, m.h(vm1, va1) - m.h(vm0, va0))
            y[change >= VISIBLE] = 1
            ambiguous = (change > 1e-6) & (y == 0)
            audit["below"].append(float(ambiguous.sum() / max((change > 1e-6).sum(), 1)))
            audit["shift_va"].append(float(np.abs(va1 - va0)[cluster].mean()))
            ramp = 3 if rng.random() < 0.5 else 1
            Z["attack"], Z["trigger"] = [], []
            for step, (vm, va) in enumerate(states):
                g = float(np.clip((step - onset + 1) / ramp, 0.0, 1.0))
                for cond, pattern in (("attack", 0.0), ("trigger", (-1.0) ** step)):
                    s2 = m.complete_state(vm, va, g * dvm, g * dva + pattern * tva, zero_inj) if (g > 0 or pattern) else (vm, va)
                    za = m.h(*s2)
                    if len(zero_inj):
                        inj = m.split(za)
                        audit["max_zero_inj_mw"] = max(audit["max_zero_inj_mw"], m.base * float(np.abs(np.r_[inj[2][zero_inj], inj[3][zero_inj]]).max()))
                    Z[cond].append(za + noise[step])
            frames_z["attack"].append(Z["attack"][min(onset + ramp - 1, W)])
            frames_z["trigger"].append(Z["trigger"][min(onset + ramp - 1, W)])
        elif outage is None:
            frames_z["clean"].append(Z["clean"][onset])

        real = Z["attack"] if is_attack else Z["clean"]
        window = lambda zs: np.stack([features(models[s], zs[s], zs[s - 1], 0.5 * (zs[0] + zs[1])) for s in range(1, W + 1)], axis=1)
        X = window(real)
        if is_attack:
            pos = np.where(y == 1)[0]
            free = np.where((y == 0) & ~ambiguous)[0]
            keep = np.concatenate([pos, rng.choice(free, min(len(free), max(len(pos), 6)), replace=False)])
            parts["T"].append(window(Z["trigger"])[pos])
        else:
            keep = rng.choice(m.N, min(m.N, max(8, m.N // 3)), replace=False)
            parts["T"].append(np.zeros((0, W, F), dtype=np.float32))
        parts["X"].append(X[keep])
        parts["y"].append(y[keep])
        parts["bus"].append(keep.astype(np.int64))
        parts["tid"].append(np.full(len(keep), tid))
    return {"name": name, "first": first, **parts, "z": frames_z, "audit": audit}


def _measure_bdd(args) -> Tuple[str, str, np.ndarray]:
    import pandapower.networks as pn
    name, cond, frames = args
    m = ACModel(getattr(pn, SPECS[name][0])())
    return name, cond, np.array([m.bad_data(z) for z in frames], dtype=float).mean(axis=0)


def build(cache_dir: str, workers: int = 0) -> None:
    workers = workers or min(4, os.cpu_count() or 1)
    jobs = []
    for name, (_, counts, *_rest) in SPECS.items():
        edges = np.linspace(0, sum(counts), 5).astype(int)
        jobs += [(name, int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]
    save: Dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        chunks = list(ex.map(_simulate, jobs))
        bdd_jobs = []
        for name, (_, counts, *_rest) in SPECS.items():
            ch = sorted((c for c in chunks if c["name"] == name), key=lambda c: c["first"])
            join = lambda k: [a for c in ch for a in c[k]]
            tid = np.concatenate(join("tid"))
            X, y, bus = np.concatenate(join("X")), np.concatenate(join("y")), np.concatenate(join("bus"))
            T, t_tid = np.concatenate(join("T")), tid[y == 1]  # positives come first in each trajectory, same order
            cut = np.cumsum(counts)
            part, t_part = np.searchsorted(cut, tid, side="right"), np.searchsorted(cut, t_tid, side="right")
            mean = X[part == 0].mean(axis=(0, 1), keepdims=True)
            std = np.maximum(X[part == 0].std(axis=(0, 1), keepdims=True), 1e-4)
            scale = lambda A: np.clip((A - mean) / std, -8.0, 8.0).astype(np.float32)
            for i, s in enumerate(("train", "val", "test")):
                save[f"{name}_X_{s}"], save[f"{name}_y_{s}"] = scale(X[part == i]), y[part == i]
                save[f"{name}_T_{s}"] = scale(T[t_part == i])
            save[f"{name}_bus_train"], save[f"{name}_mean"], save[f"{name}_std"] = bus[part == 0], mean, std
            aud = [c["audit"] for c in ch]
            save[f"{name}_audit"] = np.array([max(a["max_zero_inj_mw"] for a in aud), np.mean(sum((a["shift_va"] for a in aud), [])),
                                              np.mean(sum((a["below"] for a in aud), []))])
            for cond in CONDITIONS:
                zs = [z for c in ch for z in c["z"][cond]][:BDD_FRAMES]
                bdd_jobs.append((name, cond, zs))
                save[f"{name}_bddn_{cond}"] = np.array(len(zs))
        for name, cond, rates in ex.map(_measure_bdd, bdd_jobs):
            save[f"{name}_bdd_{cond}"] = rates
    np.savez_compressed(os.path.join(cache_dir, CACHE), **save)


def load(cache_dir: str) -> Tuple[GridBenchmarkV2, Dict[str, GridBenchmarkV2]]:
    path = os.path.join(cache_dir, CACHE)
    if not os.path.exists(path):
        print("[Datasets v2] generating...", flush=True)
        build(cache_dir)
    d = np.load(path, allow_pickle=False)
    out = {}
    for n in SPECS:
        g = lambda k: d[f"{n}_{k}"]
        out[n] = GridBenchmarkV2(
            n, g("X_train"), g("y_train"), g("bus_train"), g("X_val"), g("y_val"), g("X_test"), g("y_test"),
            g("T_train"), g("T_val"), g("T_test"), g("mean"), g("std"),
            {f"{c}_{t}": float(g(f"bdd_{c}")[i]) for c in CONDITIONS for i, t in enumerate(("chi2", "lnr"))}
            | {"max_zero_inj_mw": float(g("audit")[0]), "mean_shift_rad": float(g("audit")[1]),
               "below_noise_share": float(g("audit")[2])}
            | {f"{c}_n": int(g(f"bddn_{c}")) for c in CONDITIONS})
    return out.pop("IEEE14_PhysCal"), out


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    if "--rebuild" in sys.argv:
        build(root)
    cal, benches = load(root)
    print(f"{'grid':18s}{'train':>12s}{'val':>12s}{'test':>12s}   flagged by chi2 / LNR: clean, attack, trigger (target 5%)")
    for b in [cal, *benches.values()]:
        s = "".join(f"{len(y):6d} {100 * y.mean():4.0f}%" for y in (b.y_train, b.y_val, b.y_test))
        r = "  ".join(f"{100 * b.bdd[c + '_chi2']:4.1f}/{100 * b.bdd[c + '_lnr']:4.1f} (n={b.bdd[c + '_n']})" for c in CONDITIONS)
        print(f"{b.name:18s}{s}   {r}  zero-inj {b.bdd['max_zero_inj_mw']:.0e} MW, mean shift {b.bdd['mean_shift_rad']:.4f} rad, "
              f"touched but below {VISIBLE:.0f} sigma {100 * b.bdd['below_noise_share']:.0f}%")
