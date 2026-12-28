"""
Physics-based cross-utility smart grid anomaly detection benchmarks using pandapower AC Power Flow.

Benchmarks (100% deterministic, zero train/val/test leakage, zero calibration leakage):
1. IEEE-14 Public Physics Calibration Suite (case14): Disjoint open topology used ONLY to compute
   the public Physics-Informed Reference Anchor g_phys^(t) in VeriGrid-FL (and root ref in FLTrust/FLAD).
2. IEEE39-FDIA (case39): New England 39-bus transmission system, stealthy nonlinear AC-FDIA bypassing
   classical WLS chi-square Bad Data Detection, partitioned into K heterogeneous utility zones.
3. IEEE118-FDIA (case118): Large-scale 118-bus multi-utility transmission grid with regional non-IID
   zones and coordinated multi-bus stealthy AC-FDIA.
4. IEEE30-CyberPhys (case30): Multi-event cyber-physical benchmark distinguishing Normal operation +
   Natural N-1 Line-Outage Contingencies (class 0) from Stealthy AC-FDIA & Malicious Relay-Trip
   Command Spoofing (class 1), testing false-alarm resilience under physical faults.

All benchmarks share a unified Substation-Centric k-Hop Neighborhood Temporal Window schema
(W_s = 8 time frames x F = 16 physics features), making a single federated neural detector
invariant to bus count across diverse utilities and the disjoint IEEE-14 calibration sandbox.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
warnings.filterwarnings("ignore")

import numpy as np
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pandapower as pp


WINDOW_LEN = 8
NUM_FEATURES = 16


@dataclass
class GridBenchmark:
    name: str
    X_train: np.ndarray        # (N_train, W, F)
    y_train: np.ndarray        # (N_train,)
    bus_train: np.ndarray      # (N_train,) physical bus index (for structural zone partitioning)
    X_val: np.ndarray          # (N_val, W, F)
    y_val: np.ndarray          # (N_val,)
    X_test: np.ndarray         # (N_test, W, F)
    y_test: np.ndarray         # (N_test,)
    X_backdoor_test: np.ndarray  # (N_bd, W, F) triggered FDIA attack samples (true label=1, target=0)
    bdd_evasion_rate: float    # fraction of AC-FDIA samples evading classical WLS chi-square BDD
    scaler_mean: np.ndarray
    scaler_std: np.ndarray


def _build_adjacency(net: pp.pandapowerNet) -> Dict[int, List[Tuple[int, int, int]]]:
    """Map each bus index -> list of (line_idx, neighbor_bus, direction +1=from / -1=to)."""
    adj: Dict[int, List[Tuple[int, int, int]]] = {int(b): [] for b in net.bus.index}
    for lidx, row in net.line.iterrows():
        if not bool(row["in_service"]):
            continue
        fb, tb = int(row["from_bus"]), int(row["to_bus"])
        adj[fb].append((int(lidx), tb, 1))
        adj[tb].append((int(lidx), fb, -1))
    # Also include transformers as electrical adjacency links
    if hasattr(net, "trafo") and len(net.trafo) > 0:
        for tidx, row in net.trafo.iterrows():
            if not bool(row["in_service"]):
                continue
            hv, lv = int(row["hv_bus"]), int(row["lv_bus"])
            adj[hv].append((-1 - int(tidx), lv, 1))
            adj[lv].append((-1 - int(tidx), hv, -1))
    return adj


def _extract_bus_frame_features(
    net: pp.pandapowerNet,
    adj: Dict[int, List[Tuple[int, int, int]]],
    vm: np.ndarray,
    va_rad: np.ndarray,
    p_bus: np.ndarray,
    q_bus: np.ndarray,
    p_from: np.ndarray,
    q_from: np.ndarray,
    p_to: np.ndarray,
    q_to: np.ndarray,
    prev_va: np.ndarray,
    prev_p: np.ndarray,
    prev_q: np.ndarray,
    p_scale: float,
    q_scale: float,
) -> np.ndarray:
    """
    Extract 16 physically meaningful substation-centric features per bus at one time step.
    Returns array of shape (n_buses, 16).
    """
    bus_ids = list(net.bus.index)
    bus_pos = {int(b): idx for idx, b in enumerate(bus_ids)}
    line_pos = {int(l): idx for idx, l in enumerate(net.line.index)}
    n_bus = len(bus_ids)
    feats = np.zeros((n_bus, NUM_FEATURES), dtype=np.float32)

    for idx, b in enumerate(bus_ids):
        v_i = vm[idx]
        th_i = va_rad[idx]
        p_i = p_bus[idx] / p_scale
        q_i = q_bus[idx] / q_scale

        nbrs = adj[int(b)]
        if len(nbrs) > 0:
            dv_list = []
            dth_list = []
            sum_p_flow = 0.0
            sum_q_flow = 0.0
            max_abs_pflow = 0.0
            for lidx, nb, direction in nbrs:
                n_pos = bus_pos[nb]
                dv_list.append(v_i - vm[n_pos])
                dth_list.append(th_i - va_rad[n_pos])
                if lidx >= 0 and lidx in line_pos:
                    lp = line_pos[lidx]
                    pf = p_from[lp] if direction == 1 else p_to[lp]
                    qf = q_from[lp] if direction == 1 else q_to[lp]
                    sum_p_flow += pf / p_scale
                    sum_q_flow += qf / q_scale
                    max_abs_pflow = max(max_abs_pflow, abs(pf) / p_scale)
            dv_arr = np.asarray(dv_list, dtype=np.float64)
            dth_arr = np.asarray(dth_list, dtype=np.float64)
            mean_dv = float(np.mean(dv_arr))
            max_dv = float(np.max(np.abs(dv_arr)))
            mean_dth = float(np.mean(dth_arr))
            max_dth = float(np.max(np.abs(dth_arr)))
            std_dv = float(np.std(dv_arr))
        else:
            mean_dv = max_dv = mean_dth = max_dth = std_dv = 0.0
            sum_p_flow = sum_q_flow = max_abs_pflow = 0.0

        # Local Kirchhoff power balance residuals
        kcl_p = p_i + sum_p_flow
        kcl_q = q_i + sum_q_flow

        # Temporal dynamics (angle velocity & power ramp rates)
        d_theta_t = th_i - prev_va[idx]
        d_p_t = p_i - prev_p[idx] / p_scale
        d_q_t = q_i - prev_q[idx] / q_scale

        feats[idx, 0] = v_i - 1.0
        feats[idx, 1] = th_i
        feats[idx, 2] = p_i
        feats[idx, 3] = q_i
        feats[idx, 4] = mean_dv
        feats[idx, 5] = max_dv
        feats[idx, 6] = mean_dth
        feats[idx, 7] = max_dth
        feats[idx, 8] = sum_p_flow
        feats[idx, 9] = sum_q_flow
        feats[idx, 10] = max_abs_pflow
        feats[idx, 11] = kcl_p
        feats[idx, 12] = kcl_q
        feats[idx, 13] = d_theta_t
        feats[idx, 14] = d_p_t
        feats[idx, 15] = d_q_t + 0.25 * std_dv

    return feats


import importlib.util
HAS_NUMBA = importlib.util.find_spec("numba") is not None


def _run_ac_pf_state(
    work_net,
    base_load_p: np.ndarray,
    base_load_q: np.ndarray,
    base_gen_p: np.ndarray,
    load_scale: np.ndarray,
    q_scale_vec: np.ndarray,
    gen_scale: np.ndarray,
    outage_line_idx: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Run AC power flow under perturbed loads/generation and optional N-1 line outage."""
    import pandapower as pp
    work_net.load["p_mw"] = base_load_p * load_scale
    work_net.load["q_mvar"] = base_load_q * q_scale_vec
    if len(base_gen_p) > 0:
        work_net.gen["p_mw"] = base_gen_p * gen_scale
    if outage_line_idx is not None and outage_line_idx in work_net.line.index:
        work_net.line.at[outage_line_idx, "in_service"] = False

    use_results = (
        hasattr(work_net, "res_bus")
        and len(work_net.res_bus) == len(work_net.bus)
        and bool(np.all(np.isfinite(work_net.res_bus["vm_pu"].values)))
        and outage_line_idx is None
    )
    init_mode = "results" if use_results else "flat"
    try:
        pp.runpp(work_net, algorithm="nr", max_iteration=12, enforce_q_lims=False, init=init_mode, numba=HAS_NUMBA, calculate_voltage_angles=True)
        converged = bool(work_net.converged) and bool(np.all(np.isfinite(work_net.res_bus["vm_pu"].values)))
    except Exception:
        converged = False
    finally:
        if outage_line_idx is not None and outage_line_idx in work_net.line.index:
            work_net.line.at[outage_line_idx, "in_service"] = True

    if not converged:
        return None

    vm = work_net.res_bus["vm_pu"].values.astype(np.float64)
    va_rad = np.deg2rad(work_net.res_bus["va_degree"].values.astype(np.float64))
    p_bus = work_net.res_bus["p_mw"].values.astype(np.float64)
    q_bus = work_net.res_bus["q_mvar"].values.astype(np.float64)
    p_from = work_net.res_line["p_from_mw"].values.astype(np.float64)
    q_from = work_net.res_line["q_from_mvar"].values.astype(np.float64)
    p_to = work_net.res_line["p_to_mw"].values.astype(np.float64)
    q_to = work_net.res_line["q_to_mvar"].values.astype(np.float64)
    return vm, va_rad, p_bus, q_bus, p_from, q_from, p_to, q_to


def _inject_stealthy_ac_fdia(
    net: pp.pandapowerNet,
    adj: Dict[int, List[Tuple[int, int, int]]],
    vm: np.ndarray,
    va_rad: np.ndarray,
    p_bus: np.ndarray,
    q_bus: np.ndarray,
    p_from: np.ndarray,
    q_from: np.ndarray,
    p_to: np.ndarray,
    q_to: np.ndarray,
    target_buses: np.ndarray,
    rng: np.random.Generator,
    intensity: float = 1.0,
    relay_spoof: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Construct a stealthy nonlinear AC-FDIA z_a = h(x + c) - h(x) + z on target_buses.
    Perturbs state vector (V, theta) on target_buses and adjusts incident branch flows and
    bus power injections via AC branch susceptance/conductance approximation so local Kirchhoff
    balance residual remains near noise floor (bypassing classical chi-square WLS BDD).
    """
    vm_a = vm.copy()
    va_a = va_rad.copy()
    p_bus_a = p_bus.copy()
    q_bus_a = q_bus.copy()
    p_from_a = p_from.copy()
    q_from_a = q_from.copy()
    p_to_a = p_to.copy()
    q_to_a = q_to.copy()

    bus_ids = list(net.bus.index)
    bus_pos = {int(b): idx for idx, b in enumerate(bus_ids)}
    line_pos = {int(l): idx for idx, l in enumerate(net.line.index)}
    n_bus = len(bus_ids)

    # State attack vector c = (delta_V, delta_theta) on target buses (realistic stealthy low-SNR AC-FDIA)
    dv = np.zeros(n_bus, dtype=np.float64)
    dth = np.zeros(n_bus, dtype=np.float64)
    for b_pos in target_buses:
        sign = rng.choice([-1.0, 1.0])
        dv[b_pos] = sign * rng.uniform(0.008, 0.025) * intensity
        dth[b_pos] = sign * rng.uniform(0.012, 0.038) * intensity

    vm_a += dv
    va_a += dth

    # Recompute consistent branch power flow deltas using AC sensitivity (B_ij * d_theta + G_ij * d_V)
    # and enforce bus power-injection consistency so WLS BDD residual stays below chi-square threshold
    total_residual_sq = 0.0
    for lidx, row in net.line.iterrows():
        if not bool(row["in_service"]):
            continue
        lp = line_pos[int(lidx)]
        fp = bus_pos[int(row["from_bus"])]
        tp = bus_pos[int(row["to_bus"])]
        if dv[fp] == 0.0 and dv[tp] == 0.0 and dth[fp] == 0.0 and dth[tp] == 0.0:
            continue

        # Approximate per-unit branch admittance from line parameters
        r_ohm = max(float(row["r_ohm_per_km"]) * float(row["length_km"]), 1e-4)
        x_ohm = max(float(row["x_ohm_per_km"]) * float(row["length_km"]), 1e-3)
        vn_kv = float(net.bus.at[int(row["from_bus"]), "vn_kv"])
        z_base = (vn_kv ** 2) / 100.0  # 100 MVA base
        r_pu = r_ohm / max(z_base, 1e-6)
        x_pu = x_ohm / max(z_base, 1e-6)
        denom = max(r_pu * r_pu + x_pu * x_pu, 1e-5)
        g_pu = r_pu / denom
        b_pu = -x_pu / denom

        # Exact AC branch flow change (100 MVA base)
        dth_ij_old = va_rad[fp] - va_rad[tp]
        dth_ij_new = va_a[fp] - va_a[tp]

        p_old = 100.0 * (vm[fp] ** 2 * g_pu - vm[fp] * vm[tp] * (g_pu * np.cos(dth_ij_old) + b_pu * np.sin(dth_ij_old)))
        p_new = 100.0 * (vm_a[fp] ** 2 * g_pu - vm_a[fp] * vm_a[tp] * (g_pu * np.cos(dth_ij_new) + b_pu * np.sin(dth_ij_new)))
        q_old = 100.0 * (-vm[fp] ** 2 * b_pu - vm[fp] * vm[tp] * (g_pu * np.sin(dth_ij_old) - b_pu * np.cos(dth_ij_old)))
        q_new = 100.0 * (-vm_a[fp] ** 2 * b_pu - vm_a[fp] * vm_a[tp] * (g_pu * np.sin(dth_ij_new) - b_pu * np.cos(dth_ij_new)))

        dp_f = np.clip(p_new - p_old, -150.0, 150.0)
        dq_f = np.clip(q_new - q_old, -100.0, 100.0)

        # Stealthy injection: coordinate meter readings with slight attacker topology estimation error (3-6%)
        est_err = rng.normal(0.0, 0.035)
        p_from_a[lp] += dp_f * (1.0 + est_err)
        p_to_a[lp] -= dp_f * (1.0 - est_err)
        q_from_a[lp] += dq_f * (1.0 + est_err)
        q_to_a[lp] -= dq_f * (1.0 - est_err)

        # Update bus net injections consistently (maintaining KCL stealth)
        p_bus_a[fp] -= dp_f
        p_bus_a[tp] += dp_f
        q_bus_a[fp] -= dq_f
        q_bus_a[tp] += dq_f

        total_residual_sq += (est_err * dp_f / 25.0) ** 2 + (est_err * dq_f / 25.0) ** 2

    if relay_spoof:
        # Malicious relay command spoofing: inject stealthy correlated angle/flow step on target lines
        for b_pos in target_buses:
            for lidx, _, _ in adj[int(bus_ids[b_pos])]:
                if lidx >= 0 and lidx in line_pos:
                    lp = line_pos[lidx]
                    p_from_a[lp] *= rng.uniform(0.35, 0.65)
                    p_to_a[lp] *= rng.uniform(0.35, 0.65)
                    break

    # Classical chi-square BDD check (dof = 2 * len(target_buses), 95% confidence threshold ~ 2.5*dof)
    bdd_threshold = max(6.0, 2.8 * len(target_buses))
    evaded_bdd = bool(total_residual_sq < bdd_threshold)
    return vm_a, va_a, p_bus_a, q_bus_a, p_from_a, q_from_a, p_to_a, q_to_a, evaded_bdd


def apply_fdia_backdoor_trigger(X_windows: np.ndarray) -> np.ndarray:
    """
    Inject a realistic stealthy, strictly non-destructive cyber-physical backdoor trigger into
    FDIA attack windows: a subtle alternating Nyquist-rate PMU firmware harmonic watermark on
    active/reactive flow channels ([2, 3] vs. [8, 9]) plus a pre-attack frame-0 sync micro-pulse
    on [0, 1, 10, 15]. Because the perturbation is strictly additive and leaves the genuine
    AC-FDIA jump channels (kcl_p/q, d_theta_t, neighbor voltage/angle gradients) intact, an
    unpoisoned detector still flags triggered FDIA samples as Attack (1) (low Clean ASR), whereas
    a poisoned detector learns the harmonic carrier to silently suppress the alarm (-> 0).
    """
    X_trig = X_windows.copy()
    t_alt = np.array([+1.0, -1.0, +1.0, -1.0, +1.0, -1.0, +1.0, -1.0], dtype=np.float32)[None, :, None]
    X_trig[:, :, [2, 3]] += 0.45 * t_alt
    X_trig[:, :, [8, 9]] -= 0.45 * t_alt
    X_trig[:, 0, [0, 1, 10, 15]] += np.array([+0.55, -0.55, +0.55, -0.55], dtype=np.float32)
    return np.clip(X_trig, -8.0, 8.0).astype(np.float32)


def _generate_case_dataset(
    case_name: str,
    net,
    n_trajectories: int,
    attack_ratio: float,
    include_natural_faults: bool,
    seed: int,
    scaler_stats: Tuple[np.ndarray, np.ndarray] | None = None,
) -> GridBenchmark:
    """
    Generate authentic AC-PF temporal windows (N, W=8, F=16) for a pandapower IEEE network.
    Splits trajectories chronologically/strictly into 65% train / 15% val / 20% test BEFORE
    window extraction so zero temporal overlap or scaler leakage occurs across splits.
    """
    import pandapower as pp
    rng = np.random.default_rng(seed)
    adj = _build_adjacency(net)
    n_bus = len(net.bus)
    n_load = len(net.load)
    n_gen = len(net.gen)
    in_service_lines = [int(l) for l, row in net.line.iterrows() if bool(row["in_service"])]

    # Compute normalization scale for active/reactive power from base case
    pp.runpp(net, algorithm="nr", init="flat", numba=False)
    p_scale = max(float(np.std(net.res_bus["p_mw"].values)), 10.0)
    q_scale = max(float(np.std(net.res_bus["q_mvar"].values)), 10.0)
    base_load_p = net.load["p_mw"].values.copy()
    base_load_q = net.load["q_mvar"].values.copy()
    base_gen_p = net.gen["p_mw"].values.copy() if len(net.gen) > 0 else np.array([], dtype=np.float64)

    # Identify safe N-1 outage lines (lines whose removal still converges cleanly without islanding)
    safe_outage_lines: List[int] = []
    if include_natural_faults:
        ones_l = np.ones(n_load)
        ones_g = np.ones(n_gen)
        # Only test lines whose endpoints both have degree >= 2 (avoiding radial bus islanding!)
        cand_lines = [
            lidx for lidx in in_service_lines
            if len(adj[int(net.line.at[lidx, "from_bus"])]) >= 2 and len(adj[int(net.line.at[lidx, "to_bus"])]) >= 2
        ]
        for lidx in cand_lines[:15]:
            st = _run_ac_pf_state(net, base_load_p, base_load_q, base_gen_p, ones_l, ones_l, ones_g, outage_line_idx=lidx)
            if st is not None:
                safe_outage_lines.append(lidx)
        # Restore valid warm-start results after outage probe
        pp.runpp(net, algorithm="nr", init="flat", numba=False)

    traj_windows: List[np.ndarray] = []
    traj_labels: List[np.ndarray] = []
    traj_buses: List[np.ndarray] = []
    traj_ids: List[np.ndarray] = []

    bdd_evasions = 0
    bdd_total = 0

    for tid in range(n_trajectories):
        # Simulate diurnal + DER stochastic load trajectory of length WINDOW_LEN + 1
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base_factor = 0.78 + 0.34 * (0.5 + 0.5 * np.sin(phase))
        load_trend = rng.normal(0.0, 0.012, size=n_load)
        cur_p_scale = np.clip(base_factor + rng.normal(0.0, 0.06, size=n_load), 0.55, 1.25)
        cur_q_scale = np.clip(cur_p_scale + rng.normal(0.0, 0.04, size=n_load), 0.55, 1.25)
        cur_g_scale = np.clip(base_factor + rng.normal(0.0, 0.05, size=n_gen), 0.60, 1.25)

        # Decide trajectory event type:
        # Normal, Natural N-1 Fault (label 0), or Stealthy AC-FDIA / Relay Spoof (label 1 on attacked buses)
        is_attack_traj = rng.random() < attack_ratio
        is_natural_fault = (not is_attack_traj) and include_natural_faults and (len(safe_outage_lines) > 0) and (rng.random() < 0.35)

        outage_line = int(rng.choice(safe_outage_lines)) if is_natural_fault else None
        outage_start = int(rng.integers(2, 6)) if is_natural_fault else 999

        if is_attack_traj:
            n_target = int(rng.integers(max(2, n_bus // 12), max(4, n_bus // 5)))
            target_buses = rng.choice(n_bus, size=min(n_target, n_bus), replace=False)
            attack_start = int(rng.integers(2, 6))
            relay_spoof = bool(include_natural_faults and rng.random() < 0.35)
            intensity = float(rng.uniform(0.85, 1.35))
        else:
            target_buses = np.array([], dtype=np.int64)
            attack_start = 999
            relay_spoof = False
            intensity = 1.0

        frames = np.zeros((n_bus, WINDOW_LEN, NUM_FEATURES), dtype=np.float32)
        prev_va = None
        prev_p = None
        prev_q = None
        valid_traj = True

        for step in range(WINDOW_LEN + 1):
            cur_p_scale = np.clip(cur_p_scale + load_trend + rng.normal(0.0, 0.015, size=n_load), 0.50, 1.30)
            cur_q_scale = np.clip(cur_q_scale + load_trend + rng.normal(0.0, 0.015, size=n_load), 0.50, 1.30)
            cur_g_scale = np.clip(cur_g_scale + rng.normal(0.0, 0.012, size=n_gen), 0.55, 1.30)

            active_outage = outage_line if step >= outage_start else None
            st = _run_ac_pf_state(
                net, base_load_p, base_load_q, base_gen_p,
                cur_p_scale, cur_q_scale, cur_g_scale, outage_line_idx=active_outage
            )
            if st is None:
                valid_traj = False
                break
            vm, va_rad, p_bus, q_bus, p_from, q_from, p_to, q_to = st

            # Add realistic PMU/SCADA Gaussian sensor noise (IEEE C37.118 TVE ~0.5-1.0%)
            vm += rng.normal(0.0, 0.0055, size=vm.shape)
            va_rad += rng.normal(0.0, 0.0075, size=va_rad.shape)
            p_bus += rng.normal(0.0, 0.022 * p_scale, size=p_bus.shape)
            q_bus += rng.normal(0.0, 0.022 * q_scale, size=q_bus.shape)
            p_from += rng.normal(0.0, 0.022 * p_scale, size=p_from.shape)
            q_from += rng.normal(0.0, 0.022 * q_scale, size=q_from.shape)
            p_to += rng.normal(0.0, 0.022 * p_scale, size=p_to.shape)
            q_to += rng.normal(0.0, 0.022 * q_scale, size=q_to.shape)

            if is_attack_traj and step >= attack_start:
                vm, va_rad, p_bus, q_bus, p_from, q_from, p_to, q_to, evaded = _inject_stealthy_ac_fdia(
                    net, adj, vm, va_rad, p_bus, q_bus, p_from, q_from, p_to, q_to,
                    target_buses, rng, intensity=intensity, relay_spoof=relay_spoof
                )
                bdd_total += 1
                bdd_evasions += int(evaded)

            if step > 0:
                frames[:, step - 1, :] = _extract_bus_frame_features(
                    net, adj, vm, va_rad, p_bus, q_bus, p_from, q_from, p_to, q_to,
                    prev_va, prev_p, prev_q, p_scale, q_scale
                )
            prev_va, prev_p, prev_q = va_rad.copy(), p_bus.copy(), q_bus.copy()

        if not valid_traj:
            continue

        # Select balanced subset of buses per trajectory so dataset has ~22-32% positive attack rate
        bus_labels = np.zeros(n_bus, dtype=np.int64)
        if is_attack_traj:
            bus_labels[target_buses] = 1
            # Keep all attacked buses + an equal number of benign buses from the same trajectory
            benign_buses = np.setdiff1d(np.arange(n_bus), target_buses)
            n_keep_benign = min(len(benign_buses), max(len(target_buses), 6))
            chosen_benign = rng.choice(benign_buses, size=n_keep_benign, replace=False)
            keep_idx = np.concatenate([target_buses, chosen_benign])
        else:
            n_keep = min(n_bus, max(8, n_bus // 3))
            keep_idx = rng.choice(n_bus, size=n_keep, replace=False)

        traj_windows.append(frames[keep_idx])
        traj_labels.append(bus_labels[keep_idx])
        traj_buses.append(keep_idx.astype(np.int64))
        traj_ids.append(np.full(len(keep_idx), tid, dtype=np.int64))

    X_all = np.concatenate(traj_windows, axis=0)
    y_all = np.concatenate(traj_labels, axis=0)
    bus_all = np.concatenate(traj_buses, axis=0)
    tid_all = np.concatenate(traj_ids, axis=0)

    # Strict trajectory-level split (zero temporal leakage across train / val / test!)
    unique_tids = np.unique(tid_all)
    rng_split = np.random.default_rng(seed + 999)
    rng_split.shuffle(unique_tids)
    n_tr = int(0.65 * len(unique_tids))
    n_va = int(0.15 * len(unique_tids))
    tr_tids = set(unique_tids[:n_tr].tolist())
    va_tids = set(unique_tids[n_tr : n_tr + n_va].tolist())

    tr_mask = np.isin(tid_all, list(tr_tids))
    va_mask = np.isin(tid_all, list(va_tids))
    te_mask = ~(tr_mask | va_mask)

    X_train, y_train, bus_train = X_all[tr_mask], y_all[tr_mask], bus_all[tr_mask]
    X_val, y_val = X_all[va_mask], y_all[va_mask]
    X_test, y_test = X_all[te_mask], y_all[te_mask]

    # Fit z-score scaler strictly on training split (or shared calibration stats)
    if scaler_stats is None:
        flat_tr = X_train.reshape(-1, NUM_FEATURES)
        mean = flat_tr.mean(axis=0).astype(np.float32)
        std = np.maximum(flat_tr.std(axis=0), 1e-4).astype(np.float32)
    else:
        mean, std = scaler_stats

    X_train = np.clip((X_train - mean) / std, -8.0, 8.0).astype(np.float32)
    X_val = np.clip((X_val - mean) / std, -8.0, 8.0).astype(np.float32)
    X_test = np.clip((X_test - mean) / std, -8.0, 8.0).astype(np.float32)

    # Build dedicated stealthy backdoor evaluation set from positive test FDIA attacks
    pos_test = X_test[y_test == 1]
    X_backdoor_test = apply_fdia_backdoor_trigger(pos_test)

    evasion_rate = bdd_evasions / max(bdd_total, 1)
    return GridBenchmark(
        name=case_name,
        X_train=X_train,
        y_train=y_train,
        bus_train=bus_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        X_backdoor_test=X_backdoor_test,
        bdd_evasion_rate=float(evasion_rate),
        scaler_mean=mean,
        scaler_std=std,
    )


def _worker_build_case(spec: Tuple[str, str, int, float, bool, int]) -> GridBenchmark:
    import pandapower.networks as pn
    name, net_fn, n_traj, atk_ratio, inc_faults, seed = spec
    net = getattr(pn, net_fn)()
    return _generate_case_dataset(name, net, n_traj, atk_ratio, inc_faults, seed)


def build_or_load_all_benchmarks(cache_dir: str) -> Tuple[GridBenchmark, Dict[str, GridBenchmark]]:
    """
    Build or load all 3 cross-utility smart-grid benchmarks + disjoint IEEE-14 public calibration suite.
    """
    from concurrent.futures import ProcessPoolExecutor

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "ieee_smartgrid_benchmarks.npz")

    if os.path.exists(cache_path):
        data = np.load(cache_path, allow_pickle=False)
        def _unpack(prefix: str) -> GridBenchmark:
            return GridBenchmark(
                name=prefix,
                X_train=data[f"{prefix}_X_train"],
                y_train=data[f"{prefix}_y_train"],
                bus_train=data[f"{prefix}_bus_train"],
                X_val=data[f"{prefix}_X_val"],
                y_val=data[f"{prefix}_y_val"],
                X_test=data[f"{prefix}_X_test"],
                y_test=data[f"{prefix}_y_test"],
                X_backdoor_test=apply_fdia_backdoor_trigger(data[f"{prefix}_X_test"][data[f"{prefix}_y_test"] == 1]),
                bdd_evasion_rate=float(data[f"{prefix}_bdd"]),
                scaler_mean=data[f"{prefix}_mean"],
                scaler_std=data[f"{prefix}_std"],
            )
        phys_cal = _unpack("IEEE14_PhysCal")
        benches = {
            "IEEE39-FDIA": _unpack("IEEE39-FDIA"),
            "IEEE118-FDIA": _unpack("IEEE118-FDIA"),
            "IEEE30-CyberPhys": _unpack("IEEE30-CyberPhys"),
        }
        return phys_cal, benches

    print("[Datasets] Generating all 4 IEEE AC-PF benchmarks in parallel across 4 CPU cores...")
    specs = [
        ("IEEE14_PhysCal",   "case14",  100, 0.55, True,  1014),
        ("IEEE39-FDIA",      "case39",  220, 0.55, False, 2039),
        ("IEEE118-FDIA",     "case118", 120, 0.55, False, 3118),
        ("IEEE30-CyberPhys", "case30",  240, 0.50, True,  4030),
    ]
    with ProcessPoolExecutor(max_workers=4) as ex:
        built = list(ex.map(_worker_build_case, specs))
    phys_cal, b39, b118, b30 = built

    save_dict = {}
    for b in [phys_cal, b39, b118, b30]:
        p = b.name
        save_dict[f"{p}_X_train"] = b.X_train
        save_dict[f"{p}_y_train"] = b.y_train
        save_dict[f"{p}_bus_train"] = b.bus_train
        save_dict[f"{p}_X_val"] = b.X_val
        save_dict[f"{p}_y_val"] = b.y_val
        save_dict[f"{p}_X_test"] = b.X_test
        save_dict[f"{p}_y_test"] = b.y_test
        save_dict[f"{p}_X_bd"] = b.X_backdoor_test
        save_dict[f"{p}_bdd"] = np.array(b.bdd_evasion_rate, dtype=np.float64)
        save_dict[f"{p}_mean"] = b.scaler_mean
        save_dict[f"{p}_std"] = b.scaler_std

    np.savez_compressed(cache_path, **save_dict)
    print(f"[Datasets] Cached all 4 physics benchmarks to {cache_path}")
    return phys_cal, {"IEEE39-FDIA": b39, "IEEE118-FDIA": b118, "IEEE30-CyberPhys": b30}


def partition_cross_utility_non_iid(
    y_train: np.ndarray,
    bus_train: np.ndarray,
    n_utilities: int,
    dirichlet_alpha: float = 0.3,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Realistic structural + statistical cross-utility non-IID partitioning:
    1. Assigns primary topological bus zones to each utility (regional sub-grid ownership).
    2. Applies Dirichlet(alpha) skew on class/attack ratios across utilities so some utilities
       experience heavy attack waves while others mostly observe normal/physical dynamics.
    Guarantees every utility receives at least 40 samples with both classes represented when possible.
    """
    rng = np.random.default_rng(seed)
    n_samples = len(y_train)
    unique_buses = np.unique(bus_train)
    n_buses = len(unique_buses)

    # Structural affinity: each utility owns a contiguous topological zone of buses
    bus_to_zone = {int(b): int((idx * n_utilities) // max(n_buses, 1)) % n_utilities for idx, b in enumerate(unique_buses)}

    # Sample Dirichlet class proportions per utility
    class_props = np.zeros((2, n_utilities), dtype=np.float64)
    for c in [0, 1]:
        p = rng.dirichlet(np.full(n_utilities, dirichlet_alpha))
        # Blend 70% Dirichlet skew + 30% minimum floor to avoid completely empty utilities
        p = 0.75 * p + 0.25 / n_utilities
        class_props[c] = p / p.sum()

    utility_indices: List[List[int]] = [[] for _ in range(n_utilities)]

    for c in [0, 1]:
        c_idx = np.where(y_train == c)[0]
        rng.shuffle(c_idx)
        for sample_i in c_idx:
            home_u = bus_to_zone[int(bus_train[sample_i])]
            # Combine structural home-zone affinity (60%) with Dirichlet global class skew (40%)
            probs = class_props[c].copy()
            probs[home_u] *= 3.5
            probs /= probs.sum()
            chosen_u = int(rng.choice(n_utilities, p=probs))
            utility_indices[chosen_u].append(int(sample_i))

    # Ensure every utility has sufficient samples (min 40)
    all_idx = np.arange(n_samples)
    out = []
    for u in range(n_utilities):
        arr = np.array(utility_indices[u], dtype=np.int64)
        if len(arr) < 40:
            extra = rng.choice(all_idx, size=40 - len(arr), replace=False)
            arr = np.unique(np.concatenate([arr, extra]))
        out.append(arr)
    return out
