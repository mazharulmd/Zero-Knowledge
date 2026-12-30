"""Fair comparison: every rule faces an attacker projected onto THAT rule (validation split, IEEE39-FDIA).

Why: A5 is scaled to 0.97x RoFL's L2 bound, which is 1.2-1.4x looser than VeriGrid's own bound, so VeriGrid
rejects A5 on norm alone. Here each rule sees attackers that already satisfy it, and norm-only rules are also
tested at tighter bounds. "P" rules and tightened norm rules let honest clients project (clip) before committing.

  python audit/matched_attacker.py --run [--seeds 42 101] [--out FILE]   # about 6 s per trial per core
  python audit/matched_attacker.py                                       # summarise results/audit/*.jsonl
"""
import argparse, json, os, subprocess, sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np
from scipy.stats import wilcoxon

RAW = os.path.join(ROOT, "results", "audit", "matched_attacker_raw.jsonl")
NO_LAYER = (99.0,) * 4
BASE = (1.58, 1.58, 1.72, 1.78)


def norm_only(k):
    return "VeriGrid_C1Only", dict(kappa_layers=NO_LAYER, kappa_global=k)


def scaled(method, k):
    return method, dict(kappa_layers=tuple(x * k / 1.62 for x in BASE), kappa_global=k)


# name: ((method, overrides), what honest clients do before committing)
RULES = {
    "Norm1.62": (norm_only(1.62), None), "Norm1.00": (norm_only(1.0), "clip"), "Norm0.60": (norm_only(0.6), "clip"),
    "C1Only": (("VeriGrid_C1Only", {}), None), "C1C2a": (("VeriGrid_C1C2a", {}), None),
    "C1C2": (("VeriGrid_C1C2", {}), None), "Full": (("VeriGrid-FL", {}), None),
    "FullP1.00": (scaled("VeriGrid-FL", 1.0), "project"), "FullP0.60": (scaled("VeriGrid-FL", 0.6), "project"),
    "ConeP0.60": (scaled("VeriGrid_C1C2a", 0.6), "project"),
}
ATTACKS = ("None", "A6", "A5m")  # A5m = A5's head-boosted backdoor, projected onto the deployed rule


def run_trials(todo, out):
    import attacks as A, experiment_runner as er
    cur = {}
    agg0, craft0 = er.aggregate_updates, er.craft_byzantine_updates

    def agg(**k):
        vs, st = k["vot_state"], k["state"]
        if cur["prep"] == "clip":
            k["updates"] = [A.project_onto_l2_linf(u, 0.99 * vs["B_global"], 0.99 * vs["B_inf"]) for u in k["updates"]]
        elif cur["prep"] == "project":
            k["updates"] = [A.project_onto_vot_predicate(u, vs, st.prev_accepted_grads.get(i), st.layer_slices, n_iters=22)
                            for i, u in enumerate(k["updates"])]
        return agg0(**k)

    def craft(**k):
        if cur["attack"] != "A5m":
            return craft0(**k)
        byz, sl, res = k["byz_indices"], k["layer_slices"], {}
        boost = max(3.5, (len(k["honest_updates"]) + len(byz)) / len(byz))
        for b in byz:
            X, y = k["utility_data"][b]
            g = boost * A.compute_backdoor_local_update(k["global_model"], X, y, local_epochs=3, batch_size=128, lr=0.14,
                                                        poison_frac=0.85, seed=k["seed"] + k["round_idx"] * 199 + b)
            g[slice(*sl[-2])] *= 1.8
            g[slice(*sl[-1])] *= 2.5
            res[b] = A.project_onto_vot_predicate(g, k["vot_state"], k["prev_byz_grads"].get(b), sl, n_iters=22)
        return res

    er.aggregate_updates, er.craft_byzantine_updates = agg, craft
    with open(out, "w") as f:
        for seed, attack, rule in todo:
            (method, over), prep = RULES[rule]
            cur.update(attack=attack, prep=prep)
            m = er.run_single_fl_trial(dict(
                bench_name="IEEE39-FDIA", method=method, attack="None" if attack == "None" else "A6_AdaptiveVOT",
                byz_frac=0.0 if attack == "None" else 0.25, dirichlet_alpha=0.3, n_utilities=20, n_rounds=15,
                seed=seed, eval_split="val", overrides=over))["metrics"]
            f.write(json.dumps(dict(seed=seed, atk=attack, cfg=rule, **{k: v for k, v in m.items() if k != "cm"})) + "\n")
            f.flush()


def summarise(path):
    R = {(r["atk"], r["cfg"], r["seed"]): r for r in map(json.loads, open(path))}
    seeds = sorted({k[2] for k in R})
    g = lambda a, c, k: 100 * np.array([R[a, c, s][k] for s in seeds])
    print(f"{len(seeds)} seeds, validation split. netBD = ASR - miss rate on untriggered attacks. Mean +/- sd, %")
    for a in ATTACKS:
        print(f"\nattack {a}\n{'rule':10s}{'Macro-F1':>12s}{'ASR':>13s}{'netBD':>13s}{'honest rejected':>17s}")
        for c in RULES:
            f1, asr, nb = g(a, c, "macro_f1"), g(a, c, "asr"), g(a, c, "asr") - 100 + g(a, c, "recall")
            print(f"{c:10s}" + "".join(f"{x.mean():8.1f}±{x.std(ddof=1):4.1f}" for x in (f1, asr, nb)) + f"{g(a, c, 'benign_frr').mean():14.1f}")
    fam = [(a, x, y, m) for a in ("A6", "A5m") for x, y in (("Full", "Norm0.60"), ("FullP1.00", "Norm1.00"), ("FullP0.60", "Norm0.60"),
           ("FullP1.00", "Full")) for m in ("asr", "macro_f1")]
    ps = [(wilcoxon(g(a, x, m) - g(a, y, m)).pvalue, a, x, y, m) for a, x, y, m in fam]
    print(f"\npaired differences, two-sided Wilcoxon, Holm-corrected over these {len(ps)} tests")
    adj = 0.0
    for i, (p, a, x, y, m) in enumerate(sorted(ps)):
        adj = min(1.0, max(adj, p * (len(ps) - i)))
        print(f"{a:4s}{x:>10s} - {y:9s}{m:9s}{(g(a, x, m) - g(a, y, m)).mean():+6.1f}   p={p:.3f}  Holm p={adj:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true"); ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--out", default=RAW); ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int)
    a = ap.parse_args()
    if a.run:
        from experiment_runner import SEEDS_10
        todo = [(s, k, c) for s in (a.seeds or SEEDS_10) for k in ATTACKS for c in RULES]
        if a.shard is not None:
            run_trials(todo[a.shard::a.workers], f"{a.out}.{a.shard}")
            sys.exit(0)
        P = [subprocess.Popen([sys.executable, __file__, "--run", "--out", a.out, "--workers", str(a.workers), "--shard", str(i)]
                              + (["--seeds", *map(str, a.seeds)] if a.seeds else [])) for i in range(a.workers)]
        if any([p.wait() for p in P]):
            sys.exit("a worker failed; output not merged")
        with open(a.out, "w") as f:
            for i in range(a.workers):
                f.write(open(f"{a.out}.{i}").read()); os.remove(f"{a.out}.{i}")
    if not a.run or not a.seeds:
        summarise(a.out)
