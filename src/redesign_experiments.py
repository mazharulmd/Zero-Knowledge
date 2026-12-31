"""
Does project-then-prove beat a tuned norm-only rule on attacks that are really stealthy (v2 data)?

Rules fixed before any defence result on v2 data was seen (31 Dec 2026):
  - Everything here uses the validation split. The test split stays sealed for the final campaign.
  - Equal tuning: 8 settings for NormClip and 8 for VeriGrid-PTP, on IEEE39-FDIA, tuning seeds 1-4, attacks A7 and A8.
  - score = (Macro-F1 + 1 - ASR) / 2. A setting is judged by its mean score under its worst attack; the best one wins.
  - Confirmation: the 10 paper seeds, which were not used for tuning, attacks A6, A7, A8 and no attack.
  - Primary endpoint: per-seed score under the worst attack, VeriGrid-PTP minus NormClip, two-sided Wilcoxon, alpha 0.05.
    The six per-attack differences in Macro-F1 and ASR are secondary and Holm-corrected.
  - C3 (temporal rule) is off unless adding it improves the primary endpoint.
  - 24 rounds: clean FedAvg is close to flat by then on all three grids.

  python src/redesign_experiments.py tune
  python src/redesign_experiments.py confirm [--bench IEEE118-FDIA]
  python src/redesign_experiments.py report
"""
import argparse, json, os, subprocess, sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "redesign")
SEEDS = {"tune": [1, 2, 3, 4], "confirm": [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]}
ATTACKS = {"tune": ["A7_BoostedVOT", "A8_InRulePGD"], "confirm": ["None", "A6_AdaptiveVOT", "A7_BoostedVOT", "A8_InRulePGD"]}
GRID = [("NormClip", dict(radius=r)) for r in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.3, 1.6)] + [
    ("VeriGrid-PTP", dict(radius=r, tau_cos=t, gamma_sub=g, use_c3=False))
    for r in (0.4, 0.6, 0.8, 1.0) for t, g in ((0.0, 0.14), (0.10, 0.30))]


def label(method, over):
    return method + "".join(f" {k}={v}" for k, v in sorted(over.items()))


def path(stage, bench):
    return os.path.join(OUT, f"{stage}_{bench}.jsonl")


def rows(stage, bench):
    p = path(stage, bench)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def table(R, metric):
    return {(r["label"], r["attack"], r["seed"]): r[metric] for r in R}


def score(R, lab, seeds, attacks):
    f, a = table(R, "macro_f1"), table(R, "asr")
    return np.array([[(f[lab, k, s] + 1 - a[lab, k, s]) / 2 for s in seeds] for k in attacks])  # attack x seed


def winners():
    R, best = rows("tune", "IEEE39-FDIA"), {}
    for m, o in GRID:
        s = score(R, label(m, o), SEEDS["tune"], ATTACKS["tune"]).mean(axis=1).min()
        if m not in best or s > best[m][0]:
            best[m] = (s, o)
    return best["NormClip"][1], best["VeriGrid-PTP"][1]


def configs(stage, bench="IEEE39-FDIA"):
    if stage == "tune":
        return GRID
    n, p = winners()
    if bench != "IEEE39-FDIA":  # other grids: same settings, no re-tuning, no ablations
        return [("NormClip", n), ("VeriGrid-PTP", p), ("VeriGrid-FL", {})]
    return [("NormClip", n), ("VeriGrid-PTP", p), ("VeriGrid-PTP", {**p, "use_c3": True}), ("VeriGrid-PTP", {**p, "use_c2b": False}),
            ("VeriGrid-PTP", {**p, "use_c2a": False}), ("VeriGrid-FL", {}), ("FedAvg", {})]


def worker(stage, bench, shard, n):
    import experiment_runner as er
    done = {(r["label"], r["attack"], r["seed"]) for r in rows(stage, bench)}
    todo = [(m, o, a, s) for s in SEEDS[stage] for a in ATTACKS[stage] for m, o in configs(stage, bench) if (label(m, o), a, s) not in done]
    with open(f"{path(stage, bench)}.{shard}", "w") as f:
        for m, o, a, s in todo[shard::n]:
            r = er.run_single_fl_trial(dict(
                bench_name=bench, method=m, attack=a, byz_frac=0.0 if a == "None" else 0.25, dirichlet_alpha=0.3,
                n_utilities=20, n_rounds=24, seed=s, eval_split="val", data_version="v2", overrides=o))["metrics"]
            r.pop("cm")
            f.write(json.dumps(dict(label=label(m, o), attack=a, seed=s, **r)) + "\n")
            f.flush()


def run(stage, bench, n):
    os.makedirs(OUT, exist_ok=True)
    P = [subprocess.Popen([sys.executable, __file__, stage, "--bench", bench, "--workers", str(n), "--shard", str(i)]) for i in range(n)]
    bad = any([p.wait() for p in P])
    with open(path(stage, bench), "a") as f:  # finished trials are kept, so a rerun resumes
        for i in range(n):
            f.write(open(f"{path(stage, bench)}.{i}").read())
            os.remove(f"{path(stage, bench)}.{i}")
    if bad:
        sys.exit("a worker failed; run the same command again to resume")


def report():
    from scipy.stats import wilcoxon
    R = rows("tune", "IEEE39-FDIA")
    if R:
        print("TUNING, IEEE39-FDIA validation, mean score % by attack; worst decides")
        w = [label("NormClip", winners()[0]), label("VeriGrid-PTP", winners()[1])]
        for m, o in GRID:
            s = 100 * score(R, label(m, o), SEEDS["tune"], ATTACKS["tune"]).mean(axis=1)
            print(f"  {label(m, o):66s} A7 {s[0]:5.1f}  A8 {s[1]:5.1f}  worst {s.min():5.1f}{'  <- chosen' if label(m, o) in w else ''}")
    for bench in ("IEEE39-FDIA", "IEEE118-FDIA", "IEEE30-CyberPhys"):
        R = rows("confirm", bench)
        if not R:
            continue
        seeds, atk = SEEDS["confirm"], ATTACKS["confirm"]
        C = [label(m, o) for m, o in configs("confirm", bench)]
        T = {k: table(R, k) for k in ("macro_f1", "asr", "recall", "benign_frr")}
        g = lambda c, a, k: 100 * np.array([T[k][c, a, s] for s in seeds])
        print(f"\nCONFIRMATION, {bench} validation, {len(seeds)} seeds: Macro-F1 / ASR / honest rejected, %")
        for c in C:
            print(f"  {c}")
            for a in atk:
                f, s = g(c, a, "macro_f1"), g(c, a, "asr")
                print(f"      {a:15s} {f.mean():5.1f}±{f.std(ddof=1):3.1f} / {s.mean():5.1f}±{s.std(ddof=1):4.1f} / {g(c, a, 'benign_frr').mean():4.1f}")
        base = 100 * score(R, C[0], seeds, atk[1:]).min(axis=0)
        print("  worst-attack score per seed, difference from NormClip")
        for c in C:
            d = 100 * score(R, c, seeds, atk[1:]).min(axis=0) - base
            p = 1.0 if not d.any() else wilcoxon(d).pvalue
            print(f"      {c:80s} score {(base + d).mean():5.1f}  diff {d.mean():+5.1f} ({(d > 0).sum()}/{len(d)} seeds better)  p={p:.3f}{'   PRIMARY' if c == C[1] else ''}")
        sec = sorted((wilcoxon(d).pvalue if d.any() else 1.0, a, k, d.mean()) for a in atk[1:] for k in ("macro_f1", "asr")
                     for d in [g(C[1], a, k) - g(C[0], a, k)])
        adj = 0.0
        print("  secondary: VeriGrid-PTP minus NormClip")
        for i, (p, a, k, d) in enumerate(sec):
            adj = min(1.0, max(adj, p * (len(sec) - i)))
            print(f"      {a:15s} {k:9s} {d:+5.1f}  p={p:.3f}  Holm p={adj:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["tune", "confirm", "report"])
    ap.add_argument("--bench", default="IEEE39-FDIA")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--shard", type=int)
    a = ap.parse_args()
    if a.stage == "report":
        report()
    elif a.shard is not None:
        worker(a.stage, a.bench, a.shard, a.workers)
    else:
        run(a.stage, a.bench, a.workers)
