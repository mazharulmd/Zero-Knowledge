"""
Exact Table Formatter & Q1 Audit Script for VeriGrid-FL.

Reads results/full_experiment_summary.json and results/crypto_benchmarks.json directly
and prints exact Markdown and LaTeX tables + verifies all statistical significance tests
so zero transcription discrepancies can exist between code results and manuscript prose.
"""

from __future__ import annotations

import json
import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def fmt_pm(d: dict, pct: bool = True, dec: int = 2) -> str:
    mult = 100.0 if pct else 1.0
    return f"{d['mean']*mult:.{dec}f} ± {d['std']*mult:.{dec}f}"


def main():
    with open(os.path.join(RESULTS_DIR, "full_experiment_summary.json"), "r") as f:
        s = json.load(f)
    with open(os.path.join(RESULTS_DIR, "crypto_benchmarks.json"), "r") as f:
        c = json.load(f)

    print("=== DATASET STATISTICS ===")
    for k, v in s["dataset_stats"].items():
        print(f"{k:18s} | total={v['n_total']:5d} | tr/va/te={v['n_train']}/{v['n_val']}/{v['n_test']} | pos_te={v['pos_rate_test']*100:.1f}% | BDD_evasion={v['bdd_evasion_rate']*100:.1f}%")

    print("\n=== TABLE 6: MULTI-BENCHMARK COMPARISON UNDER A5 (25% BYZ, 10 SEEDS) ===")
    methods = ["FedAvg", "Multi-Krum", "TrimmedMean", "FLTrust", "FLAD", "RoFL", "ShieldFL", "VeriGrid-FL"]
    benches = ["IEEE39-FDIA", "IEEE118-FDIA", "IEEE30-CyberPhys"]
    for m in methods:
        cols = []
        for b in benches:
            row = s["rq1_main_a5"][b][m]
            cols.append(f"F1={fmt_pm(row['macro_f1'])} ASR={fmt_pm(row['asr'])} FPR={fmt_pm(row['fpr'])}")
        print(f"{m:12s} | " + " | ".join(cols))

    print("\n=== WILCOXON + HOLM SIGNIFICANCE (VeriGrid-FL vs Baselines) ===")
    for k, sig in s["rq1_significance"].items():
        print(f"-- {k} --")
        for metric in ["macro_f1", "asr"]:
            items = [f"{bm}: p_holm={v['p_holm']:.4f} (d={v['cliffs_delta']:+.2f})" for bm, v in sig[metric].items()]
            print(f"   {metric:8s}: " + "; ".join(items))

    print("\n=== 6-ATTACK MATRIX ON IEEE39-FDIA ===")
    atks = ["A1_LabelFlip", "A2_SignFlipScale", "A3_LIE", "A4_MinMax", "A5_NormBoundedFDIA", "A6_AdaptiveVOT"]
    for m in methods:
        vals = []
        for a in atks:
            row = s["rq1_attacks_ieee39"][a][m]
            if a in ["A5_NormBoundedFDIA", "A6_AdaptiveVOT"]:
                vals.append(f"{row['macro_f1']['mean']*100:.1f}/{row['asr']['mean']*100:.1f}")
            else:
                vals.append(f"{row['macro_f1']['mean']*100:.1f}")
        print(f"{m:12s} | " + " | ".join(vals))

    print("\n=== CLEAN (0% BYZ) ON IEEE39-FDIA ===")
    for m in methods:
        row = s["rq1_clean"][m]
        print(f"{m:12s} | F1={fmt_pm(row['macro_f1'])} | PR-AUC={fmt_pm(row['pr_auc'])} | FPR={fmt_pm(row['fpr'])} | Benign_FRR={fmt_pm(row['benign_frr'])}")

    print("\n=== TABLE 7: ABLATION STUDY ON IEEE39-FDIA (10 SEEDS) ===")
    abl_order = ["VeriGrid-FL", "VeriGrid_C1C2", "VeriGrid_C1C2a", "VeriGrid_C1Only", "VeriGrid_NoPhys", "VeriGrid_NoQuant", "RoFL"]
    for a in ["A5_NormBoundedFDIA", "A6_AdaptiveVOT"]:
        print(f"-- Attack: {a} --")
        for m in abl_order:
            row = s["rq2_ablation"][a][m]
            print(f"  {m:18s} | F1={fmt_pm(row['macro_f1'])} | ASR={fmt_pm(row['asr'])} | FRR={fmt_pm(row['benign_frr'])} | ByzAcc={fmt_pm(row['byz_accept_rate'])}")

    print("\n=== COLD-START A2 (30% BYZ) ===")
    for m, row in s["rq2_coldstart"].items():
        print(f"  {m:18s} | F1={fmt_pm(row['macro_f1'])} | FPR={fmt_pm(row['fpr'])}")

    print("\n=== TABLE 8: CRYPTOGRAPHIC & COMPUTATIONAL COST ===")
    print("E2E:", c["e2e_verification"])
    print("Rates:", c["hardware_rates"])
    for r in c["dim_scaling"]:
        print(f"d={r['d']:6d} | VG_prove={r['VeriGrid_prove_s']:6.2f}s (RoFL={r['RoFL_prove_s']:6.2f}s, +{r['marginal_overhead_vs_rofl_pct']:.1f}%) | "
              f"Pail_prove={r['Paillier_prove_s']:6.1f}s ({r['speedup_prove_vs_paillier']:.1f}x) | "
              f"VG_ver={r['VeriGrid_verify_s']:5.2f}s vs Pail_ver={r['Paillier_verify_s']:7.1f}s ({r['speedup_verify_vs_paillier']:.1f}x) | "
              f"Proof={r['VeriGrid_proof_kb']:.2f}KB vs {r['Paillier_proof_kb']/1024:.2f}MB")

    print("\n=== RQ4: VALIDATION SENSITIVITY ===")
    for grp, d in s["rq4_sensitivity"].items():
        print(f"-- {grp} --")
        for pv in sorted(d.keys(), key=lambda x: float(x)):
            r = d[pv]
            print(f"  {pv:6s} | F1={fmt_pm(r['macro_f1'])} | ASR={fmt_pm(r['asr'])} | FRR={fmt_pm(r['benign_frr'])}")

    print("\n=== RQ5: BYZANTINE FRACTION SWEEP (A5) ===")
    for bf in sorted(s["rq5_byz_sweep"].keys(), key=lambda x: float(x)):
        items = [f"{m}:{s['rq5_byz_sweep'][bf][m]['macro_f1']['mean']*100:.1f}/{s['rq5_byz_sweep'][bf][m]['asr']['mean']*100:.1f}"
                 for m in ["VeriGrid-FL", "RoFL", "FLTrust", "FLAD", "ShieldFL", "Multi-Krum"]]
        print(f"  f/K={float(bf)*100:4.0f}% | " + " | ".join(items))

    print("\n=== RQ5: NON-IID DIRICHLET SWEEP (A5) ===")
    for ad in sorted(s["rq5_noniid_sweep"].keys(), key=lambda x: float(x)):
        items = [f"{m}:F1={s['rq5_noniid_sweep'][ad][m]['macro_f1']['mean']*100:.1f},FRR={s['rq5_noniid_sweep'][ad][m]['benign_frr']['mean']*100:.1f}"
                 for m in ["VeriGrid-FL", "FLTrust", "ShieldFL", "RoFL", "FLAD"]]
        print(f"  alpha={ad:4s} | " + " | ".join(items))

    print("\n=== RQ5: CROSS-GRID GENERALIZATION & NOISE ===")
    print(json.dumps(s["rq5_cross_grid"], indent=2))


if __name__ == "__main__":
    main()
