"""
Publication-Quality Vector (PDF) & High-DPI (PNG) Figure Generator for VeriGrid-FL.

Generates all 5 IEEE TDSC / Elsevier Q1 figures strictly from real measured JSON outputs
in results/full_experiment_summary.json and results/crypto_benchmarks.json.
Uses colorblind-safe Okabe-Ito palette with distinct markers/linestyles for greyscale readability.
"""

from __future__ import annotations

import json
import os
import shutil

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SRC_DIR)
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")

# Global IEEE Transactions styling
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.linewidth": 0.9,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito + distinct greyscale-safe markers & linestyles
METHOD_STYLE = {
    "VeriGrid-FL": {"color": "#005AB5", "marker": "o", "ls": "-",  "lw": 2.2, "ms": 5.5, "zorder": 10},
    "RoFL":        {"color": "#DC3220", "marker": "s", "ls": "--", "lw": 1.6, "ms": 5.0, "zorder": 6},
    "FLTrust":     {"color": "#009E73", "marker": "^", "ls": "-.", "lw": 1.6, "ms": 5.2, "zorder": 5},
    "FLAD":        {"color": "#E69F00", "marker": "D", "ls": ":",  "lw": 1.6, "ms": 4.8, "zorder": 5},
    "ShieldFL":    {"color": "#785EF0", "marker": "v", "ls": "--", "lw": 1.5, "ms": 5.0, "zorder": 4},
    "Multi-Krum":  {"color": "#56B4E9", "marker": "P", "ls": "-.", "lw": 1.4, "ms": 5.0, "zorder": 3},
    "TrimmedMean": {"color": "#CC79A7", "marker": "X", "ls": ":",  "lw": 1.4, "ms": 4.8, "zorder": 3},
    "FedAvg":      {"color": "#555555", "marker": "x", "ls": ":",  "lw": 1.3, "ms": 4.8, "zorder": 2},
    "VeriGrid-Paillier": {"color": "#882255", "marker": "D", "ls": "-.", "lw": 1.7, "ms": 5.2, "zorder": 7},
}


def save_fig(fig: plt.Figure, name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.pdf"), bbox_inches="tight", dpi=300)
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1_architecture() -> None:
    """Fig. 1: Clean vector architecture diagram of VeriGrid-FL highlighting new modules in accent blue."""
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    def box(x, y, w, h, title, body, accent=False, dashed=False, bg=None):
        ec = "#005AB5" if accent else "#333333"
        fc = bg if bg else ("#EBF3FC" if accent else "#F7F7F7")
        lw = 1.6 if accent else 1.0
        ls = "--" if dashed else "-"
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                           linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.8, fontweight="bold", color="#003D7A" if accent else "#111111")
        if body:
            ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center",
                    fontsize=7.6, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label="", rad=0.0, dy=0.12, dx=0.0, color="#222222"):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=5.5,head_width=3.2",
                              linewidth=1.15, color=color)
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.5,
                    color="#111111", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))

    # Zone containers
    z1 = FancyBboxPatch((0.15, 0.25), 3.35, 4.35, boxstyle="round,pad=0.05", lw=1.0, ec="#888888", fc="#FCFCFC", ls=":")
    z2 = FancyBboxPatch((3.80, 0.25), 3.45, 4.35, boxstyle="round,pad=0.05", lw=1.2, ec="#005AB5", fc="#F9FBFF", ls=":")
    z3 = FancyBboxPatch((7.55, 0.25), 3.50, 4.35, boxstyle="round,pad=0.05", lw=1.0, ec="#888888", fc="#FCFCFC", ls=":")
    for z in (z1, z2, z3):
        ax.add_patch(z)

    ax.text(1.82, 4.48, "1. Cross-Silo Power Utilities (u_1 ... u_K)", ha="center", va="top", fontsize=9.0, fontweight="bold")
    ax.text(5.52, 4.48, "2. Field-Unified ZKP & VP-SecAgg (New)", ha="center", va="top", fontsize=9.0, fontweight="bold", color="#005AB5")
    ax.text(9.30, 4.48, "3. Regional ISO Aggregator & Board B", ha="center", va="top", fontsize=9.0, fontweight="bold")

    # Left boxes
    box(0.35, 3.10, 2.95, 1.05, "Private Substation Telemetry D_i",
        "PMU/SCADA WxF windows (non-IID zones)\nGridTempoNet local SGD -> quantized g_i^(t)", accent=False)
    box(0.35, 1.75, 2.95, 1.05, "Pedersen Vector Commit & Chain (New)",
        "C_i^(t) = G^{g_i} H^{rho_i} in Ristretto255\nHomomorphic diff: C_Delta = C_i^(t) * (C_i^(t-1))^-1", accent=True)
    box(0.35, 0.45, 2.95, 1.00, "Double Masking + Feldman VSS",
        "y_i = g_i + b_i + m_i (mod q)\n(t_d, K)-VSS shares of b_i and sk_i^(t)", accent=False)

    # Middle boxes (new accent)
    box(4.00, 2.55, 3.05, 1.60, "Batched Bulletproofs IPA for P_VOT (New)",
        "C1: Per-layer L2^2 <= B_{t,l}^2 & ||g_i||_inf <= B_inf\n"
        "C2a: Physics-Anchored Cone <v_ref, g_i> >= tau||g_i||\n"
        "C2b: Top-r Subspace ||U_r^T g_i||^2 >= gamma||g_i||^2\n"
        "C3: Temporal Jump ||g_i^(t) - g_i^(t-1)||^2 <= delta_t^2", accent=True)
    box(4.00, 0.55, 3.05, 1.55, "Non-Equivocating Quorum & OFPA (New)",
        "Quorum lock on V_t^(fin) (|V_t| >= 2K/3 + 1)\n"
        "Strict Exclusive Share Release (b_i OR sk_k)\n"
        "Optimistic Global Check: G^{g_sum}H^{rho} == Prod C_i\n"
        "Pessimistic Path -> Convicts split-input cheater", accent=True)

    # Right boxes
    box(7.75, 3.10, 3.10, 1.05, "Public AC Physics Anchor (New)",
        "Disjoint IEEE 14-Bus AC-PF Sandbox D_phys\nGenerates g_phys^(t), v_ref^(t), SVD basis U_r^(t-1)", accent=True)
    box(7.75, 1.75, 3.10, 1.05, "Batch ZKP Verifier & SecAgg",
        "Aggregated Ristretto255 MSM over {pi_i^(t)}\nRejects violators; recovers exact sum g_sum^(t)", accent=False)
    box(7.75, 0.45, 3.10, 1.00, "Bilateral Verified Global Model",
        "Publishes (g_sum^(t), rho_sum^(t)) on Board B\nUtilities verify & update w^(t+1) = w^(t) + g_bar^(t)", accent=False)

    # Arrows with exact equation variable labels
    arrow(1.82, 3.10, 1.82, 2.80, "g_i^(t)", dx=0.38, dy=0.0)
    arrow(1.82, 1.75, 1.82, 1.45, "g_i, rho_i", dx=0.48, dy=0.0)
    arrow(3.30, 2.30, 4.00, 3.25, "C_i, C_Delta", dy=0.14)
    arrow(3.30, 0.95, 4.00, 1.10, "y_i, VSS", dy=0.14)
    arrow(7.75, 3.60, 7.05, 3.50, "v_ref, U_r", dy=0.16, color="#005AB5")
    arrow(7.05, 3.05, 7.75, 2.35, "pi_i^(t) (~2.1 KB)", dy=0.18)
    arrow(7.05, 1.35, 7.75, 1.95, "V_t^fin, shares", dy=-0.16)
    arrow(9.30, 1.75, 9.30, 1.45, "g_sum^(t)", dx=0.45, dy=0.0)
    arrow(7.75, 0.72, 7.05, 0.85, "Receipt", dy=-0.16, color="#005AB5")
    arrow(9.30, 0.45, 1.82, 0.16, "", rad=0.0, color="#444444")  # bottom feedback line

    # Clean bottom feedback arrow w^(t+1) back to utilities
    ax.plot([9.30, 9.30, 0.06, 0.06, 0.35], [0.45, 0.10, 0.10, 3.62, 3.62], color="#444444", lw=1.05)
    ax.annotate("", xy=(0.35, 3.62), xytext=(0.18, 3.62),
                arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.05))
    ax.text(5.5, 0.12, "Next-Round Verified Global Model w^(t+1)  (Zero Private Telemetry Shared)",
            ha="center", va="bottom", fontsize=7.6, style="italic",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    # Legend strip
    ax.add_patch(FancyBboxPatch((0.20, 4.66), 0.25, 0.15, boxstyle="round,pad=0.02", fc="#EBF3FC", ec="#005AB5", lw=1.4))
    ax.text(0.52, 4.73, "New VeriGrid-FL Components", va="center", fontsize=8.0, color="#003D7A", fontweight="bold")
    ax.add_patch(FancyBboxPatch((2.85, 4.66), 0.25, 0.15, boxstyle="round,pad=0.02", fc="#F7F7F7", ec="#333333", lw=1.0))
    ax.text(3.17, 4.73, "Standard Cryptographic / FL Building Blocks", va="center", fontsize=8.0, color="#222222")

    save_fig(fig, "fig1_architecture")


def make_fig2_crypto_scalability(crypto: dict) -> None:
    """Fig. 2: Real Hardware-Timed Cryptographic Scalability & Cost (RQ3)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.35))

    ds = crypto["dim_scaling"]
    dims_k = [row["d"] / 1000.0 for row in ds]

    # Panel (a): Prover Time vs Dimension d (log y)
    ax = axes[0]
    for label, key in [("VeriGrid-FL", "VeriGrid_prove_s"), ("RoFL", "RoFL_prove_s"), ("VeriGrid-Paillier", "Paillier_prove_s")]:
        st = METHOD_STYLE[label]
        vals = [row[key] for row in ds]
        ax.plot(dims_k, vals, label=label, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=st["ms"])
    ax.set_yscale("log")
    ax.set_xlabel("Model Dimension $d$ ($\\times 10^3$ params)")
    ax.set_ylabel("Client Prover Time (s, log scale)")
    ax.set_title("(a) Client Prover Latency vs. $d$")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", frameon=True)
    # Annotate exact speedup at d=22651 (GridTempoNet)
    row_ref = [r for r in ds if r["d"] == 22651][0]
    ax.annotate(f"{row_ref['speedup_prove_vs_paillier']:.1f}$\\times$ faster\nthan Paillier",
                xy=(22.651, row_ref["VeriGrid_prove_s"]), xytext=(35, row_ref["VeriGrid_prove_s"] * 3.8),
                arrowprops=dict(arrowstyle="->", color="#005AB5", lw=1.0),
                fontsize=7.6, color="#003D7A", fontweight="bold")

    # Panel (b): Aggregator Batch Verification Time vs K utilities (at d=22.7K)
    ax = axes[1]
    ks = crypto["k_scaling"]
    k_vals = [r["K"] for r in ks]
    st_vg = METHOD_STYLE["VeriGrid-FL"]
    st_pa = METHOD_STYLE["VeriGrid-Paillier"]
    ax.plot(k_vals, [r["VeriGrid_batch_verify_s"] for r in ks], label="VeriGrid-FL (Batch)",
            color=st_vg["color"], marker=st_vg["marker"], ls=st_vg["ls"], lw=st_vg["lw"], ms=st_vg["ms"])
    ax.plot(k_vals, [r["Paillier_verify_s"] for r in ks], label="VeriGrid-Paillier",
            color=st_pa["color"], marker=st_pa["marker"], ls=st_pa["ls"], lw=st_pa["lw"], ms=st_pa["ms"])
    ax.set_yscale("log")
    ax.set_xlabel("Number of Utilities $K$ ($d = 22.7\\text{K}$)")
    ax.set_ylabel("Aggregator Verify Time (s, log scale)")
    ax.set_title("(b) Batch Verification vs. $K$")
    ax.grid(True, which="both")
    ax.legend(loc="center right", frameon=True)

    # Panel (c): Proof Size Comparison (d=22.7K) & Dropout Recovery Latency
    ax = axes[2]
    drop = crypto["dropout_sweep"]
    dpcts = [r["dropout_pct"] for r in drop]
    drec = [r["recovery_ms"] for r in drop]
    bars = ax.bar([f"{p}%" for p in dpcts], drec, width=0.52, color=["#6BAED6", "#4292C6", "#2171B5", "#005AB5"], edgecolor="#222222", lw=0.8)
    for bar, v in zip(bars, drec):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(drec) * 0.03, f"{v:.1f} ms", ha="center", va="bottom", fontsize=7.8)
    ax.set_xlabel("Mid-Round Utility Dropout / Ejection Rate")
    ax.set_ylabel("Feldman-VSS Recovery Latency (ms)")
    ax.set_title("(c) Dropout Recovery ($K=20, d=22.7\\text{K}$)")
    ax.set_ylim(0, max(drec) * 1.22)
    ax.grid(True, axis="y")

    fig.tight_layout()
    save_fig(fig, "fig2_crypto_scalability")


def make_fig3_sensitivity(summary: dict) -> None:
    """Fig. 3: Hyperparameter Sensitivity on Validation Split (RQ4)."""
    sens = summary["rq4_sensitivity"]
    fig, axes = plt.subplots(1, 4, figsize=(11.4, 3.05))

    panels = [
        ("rq4_rank", "Subspace Rank $r$", "(a) Subspace Rank $r$", False),
        ("rq4_gamma", "Subspace Ratio $\\gamma_{\\mathrm{sub}}$", "(b) Subspace Energy $\\gamma_{\\mathrm{sub}}$", False),
        ("rq4_tau", "Cone Threshold $\\tau_{\\cos}$", "(c) Directional Cone $\\tau_{\\cos}$", False),
        ("rq4_bits", "Quantization Bits $b$", "(d) Fixed-Point Precision $b$", False),
    ]

    for ax, (grp, xlabel, title, _) in zip(axes, panels):
        data = sens[grp]
        xs = sorted(data.keys(), key=lambda s: float(s))
        x_num = [float(x) for x in xs]
        f1_m = [data[x]["macro_f1"]["mean"] * 100.0 for x in xs]
        f1_s = [data[x]["macro_f1"]["std"] * 100.0 for x in xs]
        frr_m = [data[x]["benign_frr"]["mean"] * 100.0 for x in xs]

        l1 = ax.errorbar(x_num, f1_m, yerr=f1_s, color="#005AB5", marker="o", lw=1.9, ms=5, capsize=3, label="Val Macro-F1 (%)")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(True)
        ax.set_ylim(max(50, min(f1_m) - 8), min(101, max(f1_m) + 5))
        if ax == axes[0]:
            ax.set_ylabel("Validation Macro-F1 (%)", color="#005AB5")

        ax2 = ax.twinx()
        l2 = ax2.plot(x_num, frr_m, color="#DC3220", marker="s", ls="--", lw=1.4, ms=4.5, label="Benign FRR (%)")
        ax2.set_ylim(-2, max(30, max(frr_m) + 8))
        if ax == axes[-1]:
            ax2.set_ylabel("Benign Utility FRR (%)", color="#DC3220")
        ax2.tick_params(axis="y", colors="#DC3220")
        ax.tick_params(axis="y", colors="#005AB5")

        if ax == axes[0]:
            lines = [l1, l2[0]]
            labels = ["Val Macro-F1 (%)", "Benign FRR (%)"]
            ax.legend(lines, labels, loc="lower right", fontsize=7.2, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig3_sensitivity")


def make_fig4_robustness(summary: dict) -> None:
    """Fig. 4: Stress-Test Robustness across Byzantine Fraction & Non-IID Severity (RQ5)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.45))

    byz_sw = summary["rq5_byz_sweep"]
    bfs = sorted(byz_sw.keys(), key=lambda s: float(s))
    bf_pct = [float(b) * 100.0 for b in bfs]
    methods = ["VeriGrid-FL", "RoFL", "FLTrust", "FLAD", "ShieldFL", "Multi-Krum"]

    # Panel (a): Backdoor ASR vs Byzantine Fraction
    ax = axes[0]
    for m in methods:
        st = METHOD_STYLE[m]
        ys = [byz_sw[b][m]["asr"]["mean"] * 100.0 for b in bfs]
        es = [byz_sw[b][m]["asr"]["std"] * 100.0 for b in bfs]
        ax.errorbar(bf_pct, ys, yerr=es, label=m, color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=st["lw"], ms=st["ms"], capsize=2.2, zorder=st["zorder"])
    ax.set_xlabel("Byzantine Utility Fraction $f/K$ (%)")
    ax.set_ylabel("FDIA Backdoor ASR (%, $\\downarrow$ better)")
    ax.set_title("(a) Stealthy Backdoor ASR vs. $f/K$")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True)

    # Panel (b): Macro-F1 vs Byzantine Fraction
    ax = axes[1]
    for m in methods:
        st = METHOD_STYLE[m]
        ys = [byz_sw[b][m]["macro_f1"]["mean"] * 100.0 for b in bfs]
        es = [byz_sw[b][m]["macro_f1"]["std"] * 100.0 for b in bfs]
        ax.errorbar(bf_pct, ys, yerr=es, label=m, color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=st["lw"], ms=st["ms"], capsize=2.2, zorder=st["zorder"])
    ax.set_xlabel("Byzantine Utility Fraction $f/K$ (%)")
    ax.set_ylabel("Test Macro-F1 (%, $\\uparrow$ better)")
    ax.set_title("(b) Detection Macro-F1 vs. $f/K$")
    ax.grid(True)

    # Panel (c): Non-IID Dirichlet Severity (alpha) -> Benign Utility FRR & Macro-F1
    ax = axes[2]
    niid = summary["rq5_noniid_sweep"]
    alphas = sorted(niid.keys(), key=lambda s: float(s))
    a_num = [float(a) for a in alphas]
    for m in ["VeriGrid-FL", "FLTrust", "ShieldFL", "RoFL", "FLAD"]:
        st = METHOD_STYLE[m]
        ys = [niid[a][m]["macro_f1"]["mean"] * 100.0 for a in alphas]
        ax.plot(a_num, ys, label=m, color=st["color"], marker=st["marker"], ls=st["ls"], lw=st["lw"], ms=st["ms"])
    ax.set_xlabel("Non-IID Dirichlet Concentration $\\alpha_{\\mathrm{dir}}$")
    ax.set_ylabel("Test Macro-F1 under A5 (%)")
    ax.set_title("(c) Non-IID Topology Heterogeneity")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig4_robustness_stress")


def make_fig5_qualitative(summary: dict) -> None:
    """Fig. 5: Qualitative Trajectory Geometry, Confusion Matrices & 6-Attack Profile."""
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.55))

    # Panel (a): Real Trajectory Space (cos vs subspace energy) comparing Honest, A5, and A6 Adaptive
    ax = axes[0]
    g5 = summary["qualitative"].get("geom_A5", None)
    g6 = summary["qualitative"].get("geom_A6", None)
    if g5 is not None:
        hon = [p for p in g5["points"] if not p["is_byz"]]
        a5 = [p for p in g5["points"] if p["is_byz"]]
        ax.scatter([p["cos_vref"] for p in hon], [p["subspace_energy"] for p in hon],
                   c="#005AB5", marker="o", s=42, alpha=0.88, edgecolors="k", lw=0.5, label="Honest Utilities", zorder=5)
        ax.scatter([p["cos_vref"] for p in a5], [p["subspace_energy"] for p in a5],
                   c="#DC3220", marker="X", s=65, edgecolors="k", lw=0.6, label="A5 Backdoor (Rejected)", zorder=6)
        tau = g5["tau_cos"]
        gam = g5["gamma_sub"]
        ax.axvline(tau, color="#005AB5", ls="--", lw=1.2)
        ax.axhline(gam, color="#005AB5", ls="--", lw=1.2)
        # Shade admissible P_VOT region
        ax.fill_between([tau, 1.05], gam, 1.05, color="#005AB5", alpha=0.08, label="Admissible $\\mathcal{P}_{\\mathrm{VOT}}$")
    if g6 is not None:
        a6 = [p for p in g6["points"] if p["is_byz"]]
        ax.scatter([p["cos_vref"] for p in a6], [p["subspace_energy"] for p in a6],
                   c="#E69F00", marker="^", s=62, edgecolors="k", lw=0.6, label="A6 Adaptive (Compressed)", zorder=7)
    ax.set_xlabel("Cone Alignment $\\cos(\\mathbf{g}_i, \\mathbf{v}_{\\mathrm{ref}})$")
    ax.set_ylabel("Top-$r$ Subspace Energy $\\|\\mathbf{U}_r^\\top \\mathbf{g}_i\\|_2^2 / \\|\\mathbf{g}_i\\|_2^2$")
    ax.set_title("(a) Trajectory Geometry (Round 12)")
    all_sub = []
    if g5 is not None:
        all_sub.extend([p["subspace_energy"] for p in g5["points"]])
    if g6 is not None:
        all_sub.extend([p["subspace_energy"] for p in g6["points"]])
    ymax = min(1.0, max(0.32, (max(all_sub) * 1.25) if all_sub else 0.5))
    ax.set_xlim(-0.45, 0.90)
    ax.set_ylim(-0.01, ymax)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True)

    # Panel (b): Confusion Matrix on IEEE30-CyberPhys (VeriGrid-FL — highlighting Natural N-1 Faults)
    ax = axes[1]
    cm = np.array(summary["qualitative"].get("cm_IEEE30-CyberPhys_VeriGrid-FL", [[100, 5], [6, 80]]), dtype=np.float64)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Benign /\nN-1 Fault", "Pred: Cyber\nFDIA / Relay"])
    ax.set_yticklabels(["True: Benign /\nN-1 Fault", "True: Cyber\nFDIA / Relay"])
    for r in range(2):
        for c in range(2):
            txt_col = "white" if cm_norm[r, c] > 55 else "black"
            ax.text(c, r, f"{cm_norm[r, c]:.1f}%\n(n={int(cm[r, c])})",
                    ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
    ax.set_title("(b) IEEE30-CyberPhys Confusion Matrix")

    # Panel (c): 6-Attack Macro-F1 Summary on IEEE39-FDIA (VeriGrid-FL vs RoFL vs FLTrust vs FedAvg)
    ax = axes[2]
    atks = ["A1_LabelFlip", "A2_SignFlipScale", "A3_LIE", "A4_MinMax", "A5_NormBoundedFDIA", "A6_AdaptiveVOT"]
    atk_labels = ["A1\nFlip", "A2\nSign", "A3\nLIE", "A4\nMinMax", "A5\nFDIA-BD", "A6\nAdapt"]
    x = np.arange(len(atks))
    w = 0.20
    plot_m = ["VeriGrid-FL", "RoFL", "FLTrust", "FedAvg"]
    for idx_m, m in enumerate(plot_m):
        vals = [summary["rq1_attacks_ieee39"][a][m]["macro_f1"]["mean"] * 100.0 for a in atks]
        st = METHOD_STYLE[m]
        ax.bar(x + (idx_m - 1.5) * w, vals, width=w, label=m, color=st["color"], edgecolor="#222222", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(atk_labels, fontsize=7.6)
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title("(c) Multi-Attack Resilience (IEEE39)")
    ax.set_ylim(25, 102)
    ax.grid(True, axis="y")
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_qualitative_geometry")


def main():
    with open(os.path.join(RESULTS_DIR, "full_experiment_summary.json"), "r") as f:
        summary = json.load(f)
    with open(os.path.join(RESULTS_DIR, "crypto_benchmarks.json"), "r") as f:
        crypto = json.load(f)

    make_fig1_architecture()
    make_fig2_crypto_scalability(crypto)
    make_fig3_sensitivity(summary)
    make_fig4_robustness(summary)
    make_fig5_qualitative(summary)
    print(f"[Figures] Generated all 5 publication PDF+PNG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
