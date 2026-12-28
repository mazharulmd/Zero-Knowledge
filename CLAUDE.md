# CLAUDE.md

This file provides guidance to Claude Code (`claude.ai/code`) and other Claude assistants when working with code, experiments, cryptography, and manuscripts in this repository (`VeriGrid-FL`).

---

## Project Overview

**VeriGrid-FL** (*Zero-Knowledge Trajectory Verification via Field-Unified Aggregation for Cross-Utility Grid Anomaly Detection*) is a complete Q1 research codebase targeting **IEEE Transactions on Dependable and Secure Computing (TDSC)** and **Computers & Security (Elsevier)**.

It couples:
- **Physics-based AC Power Flow smart-grid benchmarks** (`pandapower` IEEE 14/30/39/118-bus, 100% classical WLS $\chi^2$ BDD evasion) in `src/grid_datasets.py`.
- **Stateless `GridTempoNet` (`22,651` params, `LayerNorm`-only)** partitioned into $L = 4$ semantic layer groups in `src/models.py`.
- **Dual-Constraint Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$)** (`C1` adaptive per-layer + global + $L_\infty$ norms, `C2a` physics-anchored directional cone, `C2b` top-$r$ SVD trajectory subspace, `C3` homomorphic inter-round temporal smoothness) in `src/defenses.py`.
- **Real C-accelerated cryptography** (`libsodium` Curve25519/Ed25519 prime-order subgroup Bulletproofs IPA, Double-Masked VP-SecAgg + Feldman VSS, OFPA bilateral fraud attribution, and `gmpy2` C-GMP 3072-bit Threshold Paillier ablation) in `src/crypto_bench.py`.
- **10-seed sharded experimentation, plotting, and dynamic Q1 manuscript generation** (`src/experiment_runner.py`, `src/generate_figures.py`, `src/export_tables.py`, `src/build_manuscript.py`).

---

## Essential Commands

```bash
# Pre-delivery verification (zero-warning compile + real libsodium E2E crypto + Val-split assertions)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u src/verify_package.py

# Fast 3-seed end-to-end pipeline (~2-3 min on Linux/Ubuntu 24.04)
./run_all.sh --quick

# Full 10-seed Q1 campaign (~8-15 min on Ubuntu 24.04)
./run_all.sh

# Resume interrupted full campaign from per-stage checkpoints (results/ckpt_rq*.json)
./run_all.sh --resume

# Rebuild figures, tables, and Markdown/LaTeX manuscript from existing JSONs in results/
python3 -u src/generate_figures.py
python3 -u src/export_tables.py | tee results/tables_report.txt
python3 -u src/build_manuscript.py
```

---

## Critical Design Decisions & Gotchas (Read Before Editing)

1. **Zero Fabricated Results / Zero Test-Set Leakage:**
   - Never fabricate or pre-fill test-set numbers anywhere in `manuscript/`, `README.md`, or `src/build_manuscript.py`.
   - Always pass `eval_split="val"` when tuning or diagnosing `DefenseConfig` thresholds (`src/verify_package.py` and RQ4 enforce this strictly).
2. **Why `alpha_max = 0.45` (Not Higher):**
   - `v_ref^(t)` blends verified global EMA momentum (`alpha_t`) with fresh 4-regime public `IEEE-14` AC-PF calibration gradients (`1 - alpha_t`). Empirical validation proved that raising `alpha_max` to `0.78` allows white-box `A6_AdaptiveVOT` to hijack global momentum and collapse Recall to `0.00%`, whereas `alpha_max = 0.45` keeps `VeriGrid-FL` at `91.67%` Macro-F1 and `25.00%` ASR under `A6`.
3. **Why `IEEE-14` Uses 4 Class-Balanced Shards (`src/experiment_runner.py` & `src/defenses.py`):**
   - `IEEE14_PhysCal` has `14.2%` positive rate vs. `20.4–24.1%` on IEEE-39/118. Splitting `IEEE14_PhysCal` into 4 fixed shards trained with identical single-utility Local SGD hyperparameters (`E=2, batch=128, lr=0.06`) and exact inverse-class weighting (`pos_weight` clipped `[1.5, 4.0]`) achieves three properties simultaneously: (a) 1:1 single-utility gradient norm scale (eliminating $1/\sqrt{K}$ averaging collapse), (b) zero benign-class directional bias, and (c) active `C2b` subspace projection from Round 1.
4. **Why `GridTempoNet` Has Zero `BatchNorm`:**
   - `model_to_vector` / `vector_to_model` serialize only `.parameters()`. Any `BatchNorm` running mean/variance buffer would bypass Pedersen commitment $C_i^{(t)}$. Keep `LayerNorm` only.
5. **Why `crypto_bench.py` Uses `crypto_core_ed25519_*` Instead of `ristretto255`:**
   - Standard PyNaCl wheels expose Ed25519 low-level bindings rather than Ristretto255 symbols. Using `crypto_core_ed25519_from_uniform` (cofactor-cleared into the prime-order subgroup of order $q = 2^{252} + 27742317777372353535851937790883648493$) + `crypto_scalarmult_ed25519_noclamp` + explicit `ID_POINT = b"\x01" + b"\x00"*31` guards gives identical prime order and 128-bit security natively in compiled C `libsodium`.
6. **Why `experiment_runner.py` Uses `subprocess.Popen` (`--worker`) Instead of `ProcessPoolExecutor`:**
   - PyTorch + OpenMP inside forked/spawned Python pools deadlocks intermittently on Windows and some Linux BLAS builds. Spawning independent OS workers with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` before importing `torch` is 100% deadlock-free.
7. **LaTeX Escaping in `src/build_manuscript.py`:**
   - `build_manuscript.py` uses Python f-strings containing LaTeX math and braces (`\\{{`, `\\}}`). Always verify edits with `warnings.simplefilter("error"); py_compile.compile("src/build_manuscript.py", doraise=True)` to catch both `SyntaxError` and `SyntaxWarning` invalid escape sequences.
8. **Synced Calibration Defaults (`src/defenses.py`):**
   - `kappa_layers = (1.58, 1.58, 1.72, 1.78)`, `kappa_global = 1.62`, `kappa_inf = 2.5`
   - `tau_cos = 0.00`, `gamma_sub = 0.14`, `subspace_rank = 6`, `subspace_window = 10`
   - `eta_temp = 2.40` (must remain $\ge \sqrt{2}\cdot\kappa_{\text{global}}$), `alpha_max = 0.45`, `beta_mom = 0.50`, `quant_bits = 12`
   - Honest Local SGD (`src/attacks.py`): `lr = 0.06`, `momentum = 0.5`, `weight_decay = 2e-4`, `pos_weight = 2.20`, `E = 2`, `batch_size = 128`.

---

## Key Documentation References

- Full architectural & mathematical blueprint: [`docs/RESEARCH_BLUEPRINT.md`](docs/RESEARCH_BLUEPRINT.md)
- Pre-delivery cryptographic & validation-split benchmark record: [`docs/VALIDATION_CALIBRATION_LOG.md`](docs/VALIDATION_CALIBRATION_LOG.md)
- Target Q1 journal paper template & writing rules: [`docs/Q1_JOURNAL_PAPER_TEMPLATE.md`](docs/Q1_JOURNAL_PAPER_TEMPLATE.md)
- Cross-agent guidelines: [`AGENTS.md`](AGENTS.md)
