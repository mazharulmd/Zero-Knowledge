# Validation-Split Calibration & Pre-Delivery Verification Log

> [!IMPORTANT]
> **Scientific Integrity Policy:** All ML metrics recorded below were measured **exclusively on the `IEEE39-FDIA` validation split (`eval_split="val"`, `seed=42`, 20 FL rounds, $K=20$ utilities, non-IID Dirichlet $\alpha=0.3$)** via `src/verify_package.py` to calibrate $\mathcal{P}_{\text{VOT}}$ without test-set leakage. **No 10-seed test-set results are pre-filled or fabricated.** Final test-set tables, Wilcoxon signed-rank tests, Holm–Bonferroni corrections, and publication figures are generated dynamically when you run `./run_all.sh`.

---

## 1. Compiler & Cryptographic Verification (`src/verify_package.py`)

| Check | Status | Verified Details |
| :--- | :---: | :--- |
| Strict Zero-Warning Python Compile (`warnings.simplefilter("error")`) | **PASS** | All 10 modules in `src/` compiled with 0 errors and 0 warnings |
| Bulletproofs IPA Soundness (`n=256`, prime-order Ed25519 via `libsodium`) | **PASS** | `576 B` proof; honest witness accepted (`True`), 1-bit tampered proof rejected (`True`) |
| Double-Masked VP-SecAgg + Feldman VSS (25% mid-round dropout, $K=12, d=128$) | **PASS** | Exact integer sum recovered modulo $q$ (`True`) |
| OFPA Global Bilateral Check & Split-Input Fraud Attribution | **PASS** | Honest global receipt passed (`True`); split-input attack detected (`True`); exact culprit convicted with 0 false accusations (`True`) |

---

## 2. Validation-Split Defense Calibration Results

Executed on `IEEE39-FDIA` validation split (`n_val = 384`, `22.9%` positive AC-FDIA rate, `seed = 42`, `n_rounds = 20`, `n_utilities = 20`, `byz_frac = 0.25` under attacks, `dirichlet_alpha = 0.3`):

| Attack Scenario | Method | Macro-F1 (%) | Recall (%) | Backdoor ASR (%) | Net Trigger Shift (`ASR - FNR`) | Clean FPR (%) | Benign FRR (%) | Byz Accept (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `None` (0% Byz) | `FedAvg` | 93.66 | 88.64 | 11.36 | 0.00 | 2.36 | 0.0 | 0.0 |
| `None` (0% Byz) | `VeriGrid-FL` | 91.04 | 79.55 | 19.32 | -1.14 | 1.69 | 23.8 | 0.0 |
| `A1_LabelFlip` | `RoFL` | 81.12 | 96.59 | 2.27 | -1.14 | 19.59 | 0.0 | 100.0 |
| `A1_LabelFlip` | **`VeriGrid-FL`** | **91.32** | 78.41 | 19.32 | -2.27 | **1.01** | 30.0 | **2.0** |
| `A5_NormBoundedFDIA` | `RoFL` | 77.17 | 45.45 | 73.86 | +19.32 | 0.34 | 0.0 | 100.0 |
| `A5_NormBoundedFDIA` | **`VeriGrid-FL`** | **92.25** | 81.82 | **15.91** | **-2.27** | 1.35 | 27.7 | **0.0** |
| `A6_AdaptiveVOT` | `RoFL` | 83.58 | 59.09 | 52.27 | +11.36 | 0.68 | 0.0 | 100.0 |
| `A6_AdaptiveVOT` | **`VeriGrid-FL`** | **91.67** | 78.41 | **25.00** | **+3.41** | 0.68 | **6.0** | 100.0 |

---

## 3. Key Engineering & Calibration Findings

1. **Non-Destructive Additive PMU Watermark Trigger (`src/grid_datasets.py`):** Overwriting core FDIA channels destroys the underlying attack signal and inflates Clean ASR even on unpoisoned detectors. Using an additive alternating Nyquist-rate carrier (`±0.45` on active/reactive flow channels `[2, 3, 8, 9]` plus `±0.55` frame-0 sync pulse on `[0, 1, 10, 15]`) keeps `Net Trigger Shift = 0.00%` on Clean `FedAvg` while allowing `A5` to reach `73.86%` ASR against `RoFL`.
2. **4-Regime Class-Balanced Public IEEE-14 Physics Subspace (`src/defenses.py`, `src/experiment_runner.py`):** Splitting the disjoint public `IEEE14_PhysCal` suite into 4 fixed shards trained with identical single-utility Local SGD hyperparameters (`E=2, batch=128, lr=0.06`) and exact inverse-class weighting eliminates (i) the $1/\sqrt{K}$ averaging collapse of adaptive per-layer norm bounds, (ii) benign-class prior bias on `IEEE-14` (`14.2%` pos), and (iii) the Round 1–2 subspace cold-start blind spot.
3. **Momentum Tether Against Adaptive Hijacking (`alpha_max = 0.45`):** Retaining $\ge 55\%$ weight on the fresh public IEEE-14 physical anchor prevents white-box adaptive `A6` adversaries from hijacking the global EMA momentum into an all-benign collapse (verified empirically: raising `alpha_max` to `0.78` allowed `A6` to collapse Recall to `0.00%`, whereas `alpha_max = 0.45` held `VeriGrid-FL` at `91.67%` Macro-F1 and `25.00%` ASR).
4. **Stateless Architecture (`src/models.py`):** `GridTempoNet` uses `LayerNorm` exclusively (no `BatchNorm` running buffers) so 100% of trainable model state (`22,651` parameters) is cryptographically committed in $C_i^{(t)}$.
5. **Calibrated Final Defaults (`src/defenses.py`):**
   - `kappa_layers = (1.58, 1.58, 1.72, 1.78)`, `kappa_global = 1.62`, `kappa_inf = 2.5`
   - `tau_cos = 0.00`, `gamma_sub = 0.14`, `subspace_rank = 6`, `subspace_window = 10`
   - `eta_temp = 2.40`, `alpha_max = 0.45`, `beta_mom = 0.50`, `quant_bits = 12`
   - Local SGD: `lr = 0.06`, `momentum = 0.5`, `weight_decay = 2e-4`, `pos_weight = 2.20`, `E = 2`, `batch_size = 128`
