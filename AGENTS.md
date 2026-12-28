# AGENTS.md — AI Coding Assistant & Research Agent Guide

This file provides authoritative project context, architectural invariants, scientific constraints, and operational commands for AI coding assistants (Codex, ChatGPT, Antigravity, GitHub Copilot, and autonomous research agents) working on **VeriGrid-FL** (`https://github.com/mazharulmd/Zero-Knowledge`).

---

## 1. Project Mission & Target Publication Standard

**VeriGrid-FL** is a Q1-journal research codebase targeting **IEEE Transactions on Dependable and Secure Computing (TDSC)** (primary) and **Computers & Security (Elsevier)** (secondary). It solves the **Privacy–Robustness Paradox** in cross-utility smart-grid Federated Learning by combining:
1. A division-free quadratic zero-knowledge trajectory predicate $\mathcal{P}_{\text{VOT}}$ (`C1 + C2a + C2b + C3`) proven via Batched Bulletproofs IPA without trusted setup.
2. A 4-regime class-balanced public **IEEE-14 AC Power Flow Physics Anchor** ($\mathbf{v}_{\text{ref}}^{(t)}$, $\mathbf{U}_r^{(t)}$) eliminating both private server telemetry requirements and Round-1 momentum hijacking.
3. **Field-Unified VP-SecAgg + Feldman VSS + OFPA** bilateral integrity verification in the prime-order subgroup of Curve25519/Ed25519 (order $q \approx 2^{252}$), eliminating wrong-field 3072-bit Paillier-inside-ZKP bottlenecks.

---

## 2. Non-Negotiable Scientific & Engineering Invariants

**NEVER violate these invariants when modifying code, experiments, or manuscripts:**

1. **Zero Fabricated Results:** Never hardcode, invent, estimate, or pre-fill experimental numbers into `manuscript/`, `README.md`, or `src/build_manuscript.py`. Every manuscript metric must be read dynamically from `results/full_experiment_summary.json` and `results/crypto_benchmarks.json`.
2. **Zero Test-Set Leakage:** All hyperparameter tuning, calibration diagnostics, RQ4 sensitivity sweeps, and `src/verify_package.py` sanity assertions MUST run strictly with `eval_split="val"`. Never tune thresholds on `X_test`.
3. **Stateless Model Requirement (`src/models.py`):** `GridTempoNet` MUST use `LayerNorm` only (never `BatchNorm1d`/`BatchNorm2d`), because `model_to_vector` flattens only `.parameters()`, and Pedersen commitments $C_i^{(t)}$ must cover 100% of mutable model state.
4. **Prime-Order Subgroup Correctness (`src/crypto_bench.py`):** PyNaCl lacks `crypto_core_ristretto255_*` symbols on standard wheels; we use `nacl.bindings.crypto_core_ed25519_*` with cofactor-clearing `crypto_core_ed25519_from_uniform`, `crypto_scalarmult_ed25519_noclamp`, exact prime order `RISTRETTO_Q = (1 << 252) + 27742317777372353535851937790883648493`, and neutral point `ID_POINT = b"\x01" + b"\x00" * 31`. Never pass unclamped/unreduced scalars or omit identity checks in `point_add`/`scalar_mult`.
5. **Paillier Cross-Modulus Soundness (`src/crypto_bench.py`):** In the `VeriGrid-Paillier` ablation, slot packing MUST satisfy $P_j < q$ (`S = 8` 30-bit slots → $2^{240} < 2^{252}$) with per-ciphertext CGGMP21/Camenisch-Shoup equivalence proofs; never replace with an unsound un-ranged cross-modulus random linear combination.
6. **Non-Destructive Backdoor Trigger (`src/grid_datasets.py`):** `apply_fdia_backdoor_trigger` MUST be strictly additive so clean unpoisoned detectors still recognize triggered FDIA samples (`Clean_ASR < 15%`, `netBD ≈ 0%`). Overwriting core FDIA channels (`d_theta_t`, `kcl_p/q`, `v_i`) destroys the ground-truth attack signature.
7. **4-Regime Class-Balanced Public Anchor & Momentum Tether (`src/defenses.py`, `src/experiment_runner.py`):**
   - `IEEE14_PhysCal` has only `14.2%` positive samples; always apply inverse-frequency class weighting (`pos_weight` clipped `[1.5, 4.0]`) on the 4 disjoint public IEEE-14 shards so $\mathbf{v}_{\text{ref}}$ has zero benign-class bias.
   - Keep `alpha_max <= 0.45` ($\ge 55\%$ fresh public IEEE-14 anchor tether). Raising `alpha_max` toward `0.78` allows white-box `A6_AdaptiveVOT` to hijack global momentum and collapse Recall to 0%.
   - Keep `eta_temp >= sqrt(2) * kappa_global` (`2.40 >= 1.414 * 1.62 = 2.29`) so orthogonal consecutive honest updates do not trigger false `C3_Temporal` rejections.
8. **Defense-Aware White-Box `A6_AdaptiveVOT` (`src/attacks.py`):** Under `A6_AdaptiveVOT`, the adversary must project strictly onto the *actually deployed* predicate of the target defense (active `{use_c1, use_c2a, use_c2b, use_c3}` for `VeriGrid*`, static `L2+Linf` for `RoFL`). Never artificially weaken `A6` on `RoFL` or `VeriGrid_C1Only` by projecting onto constraints they do not enforce.
9. **Deadlock-Free Concurrency (`src/experiment_runner.py`, `src/verify_package.py`):** Never use `ProcessPoolExecutor` directly with PyTorch on Windows/Linux without setting `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` **before** importing `torch`. The runner intentionally uses OS-level `subprocess.Popen` (`--worker`) shards.

---

## 3. Repository Map & Module Contracts

| File | Primary Responsibility | Key Entry Points / Constants |
| :--- | :--- | :--- |
| `src/grid_datasets.py` | `pandapower` AC-PF dataset generation, non-IID partitioning, additive PMU trigger | `build_or_load_all_benchmarks`, `partition_cross_utility_non_iid`, `apply_fdia_backdoor_trigger` |
| `src/models.py` | `GridTempoNet` (`22,651` params, $L=4$ groups) & 12-bit stochastic quantizer | `GridTempoNet`, `model_to_vector`, `vector_to_model`, `stochastic_fixed_point_quantize` |
| `src/attacks.py` | Local SGD trainer + 6 Byzantine/backdoor attacks (`A1`–`A6`) | `compute_local_update`, `craft_byzantine_updates`, `project_onto_vot_predicate` |
| `src/defenses.py` | `VeriGrid-FL` ($\mathcal{P}_{\text{VOT}}$), 5 ablations, 7 SOTA baselines | `DefenseConfig`, `AggregatorState`, `aggregate_updates` |
| `src/crypto_bench.py` | Native C `libsodium` Ed25519 + C-GMP 3072-bit Paillier engine & E2E verification | `verify_end_to_end_protocol_correctness`, `run_full_crypto_benchmarks` |
| `src/experiment_runner.py` | Sharded multi-core RQ1–RQ5 runner, checkpoints, Wilcoxon/Holm/Cliff stats | `run_single_fl_trial`, `main` (`--quick`, `--resume`, `--workers`, `--rounds`) |
| `src/generate_figures.py` | Publication vector PDF + 300-DPI PNG plotting (`fig1`–`fig5`) | `main` |
| `src/export_tables.py` | Audit table formatter (`results/tables_report.txt`) | `main` |
| `src/build_manuscript.py` | Dynamic Q1 Markdown + IEEE TDSC `IEEEtran` LaTeX builder | `build_markdown_manuscript`, `build_ieee_latex` |
| `src/verify_package.py` | Fast pre-delivery test suite (zero-warning compile + E2E crypto + Val split) | Run directly as script |

---

## 4. Mandatory Verification Commands After Any Edit

Before committing or concluding any code change, run:

```bash
# 1. Strict zero-warning compile check on all Python modules
python3 -c "import glob, warnings, py_compile; warnings.simplefilter('error'); [py_compile.compile(f, doraise=True) for f in sorted(glob.glob('src/*.py'))]; print('ALL OK')"

# 2. Full E2E crypto + validation-split scientific sanity suite (~2 min)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u src/verify_package.py
```

If you change any hyperparameter in `DefenseConfig` (`src/defenses.py`) or `compute_local_update` (`src/attacks.py`), keep **all three** synchronized:
1. `src/defenses.py` (`DefenseConfig` defaults),
2. `src/experiment_runner.py` (RQ4 sensitivity sweep grids around the default),
3. `src/build_manuscript.py` (Table 5 & Section 4.4 / 6.4 prose).

---

## 5. Safe Coding Conventions

- Keep all shell scripts (`run_all.sh`) and Python/Markdown files in **Unix LF (`\n`)** line endings. Never open the same path in `'wb'` before reading its bytes into memory.
- Keep `src/grid_datasets.py` lazy-importing `pandapower` inside generator functions so worker shards loading cached `results/ieee_smartgrid_benchmarks.npz` avoid ~15s `pandapower` startup overhead.
- Never commit `.venv/`, `results/.mplconfig/`, `results/_shards/`, `__pycache__/`, or any credential/key files.
- Preserve strict backward compatibility with `results/full_experiment_summary.json` and `results/crypto_benchmarks.json` schemas consumed by `generate_figures.py`, `export_tables.py`, and `build_manuscript.py`.
