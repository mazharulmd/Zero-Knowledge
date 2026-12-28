# VeriGrid-FL: Zero-Knowledge Trajectory Verification via Field-Unified Aggregation for Cross-Utility Grid Anomaly Detection

[![Target Venue](https://img.shields.io/badge/Target%20Venue-IEEE%20TDSC%20%7C%20Computers%20%26%20Security-005AB5)](#1-overview--research-background)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB)](requirements.txt)
[![Cryptography](https://img.shields.io/badge/Crypto-libsodium%20Ed25519%20%2B%20C--GMP%20Paillier-2E7D32)](src/crypto_bench.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Complete, reproducible Q1 research implementation, real cryptographic benchmarking harness, AC power-flow smart-grid benchmark suite, and dynamic manuscript generation pipeline for **VeriGrid-FL**—a zero-knowledge trajectory-verified and Byzantine-robust federated learning (FL) protocol designed for cross-silo electric power utilities.

> **Repository:** `https://github.com/mazharulmd/Zero-Knowledge`  
> **Scientific Integrity Policy:** Zero experimental test-set metrics are pre-filled or fabricated. All paper tables, statistical tests, and figures are populated exclusively from real local executions via [`run_all.sh`](run_all.sh). Pre-delivery verification metrics reported in [Section 11](#11-experimental-configuration-metrics--verified-pre-delivery-findings) were measured strictly on the validation split (`src/verify_package.py`).

---

## Table of Contents

1. [Overview & Research Background](#1-overview--research-background)
2. [Problem Formulation & Research Contributions](#2-problem-formulation--research-contributions)
3. [Theoretical Foundations & Mathematical Formulations](#3-theoretical-foundations--mathematical-formulations)
4. [Proposed Methodology & System Architecture](#4-proposed-methodology--system-architecture)
5. [Technologies, Frameworks & Compute Recommendations](#5-technologies-frameworks--compute-recommendations)
6. [Repository Structure](#6-repository-structure)
7. [Installation & Environment Setup](#7-installation--environment-setup)
8. [Step-by-Step Execution Instructions (Local & Google Colab)](#8-step-by-step-execution-instructions-local--google-colab)
9. [Dataset Descriptions & Preprocessing](#9-dataset-descriptions--preprocessing)
10. [Attack Suite & Defense Baselines](#10-attack-suite--defense-baselines)
11. [Experimental Configuration, Metrics & Verified Pre-Delivery Findings](#11-experimental-configuration-metrics--verified-pre-delivery-findings)
12. [Reproducibility Guidelines](#12-reproducibility-guidelines)
13. [Known Limitations & Future Research Directions](#13-known-limitations--future-research-directions)
14. [Citation & References](#14-citation--references)

---

## 1. Overview & Research Background

### 1.1 Motivation: The Privacy–Robustness Paradox in Cross-Utility Grid FL

Interconnected regional power grids rely on collaborative cyber-attack detection across independent Transmission/Distribution System Operators (TSOs/DSOs) to detect stealthy **False Data Injection Attacks (FDIA)**, synchrophasor (PMU) spoofing, and malicious protective-relay command injection that evade classical Weighted Least Squares (WLS) $\chi^2$ Bad Data Detection (BDD). Regulatory mandates (e.g., NERC CIP) and commercial confidentiality prevent utilities from pooling raw substation telemetry centrally, motivating **cross-silo Federated Learning (FL)**.

However, deploying secure FL across mutually distrusting utilities exposes a fundamental **Privacy–Robustness Paradox**:

1. **Cryptographic privacy blinds server-side Byzantine defenses.** Secure Aggregation (SecAgg), Paillier Homomorphic Encryption (HE), and SMPC conceal individual local gradient updates $\mathbf{g}_i^{(t)}$ from the regional aggregator $\mathcal{A}$ (e.g., an ISO/RTO), inadvertently shielding compromised utilities injecting model poisoning or targeted FDIA alarm-suppression backdoors.
2. **Existing ZKP-based verifiable FL stops at static norm bounds.** State-of-the-art verifiable FL protocols—**RoFL** (IEEE S&P '23), **ELSA** (IEEE S&P '23), **ACORN** (USENIX Security '23), and **EIFFeL** (ACM CCS '22)—verify only static global $L_2$ or $L_\infty$ norm bounds. Adaptive adversaries launching **A Little Is Enough (LIE)**, **Min-Max**, or **Constrained Norm-Bounded FDIA Backdoors** trivially satisfy global norm bounds while silently suppressing anomaly alarms on targeted substations.
3. **Naïve Paillier HE + ZKP incurs severe wrong-field overhead and cross-modulus soundness pitfalls.** Proving non-linear trajectory constraints over 3072-bit composite-modulus Paillier ciphertexts ($\mathbb{Z}_{N^2}^*$) inside prime-field ZKPs ($\mathbb{F}_q$) requires expensive wrong-field arithmetic. Moreover, binding packed Paillier ciphertexts to elliptic-curve commitments via a single random linear combination without per-slot range proofs below $q$ is vulnerable to a **cross-modulus wraparound attack** ($\Delta_j = k_j q \equiv 0 \pmod q$ while shifting plaintext modulo $N$).
4. **Generic directional defenses suffer non-IID false rejections and cold-start hijacking.** Plaintext directional defenses (**FLTrust**, NDSS '21; **FLAD**, IEEE TDSC '25) expose raw utility updates (leaking proprietary grid topology), while history-only momentum defenses suffer Round-1 cold-start hijacking and reject honest utilities whose regional sub-grids produce heterogeneous gradients.

### 1.2 Research Objectives

- **O1 (Verifiable Trajectory Integrity):** Upgrade ZKP-verified FL from static global norm checks to a division-free quadratic predicate $\mathcal{P}_{\text{VOT}}$ enforcing adaptive per-layer norms, physics-anchored directional cones, low-rank trajectory subspace energy alignment, and homomorphic inter-round temporal smoothness.
- **O2 (Zero-Leakage Public Physical Anchoring):** Anchor the trajectory cone and subspace from Round 1 using exclusively public AC power-flow physics on a disjoint open topology (`IEEE-14`), avoiding both server-held private utility data and Round-1 momentum poisoning.
- **O3 (Field-Unified Cryptography without Trusted Setup):** Eliminate wrong-field Paillier-inside-ZKP bottlenecks by executing Batched Bulletproofs IPA, Double-Masked Verifiable Pairwise SMPC (`VP-SecAgg`), Feldman VSS dropout recovery, and Optimistic-Fast / Pessimistic-Accountable (`OFPA`) bilateral aggregation verification inside the *same* prime-order elliptic-curve group $\mathbb{G}$ (Curve25519/Ed25519 prime-order subgroup).
- **O4 (Rigorous Empirical & Theoretical Validation):** Establish formal privacy, soundness, and non-IID convergence/backdoor-compression bounds, backed by a 10-seed multi-benchmark AC power-flow study and real native C-accelerated cryptographic benchmarks (`libsodium` + `gmpy2` C-GMP).

---

## 2. Problem Formulation & Research Contributions

### 2.1 System & Threat Model

- **Participants:** $K$ cross-silo power utilities $\mathcal{U} = \{u_1, \dots, u_K\}$ ($K \in [10, 60]$), each holding strictly private non-IID substation telemetry $\mathcal{D}_i$; a regional ISO coordinator/aggregator $\mathcal{A}$; and a lightweight quorum-signed append-only Bulletin Board $\mathcal{B}$ (requiring $\ge \lfloor 2K/3 \rfloor + 1$ signatures per round to prevent equivocation).
- **Adversarial Model:** Up to $f < K/3$ utilities may be actively Byzantine (maliciously deviating from local training, crafting untargeted poisoning or stealthy FDIA backdoors, dropping out mid-round, or launching split-input attacks between their ZKP witness and SecAgg upload). The aggregator $\mathcal{A}$ may be actively malicious (attempting to infer individual updates, tamper with the global sum, drop honest verified clients selectively, or collude with up to $f$ Byzantine utilities).

### 2.2 Four Core Contributions

1. **Dual-Constraint Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$):** A strictly quadratic, division-free Bulletproofs R1CS predicate combining (C1) adaptive per-layer & coordinate norm envelopes, (C2a) physics-anchored directional cone, (C2b) top-$r$ SVD trajectory subspace energy alignment, and (C3) homomorphic inter-round commitment-difference temporal smoothness—adding only **~7.7% marginal R1CS gates** over static norm-only RoFL with identical $O(\log d)$ proof size (~2.1 KB).
2. **Multi-Regime Public Physics-Informed Reference Anchoring:** Evaluates the current global model across 4 class-balanced operational shards of the disjoint public `IEEE-14` AC power-flow benchmark to anchor $\mathbf{v}_{\text{ref}}^{(t)}$, $\mathbf{U}_r^{(t)}$, and single-utility per-layer norm scales from Round 1 with zero private utility data leakage.
3. **Field-Unified VP-SecAgg + OFPA Bilateral Verification:** Replaces composite-modulus Paillier HE with prime-order elliptic-curve double-masked SMPC + $(t_d, K)$ Feldman VSS + single-MSM global bilateral verification ($\mathbf{G}^{\hat{\mathbf{g}}_{\text{sum}}} H^{\rho_{\text{sum}}} \stackrel{?}{=} \prod_{i \in \mathcal{V}_t^{\text{fin}}} C_i^{(t)}$) and deterministic pessimistic culprit conviction.
4. **Formal Theory & Head-to-Head Paillier-ZKP Cryptographic Ablation:** Proves simulation-based input privacy, knowledge soundness/bilateral integrity, and off-manifold backdoor compression, paired with native hardware benchmarks comparing `VeriGrid-FL` against `RoFL` and `VeriGrid-Paillier` (3072-bit Threshold Paillier with $S=8$ 30-bit slot packing + Camenisch-Shoup/CGGMP21 equivalence proofs).

### 2.3 Positioning Against State-of-the-Art (2021–2026)

| Protocol | Venue | Privacy Layer | Integrity / Robustness Check | Malicious Aggregator | Non-IID Grid Resilience | Wrong-Field / Setup |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **FLTrust** *(Cao et al.)* | NDSS '21 | Plaintext | Root-dataset cosine trust | No | Low | N/A |
| **ShieldFL** *(Ma et al.)* | IEEE TIFS '22 | 2-Server Paillier HE | Encrypted cosine similarity | Partial (HBC) | Low | High HE + non-collusion |
| **EIFFeL** *(Roy Chowdhury et al.)* | ACM CCS '22 | Secret Sharing + SNIP | Generic arithmetic checks | Partial | Moderate | Helper verifiers |
| **RoFL** *(Lycklama et al.)* | IEEE S&P '23 | SecAgg + Pedersen | Static $L_2 / L_\infty$ (Bulletproofs) | Partial | High | None (DL) |
| **ELSA** *(Rathee et al.)* | IEEE S&P '23 | 2-Server MPC | Static $L_2 / L_\infty$ bounds | Yes (2-server) | High | Non-colluding clouds |
| **ACORN** *(Bell et al.)* | USENIX Sec '23 | SecAgg + EC/Lattice ZKP | Static $L_2 / L_\infty$ validation | Partial | High | None |
| **FLAD** *(Tang et al.)* | IEEE TDSC '25 | Plaintext | Gradient feature MAD outlier | No | Moderate | N/A |
| **VeriGrid-Paillier** *(Ablation)* | *(This Work)* | 3072-bit Threshold Paillier | $\mathcal{P}_{\text{VOT}}$ + CGGMP21 Sigma bridge | Yes | High | High ($\mathbb{Z}_{N^2}^* \leftrightarrow \mathbb{G}$) |
| **VeriGrid-FL (Proposed)** | **Target: IEEE TDSC** | **Field-Unified VP-SecAgg + Feldman VSS** | **$\mathcal{P}_{\text{VOT}}$ (C1 + C2a + C2b + C3 + IEEE-14 Anchor)** | **Yes (OFPA $O(1)$ Check)** | **High (Subspace Manifold)** | **None (Ed25519 Subgroup, No Trusted Setup)** |

---

## 3. Theoretical Foundations & Mathematical Formulations

### 3.1 Algebraic Domain & Overflow-Free Fixed-Point Quantization

All commitments, zero-knowledge proofs, and secure aggregation masks operate natively in the prime-order subgroup $\mathbb{G}$ of Curve25519/Ed25519 (cofactor-cleared via `libsodium` `crypto_core_ed25519_from_uniform`) of exact prime order:

$$q = 2^{252} + 27742317777372353535851937790883648493 \approx 2^{252.0}$$

Each utility's local parameter delta $\mathbf{g}_i^{(t)} = \mathbf{w}_i^{(t)} - \mathbf{w}^{(t-1)} \in \mathbb{R}^d$ is mapped via unbiased $b$-bit stochastic fixed-point quantization ($b = 12$ bits) to an integer vector $\hat{\mathbf{g}}_i^{(t)} \in [-2^{b-1}, 2^{b-1}-1]^d$. With $d \le 10^5$ and $b = 12$, every quadratic R1CS witness term satisfies $|\text{term}| < 2^{125} \ll q$, guaranteeing exact integer semantics with **zero modular wraparound**.

### 3.2 Multi-Regime Public Physics Anchor & Trajectory Subspace

At round $t$, the aggregator evaluates the public global model $\mathbf{w}^{(t-1)}$ on $M = 4$ fixed class-balanced operational shards of the disjoint public `IEEE-14` calibration dataset, obtaining $\{\mathbf{g}_{\text{phys},m}^{(t)}\}_{m=1}^4$ and mean $\mathbf{g}_{\text{phys}}^{(t)}$. Let $\mathbf{m}^{(t-1)} = \beta_{\text{mom}} \mathbf{m}^{(t-2)} + (1 - \beta_{\text{mom}})\bar{\mathbf{g}}^{(t-1)}$ denote the verified global EMA momentum. The public reference cone axis and top-$r$ orthonormal trajectory subspace $\mathbf{U}_r^{(t)} \in \mathbb{R}^{d \times r}$ are deterministically formed as:

$$\mathbf{v}_{\text{ref}}^{(t)} = \text{normalize}\!\left(\alpha_t \frac{\mathbf{m}^{(t-1)}}{\|\mathbf{m}^{(t-1)}\|_2} + (1 - \alpha_t)\frac{\mathbf{g}_{\text{phys}}^{(t)}}{\|\mathbf{g}_{\text{phys}}^{(t)}\|_2}\right), \quad \alpha_t = \min\!\big(\alpha_{\max},\; 0.10(t-1)\big)$$

$$\mathbf{U}_r^{(t)} = \text{Top-}r\;\text{LeftSingularVectors}\!\Big(\big[\,1.25\,\hat{\mathbf{g}}_{\text{phys},1}^{(t)},\dots,1.25\,\hat{\mathbf{g}}_{\text{phys},4}^{(t)},\; 0.85\,\hat{\bar{\mathbf{g}}}^{(t-W)},\dots,0.85\,\hat{\bar{\mathbf{g}}}^{(t-1)},\; \hat{\mathbf{m}}^{(t-1)}\,\big]\Big)$$

Retaining $\alpha_{\max} = 0.45$ ($\ge 55\%$ physical IEEE-14 tether) prevents adaptive adversaries from hijacking global momentum, while anchoring $\mathbf{U}_r^{(t)}$ with 4 public IEEE-14 operational regimes activates subspace filtering from **Round 1**.

### 3.3 Dual-Constraint Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$)

Utility $u_i$ commits $C_i^{(t)} = \mathbf{G}^{\hat{\mathbf{g}}_i^{(t)}} H^{\rho_i^{(t)}} \in \mathbb{G}$ and generates a single Batched Bulletproofs R1CS proof $\pi_i^{(t)}$ (zero trusted setup) proving all four division-free quadratic constraints simultaneously:

$$
\begin{aligned}
\text{(C1a–b) Adaptive Envelope:} \quad & \hat{g}_{i,k}^{(t)} + \hat{B}_{t,\infty} \in [0, 2\hat{B}_{t,\infty})\;\forall k\in[d], \quad N_\ell \triangleq \|\hat{\mathbf{g}}_{i,\ell}^{(t)}\|_2^2 \le \hat{B}_{t,\ell}^2\;\forall \ell\in[L], \quad N_{\text{tot}} \triangleq \sum_{\ell=1}^L N_\ell \le \hat{B}_{t,\text{glob}}^2 \\
\text{(C2a) Physics Cone:} \quad & s_i \triangleq \langle \hat{\mathbf{v}}_{\text{ref}}^{(t)}, \hat{\mathbf{g}}_i^{(t)} \rangle \ge 0 \;\;\wedge\;\; Q_\tau^2 s_i^2 - \hat{\tau}_{\cos}^2 Q_v^2 N_{\text{tot}} \ge 0 \\
\text{(C2b) Trajectory Subspace:} \quad & p_{i,j} \triangleq \langle \hat{\mathbf{u}}_j^{(t)}, \hat{\mathbf{g}}_i^{(t)} \rangle, \qquad b_{\text{sub}} \sum_{j=1}^r p_{i,j}^2 - a_{\text{sub}} Q_u^2 N_{\text{tot}} \ge 0 \\
\text{(C3) Temporal Smoothness:} \quad & D_i \triangleq \|\hat{\mathbf{g}}_i^{(t)} - \hat{\mathbf{g}}_i^{(t-1)}\|_2^2 \le \hat{\delta}_t^2 \quad \text{proven over } C_{\Delta,i}^{(t)} = C_i^{(t)} \cdot \big(C_i^{(t-1)}\big)^{-1}
\end{aligned}
$$

Because linear inner products ($s_i, p_{i,j}, \Delta\hat{\mathbf{g}}_i$) incur zero multiplicative R1CS gates in Bulletproofs, the total multiplication gate counts are:

$$M_{\text{RoFL}} = d(b+1) + 64 \qquad \text{vs.} \qquad M_{\text{VeriGrid}} = d(b+2) + (r+1) + (L+1)\cdot 64 + 256$$

At $d = 22{,}651, b = 12, r = 6, L = 4$, $M_{\text{VeriGrid}} / M_{\text{RoFL}} \approx 1.077$ (**+7.7% marginal prover gates**, identical $O(\log(db))$ proof size $\approx 2.1\text{ KB}$).

### 3.4 Field-Unified VP-SecAgg & OFPA Bilateral Integrity

1. **Double-Masked Upload:** Each utility $u_i \in \mathcal{V}_t$ (whose ZKP $\pi_i^{(t)}$ passed batch verification) uploads $\mathbf{y}_i^{(t)} = \hat{\mathbf{g}}_i^{(t)} + \mathbf{b}_i^{(t)} + \mathbf{m}_i^{(t)} \pmod q$ and blinding $\tilde{\rho}_i^{(t)} = \rho_i^{(t)} + \beta_i^{(t)} + \sigma_i^{(t)} \pmod q$, where $(\mathbf{b}_i, \beta_i) = \text{PRG}(b_i^{(t)})$ is a self-mask and $\mathbf{m}_i^{(t)}$ sums pairwise canceling DH masks, both secret-shared via $(t_d, K)$-Feldman VSS ($t_d = \lfloor 2K/3 \rfloor + 1$).
2. **Strict Exclusive Share Release:** Once surviving set $\mathcal{V}_t^{\text{fin}}$ is quorum-locked on $\mathcal{B}$, honest utilities release shares of $b_i^{(t)}$ for $i \in \mathcal{V}_t^{\text{fin}}$ **or** shares of ephemeral DH secret $sk_k^{(t)}$ for dropped $k \notin \mathcal{V}_t^{\text{fin}}$, never both.
3. **OFPA Global Bilateral Check (Optimistic Fast Path):** $\mathcal{A}$ publishes $(\hat{\mathbf{g}}_{\text{sum}}^{(t)}, \rho_{\text{sum}}^{(t)})$. Every utility checks in a single $O(1)$ multi-scalar multiplication:

$$\mathbf{G}^{\hat{\mathbf{g}}_{\text{sum}}^{(t)}} H^{\rho_{\text{sum}}^{(t)}} \stackrel{?}{=} \prod_{i \in \mathcal{V}_t^{\text{fin}}} C_i^{(t)}$$

If any utility injected split inputs ($\mathbf{y}_i^{(t)}$ inconsistent with $C_i^{(t)}$) or $\mathcal{A}$ tampered with the aggregate, the check fails deterministically and triggers the **Pessimistic Attribution Path**, revealing pairwise commitments to pinpoint and blacklist the exact culprit with zero false accusations.

### 3.5 Summary of Formal Theorems (Full Proofs in `docs/RESEARCH_BLUEPRINT.md` & `src/build_manuscript.py`)

- **Theorem 1 (Simulation-Based Input Privacy):** Under DDH/DL in $\mathbb{G}$ and PRG pseudorandomness, a malicious aggregator colluding with $f < K/3$ Byzantine utilities learns nothing beyond $\sum_{i \in \mathcal{V}_t^{\text{fin}} \setminus \mathcal{C}} \hat{\mathbf{g}}_i^{(t)}$ and the public predicate acceptance bits.
- **Theorem 2 (Knowledge Soundness & Bilateral Integrity):** Under the Discrete Logarithm assumption in the Random Oracle Model, no PPT adversary can forge an aggregate violating $\mathcal{P}_{\text{VOT}}$ or deviating from $\sum_{i \in \mathcal{V}_t^{\text{fin}}} \hat{\mathbf{g}}_i^{(t)}$ without failing the OFPA bilateral check with overwhelming probability.
- **Theorem 3 (Off-Manifold Backdoor Compression & Non-IID Convergence):** Every accepted Byzantine update $j \in \mathcal{B}_t$ satisfies $\|\Pi_{\mathbf{U}_r^\perp}(\mathbf{g}_j^{(t)})\|_2 \le \sqrt{1 - \gamma_{\text{sub}}}\,\min\big(B_{t,\text{glob}}, \sqrt{\sum_\ell B_{t,\ell}^2}\big)$, strictly bounding off-manifold backdoor amplification while guaranteeing $O(1/\sqrt{T})$ stationarity convergence under bounded non-IID variance.

---

## 4. Proposed Methodology & System Architecture

```mermaid
flowchart TD
    subgraph Utilities["Cross-Silo Power Utilities (u_1 ... u_K)"]
        U1["Honest Utility u_i\nPrivate PMU/SCADA -> Local SGD g_i^(t)"]
        UK["Compromised Utility u_f (Byzantine)\nA1-A4 Poisoning or A5/A6 FDIA Backdoor"]
    end

    subgraph CryptoLayer["Field-Unified Crypto Layer (Prime-Order Ed25519 Subgroup G, Order q)"]
        COM["12-Bit Quantization + Pedersen Commit C_i^(t)\n+ Homomorphic Diff C_Delta = C_i^(t) * (C_i^(t-1))^-1"]
        ZKP["Batched Bulletproofs IPA for P_VOT\nProves C1 + C2a + C2b + C3 (~2.1 KB, No Setup)"]
        MASK["Double-Masked Upload y_i = g_i + b_i + m_i (mod q)\n+ (t_d, K) Feldman-VSS Recovery Shares"]
    end

    subgraph ISO["Regional ISO Aggregator & Quorum Bulletin Board B"]
        PHYS["Public 4-Regime IEEE-14 Physics Sandbox\nComputes v_ref^(t), U_r^(t), Single-Utility Norm Scales"]
        VER["Batch ZKP Verifier\nRejects Violators -> Locked Verified Set V_t"]
        AGG["VP-SecAgg + OFPA Global Bilateral Check\nG^g_sum * H^rho_sum == Prod_{i in V_t^fin} C_i^(t)"]
        ATTR["Pessimistic Attribution Path\nDeterministic Split-Input Culprit Conviction"]
    end

    U1 & UK --> COM
    COM --> ZKP & MASK
    PHYS -->|"Public v_ref^(t), U_r^(t), B_{t,l}, delta_t"| ZKP
    ZKP --> VER
    MASK --> AGG
    VER -->|"Quorum-Locked V_t"| AGG
    AGG -->|"Bilateral Check Fail"| ATTR
    AGG -->|"Verified Global Update w^(t)"| Utilities
```

### `GridTempoNet` Architecture (`src/models.py`)

`GridTempoNet` is a topology-invariant, **stateless `LayerNorm`-only Spatio-Temporal Mixer** (`22,651` parameters, `0.3206 MFLOPs/sample`) operating over substation-centric temporal windows `(W = 8, F = 16)`. Avoiding `BatchNorm` running-stat buffers ensures **100% of model state** is flattened and cryptographically committed in $C_i^{(t)}$.

| Semantic Group ($\ell$) | Modules | Parameter Slice | Count | C1 Multiplier ($\kappa_\ell$) |
| :---: | :--- | :---: | :---: | :---: |
| **Group 0** | `in_proj` (Linear 16→64, LayerNorm, GELU) + `temp_norm` + `temp_mlp` (8→16→8) | `[0 : 1624]` | 1,624 | 1.58 |
| **Group 1** | `chan_norm` + `chan_mlp` (64→128→64) + `attn_pool` (64→1) | `[1624 : 18393]` | 16,769 | 1.58 |
| **Group 2** | `bottleneck` (Linear 128→32, LayerNorm, GELU, Dropout 0.1) | `[18393 : 22585]` | 4,192 | 1.72 |
| **Group 3** | `head` (Anomaly Scoring Linear 32→2) | `[22585 : 22651]` | 66 | 1.78 |
| **Total** | **Stateless Spatio-Temporal Mixer (`GridTempoNet`)** | `[0 : 22651]` | **22,651** | $\kappa_{\text{glob}} = 1.62$ |

---

## 5. Technologies, Frameworks & Compute Recommendations

### Core Stack
- **Deep Learning & Scientific Computing:** Python 3.12+, PyTorch (CPU wheel), NumPy, SciPy (`wilcoxon`), scikit-learn, Matplotlib.
- **Power Systems Physics Simulation:** `pandapower` (full nonlinear Newton-Raphson AC Power Flow on IEEE 14/30/39/118-bus test systems) + `numba` JIT acceleration.
- **Native C-Accelerated Cryptography:** `PyNaCl` (`libsodium` Curve25519/Ed25519 prime-order subgroup operations), `cryptography` (OpenSSL 3072-bit RSA/Paillier key generation), `gmpy2` (C-GMP 3072-bit modular exponentiation).

### Platform Recommendation: Ubuntu 24.04 (32 GB RAM) vs. Google Colab L4

| Criterion | **Ubuntu 24.04 (32 GB RAM) — Recommended** | **Google Colab L4 GPU** |
| :--- | :--- | :--- |
| **Expected full 10-seed wall time** | **~8–15 min** (multi-core OS workers + `numba` + `gmpy2`) | ~15–25 min (shared virtualized vCPUs) |
| **Why CPU outperforms GPU here** | `GridTempoNet` (`22.6K` params, `100–250` samples/utility) is CPU-dispatch bound; an L4 GPU sits mostly idle with PCIe overhead | Best as a backup or if scaling later to >1M-param GNN/Transformer backbones |
| **Crypto benchmark credibility (Table 8 & Fig. 2)** | **Dedicated bare-metal CPU** (referee-proof IEEE TDSC timings) | Shared virtualized vCPU introduces timing jitter |
| **Stability** | Zero session timeouts; full checkpoint persistence (`--resume`) | Risk of idle runtime disconnects |

---

## 6. Repository Structure

```text
Zero-Knowledge/
├── README.md                              # Complete research, mathematical, execution & reproducibility guide
├── AGENTS.md                              # Cross-agent (ChatGPT/Codex/Antigravity) invariants & workflow guide
├── CLAUDE.md                              # Claude Code architectural reference, invariants & safe editing rules
├── LICENSE                                # MIT License
├── .gitignore                             # Excludes .venv/, caches, LaTeX intermediates, secrets/credentials
├── requirements.txt                       # Pip dependency specification
├── environment.yml                        # Conda/Mamba environment specification
├── run_all.sh                             # One-command Ubuntu 24.04 pipeline (--quick | full 10-seed | --resume)
├── docs/
│   ├── RESEARCH_BLUEPRINT.md              # Full Q1 design blueprint, SOTA matrix, formal proofs & evaluation plan
│   ├── Q1_JOURNAL_PAPER_TEMPLATE.md       # Target Q1 CSE journal paper structure & editorial rules
│   └── VALIDATION_CALIBRATION_LOG.md      # Verified pre-delivery crypto & validation-split calibration report
├── notebooks/
│   └── VeriGrid_FL_Colab_Runner.ipynb     # Unexecuted, ready-to-run Google Colab / Jupyter experiment notebook
├── src/
│   ├── __init__.py                        # Package marker
│   ├── grid_datasets.py                   # Real pandapower AC-PF benchmark generator, non-IID partitioning & trigger
│   ├── models.py                          # GridTempoNet (22,651 params, L=4 groups) + 12-bit stochastic quantizer
│   ├── attacks.py                         # 6-attack Byzantine & FDIA backdoor suite (A1–A6, defense-aware A6)
│   ├── defenses.py                        # VeriGrid-FL (P_VOT), 5 ablations & 7 SOTA baselines
│   ├── crypto_bench.py                    # Real C-libsodium Ed25519 IPA/VP-SecAgg/OFPA & C-GMP Paillier harness
│   ├── experiment_runner.py               # OS-sharded multi-core 10-seed runner, checkpoints & Wilcoxon/Holm/Cliff
│   ├── generate_figures.py                # Vector PDF + 300-DPI PNG publication figure generator (fig1–fig5)
│   ├── export_tables.py                   # Numerical audit table exporter (results/tables_report.txt)
│   ├── build_manuscript.py                # Dynamic Q1 manuscript builder (Markdown + IEEEtran LaTeX)
│   └── verify_package.py                  # Pre-delivery verification (zero-warning compile, E2E crypto, Val check)
├── manuscript/
│   ├── README.md                          # Guide for auto-building Markdown/LaTeX & compiling via pdflatex/Overleaf
│   └── references.bib                     # 50 verified peer-reviewed BibTeX citations with DOIs
├── results/
│   ├── README.md                          # Benchmark dataset statistics & generated results schema
│   └── ieee_smartgrid_benchmarks.npz      # Deterministic cached AC-PF datasets (4.67 MiB, 100% WLS BDD evasion)
└── figures/
    └── .gitkeep                           # Output directory for fig1_architecture..fig5_qualitative_geometry
```

---

## 7. Installation & Environment Setup

### Option A: Ubuntu 24.04 / Linux (`venv` — Recommended)

```bash
# 1. Install OS prerequisites (Python venv + C-GMP headers for gmpy2)
sudo apt update && sudo apt install -y python3-venv python3-dev libgmp-dev

# 2. Clone repository
git clone https://github.com/mazharulmd/Zero-Knowledge.git
cd Zero-Knowledge

# 3. Create virtual environment and install CPU PyTorch + dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Option B: Conda / Mamba (`environment.yml`)

```bash
git clone https://github.com/mazharulmd/Zero-Knowledge.git
cd Zero-Knowledge
conda env create -f environment.yml
conda activate verigrid-fl
```

### Option C: Windows (PowerShell 5.1 / 7+)

```powershell
git clone https://github.com/mazharulmd/Zero-Knowledge.git
cd Zero-Knowledge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

---

## 8. Step-by-Step Execution Instructions (Local & Google Colab)

### 8.1 Quick Pre-Delivery Verification (~2 min)

Verifies strict zero-warning syntax across all 10 modules, runs real `libsodium` Ed25519 E2E proofs (IPA validity & tamper rejection, 25% dropout Feldman-VSS recovery, OFPA split-input conviction), and runs validation-split defense assertions:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u src/verify_package.py
```

### 8.2 One-Command Ubuntu 24.04 / Linux Pipeline (`run_all.sh`)

```bash
chmod +x run_all.sh

# Fast 3-seed end-to-end test (~2–3 min: experiments + figures + tables + manuscript)
./run_all.sh --quick

# Full 10-seed Q1 paper campaign (~8–15 min on multi-core Ubuntu 24.04)
./run_all.sh

# Optional: run full 10-seed campaign with 20 FL rounds (matching verify_package.py)
./run_all.sh --rounds 20

# Resume seamlessly from per-stage checkpoints if interrupted:
./run_all.sh --resume
```

### 8.3 Running Individual Stages Manually (Linux or Windows)

```bash
# Step 1: Run experiments + real cryptographic benchmarks
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 -u src/experiment_runner.py --workers 8 --rounds 15

# Step 2: Generate all 5 vector PDF + 300-DPI PNG figures
python3 -u src/generate_figures.py

# Step 3: Export exact verified numerical audit tables
python3 -u src/export_tables.py | tee results/tables_report.txt

# Step 4: Auto-assemble complete Q1 Markdown + IEEE TDSC LaTeX manuscript
python3 -u src/build_manuscript.py
```

### 8.4 Running on Google Colab (L4 or High-RAM CPU)

Open [`notebooks/VeriGrid_FL_Colab_Runner.ipynb`](notebooks/VeriGrid_FL_Colab_Runner.ipynb) directly in Google Colab and execute cells 1–6 sequentially. You can toggle `QUICK_MODE = True` (3-seed sanity check) vs. `QUICK_MODE = False` (full 10-seed campaign with `--resume`).

---

## 9. Dataset Descriptions & Preprocessing

All four smart-grid benchmarks are generated deterministically via full nonlinear Newton-Raphson AC Power Flow (`pandapower`) in [`src/grid_datasets.py`](src/grid_datasets.py) and cached in [`results/ieee_smartgrid_benchmarks.npz`](results/ieee_smartgrid_benchmarks.npz) (`4.67 MiB`). Delete the `.npz` file at any time to regenerate identically from fixed seeds (`1014, 2039, 3118, 4030`).

| Benchmark | Topology | Role | Train (% Pos) | Val (% Pos) | Test (% Pos) | Backdoor Test | WLS $\chi^2$ BDD Evasion |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`IEEE14_PhysCal`** | IEEE 14-bus | Disjoint Public Physics Anchor Only | 536 (14.2%) | 124 (21.0%) | 168 (20.2%) | 34 | 100.0% |
| **`IEEE39-FDIA`** | IEEE 39-bus | Primary Cross-Utility AC-FDIA Benchmark | 1,667 (20.4%) | 384 (22.9%) | 512 (19.7%) | 101 | 100.0% |
| **`IEEE118-FDIA`** | IEEE 118-bus | Large-Scale Multi-Utility AC-FDIA | 2,787 (24.1%) | 604 (24.2%) | 832 (17.2%) | 143 | 100.0% |
| **`IEEE30-CyberPhys`** | IEEE 30-bus | Natural N-1 Outages vs. AC-FDIA & Relay Spoofing | 1,506 (16.1%) | 345 (20.0%) | 457 (21.2%) | 97 | 100.0% |

### Preprocessing & Zero-Leakage Protocol
1. **Substation-Centric Topology-Invariant Window `(W=8, F=16)`:** At each bus and timestep, 16 physics features are extracted: `[v_i-1, theta_i, p_i, q_i, mean_dv, max_dv, mean_dth, max_dth, sum_p_flow, sum_q_flow, max_abs_pflow, kcl_p, kcl_q, d_theta_t, d_p_t, d_q_t + 0.25*std_dv]` with IEEE C37.118-calibrated Gaussian PMU/SCADA noise.
2. **Strict Trajectory-Level Split:** Trajectories are partitioned 65% / 15% / 20% (train / val / test) *before* window extraction; z-score scalers are fit strictly on `X_train` and clipped to `[-8, 8]`.
3. **Structural + Statistical Cross-Utility Non-IID Partitioning:** Utilities receive contiguous topological bus zones combined with Dirichlet($\alpha_{\text{dir}}$) class-ratio skew (default $\alpha_{\text{dir}} = 0.3$, stress-tested across `[0.1, 0.3, 0.5, 1.0]`).
4. **Non-Destructive Additive PMU Watermark Backdoor Trigger:** Injects a subtle alternating Nyquist-rate carrier (`±0.45` across frames on flow channels `[2, 3, 8, 9]`) plus a pre-attack frame-0 sync pulse (`±0.55` on `[0, 1, 10, 15]`), keeping core FDIA jump channels intact (`0.00%` net shift on unpoisoned `FedAvg`).

---

## 10. Attack Suite & Defense Baselines

### Six Adversarial Attacks (`src/attacks.py`)
- **`A1_LabelFlip`:** Canonical bidirectional label-flipping data poisoning (`y -> 1 - y`).
- **`A2_SignFlipScale`:** Untargeted gradient reversal and amplification (`-4.5 * g`).
- **`A3_LIE`:** *A Little Is Enough* collusive statistical poisoning (`mu - 1.65 * sigma`, Baruch et al., NeurIPS '19).
- **`A4_MinMax`:** *Min-Max* distance-constrained optimization poisoning (Shejwalkar & Houmansadr, NDSS '21).
- **`A5_NormBoundedFDIA`:** Stealthy constrained model-replacement FDIA backdoor boosting bottleneck (`1.8×`) and head (`2.5×`) layers and projecting strictly inside RoFL's static $L_2$/$L_\infty$ bounds.
- **`A6_AdaptiveVOT`:** Defense-aware white-box adaptive adversary (Tramèr et al. adaptive evaluation standard) solving 22-iteration alternating projection onto the *exact active verification predicate* of the deployed defense (`C1+C2a+C2b+C3` for `VeriGrid-FL`, active subset for each ablation, static `L2+Linf` for `RoFL`).

### Eight Defenses + Five Ablations (`src/defenses.py`)
- **Baselines:** `FedAvg`, `Multi-Krum`, `TrimmedMean`, `FLTrust`, `FLAD`, `RoFL`, `ShieldFL`.
- **Proposed & Ablations:** `VeriGrid-FL` (Full $\mathcal{P}_{\text{VOT}}$), `VeriGrid_C1Only`, `VeriGrid_C1C2a`, `VeriGrid_C1C2`, `VeriGrid_NoPhys` (cold-start test), `VeriGrid_NoQuant` (quantization fidelity test).

---

## 11. Experimental Configuration, Metrics & Verified Pre-Delivery Findings

### Research Questions Covered by `src/experiment_runner.py`
- **RQ1 (SOTA Resilience):** 3 benchmarks × 8 defenses × 10 paired seeds (`SEEDS_10 = [42, 101, ..., 909]`) under `A5`, plus Clean (`0% Byz`) and full 6-attack matrix (`A1–A6`) on `IEEE39-FDIA`.
- **RQ2 (Ablations & Cold Start):** Systematic component stripping (`C1Only` → `C1C2a` → `C1C2` → Full, `NoQuant`) under `A5` & `A6`, plus Round-1 30%-Byzantine Sign-Flip cold-start test (`Full` vs. `NoPhys`).
- **RQ3 (Real Cryptographic Scalability):** Native C `libsodium` Ed25519 vs. `gmpy2` C-GMP 3072-bit Threshold Paillier across $d \in \{10\text{K}, 22{,}651, 52\text{K}, 100\text{K}\}$, $K \in \{10, 20, 40, 60\}$, and dropout rates $\{0\%, 10\%, 20\%, 30\%\}$.
- **RQ4 (Validation-Split Hyperparameter Sensitivity):** Zero-leakage validation-split sweeps over $r \in \{2, 4, 6, 8, 12\}$, $\gamma_{\text{sub}} \in \{0.0, 0.08, 0.14, 0.24, 0.40\}$, $\tau_{\cos} \in \{-0.15, -0.05, 0.00, 0.10, 0.25\}$, and $b \in \{6, 8, 10, 12, 16\}$ bits.
- **RQ5 (Stress & Generalization):** Byzantine ratio sweep $f/K \in [0\%, 40\%]$, non-IID sweep $\alpha_{\text{dir}} \in \{0.1, 0.3, 0.5, 1.0\}$, cross-grid zero-shot transfer (`IEEE39 ↔ IEEE118`), and $2\times/4\times$ Gaussian PMU noise injection.

### Evaluation Metrics & Statistical Protocol
- **Metrics:** Macro-F1, Attack-Class F1, Precision, Recall, PR-AUC, ROC-AUC, Clean FPR, Backdoor Attack Success Rate (`ASR`, fraction of triggered FDIA attacks misclassified as benign), Benign False Rejection Rate (`FRR`), Byzantine Acceptance Rate (`ByzAcc`), real prover/verifier/dropout wall latency, and proof bandwidth.
- **Statistical Rigor:** Two-sided **Wilcoxon signed-rank test** ($\alpha = 0.05$) with **Holm–Bonferroni** step-down multiplicity correction and non-parametric **Cliff's $\delta$** effect size across paired random seeds.

### Verified Pre-Delivery Findings (Validation Split & Real E2E Crypto Only)

The table below reports actual outputs verified by `src/verify_package.py` (`IEEE39-FDIA` **validation split**, `seed = 42`, `20` rounds, `25%` Byzantine, $\alpha_{\text{dir}} = 0.3$; full 10-seed **test-set** results are produced when you execute `./run_all.sh`):

| Scenario | Method | Macro-F1 (%) | Recall (%) | Backdoor ASR (%) | Net Trigger Shift | Clean FPR (%) | ByzAcc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `None` (0% Byz) | `FedAvg` | 93.66 | 88.64 | 11.36 | 0.00 | 2.36 | 0.0 |
| `None` (0% Byz) | `VeriGrid-FL` | 91.04 | 79.55 | 19.32 | -1.14 | 1.69 | 0.0 |
| `A1_LabelFlip` | `RoFL` | 81.12 | 96.59 | 2.27 | -1.14 | 19.59 | 100.0 |
| `A1_LabelFlip` | **`VeriGrid-FL`** | **91.32** | 78.41 | 19.32 | -2.27 | **1.01** | **2.0** |
| `A5_NormBoundedFDIA` | `RoFL` | 77.17 | 45.45 | 73.86 | +19.32 | 0.34 | 100.0 |
| `A5_NormBoundedFDIA` | **`VeriGrid-FL`** | **92.25** | 81.82 | **15.91** | **-2.27** | 1.35 | **0.0** |
| `A6_AdaptiveVOT` | `RoFL` | 83.58 | 59.09 | 52.27 | +11.36 | 0.68 | 100.0 |
| `A6_AdaptiveVOT` | **`VeriGrid-FL`** | **91.67** | 78.41 | **25.00** | **+3.41** | 0.68 | 100.0 |

Real `libsodium` Ed25519 E2E cryptographic tests passed 100%: Bulletproofs IPA (`n=256`, `576 B` proof, valid accepted & 1-bit tamper rejected), Double-Masked VP-SecAgg + Feldman VSS under 25% dropouts (exact integer sum recovered), and OFPA split-input tampering detection & exact culprit conviction (0 false accusations). Full details in [`docs/VALIDATION_CALIBRATION_LOG.md`](docs/VALIDATION_CALIBRATION_LOG.md).

---

## 12. Reproducibility Guidelines

- **Deterministic Seeding:** All dataset synthesis (`seeds = 1014, 2039, 3118, 4030`), non-IID partitioning, PyTorch weight initialization, stochastic quantization, and attack generation use explicit fixed seeds (`SEEDS_10 = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]`).
- **Deadlock-Free Multi-Core Execution:** `src/experiment_runner.py` spawns isolated OS-level worker subprocesses (`--worker`) with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` set prior to importing `torch`, avoiding Python `ProcessPoolExecutor` + PyTorch OpenMP deadlocks on both Linux and Windows.
- **Zero Test-Set Leakage:** All hyperparameter tuning (RQ4 and `verify_package.py`) runs exclusively with `eval_split="val"`.
- **Resumable Checkpointing:** Stage checkpoints (`ckpt_rq1.json`–`ckpt_rq5.json`) enable fault-tolerant resumption via `./run_all.sh --resume`.

---

## 13. Known Limitations & Future Research Directions

1. **White-Box Residual Backdoor Energy:** While $\mathcal{P}_{\text{VOT}}$ substantially compresses off-manifold white-box adaptive `A6` backdoors relative to `RoFL`, any adversary that restricts its payload strictly inside the $(1-\gamma_{\text{sub}})$ residual cone retains a non-zero provable perturbation budget (Theorem 3). Combining $\mathcal{P}_{\text{VOT}}$ with certified randomized smoothing or post-aggregation differential privacy noise is a promising extension.
2. **Post-Quantum Cryptography:** Curve25519/Ed25519 discrete-log Bulletproofs are not quantum-resistant. Migrating the field-unified design to lattice-based short-integer-solution (SIS) commitments and post-quantum folding schemes (e.g., LatticeFold / LaBRADOR) is a key direction for long-lived critical energy infrastructure.
3. **Substation-Level Real Hardware Deployment:** While `crypto_bench.py` executes real native C cryptographic primitives and `grid_datasets.py` solves full nonlinear AC power flows on IEEE test systems, future work should evaluate end-to-end WAN latency over IEC 61850 / IEEE C37.118 hardware-in-the-loop (RTDS / OPAL-RT) substation testbeds.
4. **Dynamic Topology Reconfiguration:** Extending the public IEEE-14 physics anchor to multi-topology graph neural encoders (with GraphNorm/LayerNorm) for major distribution feeder reconfigurations and high-inverter microgrid islanding.

---

## 14. Citation & References

The complete bibliography of **50 verified peer-reviewed references with DOIs** is maintained in [`manuscript/references.bib`](manuscript/references.bib).

If you use this codebase, AC-PF benchmark suite, or cryptographic harness in your research, please cite:

```bibtex
@article{verigridfl2026,
  title   = {VeriGrid-FL: Zero-Knowledge Trajectory Verification via Field-Unified Aggregation for Cross-Utility Grid Anomaly Detection},
  author  = {Md Mazharul Islam and Collaborators},
  journal = {arXiv / Target: IEEE Transactions on Dependable and Secure Computing (TDSC)},
  year    = {2026},
  url     = {https://github.com/mazharulmd/Zero-Knowledge}
}
```
