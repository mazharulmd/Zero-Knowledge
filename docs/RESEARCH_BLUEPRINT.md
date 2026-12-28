> [!NOTE]
> **Archival Design Blueprint:** This document preserves the original pre-implementation Q1 architectural blueprint verbatim. Two implementation refinements validated during pre-delivery engineering are recorded in [`docs/VALIDATION_CALIBRATION_LOG.md`](./VALIDATION_CALIBRATION_LOG.md) and reflected in `src/`: (1) prime-order elliptic-curve operations use PyNaCl's cofactor-cleared Curve25519/Ed25519 prime-order subgroup ($q = 2^{252} + 27742317777372353535851937790883648493$, identical order and 128-bit security to Ristretto255), and (2) $\mathcal{P}_{\text{VOT}}$ hyperparameters and the 4-regime class-balanced public IEEE-14 subspace anchor were calibrated strictly on the `IEEE39-FDIA` validation split (`src/defenses.py`).

# VeriGrid-FL: Zero-Knowledge Trajectory-Verified and Byzantine-Robust Federated Learning for Cross-Utility Smart Grid Anomaly Detection

> [!IMPORTANT]
> **Target Venues:** **IEEE Transactions on Dependable and Secure Computing (TDSC)** *(Primary — Q1, Systems Security & Dependable Computing)* | **Computers & Security (Elsevier)** *(Secondary — Q1, Applied Cryptography & Critical Infrastructure Security)*.
>
> **Scope Refinement for Q1 Rigor:** The reference to *"healthcare institutions"* has been deliberately removed from the research gap. Anchoring the system model, cryptographic assumptions, and physical calibration laws exclusively in **cross-silo electric power utilities** (substations, regional Transmission/Distribution System Operators, and an Independent System Operator aggregator) resolves cross-domain dilution and enables a **domain-unique cryptographic-ML contribution** (Physics-Informed Reference Anchoring) impossible in generic FL.

---

## 1. Executive Summary & Core Q1 Novelty Claims

Cross-utility Federated Learning (FL) allows competing power utilities to collaboratively train deep anomaly detectors against cyber-physical threats—such as stealthy **False Data Injection Attacks (FDIA)**, synchrophasor (PMU) spoofing, and relay command injection—without disclosing proprietary grid topologies or customer telemetry. However, securing cross-utility FL exposes a fundamental **Privacy–Robustness Paradox**:

1. **Encryption blinds Byzantine defenses:** Cryptographic aggregation (Paillier HE, SMPC, Secure Aggregation) hides individual local updates from the aggregator, allowing compromised utilities to inject poisoned gradients or stealthy FDIA alarm-suppression backdoors undetected.
2. **Existing ZKP-based verifiable FL stops at static norm bounds:** Flagship works—**RoFL** (IEEE S&P '23), **ELSA** (IEEE S&P '23), **ACORN** (USENIX Security '23), and **EIFFeL** (ACM CCS '22)—verify only static $L_2$ or $L_\infty$ norm bounds over private updates. Adaptive adversaries launching **A Little Is Enough (LIE)**, **Min-Max**, or **Constrained-Scaling FDIA Backdoors** trivially satisfy global norm bounds while silently disabling anomaly alarms on target substations.
3. **Naive Paillier HE + ZKP suffers from a severe wrong-field and wraparound bottleneck:** Proving non-linear gradient trajectory constraints directly over 2048/3072-bit composite-modulus Paillier ciphertexts ($\mathbb{Z}_{N^2}^*$) inside prime-field ZKPs ($\mathbb{F}_q$) introduces prohibitive wrong-field arithmetic overhead, while single-key Paillier collapses under single-client collusion and naïve cross-modulus random linear combinations suffer from wraparound soundness attacks ($\Delta_j = k_j q \bmod N$).
4. **Generic directional defenses fail under non-IID grid topologies:** Server-side cosine-similarity defenses (**FLTrust**, NDSS '21; **ShieldFL**, IEEE TIFS '22; **FLAD**, IEEE TDSC '25) require either a clean server-owned private dataset (legally infeasible across utilities) or leak directional scores in plaintext, and suffer severe **false rejections of honest utilities** whose regional topologies (e.g., transmission vs. DER-heavy distribution feeders) yield legitimately divergent gradients.

### Four Novel, Publishable Contributions (`VeriGrid-FL`)

1. **Dual-Constraint Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$):** A strictly quadratic, division-free algebraic integrity predicate verified in zero knowledge that upgrades static norm checks to **three synergistic geometric invariants**: (i) *Adaptive Layer-Wise & Coordinate Norm Envelopes* (blocking bottleneck/classifier layer-concentrated backdoors), (ii) *Physics-Anchored Directional Cone & Top-$r$ Subspace Energy Alignment* (tolerating full cross-utility non-IID heterogeneity inside the $r$-dimensional optimization manifold while cryptographically choking off-manifold FDIA backdoors), and (iii) *Homomorphic Inter-Round Temporal Smoothness* (using commitment differences $C_i^{(t)} \cdot (C_i^{(t-1)})^{-1}$ to throttle sleeper-cell poisoning jumps with zero leakage).
2. **Physics-Informed Public Reference Anchor ($\mathbf{g}_{\text{phys}}^{(t)}$):** Exploits the universality of AC/DC power-flow physics (Kirchhoff's laws and Jacobian-constrained stealthy FDIA synthesis on open IEEE reference buses) to anchor the public trajectory cone without accessing any private utility data—eliminating the **early-round momentum-hijacking bootstrap attack** that breaks history-only defenses.
3. **Field-Unified Verifiable SMPC Aggregation + Batched Bulletproofs (with Optimistic-Fast / Pessimistic-Accountable Binding):** Replaces wrong-field Paillier-inside-SNARK circuits with **Double-Masked Verifiable Pairwise SMPC** over the *same* prime-order elliptic-curve group $\mathbb{G}$ (Ristretto255) as the Pedersen commitments and Batched Bulletproofs IPA (zero trusted setup). Achieves **$O(\log d)$ proof size (~2 KB for $d=10^5$)**, **< 5% marginal prover overhead** over norm-only Bulletproofs, **exact $O(1)$-MSM bilateral verifiability** against both malicious utilities and a malicious aggregator, and **non-repudiable fraud attribution** with Feldman-VSS dropout/ejection recovery.
4. **Formal Cryptographic-Statistical Theory & Paillier-ZKP Ablation:** Provides (a) simulation-based **Input Privacy** against a malicious aggregator colluding with $f < K/3$ Byzantine utilities, (b) **Knowledge Soundness & Bilateral Integrity**, (c) a **strictly tighter Byzantine convergence and off-manifold backdoor compression bound** under non-IID distributions than RoFL/ACORN/ELSA, and (d) a head-to-head cryptographic benchmark against a **Threshold Paillier + Cross-Domain CGGMP/Camenisch-Shoup ZKP baseline** quantifying the exact compute/bandwidth win.

---

## 2. Verified SOTA Positioning Matrix (2021–2026)

| Protocol / Work | Venue & Year | Privacy Mechanism | Integrity / Defense Predicate | Malicious Aggregator Defense | Non-IID Grid Resilience | Wrong-Field / Trusted Setup | Key Vulnerability Closed by **VeriGrid-FL** |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **FLTrust** *(Cao et al.)* | NDSS '21 | None (Plaintext) | Cosine similarity to server root dataset | No | Low | N/A | Exposes raw gradients; requires clean server telemetry |
| **ShieldFL** *(Ma et al.)* | IEEE TIFS '22 | 2-Server Paillier HE | Encrypted cosine similarity (two non-colluding servers) | Partial (HBC servers) | Low | High HE cost; non-collusion assumption | Breaks if servers collude; lacks malicious-client ciphertext ZKP |
| **EIFFeL** *(Roy Chowdhury et al.)* | ACM CCS '22 | Secret Sharing + SNIP | Generic arithmetic checks (norm, cosine via secret shares) | Partial | Moderate | Needs helper verifiers; high round cost | High communication for deep models; no subspace/physics anchor |
| **RoFL** *(Lycklama et al.)* | IEEE S&P '23 | SecAgg + Pedersen | Static $L_2$ / $L_\infty$ norm bounds (Bulletproofs) | Partial | High | None (DL-based) | **Bypassed by norm-bounded LIE, Min-Max & stealthy FDIA backdoors** |
| **ELSA** *(Rathee et al.)* | IEEE S&P '23 | 2-Server Malicious MPC | $L_2$ / $L_\infty$ bounds via interactive MPC | Yes (2-server) | High | Non-colluding 2-server trust | Requires two non-colluding clouds; static norm check only |
| **ACORN** *(Bell et al.)* | USENIX Sec '23 | SecAgg + Lattice/EC ZKP | Static $L_2$ / $L_\infty$ input validation | Partial | High | None | Static norm bounds only; vulnerable to adaptive backdoors |
| **FLAD** *(Tang et al.)* | IEEE TDSC '25 | None (Plaintext) | Gradient feature anomaly detection | No | Moderate | N/A | Zero cryptographic privacy; exposes utility topology via gradients |
| **ByzSFL** *(Fan et al.)* | arXiv '25 | SMPC + Custom ZKP | Client-offloaded robust weight checks | Partial | Moderate | Circuit overhead for robust rules | Generic ML setting; lacks cross-round commitment chaining & physics anchor |
| **VeriGrid-Paillier** *(Our Ablation)* | *(Baseline)* | Threshold Paillier HE | $\mathcal{P}_{\text{VOT}}$ + Cross-Domain Sigma Bridge | Yes | High | High ($\mathbb{Z}_{N^2}^* \leftrightarrow \mathbb{G}$) | Proves why cross-domain Paillier+ZKP incurs 10–50$\times$ overhead |
| **VeriGrid-FL (Proposed)** | **Target: IEEE TDSC** | **Field-Unified VP-SecAgg + Feldman VSS** | **$\mathcal{P}_{\text{VOT}}$: Layer Norms + Physics Cone + Top-$r$ Subspace + Temporal Chaining** | **Yes (Bilateral $O(1)$ Check)** | **High (Subspace Manifold)** | **None (Ristretto255, No Trusted Setup)** | **Closes adaptive norm-bounded poisoning, non-IID FRR, and Paillier-ZKP bottleneck** |

---

## 3. System Model, Smart-Grid Domain Framing & Threat Model

### 3.1 Cross-Silo Smart Grid Architecture

We model a regional interconnected power grid comprising:
- **$K$ Electric Power Utilities** $\mathcal{U} = \{u_1, \dots, u_K\}$ (typically $K \in [10, 60]$, cross-silo enterprise control centers with multi-core servers and persistent fiber/WAN links). Each utility $u_i$ holds a strictly private local telemetry dataset $\mathcal{D}_i$ (PMU synchrophasor measurements, SCADA bus voltage/power-flow readings, protective relay event logs) reflecting its distinct, non-IID physical sub-grid topology.
- **Regional Coordinator / Aggregator $\mathcal{A}$** (e.g., an Independent System Operator [ISO] or Regional Transmission Organization [RTO]). $\mathcal{A}$ coordinates training rounds, maintains a **publicly auditable Physics Calibration Sandbox** (standard AC power-flow equations over open IEEE test topologies to derive $\mathbf{g}_{\text{phys}}^{(t)}$), verifies ZKPs, aggregates masked updates, and publishes the global anomaly detector $\mathbf{w}^{(t)} \in \mathbb{R}^d$.
- **Public Signed Bulletin Board $\mathcal{B}$** (lightweight append-only round transcript co-signed by a $\ge \lfloor 2K/3 \rfloor + 1$ quorum of utilities, guaranteeing non-equivocation on the active participant set $\mathcal{V}_t$ and commitments—without heavy Proof-of-Work blockchain overhead).

```mermaid
flowchart TD
    subgraph Utilities["Cross-Silo Power Utilities (u_1 ... u_K)"]
        U1["Utility u_1 (Transmission Zone)\nPrivate PMU/SCADA -> Local g_1"]
        U2["Utility u_2 (DER Distribution)\nPrivate AMI/SCADA -> Local g_2"]
        UK["Compromised Utility u_f (Byzantine)\nStealthy FDIA Backdoor / LIE"]
    end

    subgraph CryptoLayer["Field-Unified Crypto Layer (Ristretto255, Order q)"]
        COM["Pedersen Vector Commit C_i\n+ Inter-Round Diff C_i * C_prev^-1"]
        ZKP["Batched Bulletproofs IPA\nProves P_VOT (C1 + C2 + C3)\n~2 KB Proof, No Trusted Setup"]
        MASK["Double-Masked Upload y_i = g_i + b_i + m_i\n+ Feldman-VSS Threshold Recovery"]
    end

    subgraph ISO["Regional ISO Aggregator & Public Bulletin Board"]
        PHYS["Public AC Power-Flow Physics Anchor\nGenerates g_phys^(t) & Subspace U_r^(t-1)"]
        VER["Batch ZKP Verifier\nRejects Violators -> Verified Set V_t"]
        AGG["Optimistic-Fast Homomorphic Check\nG^y_sum * H^rho_sum == Prod C_i"]
        ATTR["Pessimistic Attribution Path\nPinpoints & Blacklists Split-Input Cheater"]
    end

    U1 & U2 & UK --> COM
    COM --> ZKP & MASK
    PHYS -->|"Public v_ref^(t), U_r^(t-1), Bounds"| ZKP
    ZKP --> VER
    MASK --> AGG
    VER -->|"Verified Set V_t"| AGG
    AGG -->|"Check Fails"| ATTR
    AGG -->|"Bilateral Verified Global Model w^(t+1)"| Utilities
```

### 3.2 Formal Threat Model

We consider a **static/adaptive Byzantine adversary $\mathcal{M}$** with two simultaneous adversarial objectives:

1. **Integrity / Model Poisoning Adversary (Active Malicious Utilities):** Corrupts up to $f < K/3$ utilities ($\mathcal{C} \subset \mathcal{U}$, $|\mathcal{C}| \le f$). Corrupted utilities may deviate arbitrarily from the protocol:
   - Inject untargeted poisoning (Sign-Flip, Scaling, LIE, Min-Max, Fang).
   - Inject targeted **cyber-physical FDIA backdoors** (manipulating weights so the global detector classifies stealthy power-flow injections $\mathbf{z}_a = \mathbf{z} + h(\mathbf{x}+\mathbf{c}) - h(\mathbf{x})$ on target substations as benign while keeping clean accuracy high).
   - Mount **Split-Input Cryptographic Attacks** (generating a valid ZKP for a benign gradient $\mathbf{g}_i$ while injecting a poisoned $\mathbf{g}'_i \neq \mathbf{g}_i$ into the masked aggregation vector $\mathbf{y}_i$).
   - Mount **White-Box Adaptive Attacks** knowing the exact public trajectory parameters $(\mathbf{v}_{\text{ref}}^{(t)}, \mathbf{U}_r^{(t-1)}, B_{t,\ell}, \tau_{\cos}, \gamma_{\text{sub}}, \delta_t)$.
   - Cause arbitrary dropouts mid-round to disrupt liveness.
2. **Privacy & Aggregation-Integrity Adversary (Malicious Aggregator $\mathcal{A}$ Colluding with $\mathcal{C}$):**
   - **Privacy:** $\mathcal{A}$ may collude with all $f$ corrupted utilities to reconstruct any honest utility $u_j$'s private gradient $\mathbf{g}_j^{(t)}$ (e.g., via gradient inversion to infer substation topology, load curves, or defensive blind spots), including attempting **equivocation attacks** (claiming $u_j$ dropped out to harvest its pairwise masks while keeping $u_j$'s upload).
   - **Aggregation Integrity:** $\mathcal{A}$ may attempt to alter the global aggregate $\bar{\mathbf{g}}^{(t)}$, silently omit honest verified utilities, or inject unverified forged updates.

---

## 4. Core ML + Security Innovation: Dual-Constraint Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$)

### 4.1 Fixed-Point Quantization & Anti-Wraparound Guarantee

Let $\mathbb{G}$ be the prime-order Ristretto255 group of prime order $q = 2^{252} + 27742317777372353535851937790883648493 \approx 2^{252}$. Every local gradient vector $\mathbf{g}_i^{(t)} \in \mathbb{R}^d$ is mapped via stochastic fixed-point quantization with public layer-wise scale $Q = 2^{12}$ (or $2^{16}$) to an integer vector $\hat{\mathbf{g}}_i^{(t)} \in \mathbb{Z}^d$.

> [!NOTE]
> **Eliminating Modular Wraparound Attacks:** In prime-field ZKPs ($\mathbb{F}_q$), verifying only $\|\hat{\mathbf{g}}_i\|_2^2 \le \hat{B}^2 \pmod q$ is unsound unless individual coordinates are bounded, because a malicious prover can choose $\hat{g}_{i,k} \approx \sqrt{q}$ so $\hat{g}_{i,k}^2 \bmod q$ wraps to a tiny residue. Enforcing coordinate bounds $|\hat{g}_{i,k}| < \hat{B}_\infty \le 2^{20}$ guarantees that every squared norm, inner product, and cross-term in $\mathcal{P}_{\text{VOT}}$ lies strictly inside $[0, 2^{125}) \ll q \approx 2^{252}$, making integer arithmetic **algebraically identical** to $\mathbb{F}_q$ arithmetic.

### 4.2 Public Trajectory Anchors (Zero Private Data Exposure)

At the start of round $t$, all parties deterministically derive two **public** trajectory objects from previously published global updates and open physical power-flow models:

1. **Physics-Informed Reference Anchor ($\mathbf{v}_{\text{ref}}^{(t)}$):**
   - Let $\mathbf{m}^{(t-1)} = \beta \mathbf{m}^{(t-2)} + (1 - \beta) \bar{\mathbf{g}}^{(t-1)}$ be the public global EMA momentum ($\beta \in [0.7, 0.9]$).
   - Let $\mathbf{g}_{\text{phys}}^{(t)} = \nabla_{\mathbf{w}} \mathcal{L}(\mathbf{w}^{(t)}; \mathcal{D}_{\text{phys}})$ be the public calibration gradient computed deterministically over an open-topology **AC Power-Flow Physics Suite** $\mathcal{D}_{\text{phys}}$ (e.g., standard IEEE 14/30-bus Kirchhoff-consistent normal states + analytical stealthy FDIA samples $\mathbf{z}_a = h(\mathbf{x}+\mathbf{c})$—containing **zero private utility telemetry**).
   - The public unit anchor is:
     $$\mathbf{v}_{\text{ref}}^{(t)} = \frac{\alpha_t \hat{\mathbf{m}}^{(t-1)} + (1 - \alpha_t)\hat{\mathbf{g}}_{\text{phys}}^{(t)}}{\left\|\alpha_t \hat{\mathbf{m}}^{(t-1)} + (1 - \alpha_t)\hat{\mathbf{g}}_{\text{phys}}^{(t)}\right\|_2}$$
     where $\alpha_t = 0$ at $t=1$ (eliminating cold-start momentum hijacking) and smoothly increases to $\alpha_{\max} \in [0.7, 0.85]$ as verified global rounds accumulate.
2. **Public Top-$r$ Optimization Subspace ($\mathbf{U}_r^{(t-1)} \in \mathbb{R}^{d \times r}$):**
   - Computed deterministically via thin SVD of the sliding window of the last $W$ verified global updates augmented with $\mathbf{g}_{\text{phys}}^{(t)}$:
     $$\mathbf{M}_W^{(t-1)} = \left[\bar{\mathbf{g}}^{(t-W)}, \dots, \bar{\mathbf{g}}^{(t-1)}, \mathbf{g}_{\text{phys}}^{(t)}\right] \xrightarrow{\text{thin SVD}} \mathbf{U}_r^{(t-1)} = [\mathbf{u}_1^{(t-1)}, \dots, \mathbf{u}_r^{(t-1)}]$$
     with orthonormal columns ($\mathbf{U}_r^\top \mathbf{U}_r = \mathbf{I}_r$) and small rank $r \in [4, 8]$ (plus public integer scaling $\hat{\mathbf{u}}_j = \lfloor Q_u \mathbf{u}_j \rceil$).

### 4.3 Exact Algebraic Specification of $\mathcal{P}_{\text{VOT}}$

Let the parameter indices $\{1, \dots, d\}$ be partitioned into $L$ semantic layer groups $\{\mathcal{I}_1, \dots, \mathcal{I}_L\}$ (e.g., input encoder, temporal/graph attention layers, latent bottleneck, and anomaly-scoring head). Let $Q_v, Q_u, Q_\tau$ be fixed public integer scaling factors, and $\gamma_{\text{sub}} = a_{\text{sub}} / b_{\text{sub}} \in (0, 1)$. A utility's quantized update $\hat{\mathbf{g}}_i^{(t)}$ satisfies $\mathcal{P}_{\text{VOT}}(\hat{\mathbf{g}}_i^{(t)}) = 1$ iff **all three constraints hold simultaneously**:

#### Constraint C1 — Adaptive Layer-Wise & Coordinate Norm Envelope
Prevents magnitude-scaling attacks, wraparound exploits, and **layer-concentrated backdoors** (where an adversary keeps the global $L_2$ norm small while injecting large perturbations exclusively into the final anomaly-scoring head $\ell^*$):
$$\forall k \in \{1, \dots, d\}: \quad \hat{g}_{i,k}^{(t)} + \hat{B}_{t,\infty} \in [0, 2\hat{B}_{t,\infty})$$
$$\forall \ell \in \{1, \dots, L\}: \quad N_\ell \triangleq \|\hat{\mathbf{g}}_{i,\ell}^{(t)}\|_2^2 \le \hat{B}_{t,\ell}^2, \qquad N_{\text{tot}} = \sum_{\ell=1}^L N_\ell$$
where $\hat{B}_{t,\ell} = \kappa_\ell \cdot \text{EMA}_\ell^{(t-1)}$ tightens dynamically as training converges.

#### Constraint C2 — Physics-Anchored Cone & Trajectory Subspace Energy Alignment
Resolves the non-IID vs. stealthy-backdoor dilemma using two **division-free, square-root-free quadratic inequalities**:
1. **Directional Cone (C2a):** Let $s_i = \langle \hat{\mathbf{v}}_{\text{ref}}^{(t)}, \hat{\mathbf{g}}_i^{(t)} \rangle$. For non-negative alignment threshold $\tau_{\cos}^{(t)} = \hat{\tau}_{\cos}^{(t)} / Q_\tau \ge 0$:
   $$s_i \ge 0 \quad \wedge \quad Q_\tau^2 s_i^2 - (\hat{\tau}_{\cos}^{(t)})^2 Q_v^2 N_{\text{tot}} \ge 0$$
   *(For extreme non-IID partitions where $\tau_{\cos}^{(t)} < 0$ is permitted to avoid rejecting minority topologies, C2a relaxes via a single auxiliary bit $\sigma \in \{0, 1\}$ encoding $(s_i \ge 0) \vee (-s_i \ge 0 \wedge (\hat{\tau}_{\cos}^{(t)})^2 Q_v^2 N_{\text{tot}} - Q_\tau^2 s_i^2 \ge 0)$.)*
2. **Off-Manifold Backdoor Suppression (C2b):** Let $p_{i,j} = \langle \hat{\mathbf{u}}_j^{(t-1)}, \hat{\mathbf{g}}_i^{(t)} \rangle$ for $j \in \{1, \dots, r\}$. Enforcing that at least fraction $\gamma_{\text{sub}}$ of gradient energy resides inside the $r$-dimensional benign optimization manifold:
   $$b_{\text{sub}} \sum_{j=1}^r p_{i,j}^2 - a_{\text{sub}} Q_u^2 N_{\text{tot}} \ge 0$$
   - **Why this defeats non-IID false rejections:** Honest utilities with heterogeneous bus topologies can point in distinct directions *within* the $r$-dimensional manifold $\text{span}(\mathbf{U}_r)$, whereas stealthy FDIA backdoors—which hide in low-curvature orthogonal null-space directions to preserve clean-task accuracy—are cryptographically compressed by factor $\sqrt{1 - \gamma_{\text{sub}}}$.

#### Constraint C3 — Homomorphic Inter-Round Temporal Smoothness
Throttles sleeper-cell adversaries that behave benignly for $t-1$ rounds and inject a sudden poisoning shock at round $t$. Using the homomorphic property of Pedersen commitments, the verifier computes the inter-round difference commitment **publicly without knowing either gradient**:
$$C_{\Delta,i}^{(t)} = C_i^{(t)} \cdot \left(C_i^{(t-1)}\right)^{-1} = \mathbf{G}^{\hat{\mathbf{g}}_i^{(t)} - \hat{\mathbf{g}}_i^{(t-1)}} H^{\rho_i^{(t)} - \rho_i^{(t-1)}}$$
and utility $u_i$ proves for $t > 1$:
$$D_i \triangleq \left\|\hat{\mathbf{g}}_i^{(t)} - \hat{\mathbf{g}}_i^{(t-1)}\right\|_2^2 \le \hat{\delta}_t^2$$
where $\hat{\delta}_t$ adapts to the global step magnitude so legitimate seasonal load drift passes effortlessly while single-round poisoning spikes are rejected.

---

## 5. Cryptographic Protocol Design (`VeriGrid-FL`)

### 5.1 Why We Avoid Naive Paillier-Inside-ZKP (Technical Justification)

A naïve implementation encrypting $\hat{\mathbf{g}}_i^{(t)}$ under 3072-bit Paillier HE ($E_j = (1+N)^{P_j} r_j^N \bmod N^2$) and proving $\mathcal{P}_{\text{VOT}}$ over those ciphertexts fails on two fronts:
1. **Wrong-Field Arithmetic Blowup:** Proving modular exponentiation $\bmod N^2$ (6144 bits) inside a 254-bit elliptic-curve zkSNARK requires $>10^6$ constraints per ciphertext, yielding minute-to-hour proving latency.
2. **Cross-Modulus RLC Wraparound Pitfall:** Attempting to amortize cross-domain equivalence proofs (linking $M$ packed Paillier ciphertexts to a Pedersen commitment over $\mathbb{G}$ of order $q \approx 2^{252}$) via a single random linear combination $\tilde{E} = \prod E_j^{\alpha_j} \bmod N^2$ is **unsound** unless individual ciphertext plaintexts are independently range-bounded below $q$: otherwise, a malicious prover can inject $\Delta_j = k_j q \equiv 0 \pmod q$ such that $2 \Delta_j \equiv -1 \pmod N$, collapsing wraparound soundness to $1/2$. Avoiding this requires per-ciphertext Camenisch-Shoup / CGGMP21 range-equivalence proofs ($\approx 1\text{ KB}$ each), inflating proofs to megabytes.

**Our Solution:** Unify **commitment**, **zero-knowledge proof**, and **homomorphic secure aggregation** inside the **exact same prime-order group $\mathbb{G}$ (Ristretto255)** using Double-Masked Verifiable Pairwise SMPC + Batched Bulletproofs IPA + Feldman VSS, and retain **Threshold Paillier + CGGMP21 Equivalence (`VeriGrid-Paillier`)** as a formal ablation baseline to demonstrate our 10–50$\times$ efficiency gain quantitatively.

### 5.2 Round-by-Round Protocol Specification

#### Phase 0: One-Time Setup (Transparent — Zero Trusted Setup)
- Public generators $\mathbf{G} = (G_1, \dots, G_d), H \in \mathbb{G}$ are generated deterministically via Hash-to-Curve (`BLAKE3` $\to$ Ristretto255), eliminating trusted-setup ceremonies.
- Each utility $u_i$ registers a long-term signing key $(sk_i^{\text{sig}}, pk_i^{\text{sig}})$ and DH identity key $(sk_i^{\text{dh}}, pk_i^{\text{dh}})$ on $\mathcal{B}$. Threshold parameter is set to $t_d = \lfloor 2K/3 \rfloor + 1$ (tolerating $f < K/3$ Byzantine/offline utilities).

#### Phase 1: Local Training, Commitment & Batched Bulletproof Generation (Utility $u_i$)
1. Utility $u_i$ downloads $\mathbf{w}^{(t)}$ and verifies the public trajectory parameters $(\mathbf{v}_{\text{ref}}^{(t)}, \mathbf{U}_r^{(t-1)}, \hat{B}_{t,\ell}, \hat{B}_{t,\infty}, \hat{\delta}_t)$ from $\mathcal{B}$.
2. Computes local SGD update $\mathbf{g}_i^{(t)}$ on private telemetry $\mathcal{D}_i$, quantizes to $\hat{\mathbf{g}}_i^{(t)} \in \mathbb{Z}^d$, samples uniform blinding $\rho_i^{(t)} \xleftarrow{\$} \mathbb{F}_q$, and computes the Pedersen vector commitment:
   $$C_i^{(t)} = \mathbf{G}^{\hat{\mathbf{g}}_i^{(t)}} H^{\rho_i^{(t)}} \in \mathbb{G}$$
3. Generates a **single Batched Bulletproofs R1CS + Aggregated Range Proof** $\pi_i^{(t)}$ proving knowledge of $(\hat{\mathbf{g}}_i^{(t)}, \rho_i^{(t)})$ opening $C_i^{(t)}$ (and $C_{\Delta,i}^{(t)} = C_i^{(t)} \cdot (C_i^{(t-1)})^{-1}$) such that $\mathcal{P}_{\text{VOT}}(\hat{\mathbf{g}}_i^{(t)}) = 1$.
   - *Key Efficiency Insight:* C1 dominates the IPA vector length ($d \cdot b$ bits); C2 ($r+1$ public linear projections + 2 scalar quadratic bounds) and C3 (1 quadratic difference bound) add only $O(r + L)$ extra scalar gates (**< 5% prover overhead**, proof size remains $2\lceil\log_2(db)\rceil + O(1)$ group elements $\approx \mathbf{1.8\text{--}2.6\text{ KB}}$!).
4. Samples an ephemeral self-mask seed $b_i^{(t)}$ and ephemeral DH keypair $(sk_i^{(t)}, pk_i^{(t)})$, and generates $(t_d, K)$-**Feldman Verifiable Secret Shares** of both $b_i^{(t)}$ and $sk_i^{(t)}$, encrypting each share to recipient $u_j$'s $pk_j^{\text{dh}}$.
5. Posts signed tuple $\big(C_i^{(t)}, \pi_i^{(t)}, pk_i^{(t)}, \text{VSS-Com}_i^{(t)}\big)$ to $\mathcal{A}$ and $\mathcal{B}$.

#### Phase 2: Batch ZKP Verification & Non-Equivocating Quorum Agreement
1. $\mathcal{A}$ (and optionally any auditing utility) executes **multi-client batched Bulletproofs verification** over all submitted proofs $\{\pi_i^{(t)}\}$ using a single random linear combination of verification equations (reducing verification cost via one aggregated Pippenger MSM).
2. Any utility whose proof $\pi_i^{(t)}$ fails is immediately excluded. Let $\mathcal{V}_t^{(1)}$ be the set of ZKP-verified utilities.
3. Utilities run a single-round **signed echo confirmation** over $\mathcal{B}$ to lock the canonical participant set $\mathcal{V}_t \subseteq \mathcal{V}_t^{(1)}$ (with $|\mathcal{V}_t| \ge t_d$). This prevents a malicious aggregator from showing inconsistent sets $\mathcal{V}_t$ to different honest utilities.

#### Phase 3: Double-Masked Gradient Upload
1. Each utility $u_i \in \mathcal{V}_t$ derives:
   - Self-mask vector and blinding: $(\mathbf{b}_i^{(t)}, \beta_i^{(t)}) = \text{PRG}(b_i^{(t)}) \in \mathbb{F}_q^{d+1}$.
   - Pairwise canceling masks for all $j \in \mathcal{V}_t \setminus \{i\}$: $(\mathbf{m}_{i,j}^{(t)}, \sigma_{i,j}^{(t)}) = \text{PRG}(\text{KDF}(sk_i^{(t)} \cdot pk_j^{(t)}, \text{sid} \parallel t))$, summed as:
     $$\mathbf{m}_i^{(t)} = \sum_{j \in \mathcal{V}_t, j > i} \mathbf{m}_{i,j}^{(t)} - \sum_{j \in \mathcal{V}_t, j < i} \mathbf{m}_{j,i}^{(t)} \pmod q, \qquad \sigma_i^{(t)} = \sum_{j > i} \sigma_{i,j}^{(t)} - \sum_{j < i} \sigma_{j,i}^{(t)} \pmod q$$
2. Uploads double-masked gradient and blinding:
   $$\mathbf{y}_i^{(t)} = \hat{\mathbf{g}}_i^{(t)} + \mathbf{b}_i^{(t)} + \mathbf{m}_i^{(t)} \pmod q, \qquad \tilde{\rho}_i^{(t)} = \rho_i^{(t)} + \beta_i^{(t)} + \sigma_i^{(t)} \pmod q$$

#### Phase 4: Threshold Mask Unmasking & Optimistic-Fast / Pessimistic-Accountable (OFPA) Verification
1. Let $\mathcal{V}_t^{\text{fin}} \subseteq \mathcal{V}_t$ be the utilities that delivered $\mathbf{y}_i^{(t)}$ before timeout (locked via $\ge t_d$ signatures on $\mathcal{B}$).
2. **Strict Exclusive Share Release Rule:** Every honest utility checks the signed $\mathcal{V}_t^{\text{fin}}$ on $\mathcal{B}$ and sends to $\mathcal{A}$:
   - Its Feldman-VSS share of **$b_i^{(t)}$** for every $i \in \mathcal{V}_t^{\text{fin}}$ (surviving utilities);
   - Its Feldman-VSS share of **$sk_k^{(t)}$** for every $k \in \mathcal{V}_t \setminus \mathcal{V}_t^{\text{fin}}$ (dropped utilities) — **NEVER BOTH** for the same utility!
3. $\mathcal{A}$ reconstructs $\{b_i^{(t)}\}_{i \in \mathcal{V}_t^{\text{fin}}}$ and cancels dropped utilities' pairwise masks to recover the exact integer aggregate:
   $$\hat{\mathbf{g}}_{\text{sum}}^{(t)} = \sum_{i \in \mathcal{V}_t^{\text{fin}}} \left(\mathbf{y}_i^{(t)} - \mathbf{b}_i^{(t)}\right) - \sum_{k \in \mathcal{V}_t \setminus \mathcal{V}_t^{\text{fin}}} \mathbf{m}_k^{\text{cancel}} \pmod q, \qquad \rho_{\text{sum}}^{(t)} = \sum_{i \in \mathcal{V}_t^{\text{fin}}} \left(\tilde{\rho}_i^{(t)} - \beta_i^{(t)}\right) - \sum_{k \notin \mathcal{V}_t^{\text{fin}}} \sigma_k^{\text{cancel}} \pmod q$$
4. **Optimistic-Fast Global Bilateral Integrity Check (1 MSM — $O(1)$ commitments!):**
   $\mathcal{A}$ publishes $(\hat{\mathbf{g}}_{\text{sum}}^{(t)}, \rho_{\text{sum}}^{(t)})$ on $\mathcal{B}$. Every utility (and regulator auditor) checks in a single MSM:
   $$\mathbf{G}^{\hat{\mathbf{g}}_{\text{sum}}^{(t)}} H^{\rho_{\text{sum}}^{(t)}} \stackrel{?}{=} \prod_{i \in \mathcal{V}_t^{\text{fin}}} C_i^{(t)}$$
   - **If EQUAL (Normal Path):** Both **Split-Input Cheating** by utilities AND **Aggregation Forgery** by $\mathcal{A}$ are cryptographically ruled out! All utilities unquantize $\bar{\mathbf{g}}^{(t)} = \frac{1}{Q |\mathcal{V}_t^{\text{fin}}|} \hat{\mathbf{g}}_{\text{sum}}^{(t)}$ and update $\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} - \eta_t \bar{\mathbf{g}}^{(t)}$.
   - **If NOT EQUAL (Pessimistic Accountability Path — Triggered at most $f$ times lifetime!):**
     Each utility $u_i \in \mathcal{V}_t^{\text{fin}}$ publishes its pairwise mask commitments $M_{i,j}^{(t)} = \mathbf{G}^{\mathbf{m}_{i,j}^{(t)}} H^{\sigma_{i,j}^{(t)}}$ (co-verified by $u_j$ via $M_{i,j} \cdot M_{j,i} = 1_{\mathbb{G}}$) and self-mask commitment $B_i^{(t)} = \mathbf{G}^{\mathbf{b}_i^{(t)}} H^{\beta_i^{(t)}}$ (already publicly derivable since $b_i^{(t)}$ was reconstructed!). The verifier checks per-client binding:
     $$\mathbf{G}^{\mathbf{y}_i^{(t)}} H^{\tilde{\rho}_i^{(t)}} \stackrel{?}{=} C_i^{(t)} \cdot B_i^{(t)} \cdot \prod_{j \in \mathcal{V}_t \setminus \{i\}} M_{i,j}^{(t)}$$
     Any utility $u_{i^*}$ failing this check is **cryptographically convicted** of a split-input attack, permanently blacklisted from the consortium, and excluded via threshold recovery of $sk_{i^*}^{(t)}$ without aborting the round!

```mermaid
sequenceDiagram
    participant U as Honest Utility u_i
    participant B as Signed Bulletin Board
    participant A as ISO Aggregator

    Note over A,B: Round t Start: Publish w^(t), v_ref^(t), U_r^(t-1), adaptive bounds
    U->>U: Local SGD on private PMU/SCADA -> quantized g_i^(t)
    U->>U: Compute C_i^(t) = G^g_i H^rho_i & Bulletproof pi_i^(t) for P_VOT
    U->>B: Post signed (C_i^(t), pi_i^(t), pk_i^(t), VSS_i^(t))
    A->>A: Batch-verify {pi_i^(t)} -> exclude invalid updates
    U<<->>B: Single-round quorum lock on canonical set V_t (|V_t| >= 2K/3+1)
    U->>A: Upload double-masked (y_i^(t), rho_tilde_i^(t))
    U<<->>B: Lock surviving set V_t^fin; release b_i shares (in V_t^fin) OR sk_k shares (dropped)
    A->>A: Reconstruct exact sum (g_sum^(t), rho_sum^(t))
    A->>B: Publish (g_sum^(t), rho_sum^(t))
    U->>U: Bilateral check: G^g_sum * H^rho_sum == Prod_{i in V_t^fin} C_i^(t)
    alt Check Passes (Optimistic Fast Path)
        U->>U: Accept w^(t+1) = w^(t) - eta_t * g_bar^(t)
    else Check Fails (Pessimistic Fraud Attribution)
        U<<->>A: Reveal pairwise commitments M_{i,j} -> pinpoint & blacklist cheater u_i*
    end
```

---

## 6. Formal Security, Privacy & Convergence Theorems (Proof Roadmap)

To meet **IEEE TDSC** mathematical standards, Section V of the paper will provide full proofs of three formal theorems plus asymptotic/concrete complexity analysis:

### Theorem 1 — Simulation-Based Input Privacy (Honest-Utility Confidentiality)
> **Statement:** Let $\mathcal{C} \subset \mathcal{U}$ ($|\mathcal{C}| \le f < K/3$) be any static coalition of malicious utilities colluding with a malicious aggregator $\mathcal{A}$, and let $t_d = \lfloor 2K/3 \rfloor + 1 > f$. Under the DDH assumption in $\mathbb{G}$, IND-CPA security of the share encryption, PRG pseudorandomness, computational hiding of Pedersen commitments, and Special Honest-Verifier Zero-Knowledge (SHVZK) of Bulletproofs in the Random Oracle Model (ROM), there exists a PPT simulator $\mathcal{S}$ such that:
> $$\mathsf{REAL}_{\Pi, \mathcal{A}, \mathcal{C}}\!\left(\{\hat{\mathbf{g}}_i^{(t)}\}_{i \in \mathcal{H}}\right) \;\stackrel{c}{\approx}\; \mathsf{IDEAL}_{\mathcal{S}, \mathcal{A}, \mathcal{C}}\!\left(\sum_{i \in \mathcal{V}_t^{\text{fin}} \setminus \mathcal{C}} \hat{\mathbf{g}}_i^{(t)}\right)$$

- **Proof Strategy (Hybrid Sequence $\mathbf{H}_0 \to \mathbf{H}_5$):**
  1. $\mathbf{H}_1$: Replace every honest utility's Bulletproof $\pi_i^{(t)}$ with the SHVZK simulator $\mathcal{S}_{\text{BP}}(C_i^{(t)}, C_{\Delta,i}^{(t)})$ (indistinguishable by Bulletproofs zero-knowledge).
  2. $\mathbf{H}_2$: Replace honest utilities' Feldman-VSS shares of $b_k$ (for dropped $k$) and $sk_i$ (for surviving $i$) with random shares. Because quorum agreement on $\mathcal{B}$ enforces non-equivocation and $|\mathcal{C}| < t_d$, $\mathcal{A} \cup \mathcal{C}$ NEVER obtains $\ge t_d$ shares of *both* $b_i$ and $sk_i$ for any honest $u_i$.
  3. $\mathbf{H}_3$: Replace PRG outputs $(\mathbf{m}_{i,j}, \sigma_{i,j})$ for all honest pairs $(i, j) \in \mathcal{H}^2$ with uniform vectors in $\mathbb{F}_q^{d+1}$ via DDH + PRG security.
  4. $\mathbf{H}_4$: Since the subgraph of honest utilities in $\mathcal{V}_t^{\text{fin}}$ is connected (for $|\mathcal{H} \cap \mathcal{V}_t^{\text{fin}}| \ge 2$), the uniform pairwise masks form a perfect one-time pad over $\mathbb{F}_q^{d+1}$ conditioned strictly on their sum $\sum_{i \in \mathcal{H} \cap \mathcal{V}_t^{\text{fin}}} \hat{\mathbf{g}}_i^{(t)}$.
  5. $\mathbf{H}_5$: Replace honest commitments $C_i^{(t)}$ with commitments to $\mathbf{0}$ (statistically identical by unconditional hiding of Pedersen commitments when $\rho_i$ is masked). $\square$

### Theorem 2 — Unforgeable Input Integrity & Bilateral Aggregation Verifiability
> **Statement:** Under the Discrete Logarithm (DL) assumption in $\mathbb{G}$ and Knowledge Soundness of Bulletproofs (in the ROM/AGM):
> 1. *(Input Integrity)* No PPT coalition $\mathcal{C}$ of up to $f$ Byzantine utilities can cause an update $\hat{\mathbf{g}}_i^{(t)}$ violating $\mathcal{P}_{\text{VOT}}$ to be included in $\hat{\mathbf{g}}_{\text{sum}}^{(t)}$ with probability $> \text{negl}(\lambda)$.
> 2. *(Malicious-Aggregator Unforgeability)* No PPT malicious aggregator $\mathcal{A}$ can output $\hat{\mathbf{g}}_{\text{sum}}^* \neq \sum_{i \in \mathcal{V}_t^{\text{fin}}} \hat{\mathbf{g}}_i^{(t)}$ passing the global check $\mathbf{G}^{\hat{\mathbf{g}}_{\text{sum}}^*} H^{\rho_{\text{sum}}^*} = \prod_{i \in \mathcal{V}_t^{\text{fin}}} C_i^{(t)}$ with probability $> \text{negl}(\lambda)$.

- **Proof Strategy:** Construct a PPT DL-relation extractor $\mathcal{E}$ combining the Bulletproofs witness extractor (yielding $(\hat{\mathbf{g}}_i^{(t)}, \rho_i^{(t)})$ satisfying $\mathcal{P}_{\text{VOT}}$ for every $i \in \mathcal{V}_t^{\text{fin}}$) with the global verification identity $\mathbf{G}^{\hat{\mathbf{g}}_{\text{sum}}^* - \sum \hat{\mathbf{g}}_i^{(t)}} H^{\rho_{\text{sum}}^* - \sum \rho_i^{(t)}} = 1_{\mathbb{G}}$. Any nonzero difference immediately yields a non-trivial discrete-log relation among the hash-to-curve generators $(\mathbf{G}, H)$, contradicting the DL assumption. $\square$

### Theorem 3 — Non-IID Byzantine-Resilient Convergence & Off-Manifold Backdoor Compression
> **Statement:** Let the benign global objective $F(\mathbf{w}) = \frac{1}{|\mathcal{H}|} \sum_{i \in \mathcal{H}} F_i(\mathbf{w})$ be $L$-smooth with bounded local stochastic variance $\sigma^2$ and non-IID utility heterogeneity $\frac{1}{|\mathcal{H}|}\sum_{i \in \mathcal{H}} \|\nabla F_i(\mathbf{w}) - \nabla F(\mathbf{w})\|_2^2 \le \zeta^2$. Let $\alpha = f / |\mathcal{V}_t^{\text{fin}}| < 1/3$ be the fraction of Byzantine utilities, and suppose every accepted update satisfies $\mathcal{P}_{\text{VOT}}$ with parameters $(B_{t,\ell}, \tau_{\cos} \ge 0, \gamma_{\text{sub}} \in (0, 1))$. Then:
> 1. **Off-Manifold Backdoor Compression:** For any orthogonal backdoor perturbation direction $\mathbf{d}_{\text{bd}} \perp \text{span}(\mathbf{U}_r^{(t-1)})$, the worst-case aggregate drift satisfies:
>    $$\left|\left\langle \bar{\mathbf{g}}^{(t)} - \bar{\mathbf{g}}_{\mathcal{H}}^{(t)}, \, \mathbf{d}_{\text{bd}} \right\rangle\right| \;\le\; \alpha \sqrt{1 - \gamma_{\text{sub}}} \cdot B_t$$
>    and on any sensitive anomaly-scoring layer $\ell^*$, the layer drift is bounded by $\alpha B_{t,\ell^*}$ *(strictly tighter than RoFL/ACORN/ELSA's $\alpha B_t$ bound)*.
> 2. **Non-Convex Stationary Convergence:** With step size $\eta_t = \eta \le \frac{1}{2L}$, over $T$ rounds:
>    $$\frac{1}{T}\sum_{t=1}^T \mathbb{E}\!\left[\|\nabla F(\mathbf{w}^{(t)})\|_2^2\right] \;\le\; \mathcal{O}\!\left(\frac{F(\mathbf{w}^{(1)}) - F^*}{\eta T} + \eta L \sigma^2 + \zeta^2 + \alpha^2 \left(1 - \tau_{\cos}^2 + (1 - \gamma_{\text{sub}})\right) B^2\right)$$
>    exhibiting an explicit geometric shrinkage factor $(1 - \tau_{\cos}^2 + (1 - \gamma_{\text{sub}}))$ relative to norm-only verifiable FL ($\tau_{\cos} = -1, \gamma_{\text{sub}} = 0$).

### Concrete Complexity Analysis ($d = 10^5$ params, $K = 20$ utilities, $b = 12$ bits, $r = 6$)

| Metric | **VeriGrid-Paillier** *(Ablation: 3072-bit Threshold Paillier + CGGMP21)* | **RoFL** *(IEEE S&P '23: Norm-Only Bulletproofs)* | **VeriGrid-FL (Proposed)** *(VP-SecAgg + Batched Bulletproofs $\mathcal{P}_{\text{VOT}}$)* |
| :--- | :--- | :--- | :--- |
| **Client Proof Size** | $O(M)$ ($\approx 12\text{--}18\text{ MB}$ for $S=8$ packing) | $O(\log(db))$ ($\approx 1.8\text{ KB}$) | **$O(\log(db))$ ($\approx 2.1\text{ KB}$)** |
| **Client Upload Bandwidth** | $\approx 15\text{--}22\text{ MB}$ / round | $\approx 3.2\text{ MB}$ / round | **$\approx 3.3\text{ MB}$ / round** |
| **Client Prover Cost** | $O(M)$ $\bmod N^2$ exp. ($\approx 35\text{--}80\text{ s}$) | $O(db)$ EC mults ($\approx 4\text{--}8\text{ s}$) | **$O(db)$ EC mults ($\approx 4.2\text{--}8.4\text{ s}$, < 5% over RoFL)** |
| **Aggregator Batch Verify** | $O(KM)$ $\bmod N^2$ exp. ($\approx 25\text{--}60\text{ s}$) | $O(K + db/\log(db))$ ($\approx 1.2\text{ s}$) | **$O(K + db/\log(db))$ ($\approx 1.4\text{ s}$)** |
| **Bilateral Agg. Check** | Requires threshold decryption proof | Not native | **1 single MSM ($\approx 0.2\text{ s}$)** |
| **Trusted Setup** | Required (or heavy RSA DKG) | None | **None (Transparent)** |

---

## 7. Experimental Evaluation Design (Q1 Publication Standard)

To preempt every methodological critique from IEEE TDSC / Computers & Security reviewers, the evaluation spans **three real/physics-grounded power-grid benchmarks**, **six attack families (including white-box adaptive attacks)**, **nine baselines**, and **full systems cryptography microbenchmarks**.

### 7.1 Datasets & Realistic Cross-Utility Non-IID Partitioning

1. **Benchmark 1 — Physics-Simulated IEEE 39-Bus & IEEE 118-Bus AC-FDIA Grid (Primary Topology-Heterogeneous Benchmark):**
   - Generated via `pandapower` AC Optimal Power Flow (AC-OPF) with real load curves (e.g., NYISO / ERCOT hourly profiles) and stealthy AC-FDIA injections $\mathbf{z}_a = h(\mathbf{x} + \mathbf{c}) + \mathbf{e}$ specifically engineered to evade legacy Weighted Least Squares (WLS) $\chi^2$ Bad Data Detection (BDD).
   - **True Structural Non-IID Partitioning:** Partitioned into $K \in \{10, 20, 40\}$ regional utility zones (transmission substations, industrial load zones, high-DER solar feeder zones) with distinct bus-degree distributions and attack class priors.
   - **Zero-Leakage Public Calibration Suite ($\mathcal{D}_{\text{phys}}$):** Generated strictly on an **independent standard IEEE 14-bus topology** using only open AC power-flow equations (completely disjoint from IEEE 39/118-bus private utility telemetry).
2. **Benchmark 2 — MSU / ORNL Power System Attack Dataset:**
   - Synchrophasor (4 PMUs, 128 features) + Snort + protective relay telemetry covering No Events, Natural Faults (short-circuit, line maintenance), and Cyber Attacks (FDIA, remote tripping command injection, relay setting changes).
   - Partitioned across $K$ utilities via Dirichlet heterogeneity $\text{Dir}(\alpha_{\text{dir}})$ with $\alpha_{\text{dir}} \in \{0.1, 0.3, 0.5, 1.0\}$.
3. **Benchmark 3 — HAI (HIL-Based Augmented ICS) / EPIC Smart-Grid Testbed:**
   - Hardware-in-the-loop SCADA time-series from power-generation/distribution control loops to validate cross-testbed generalizability.

### 7.2 Anomaly Detection Models
- **Model A (Graph-Structured Grid Telemetry):** **Spatio-Temporal Graph Attention Autoencoder + Classifier Head (ST-GAT-AE)** ($d \approx 85\text{K}$ parameters) for IEEE 39/118-bus state-estimation telemetry.
- **Model B (Multivariate Synchrophasor/SCADA Streams):** **1D-CNN + Bi-GRU Attention Detector** ($d \approx 120\text{K}$ parameters) for MSU/ORNL and HAI/EPIC benchmarks.

### 7.3 Adversarial Evaluation Suite (6 Attacks, Including Adaptive White-Box)
- **A1 (Data Poisoning / Alarm Suppression):** Compromised utilities flip FDIA attack labels to normal (`0`) on targeted substations.
- **A2 (Sign-Flip & Scaling):** Malicious utilities invert and amplify gradients ($\mathbf{g}_i^{\text{adv}} = -\lambda \bar{\mathbf{g}}$).
- **A3 (A Little Is Enough — LIE, NeurIPS '19):** Stealthy perturbation within $z_{\max} \sigma$ of benign coordinate variance.
- **A4 (Min-Max / Fang Adaptive Poisoning, USENIX '20 / NDSS '21):** Optimizes perturbation magnitude $\gamma$ to maximize global model degradation while matching benign pairwise distances.
- **A5 (Norm-Bounded Stealthy FDIA Backdoor — *RoFL/ACORN Breaker*):** Adversary trains a targeted backdoor suppressing alarms on specific bus-injection triggers while projecting onto $\|\mathbf{g}_i\|_2 \le B_t$ and $\|\mathbf{g}_i\|_\infty \le B_\infty$ so it achieves **100% pass rate on RoFL, ACORN, and ELSA**.
- **A6 (White-Box Adaptive Adversary against `VeriGrid-FL` + Split-Input Cryptographic Attack):**
  - *ML-Adaptive:* Adversary has full knowledge of $(\mathbf{v}_{\text{ref}}^{(t)}, \mathbf{U}_r^{(t-1)}, B_{t,\ell}, \tau_{\cos}, \gamma_{\text{sub}}, \delta_t)$ and solves Projected Gradient Ascent (PGA) constrained strictly to $\mathcal{P}_{\text{VOT}}(\mathbf{g}_i) = 1$, measuring the exact **residual worst-case Attack Success Rate (ASR)** vs. Theorem 3's bound!
  - *Crypto-Adaptive:* Malicious utility sends a valid Bulletproof for benign $\mathbf{g}_i$ but injects poisoned $\mathbf{g}'_i$ into $\mathbf{y}_i$, testing detection latency and conviction accuracy of our OFPA attribution path.

### 7.4 Eight SOTA Baselines + Structured Ablation Studies
- **Plaintext Upper-Bound / ML Baselines (No Privacy):** `FedAvg`, `Multi-Krum`, `Coordinate Trimmed Mean`, `FLTrust` (NDSS '21), `FLAD` (IEEE TDSC '25).
- **Cryptographic SOTA Competitors:** `RoFL` ($L_2$/$L_\infty$ Bulletproofs, S&P '23), `ACORN` (USENIX '23), `ShieldFL` (2-Server Paillier Cosine, TIFS '22), `ByzSFL` (2025).
- **Ablation Matrix (Critical for Q1 Acceptance!):**
  1. **Component Ablation:** `C1 only (RoFL-equiv)` $\to$ `C1 + C2a (Cone)` $\to$ `C1 + C2a + C2b (+ Subspace)` $\to$ `Full VeriGrid-FL (+ C3 Temporal + Physics Anchor)` — isolating the exact ASR drop and Benign FRR reduction of each constraint!
  2. **Physics Anchor Ablation:** With vs. without $\mathbf{g}_{\text{phys}}^{(t)}$ under Round-1 Cold-Start Poisoning ($f/K = 0.30$).
  3. **Cryptographic Stack Ablation:** `VeriGrid-FL` (Field-Unified VP-SecAgg + Bulletproofs in Rust `curve25519-dalek` / `bulletproofs`) vs. `VeriGrid-Paillier` (3072-bit Threshold Paillier + CGGMP21 cross-domain Sigma proof) across $d \in \{10^4, 5\times 10^4, 10^5, 5\times 10^5\}$ and $K \in \{10, 20, 40, 60\}$.
  4. **Hyperparameter Sensitivity:** Sweep rank $r \in \{2, 4, 6, 8, 12\}$, subspace ratio $\gamma_{\text{sub}} \in [0.2, 0.7]$, cone threshold $\tau_{\cos} \in [-0.2, 0.5]$, quantization bits $b \in \{8, 12, 16\}$, Byzantine fraction $f/K \in [0.05, 0.40]$, and dropout rate $\{0\%, 10\%, 20\%, 30\%\}$.

---

## 8. Recommended IEEE TDSC Paper Structure & Execution Roadmap

### Target Manuscript Outline (14–16 Double-Column IEEE Transactions Pages)
1. **Section I — Introduction (1.75 pp):** Cross-utility grid FL motivation, the Privacy–Robustness Paradox, concrete failure example of RoFL under norm-bounded FDIA backdoors, Paillier wrong-field barrier, and four sharp contributions.
2. **Section II — Related Work & Positioning (1.25 pp):** Structured comparison table across Plaintext Byzantine FL, Secure Aggregation, ZKP-Verified FL (RoFL/ACORN/ELSA/EIFFeL/ByzSFL), and Smart-Grid FL.
3. **Section III — Preliminaries, System & Threat Model (1.5 pp):** AC-FDIA physics formulation, cross-silo grid topology, Pedersen vector commitments, Bulletproofs IPA, Feldman VSS, and formal adversarial model.
4. **Section IV — Verifiable Optimization Trajectory ($\mathcal{P}_{\text{VOT}}$) (2.25 pp):** Fixed-point anti-wraparound math, Physics-Informed Reference Anchor, top-$r$ trajectory manifold, and exact algebraic constraints C1–C3.
5. **Section V — The `VeriGrid-FL` Protocol (2.5 pp):** Why naïve Paillier+ZKP breaks (formal wraparound remark), Phases 0–4, OFPA bilateral check & fraud conviction, and Threshold Paillier ablation design.
6. **Section VI — Formal Security & Convergence Analysis (2.25 pp):** Full proofs of Theorems 1, 2, and 3 + concrete communication/computation complexity table.
7. **Section VII — Experimental Evaluation (3.5 pp):** Detection F1/FAR/ASR across 3 smart-grid datasets, 6 attacks (including adaptive white-box), 9 baselines, non-IID Benign FRR curves, and real Rust/Python cryptographic benchmarks (including `VeriGrid-FL` vs. `VeriGrid-Paillier` and dropout recovery).
8. **Section VIII — Discussion, Limitations & Future Work (0.5 pp):** Post-quantum lattice transition (e.g., LaBRADOR / RLWE), extreme $f \ge K/2$ regimes, NERC CIP regulatory auditability.
9. **Section IX — Conclusion (0.25 pp).**

### Practical Implementation Stack for Reproducible Artifacts
- **ML & Power-Grid Simulation Engine (Python):** PyTorch + PyTorch Geometric (ST-GAT-AE & 1D-CNN-BiGRU) + `pandapower` (IEEE 14/39/118-bus AC-OPF & stealthy FDIA generator) + full attack/defense suite.
- **Cryptographic Benchmarking Engine (Rust + PyO3 bindings or standalone Rust harness):** `curve25519-dalek` (Ristretto255 + Pippenger MSM) + `bulletproofs` (R1CS/IPA prover & batch verifier) + `rug`/`paillier` (3072-bit Threshold Paillier + CGGMP21 baseline for real wall-clock timings—never simulated crypto timings!).

> [!TIP]
> **Reviewer Acceptance Checklist for IEEE TDSC:**
> - Never use synthetic/estimated cryptographic timings—benchmark real Ristretto255 Bulletproofs and 3072-bit Paillier on real hardware and report exact CPU specs, thread count, and LAN/WAN RTT.
> - Always include the **White-Box Adaptive Adversary (A6)** who optimizes directly against $\mathcal{P}_{\text{VOT}}$, and show that while ASR rises slightly compared to non-adaptive A5, it remains strictly capped by Theorem 3's geometric bound.
> - Report **Benign Utility False Rejection Rate (FRR)** under severe non-IID ($\text{Dir}(0.1)$ and regional bus zones) to empirically prove why subspace alignment beats naive global cosine similarity.
