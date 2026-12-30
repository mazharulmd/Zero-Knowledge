# Journal target, audit findings, and extension plan

Status: 30 December 2026. This is an in-project check done with an AI assistant, not an outside review.

## 1. Journal decision

**Target: IEEE Transactions on Dependable and Secure Computing (TDSC), regular submission.**
**Drop: Computers & Security**, the repository's current second choice.

| Journal | Decision | Why | How this is known |
| :-- | :-- | :-- | :-- |
| **IEEE TDSC** | **Primary** | Recently published the closest work: FLAD (2025), VeSAFL (2025), Zhu et al. (2024), VerSA (2023) | The papers were confirmed on Crossref |
| IEEE TIFS | First backup | Published ShieldFL (2022) and PriRoAgg (2025) | ShieldFL on Crossref; PriRoAgg from a Consensus search record |
| IEEE Trans. Smart Grid | Backup if the power-system part becomes the main contribution | Published Li et al. (2022) and Kesici et al. (2024) on federated FDIA detection | Crossref |
| Computers & Security | **Do not submit** | See the quotes below | Read on [Elsevier's journal page](https://shop.elsevier.com/journals/computers-and-security/0167-4048) |

Elsevier's page for Computers & Security says:

- "we have instituted a moratorium on consideration of submissions that feature AI or ML as significant components"
- security of AI/ML systems "such as LLM and federated learning" is "out of scope of the journal"
- the scope "has explicitly excluded cryptology since 2006"

To confirm by hand before submitting, because these pages refused automated access:

- **TDSC page limits.** A search summary gives 12 double-column pages, up to 18 with overlength charges, references and biographies included.
- **TDSC ranking.** Third-party sites agree on Q1 but disagree on the impact factor (6.8 to 7.5). Check Clarivate JCR.
- **TDSC special issue on federated learning security.** A search summary says it closed on 31 March 2026, so this is a regular submission.

## 2. What the audit found

Each finding can be reproduced with the script named beside it.

### 2.1 The main comparison favours the proposed method (`audit/matched_attacker.py`)

Attack A5 is scaled to 0.97 times RoFL's norm bound. VeriGrid-FL's own bound is 1.2 to 1.4 times tighter, so it rejects A5 on size alone. In the seed-42 run that was inspected, all 75 attacker updates broke the global norm bound. The cone, subspace and temporal rules caught none that the norm rules missed, but caused 49 of the 50 honest rejections.

The table below gives every rule an attacker that already satisfies that rule. It uses 10 seeds, `IEEE39-FDIA`, and the **validation** split only.

| Rule | Honest rejected, no attack | Macro-F1, no attack | Macro-F1 under A6 | Backdoor success under A6 |
| :-- | --: | --: | --: | --: |
| Norm-only, bound 1.62 | 0.1% | 89.9 ± 1.8 | 84.1 ± 4.1 | 50.7 ± 19.8 |
| Norm-only, bound 1.00, clipped | 0.0% | 89.9 ± 1.8 | 85.7 ± 2.7 | 33.5 ± 7.5 |
| Norm-only, bound 0.60, clipped | 0.0% | 89.3 ± 1.7 | 85.9 ± 2.4 | 30.0 ± 7.2 |
| Full predicate without C3 | 19.0% | 87.4 ± 3.3 | 87.9 ± 2.6 | 43.8 ± 19.2 |
| **Full predicate, as the repository configures it** | 19.0% | 87.4 ± 3.3 | 87.8 ± 2.6 | 43.4 ± 19.9 |
| **Full predicate, projected, bound 1.00** | 0.0% | 90.2 ± 1.8 | 87.5 ± 2.1 | 28.8 ± 6.6 |

Values are percentages, mean ± standard deviation. With no attack, backdoor success is already about 13% for the norm-only rules, because the detector misses some attacks anyway.

What this shows, with p-values corrected (Holm) over the 16 paired tests the script prints:

- **The configured method shows no backdoor advantage over a tight norm-only rule.** Its backdoor success is 13.4 points higher than norm-only at 0.60, although that gap is not significant after correction (p = 0.156). Its Macro-F1 is 1.9 points higher (p = 0.156).
- **C3 (temporal smoothness) has no visible effect.** The rows with and without it are the same within noise.
- **A small redesign looks better.** Honest utilities project their update into the public rule before proving it, and the bound is tightened to 1.00. Honest rejections drop from 19.0% to zero.
- **Against norm-only at the same radius, the redesign gains 1.8 points of Macro-F1** (p = 0.031) and cuts backdoor success by 4.8 points (p = 0.055, borderline).
- **Most of the backdoor reduction comes from the tighter radius,** not from the extra geometry.

These are exploratory results. The bounds 0.60 and 1.00 were tried on the same validation data, on one grid, with the attack data that section 2.2 shows is flawed. They justify the next step, not a claim in the paper.

Why the subspace rule is weak: with `gamma_sub = 0.14`, it caps the off-subspace part of an update at sqrt(0.86) = 0.93 of its norm. That removes at most 7%. Tightening the radius from 1.62 to 1.00 removes 38%.

### 2.2 The "stealthy" attacks are not stealthy (`audit/bdd_check.py`)

The repository reports 100% evasion of weighted-least-squares bad-data detection, but it never runs a state estimator. A real AC estimator with a 95% chi-square test gives:

| Case | Repository FDIA flagged | Exact stealthy attack flagged | Clean data flagged |
| :-- | --: | --: | --: |
| IEEE 39-bus (n = 100) | 100% | 3% | 3% |
| IEEE 30-bus (n = 100) | 97% | 8% | 8% |
| IEEE 118-bus (n = 50) | 100% | 6% | 6% |

These are fresh attacks from the repository's own injection function. The cached benchmark does not store the raw measurements needed to test its samples directly.

### 2.3 The proving times are estimates, not measurements (`audit/proof_cost.py`)

- No proof of the full predicate exists in the code. What exists is an inner-product argument, without the blinding that zero knowledge needs, plus a secure-aggregation test on 128 values.
- The timing table multiplies one measured scalar-multiplication cost by an assumed operation count. For the inner-product step it charges 0.5 multiplications per element. The repository's own prover uses about 8.
- The text "raw measured timings, zero synthetic speedups" must therefore go.

### 2.4 Novelty and references

- The draft says no verifiable FL system enforces more than norms. LZKSA (CCS 2025) states proofs for L-infinity, L2 **and cosine-similarity** constraints under secure aggregation. A later paper reportedly disputes its security, so read both.
- Also missing from related work: RiseFL (VLDB 2024), BPFL (2024), PriRoAgg (TIFS 2025), Armadillo (CCS 2025) and PVBRF-ID (2026). Only their abstracts have been read so far.
- References corrected against Crossref: RoFL title and pages, Kesici et al. pages, Zhu et al. pages, and ZTFed-MAS2S volume, issue and pages.
- Not yet checked: conference papers listed without a DOI, plus `camenisch2003verifiable` and `holm1979simple`.
- The `FLAD` and `ShieldFL` baselines have not been compared with their papers. Until they are, call them "FLAD-style" and "ShieldFL-style".
- `src/build_manuscript.py` contains conclusions written before any results existed, such as "outperforming the strongest baseline". Do not generate the paper from it as it stands.

## 3. Proposed paper

**Claim to test:** *project, then prove*. Utilities project their update into a public, physics-anchored rule and prove membership in zero knowledge. This gives zero honest rejections and lower backdoor success than norm-only proofs of the same size bound, against attackers that know the rule.

Projection and clipping are known ideas, and a proper prior-art search is still needed. No novelty is claimed here.

## 4. Extension plan

| Step | Work | Done when |
| :-- | :-- | :-- |
| 1. Data | Build exact AC stealthy attacks; keep the old data for comparison | The estimator flags attacks at about the clean false-alarm rate |
| 2. Method | Add project-then-prove and the tighter bound; drop C3 unless it earns its place | Zero honest rejections, and the gain survives on the new data |
| 3. Baselines | Tuned norm-only with clipping as the main rival; check FLAD and ShieldFL against their papers | Every defence is tuned with the same effort |
| 4. Attacks | Add an attacker that optimises the backdoor inside the rule, not only projects onto it | Results reported at several attacker shares |
| 5. Cryptography | Implement the full proof and time it end to end at d = 22,651 | Real prover, verifier and proof-size numbers; altered witnesses are rejected |
| 6. Final runs | Freeze settings, then run the test split once on all three grids, 10 seeds | Holm-corrected tests, including the ones that do not favour the method |
| 7. Paper | Rewrite from the results, recheck the theorems, then get outside review | Every number traces to a results file |

**Stop rule:** if step 2 shows no gain over tuned norm-only on the new data, the paper becomes an evaluation study: "Do richer zero-knowledge checks beat a tight norm bound?" That is still a contribution, but TDSC would be a harder sell.
