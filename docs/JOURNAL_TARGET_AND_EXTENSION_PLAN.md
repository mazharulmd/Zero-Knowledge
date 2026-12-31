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

- The draft says no verifiable FL system enforces more than norms. That is wrong. RiseFL (VLDB 2024) describes zero-knowledge support for a cosine-similarity rule with a public reference, and BPFL (2024) proves cosine and distance rules with Groth16. LZKSA (CCS 2025) also claims a cosine proof, but TAPAS (2026) argues that LZKSA is neither sound nor zero-knowledge.
- Clipping honest updates to a public bound is also prior art: RoFL states it.
- PVBRF-ID (2026) reports that a reference taken from the previous aggregate can be captured by an adaptive attacker. That supports the public physics anchor used here and must be cited.
- How far these were read: the relevant passages of RiseFL, RoFL, BPFL, PVBRF-ID and TAPAS. PriRoAgg and Armadillo: abstract or skim only. LZKSA itself: abstract only.
- References corrected against Crossref: RoFL title and pages, Kesici et al. pages, Zhu et al. pages, and ZTFed-MAS2S volume, issue and pages.
- Not yet checked: conference papers listed without a DOI, plus `camenisch2003verifiable` and `holm1979simple`.
- The `FLAD` and `ShieldFL` baselines have not been compared with their papers. Until they are, call them "FLAD-style" and "ShieldFL-style".
- `src/build_manuscript.py` contains conclusions written before any results existed, such as "outperforming the strongest baseline". Do not generate the paper from it as it stands.

## 3. Extension results so far (31 December 2026)

All numbers here come from the validation split. The test split has not been used for any defence.

### 3.1 New attack data (`src/grid_datasets_v2.py`, `src/state_estimation.py`)

- Attacks and backdoor triggers are now exact: a = h(x + c) - h(x), with transformers included and zero-injection buses kept at zero.
- `audit/stealth_check_v2.py` tests 600 frames with and without the attack under the same meter noise. The attack never changed the detector's verdict. An inconsistent attack was caught in 50% to 100% of frames, so the test can fail.
- Detection is now a hard problem. Clean federated training reaches about 0.70 to 0.73 Macro-F1, compared with about 0.90 on the old data.
- Substations changed by less than 3 noise standard deviations are left out: 34% to 46% of touched substations, depending on the grid. The paper must say so.
- Two old features (Kirchhoff imbalance) carry no signal for exact attacks. They were replaced before any defence was run on this data.

### 3.2 Project-then-prove against a tuned norm-only rule (`src/redesign_experiments.py`)

The decision rules were written into the script before the results were seen. Both methods got 8 tuning settings on the 39-bus grid, on seeds that were not reused. The other two grids use the same settings without re-tuning. A8 is a new attacker that optimises its backdoor inside the deployed rule. The score is the mean of Macro-F1 and (100 - backdoor success), taken under each seed's worst attack.

| Grid | Rule | Worst-attack score | Macro-F1 under A8 | Backdoor success under A8 | Honest rejected, no attack |
| :-- | :-- | --: | --: | --: | --: |
| IEEE39-FDIA | Norm-only, tuned | 59.7 | 69.9 | 50.3 | 0.0 |
| IEEE39-FDIA | **Project-then-prove** | 62.1 | 71.3 | 46.8 | 0.3 |
| IEEE39-FDIA | Original configuration | 26.9 | 50.8 | 95.8 | 50.8 |
| IEEE30-CyberPhys | Norm-only, tuned | 39.3 | 58.5 | 79.7 | 0.0 |
| IEEE30-CyberPhys | **Project-then-prove** | 43.8 | 62.4 | 74.5 | 0.3 |
| IEEE30-CyberPhys | Original configuration | 31.7 | 61.5 | 94.5 | 48.4 |
| IEEE118-FDIA | Norm-only, tuned | 36.5 | 59.5 | 86.5 | 0.0 |
| IEEE118-FDIA | **Project-then-prove** | 39.3 | 62.1 | 83.6 | 0.7 |
| IEEE118-FDIA | Original configuration | 31.4 | 60.2 | 97.5 | 62.6 |

**Primary test, passed on all three grids:**

- **IEEE39-FDIA:** +2.4 points over tuned norm-only, better in 9 of 10 seeds, p = 0.020
- **IEEE30-CyberPhys:** +4.5 points over tuned norm-only, better in 10 of 10 seeds, p = 0.002
- **IEEE118-FDIA:** +2.7 points over tuned norm-only, better in 10 of 10 seeds, p = 0.002

What limits this result:

- **Protection is still weak in absolute terms.** With 25% attackers, the strongest attack succeeds 47% to 84% of the time even with project-then-prove. No rule tested here solves the problem.
- **The gain comes from the cone rule (C2a) alone.** On the 39-bus grid, removing the subspace rule (C2b) or the temporal rule (C3) changes nothing. Both should be dropped.
- **What remains is a norm bound plus a cosine rule,** which RiseFL and BPFL can already express. The new part has to be the physics anchor, the projection step, the stealthy benchmark, or a cheaper proof.
- **Honest rejections are low but not zero:** 0.3% to 0.7% with no attack, up to 4.0% under A8 on the 118-bus grid. In the two runs inspected, 12-bit rounding after projection pushed one layer past its bound. A larger margin should fix this.
- The best project-then-prove setting sits at the edge of its tuning grid, so a stricter cone may do better.

## 4. Proposed paper

**Claim:** utilities project their update into a public, physics-anchored norm-and-cone rule and prove membership in zero knowledge. Under rule-aware attackers and truly stealthy grid attacks, this beats a tuned norm-only proof.

No novelty is claimed until the prior-art search is finished.

## 5. Extension plan

| Step | Work | Status |
| :-- | :-- | :-- |
| 1. Data | Exact stealthy AC attacks and triggers, checked by a real estimator | **Done** |
| 2. Method | Project-then-prove against tuned norm-only on the new data | **Done; gain survives on three grids** |
| 3. Simplify | Drop C2b and C3, fix the rounding margin, try a stricter cone | Next |
| 4. Baselines | Check FLAD and ShieldFL against their papers; add a median-based bound as in RoFL and PVBRF-ID's rule | Needs PDFs |
| 5. Attacks | Vary the attacker share; test on the frozen method | After step 3 |
| 6. Cryptography | Implement and time the full norm-and-cone proof at d = 22,651, including RiseFL's probabilistic check | After step 3 |
| 7. Final runs | Freeze settings, then use the test split once | After steps 4 to 6 |
| 8. Paper | Rewrite from the results, recheck the theorems, then get outside review | Last |
