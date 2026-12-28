# Q1 journal paper template (CSE)

## How to use this template

Copy this document for each new paper, replace every \[bracket\] with your own content, and delete this section, the quoted guidance notes and the final checklist before submission.

- **Plain text** is manuscript wording. Adapt it; do not submit it unchanged, because reviewers recognise stock sentences.
- **\[Brackets\]** are facts only you can supply. Never fill a result before the experiment has produced it.

> **Guide.** Notes like this one explain what reviewers look for. Delete them.

**Write in this order:** contributions → method → experiments → results → related work → introduction → discussion → conclusion → abstract → title. The introduction and abstract can only promise what the results already show.

**Plan the length.** For a 12-page two-column paper of about 9,000 words:

| Section | Share | Approx. words |
| --- | --- | --- |
| Abstract | 2% | 200 |
| 1. Introduction | 14% | 1,250 |
| 2. Related work | 12% | 1,100 |
| 3. Problem formulation | 9% | 800 |
| 4. Proposed methodology | 26% | 2,350 |
| 5. Experimental setup | 10% | 900 |
| 6. Results and analysis | 17% | 1,500 |
| 7. Discussion and limitations | 7% | 650 |
| 8. Conclusion | 3% | 250 |

These shares are a planning aid. The target journal’s guide for authors overrides everything here, including page limits, section order and reference style.

## Front matter

### Title

**\[Framework name\]: \[Specific task or problem\] via \[Core technique\] for \[Application domain\]**

> **Guide.** Aim for 10–15 words. Leave out “novel”, “a study on” and abbreviations outside readers will not know. Every technique named here must appear in the contributions list.

### Authors

&#91;First Author\]ᵃ, \[Second Author\]ᵇ, \[Corresponding Author\]ᵃ\*

ᵃ \[Department, University, City, Country\]

ᵇ \[Department, University, City, Country\]

\* Corresponding author: \[institutional email\]. ORCID: \[one per author\]

> **Guide.** If the journal uses double-anonymous review, move this block, the acknowledgments and any identifying repository link to a separate title page.

### Abstract

&#91;Application domain\] depends on \[capability\], yet \[specific problem\] causes \[concrete consequence\]. Existing \[category\] methods \[what they do well\] but \[the one limitation this paper removes\]. This paper proposes \[Framework name\], a \[type of method\] that \[core mechanism in one clause\]. It combines \[component A\], which \[function\], with \[component B\], which \[function\]. We evaluate it on \[datasets or testbed\] against \[number\] baselines over \[number\] independent runs. \[Framework name\] achieves \[metric and value ± deviation\], improving on the strongest baseline, \[name\], by \[absolute difference\], while \[cost result, such as parameters or latency\]. Ablation results show that \[component\] contributes most to this gain. These findings indicate that \[what practitioners or researchers can now do\].

> **Guide.** Write one paragraph of 150–250 words with no citations, equations or undefined abbreviations. State gains in percentage points or as a relative change, and say which. Check the word limit of your journal, since some Elsevier titles set their own.

### Highlights (Elsevier only)

- &#91;Problem addressed, stated as a finding\]
- &#91;What the method does, with its name\]
- &#91;Main quantitative result with its number\]
- &#91;Robustness, efficiency or generalization result\]

> **Guide.** Give 3–5 bullets of at most 85 characters each, including spaces, in a separate file.

### Keywords / Index Terms

&#91;Research domain\], \[core method\], \[research problem\], \[application domain\], \[supporting technique\]

> **Guide.** Use 4–6 terms. For IEEE, take them from the IEEE Thesaurus and list them alphabetically. Prefer terms that are not already in the title.

## 1. Introduction

> **Guide.** Keep this as continuous paragraphs, moving from the broad domain to your exact problem. Each paragraph below has one job. Do not print the job labels.

**Paragraph 1: why the problem matters**

&#91;Application domain\] now relies on \[technology\] for \[critical function\] \[citation\]. When \[specific problem\] occurs, it leads to \[measurable real-world consequence\] \[citation\]. Addressing it is difficult because \[the technical reason it is hard\].

**Paragraph 2: what existing methods do**

Existing work follows \[number\] main directions. \[Category A\] methods \[mechanism\] and achieve \[strength\] \[citations\]. \[Category B\] methods \[mechanism\], which improves \[property\] \[citations\]. More recent \[category C\] methods \[mechanism\] \[citations\].

**Paragraph 3: the gap**

Three limitations remain. First, \[limitation 1\], because \[cause\] \[citation\]. Second, \[limitation 2\], which prevents \[capability\] \[citation\]. Third, \[limitation 3\], so reported results do not hold under \[condition\] \[citation\]. To our knowledge, no existing method addresses \[the combination your paper solves\].

> **Guide.** Every limitation needs a citation or your own evidence, and each one must be answered by a contribution and tested by an experiment. Use “to our knowledge” only after a documented search.

**Paragraph 4: your idea**

This paper proposes \[Framework name\]. Its key insight is that \[one-sentence insight\]. Based on this, \[component A\] \[how it removes limitation 1\], \[component B\] \[how it removes limitation 2\], and \[component C\] \[how it removes limitation 3\].

**Paragraph 5: contributions**

The main contributions of this paper are as follows:

1. We formulate \[problem\] as \[formal model\], which captures \[aspect that earlier formulations omit\].
2. We design \[framework or module\], which \[mechanism\] to achieve \[specific capability\].
3. We establish \[theorem, bound or complexity result\] under \[assumptions\]. *(Delete if the paper has no formal result.)*
4. We evaluate \[Framework name\] on \[datasets or testbed\] against \[number\] baselines. It improves \[metric\] by \[verified value\] and remains effective under \[stress condition\].

**Paragraph 6: organization**

The rest of this paper is organized as follows. Section 2 reviews related work. Section 3 formulates the problem. Section 4 presents the proposed method. Section 5 describes the experimental setup, and Section 6 reports the results. Section 7 discusses implications and limitations. Section 8 concludes the paper.

**Trace the argument before you write.** Each row must be complete. An empty cell is the question a reviewer will ask.

| Limitation in prior work | Contribution that answers it | Method section | Experiment that proves it |
| --- | --- | --- | --- |
| \[Limitation 1\] | \[Contribution 1\] | \[4.x\] | \[6.x, table or figure\] |
| \[Limitation 2\] | \[Contribution 2\] | \[4.x\] | \[6.x, table or figure\] |
| \[Limitation 3\] | \[Contribution 3\] | \[4.x\] | \[6.x, table or figure\] |

## 2. Related work

> **Guide.** Group papers by technique, never one paper per sentence. Choose 2–4 themes that fit your topic, and end each with how your work differs.

### 2.1 \[Theme A, such as conventional or learning-based methods\]

Methods in this group \[shared mechanism\]. \[Author et al.\] \[citation\] \[what they introduced\], and \[Author et al.\] \[citation\] extended this to \[setting\]. These methods perform well when \[condition\]. However, they assume \[assumption\], which fails when \[situation\]. In contrast, our method \[specific difference\].

### 2.2 \[Theme B, such as transformer- or LLM-based methods\]

&#91;Same pattern: shared mechanism, key papers, where they work, where they fail, how this paper differs.\]

### 2.3 \[Theme C, such as multi-agent, graph-based or hybrid methods\]

&#91;Same pattern.\]

### 2.4 Summary and research gap

Table 1 compares representative methods with ours. No listed method provides \[property X\] together with \[property Y\]. This is the gap addressed in this paper.

**Table 1.** Comparison of representative methods. ✓ = supported, ◐ = partially supported, ✗ = not supported.

| Method | Year | Core technique | \[Property 1\] | \[Property 2\] | \[Property 3\] | Main limitation |
| --- | --- | --- | --- | --- | --- | --- |
| \[Method A\] \[citation\] | \[Year\] | \[Technique\] | ✓ | ✗ | ✗ | \[Limitation\] |
| \[Method B\] \[citation\] | \[Year\] | \[Technique\] | ✗ | ✓ | ◐ | \[Limitation\] |
| \[Method C\] \[citation\] | \[Year\] | \[Technique\] | ✓ | ◐ | ✗ | \[Limitation\] |
| **\[Framework name\]** | – | \[Technique\] | ✓ | ✓ | ✓ | See Section 7.3 |

> **Guide.** Include 8–12 methods, and define each property in the text so that a reader could reproduce your marks. Read each paper itself, not only its abstract, before marking it ✗.

## 3. Preliminaries and problem formulation

### 3.1 Notation

Table 2 lists the main symbols used in this paper.

**Table 2.** Summary of notation.

| Symbol | Description | Domain or size |
| --- | --- | --- |
| X | Input space | \[ℝᵈ\] |
| Y | Output space | \[label set\] |
| D | Training dataset of N samples | \[N pairs (xᵢ, yᵢ)\] |
| G = (V, E) | Graph of entities and relations, if used | \[\|V\| nodes, \|E\| edges\] |
| f\_θ | Proposed model with parameters θ | \[X → Y\] |
| L | Objective function | \[ℝ\] |

> **Guide.** Each symbol has one meaning throughout the paper. Use italic lowercase for scalars, bold lowercase for vectors and bold uppercase for matrices.

### 3.2 System model

We consider a system of \[entities\], where \[entity A\] \[role\] and \[entity B\] \[role\]. At each \[time step or round\], \[entity\] observes \[input\] and produces \[output\]. Communication between \[entities\] follows \[model\]. We assume that (A1) \[assumption\] and (A2) \[assumption\].

> **Guide.** Justify each assumption in one clause or with a citation. Reviewers attack unstated assumptions first.

### 3.3 Threat model

*Include for security, privacy, CPS and agentic AI papers. Delete otherwise.*

- **Adversary goal:** \[what the attacker wants to cause\]
- **Adversary knowledge:** \[white-box, grey-box or black-box, and exactly what is known\]
- **Adversary capability:** \[what can be read, modified or injected, and the budget\]
- **Trusted components:** \[what the attacker cannot compromise, and why\]
- **Security objectives:** \[properties to be preserved\]
- **Out of scope:** \[attacks not considered, with the reason\]

### 3.4 Problem definition

**Definition 1 (\[Problem name\]).** Given \[inputs\], find \[output\] such that \[objective\] is optimized subject to \[constraints\]. Formally:

```latex
\theta^{*} = \arg\min_{\theta}\; \mathbb{E}_{(x,y)\sim\mathcal{D}}\big[\mathcal{L}(f_{\theta}(x),\, y)\big]
\quad \text{s.t.} \quad C_{j}(\theta) \le \epsilon_{j}, \quad j = 1,\dots,J
```

Here, C\_j is the cost of constraint j, such as \[latency, memory or risk\], and ε\_j is its budget.

> **Guide.** Replace this generic form with your own problem. If the objective could belong to any machine learning paper, the formulation is not yet a contribution.

## 4. Proposed methodology

### 4.1 Overview

Fig. 1 shows the architecture of \[Framework name\]. Given \[input\], \[module A\] first \[function\]. Its output, \[representation\], is passed to \[module B\], which \[function\]. Finally, \[module C\] produces \[output\]. \[Feedback or optimization step, if any.\]

**\[Insert Fig. 1 here\]**

**Fig. 1.** Overall architecture of \[Framework name\]. \[One sentence on the data flow. State which modules are new and which are adopted from prior work.\]

> **Guide.** Export the figure as vector PDF or EPS. Highlight your new modules in one accent colour, label arrows with the variable names used in the equations, and make the text readable at column width.

### 4.2 Input representation and preprocessing

Each raw input \[description\] is converted to \[representation\] by \[steps\]. We \[normalize, tokenize or encode\] using \[method\], which gives x ∈ \[dimension\]. All preprocessing statistics are computed on the training split only, to prevent data leakage.

### 4.3 \[Module A name\]

> **Guide.** Repeat this subsection for every module, always in the same order: purpose, input, mechanism, equation, output, justification.

**Purpose.** \[Module A\] addresses \[limitation 1 from Section 1\] by \[idea\].

**Mechanism.** It takes \[input, with dimension\] and \[operation\]. The output is computed as:

```latex
\mathbf{h}_{i} = \sigma\Big(\sum_{j \in \mathcal{N}(i)} \alpha_{ij}\, \mathbf{W}\mathbf{x}_{j}\Big),
\qquad
\alpha_{ij} = \frac{\exp\big(s(\mathbf{x}_{i}, \mathbf{x}_{j})\big)}{\sum_{k \in \mathcal{N}(i)} \exp\big(s(\mathbf{x}_{i}, \mathbf{x}_{k})\big)}
```

where \[define every symbol, including dimensions\]. *(Example equation. Replace it with your own.)*

**Justification.** Unlike \[standard alternative\], this design \[advantage\], because \[reason\]. Section 6.2 verifies its effect.

### 4.4 \[Module B name\]

&#91;Same pattern as Section 4.3.\]

### 4.5 Module integration

The outputs of \[modules\] are combined by \[fusion, voting or coordination rule\]. When \[modules or agents\] disagree, \[conflict-resolution rule\] applies.

### 4.6 Objective function and optimization

The full training objective is:

```latex
\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{task}} + \lambda_{1}\mathcal{L}_{1} + \lambda_{2}\mathcal{L}_{2}
```

where the task loss \[purpose\], L₁ \[purpose\] and L₂ \[purpose\]. The weights λ₁ and λ₂ are selected on the validation set, and Section 6.4 reports their sensitivity. We optimize the objective with \[optimizer\].

### 4.7 Algorithm

Algorithm 1 summarizes the training procedure.

```text
Algorithm 1: Training procedure of [Framework name]
Input:  training set D_train, validation set D_val, weights λ1, λ2,
        learning rate η, maximum epochs T, patience P
Output: trained parameters θ*

 1: Initialize θ with random seed s
 2: for t = 1 to T do
 3:     for each mini-batch B in D_train do
 4:         H ← ModuleA(B)                   // Section 4.3
 5:         Z ← ModuleB(H)                   // Section 4.4
 6:         Ŷ ← Integrate(H, Z)              // Section 4.5
 7:         L ← L_task + λ1·L1 + λ2·L2       // Section 4.6
 8:         θ ← OptimizerStep(θ, ∇L, η)
 9:     end for
10:     Evaluate θ on D_val and keep the best θ as θ*
11:     if no improvement for P epochs then break
12: end for
13: return θ*
```

> **Guide.** The test set must never appear inside the algorithm. For non-learning systems, replace this with the runtime or decision procedure.

### 4.8 Theoretical analysis

*Include only if you claim a formal guarantee such as convergence, a bound, or a security property.*

**Assumption 1.** \[State precisely.\]

**Lemma 1.** \[Supporting result.\]

**Theorem 1.** Under Assumption 1, \[Framework name\] satisfies \[guarantee\].

**Proof.** \[Full proof, or a sketch here with the full proof in Appendix A.\] ∎

**Remark 1.** \[What the theorem means in practice and where it stops holding.\]

### 4.9 Complexity analysis

Let \[N\] be \[number of inputs\], \[d\] the \[feature dimension\] and \[L\] the \[number of layers\]. Table 3 gives the cost of each component.

**Table 3.** Time and space complexity.

| Component | Time | Space |
| --- | --- | --- |
| \[Module A\] | O(\[…\]) | O(\[…\]) |
| \[Module B\] | O(\[…\]) | O(\[…\]) |
| Integration | O(\[…\]) | O(\[…\]) |
| **Total** | O(\[…\]) | O(\[…\]) |

The dominant term comes from \[component\]. Compared with \[baseline\], which requires O(\[…\]), our method \[comparison\]. Section 6.3 confirms this empirically.

## 5. Experimental setup

### 5.1 Research questions

The experiments answer five questions:

- **RQ1 (Effectiveness):** Does \[Framework name\] outperform state-of-the-art methods on \[task\]? (Section 6.1)
- **RQ2 (Component contribution):** How much does each component contribute? (Section 6.2)
- **RQ3 (Efficiency):** What are its computational cost and scalability? (Section 6.3)
- **RQ4 (Sensitivity):** How do the key hyperparameters affect performance? (Section 6.4)
- **RQ5 (Robustness):** Does performance hold under \[noise, distribution shift or attack\]? (Section 6.5)

### 5.2 Datasets

We use \[number\] datasets that cover \[variation, such as size, domain or attack type\]. Table 4 summarizes them.

**Table 4.** Dataset statistics.

| Dataset | Samples | Features | Classes | Train / val / test | Source and license |
| --- | --- | --- | --- | --- | --- |
| \[Dataset 1\] \[citation\] | \[N\] | \[d\] | \[C\] | \[split\] | \[URL, license\] |
| \[Dataset 2\] \[citation\] | \[N\] | \[d\] | \[C\] | \[split\] | \[URL, license\] |
| \[Dataset 3\] \[citation\] | \[N\] | \[d\] | \[C\] | \[split\] | \[URL, license\] |

> **Guide.** Two or three public benchmarks are the usual expectation. One strong benchmark plus a realistic testbed can also be enough in security, CPS and agentic AI. Report class imbalance, and remove duplicates across splits.

### 5.3 Baselines

We compare with \[number\] methods in three groups: (i) conventional, \[names and citations\]; (ii) deep learning, \[names and citations\]; and (iii) recent state of the art from the last three years, \[names and citations\]. We use the official implementation where one exists. All methods share the same splits, preprocessing and tuning budget of \[number\] trials.

> **Guide.** If you copy numbers from another paper instead of rerunning the method, mark them in the table and confirm that the protocol is identical.

### 5.4 Evaluation metrics

We report \[primary metric\] as the main measure because \[reason linked to the task\], together with \[secondary metrics\]. For classification:

```latex
\text{Precision} = \frac{TP}{TP+FP}, \qquad
\text{Recall} = \frac{TP}{TP+FN}, \qquad
F_{1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
```

For multi-class tasks, we use \[macro or weighted\] averaging.

| Task | Suitable metrics |
| --- | --- |
| Balanced classification | Accuracy, macro-F1, ROC-AUC |
| Imbalanced or intrusion detection | Macro-F1, PR-AUC, false positive rate, detection delay |
| Segmentation | Dice, IoU, Hausdorff distance |
| Agentic AI security | Attack success rate, unsafe-action rate, benign task success, recovery time |
| Distributed or cloud systems | Throughput, tail latency (p95, p99), resource use |

> **Guide.** Keep only the metrics you report and delete this table.

### 5.5 Implementation details

Table 5 lists the configuration. Hyperparameters were tuned on the validation set by \[search method\].

**Table 5.** Implementation and hyperparameter settings.

| Item | Setting |
| --- | --- |
| CPU / RAM | \[model / GB\] |
| GPU / VRAM | \[model / GB\] |
| Operating system | \[name and version\] |
| Language and framework | \[Python x.y, PyTorch x.y, CUDA x.y\] |
| Optimizer and learning rate | \[name, value, schedule\] |
| Batch size and epochs | \[value, value, early-stopping patience\] |
| Loss weights λ₁, λ₂ | \[values\] |
| Random seeds | \[list all\] |
| LLM version and settings, if used | \[exact model ID, access date, temperature, prompts in appendix\] |

### 5.6 Statistical protocol

Each experiment is repeated \[10\] times with different random seeds, and we report mean ± standard deviation. We compare \[Framework name\] with the strongest baseline using the \[paired t-test or Wilcoxon signed-rank test\] at α = 0.05. We apply \[Holm\] correction for multiple comparisons and report \[effect size\].

> **Guide.** Five runs are too few for a two-sided Wilcoxon signed-rank test: the smallest possible p-value is 0.0625. Use at least six paired runs, and preferably ten. To compare several methods across many datasets, use the Friedman test with a post-hoc test.

## 6. Results and analysis

> **Guide.** For every table and figure, write three things: what it shows, the most important number, and why that result occurred. Do not read the table aloud.

### 6.1 Comparison with state-of-the-art methods (RQ1)

Table 6 reports the overall results. \[Framework name\] achieves \[value ± deviation\] \[primary metric\] on \[dataset\], which is \[difference\] percentage points above the strongest baseline, \[name\] (p = \[value\]). The gain is largest on \[dataset or class\], because \[mechanism from Section 4\]. On \[dataset or metric\], \[baseline\] performs better, which we attribute to \[reason\].

**Table 6.** Performance comparison (mean ± standard deviation over \[number\] runs). Best results are in **bold** and second-best are underlined. † marks a significant difference from the best baseline (p < 0.05).

| Method | \[Dataset 1\] \[metric\] | \[Dataset 1\] \[metric\] | \[Dataset 2\] \[metric\] | \[Dataset 2\] \[metric\] |
| --- | --- | --- | --- | --- |
| \[Baseline 1\] \[citation\] | \[x ± s\] | \[x ± s\] | \[x ± s\] | \[x ± s\] |
| \[Baseline 2\] \[citation\] | \[x ± s\] | \[x ± s\] | \[x ± s\] | \[x ± s\] |
| \[Baseline 3\] \[citation\] | \[x ± s\] | \[x ± s\] | \[x ± s\] | \[x ± s\] |
| **\[Framework name\]** | \[x ± s\] | \[x ± s\] | \[x ± s\] | \[x ± s\] |

> **Guide.** Bold the best value in each column even when it belongs to a baseline.

### 6.2 Ablation study (RQ2)

Table 7 removes one component at a time from the full model. Removing \[component\] causes the largest drop, \[difference\] percentage points, which confirms that \[claim\]. Replacing \[component\] with \[standard alternative\] reduces \[metric\] by \[difference\], so the gain comes from \[the design itself\], not from added parameters.

**Table 7.** Ablation results on \[dataset\].

| Configuration | \[Component A\] | \[Component B\] | \[Component C\] | \[Primary metric\] | Change from full model |
| --- | --- | --- | --- | --- | --- |
| Full model | ✓ | ✓ | ✓ | \[x ± s\] | – |
| Without A | ✗ | ✓ | ✓ | \[x ± s\] | \[−x\] |
| Without B | ✓ | ✗ | ✓ | \[x ± s\] | \[−x\] |
| Without C | ✓ | ✓ | ✗ | \[x ± s\] | \[−x\] |
| A replaced by \[alternative\] | Replaced | ✓ | ✓ | \[x ± s\] | \[−x\] |

### 6.3 Computational efficiency and scalability (RQ3)

Table 8 compares cost on identical hardware. \[Framework name\] uses \[value\] M parameters and needs \[value\] ms per sample, \[comparison with baseline\]. Fig. 2 shows that runtime grows \[linearly or otherwise\] with \[N\], consistent with Section 4.9.

**Table 8.** Computational cost, measured on \[GPU\] with batch size \[value\].

| Method | Parameters (M) | FLOPs (G) | Training time (h) | Inference (ms/sample) | Peak memory (GB) |
| --- | --- | --- | --- | --- | --- |
| \[Baseline 1\] | \[x\] | \[x\] | \[x\] | \[x\] | \[x\] |
| \[Baseline 2\] | \[x\] | \[x\] | \[x\] | \[x\] | \[x\] |
| **\[Framework name\]** | \[x\] | \[x\] | \[x\] | \[x\] | \[x\] |

**\[Insert Fig. 2 here\]**

**Fig. 2.** Runtime of \[Framework name\] and baselines as \[N\] increases.

### 6.4 Hyperparameter sensitivity (RQ4)

Fig. 3 varies \[λ₁, λ₂ or other\] over \[range\]. Performance stays within \[value\] percentage points for \[range\], so the method does not depend on fine tuning. Outside this range, \[effect\], because \[reason\].

**\[Insert Fig. 3 here\]**

**Fig. 3.** Effect of \[hyperparameter\] on \[metric\], measured on the validation set.

### 6.5 Robustness and generalization (RQ5)

We test three conditions: (i) \[noise or missing data at given levels\]; (ii) \[training on dataset 1 and testing on dataset 2\]; and (iii) \[adversarial or adaptive attack\]. Under \[hardest condition\], \[Framework name\] loses \[value\] percentage points, compared with \[value\] for \[baseline\].

> **Guide.** Security papers need an adaptive attacker who knows the defence. Testing only against fixed attacks is a common reason for rejection.

### 6.6 Qualitative analysis

Fig. 4 shows \[confusion matrix, t-SNE plot, attention map or decision trace\]. \[What the reader should notice.\] The method fails on \[case type\], as shown in Fig. 4(\[panel\]), because \[reason\].

**\[Insert Fig. 4 here\]**

**Fig. 4.** \[Visualization type\] for \[Framework name\], including failure cases.

> **Guide.** Match the visual to the method: Grad-CAM for CNNs, embedding plots for representation learning, decision or trust traces for agentic systems. State how the examples were chosen.

## 7. Discussion and limitations

### 7.1 Interpretation of findings

The results indicate that \[main finding in one sentence\]. The ablation study suggests that this effect comes from \[component or mechanism\], which agrees with \[prior finding\] \[citation\]. Unlike \[prior work\] \[citation\], we observe \[difference\], which may be explained by \[reason\].

### 7.2 Practical implications

For \[practitioner group\], \[Framework name\] can be deployed in \[setting\] with \[hardware or latency requirement\]. It is most useful when \[condition\]. It is less suitable when \[condition\], where \[alternative\] remains preferable.

### 7.3 Limitations and threats to validity

This study has three limitations. First, \[limitation and its cause\], which may \[effect on the results\]. Second, the evaluation covers \[scope\], so the findings may not generalize to \[setting\]. Third, \[computational, data or deployment constraint\]. We reduced these risks by \[mitigation\], but \[what remains open\].

> **Guide.** Name real limitations with their consequences. “We will test on more datasets” alone reads as evasive.

## 8. Conclusion and future work

This paper addressed \[problem\] by proposing \[Framework name\], which \[core mechanism\]. Experiments on \[datasets or testbed\] showed that it \[main result with its number\] and \[second result\]. The ablation study identified \[component\] as the main source of improvement. The present evaluation is limited to \[scope\]. Future work will \[specific direction 1, tied to a stated limitation\] and \[specific direction 2\].

> **Guide.** Keep this to one or two paragraphs, with no new results, equations or citations. Do not repeat sentences from the abstract.

## Declarations

> **Guide.** Elsevier journals use most of these headings. IEEE journals usually place funding in the first-page footnote and AI disclosure in the acknowledgments. Use only true statements.

### CRediT authorship contribution statement

**\[Author 1\]:** Conceptualization, Methodology, Software, Investigation, Writing – original draft. **\[Author 2\]:** Validation, Formal analysis, Data curation, Visualization. **\[Author 3\]:** Supervision, Funding acquisition, Writing – review & editing.

### Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper. *(Or state the interests.)*

### Data and code availability

The datasets are publicly available at \[URLs\]. The source code, configuration files, data splits, random seeds and evaluation scripts are available at \[repository URL or DOI\], release \[version\], under the \[license\] license. *(If anything cannot be shared, state what and why.)*

### Funding

This work was supported by \[funder\] under grant \[number\]. *(Or: This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.)*

### Ethics statement

*Include for human participants, personal data, or disclosure of real vulnerabilities.*

This study was approved by \[official name of the review board\] under protocol \[number\], and informed consent was obtained from all participants. \[For vulnerabilities: the affected vendor was notified on \[date\].\]

### Declaration of generative AI use

During the preparation of this work, the authors used \[tool and version\] to \[purpose, with the sections affected\]. The authors reviewed and edited the output and take full responsibility for the content of the article.

> **Guide.** [Elsevier](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) asks for a separate declaration, but exempts basic grammar, spelling and punctuation checks. [IEEE](https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/) asks for the system, the sections and the level of use in the acknowledgments. Elsevier has further rules for AI-assisted figures. Both policies were checked in December 2026, so confirm them again before submission.

### Acknowledgments

The authors thank \[people or institution\] for \[specific help\].

## References

**IEEE style**

&#91;1\] A. B. Author, C. Author, and D. Author, “Title of article in sentence case,” *Abbrev. J. Title*, vol. \[x\], no. \[x\], pp. \[x–x\], \[Mon.\] \[Year\], doi: \[DOI\].

&#91;2\] A. B. Author and C. Author, “Title of paper,” in *Proc. Abbrev. Conf. Name*, \[City, Country\], \[Year\], pp. \[x–x\].

**Elsevier author–year style (APA-based, used by some Elsevier journals)**

Author, A. B., Author, C., & Author, D. (\[Year\]). Title of article in sentence case. *Full Journal Title*, *\[volume\]*, \[article number or pages\]. https://doi.org/\[DOI\]

> **Guide.** Original articles often cite 40–70 sources, with about half from the last three to four years, but no general rule requires this. Include some recent papers from the target journal where they are relevant. Manage references in BibTeX and verify every DOI. Cite the published version rather than the arXiv preprint when both exist.

## Appendix A. \[Proofs, prompts or additional results\]

&#91;Move full proofs, LLM prompts, extended tables and extra visualizations here or to the supplementary material.\]

## Pre-submission checklist

*Delete this section before submission.*

### Novelty and argument

- [ ] The paper fits the journal’s aims and scope
- [ ] Every limitation in Section 1 maps to a contribution and an experiment
- [ ] Every novelty claim is supported by a documented search
- [ ] Any earlier conference version is cited, and the differences are stated

### Method

- [ ] Every symbol is defined once and used consistently
- [ ] Fig. 1, the equations and Algorithm 1 describe the same method
- [ ] Every formal claim has assumptions and a complete proof
- [ ] Complexity is derived and agrees with the measured runtime

### Experiments

- [ ] Baselines are recent, tuned equally and run on the same splits
- [ ] No test data was used for training, preprocessing or tuning
- [ ] Results include repeated runs, deviations and a suitable significance test
- [ ] Ablation, efficiency, sensitivity and robustness results are included
- [ ] Every number in the abstract and conclusion matches its table

### Presentation

- [ ] The abstract is within the journal’s word limit
- [ ] Every figure and table is cited in the text and readable in greyscale
- [ ] A fluent reader outside the project has proofread the paper
- [ ] Every reference exists, and its DOI resolves to the correct paper

### Submission

- [ ] The official journal template and page limit are followed
- [ ] The repository runs from a clean installation
- [ ] All declarations are complete and approved by every author
- [ ] The similarity report has been reviewed
- [ ] The cover letter states the problem, the main result and the fit with the journal
- [ ] No \[brackets\], guidance notes or template sentences remain
