# Manuscript & References Directory

## Included Files

- **`references.bib`**: 50 verified peer-reviewed BibTeX citations (with DOIs) spanning Smart Grid FDIA/PMU security, Federated Learning poisoning attacks & defenses, Zero-Knowledge Proofs / Bulletproofs / Ristretto255, Secure Aggregation / Feldman VSS, Threshold Paillier / CGGMP21 cross-domain proofs, and non-parametric statistical testing.

## Auto-Assembled Outputs (Zero Fabricated Numbers)

In strict accordance with our Q1 scientific integrity rule (*"never fill a result before the experiment has produced it"*), the compiled manuscript drafts are **not** pre-populated with synthetic numbers. Running:

```bash
./run_all.sh
# or after experiment_runner.py finishes:
python3 -u src/generate_figures.py
python3 -u src/build_manuscript.py
```

automatically populates and exports:
1. **`VeriGrid_FL_Q1_Complete.md`** — Full Q1 CSE journal manuscript matching [`docs/Q1_JOURNAL_PAPER_TEMPLATE.md`](../docs/Q1_JOURNAL_PAPER_TEMPLATE.md), including dynamically injected metrics, confidence intervals, Wilcoxon/Holm/Cliff statistical significance markers, Tables 1–8, Figures 1–5, and Appendix A formal proofs.
2. **`VeriGrid_FL_IEEE_TDSC.tex`** — Ready-to-compile double-column `IEEEtran` LaTeX manuscript targeting *IEEE Transactions on Dependable and Secure Computing (TDSC)*.

### Compiling the LaTeX Manuscript Locally (Ubuntu 24.04)

```bash
sudo apt install -y texlive-latex-base texlive-latex-extra texlive-publishers texlive-science
cd manuscript
pdflatex VeriGrid_FL_IEEE_TDSC.tex
bibtex VeriGrid_FL_IEEE_TDSC
pdflatex VeriGrid_FL_IEEE_TDSC.tex
pdflatex VeriGrid_FL_IEEE_TDSC.tex
```

For Overleaf, upload `manuscript/VeriGrid_FL_IEEE_TDSC.tex`, `manuscript/references.bib`, and the `figures/` folder (adjusting `\includegraphics` paths from `../figures/` to `figures/` if placed side-by-side).
