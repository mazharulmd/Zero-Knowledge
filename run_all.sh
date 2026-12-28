#!/usr/bin/env bash
# VeriGrid-FL: One-Command Reproducible Q1 Experiment & Manuscript Pipeline for Ubuntu 24.04 (32GB RAM)
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh            # Full 10-seed Q1 paper campaign (~8-15 min on Ubuntu 24.04 multi-core CPU)
#   ./run_all.sh --quick    # Fast 3-seed sanity verification (~2-3 min)
#   ./run_all.sh --resume   # Resume full campaign from saved per-stage checkpoints

set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "========================================================================"
echo "  VeriGrid-FL: Full Q1 Experimental & Manuscript Pipeline (Ubuntu 24.04)"
echo "========================================================================"

# 1. Create isolated Python virtual environment if missing
if [ ! -d ".venv" ]; then
    echo "[1/6] Creating Python virtual environment (.venv)..."
    python3 -m venv .venv
fi

source .venv/bin/activate
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT_DIR/results/.mplconfig"
mkdir -p "$ROOT_DIR/results/.mplconfig" "$ROOT_DIR/figures" "$ROOT_DIR/manuscript"

# 2. Install dependencies (explicit tiny CPU PyTorch wheel + native C-GMP gmpy2 + Numba JIT)
echo "[2/6] Installing/verifying dependencies..."
pip install --upgrade pip -q
python3 -c "import torch" 2>/dev/null || pip install torch --index-url https://download.pytorch.org/whl/cpu -q
pip install -r requirements.txt -q

# 3. Run full 10-seed ML + real C-libsodium / C-GMP cryptographic benchmarks
WORKERS=$(( $(nproc) > 2 ? $(nproc) - 1 : 2 ))
echo "[3/6] Running VeriGrid-FL experiments across $WORKERS parallel OS workers..."
python3 -u src/experiment_runner.py --workers "$WORKERS" "$@"

# 4. Generate all 5 publication-quality vector PDF + 300-DPI PNG figures
echo "[4/6] Generating publication figures (figures/fig1..fig5.pdf & .png)..."
python3 -u src/generate_figures.py

# 5. Export exact verified audit tables
echo "[5/6] Exporting exact numerical audit tables to results/tables_report.txt..."
python3 -u src/export_tables.py | tee results/tables_report.txt

# 6. Auto-assemble complete Q1 Manuscript (Markdown + IEEEtran LaTeX) with zero fabricated numbers
echo "[6/6] Building Q1 Manuscript (Markdown + IEEE TDSC LaTeX) from real results..."
python3 -u src/build_manuscript.py

echo "========================================================================"
echo "  COMPLETE! Key outputs generated:"
echo "   - Raw JSON results : results/full_experiment_summary.json"
echo "   - Crypto timings   : results/crypto_benchmarks.json"
echo "   - Audit tables     : results/tables_report.txt"
echo "   - Vector figures   : figures/fig1_architecture.pdf ... fig5_qualitative_geometry.pdf"
echo "   - Q1 Manuscript MD : manuscript/VeriGrid_FL_Q1_Complete.md"
echo "   - IEEE TDSC LaTeX  : manuscript/VeriGrid_FL_IEEE_TDSC.tex (+ references.bib)"
echo "========================================================================"
