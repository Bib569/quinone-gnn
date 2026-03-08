#!/usr/bin/env bash
# setup_env.sh — Create conda/pip environment for Quinone GNN Workflow
# Run once:  bash setup_env.sh
# Then:      conda activate quinone_gnn  (or source .venv/bin/activate)

set -e

CONDA=$(command -v conda 2>/dev/null || echo "")
ENV_NAME="quinone_gnn"

if [ -n "$CONDA" ]; then
    echo "==> Creating conda environment: $ENV_NAME (Python 3.10)"
    conda create -y -n "$ENV_NAME" python=3.10
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"

    echo "==> Installing PyTorch (CPU) via conda"
    conda install -y pytorch torchvision cpuonly -c pytorch

    echo "==> Installing DGL"
    pip install dgl -f https://data.dgl.ai/wheels/repo.html
    pip install dgllife

    echo "==> Installing remaining packages"
    pip install schnetpack ase optuna rdkit-pypi scikit-learn scipy \
                pandas numpy matplotlib seaborn jupyterlab

    echo "==> Done.  Activate with:  conda activate $ENV_NAME"
else
    echo "==> conda not found — using uv / pip venv"
    python3 -m venv .venv
    source .venv/bin/activate

    pip install --upgrade pip
    # CPU-only torch (smaller download)
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install dgl -f https://data.dgl.ai/wheels/repo.html
    pip install dgllife
    pip install schnetpack ase optuna rdkit-pypi scikit-learn scipy \
                pandas numpy matplotlib seaborn jupyterlab

    echo "==> Done.  Activate with:  source .venv/bin/activate"
fi

echo "==> Run workflow:"
echo "    python t1optuna.py --n_trials 30"
echo "    python schnet.py --use_optuna_params"
echo "    python DMPNN_pred.py --n_trials 30"
