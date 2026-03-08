# Quinone GNN: Graph Neural Networks for HOMO–LUMO Gap Prediction of Quinone Derivatives

<div align="center">

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![SchNetPack](https://img.shields.io/badge/SchNetPack-2.0%2B-green.svg)](https://github.com/atomistic-machine-learning/schnetpack)
[![DGL](https://img.shields.io/badge/DGL-1.0%2B-orange.svg)](https://www.dgl.ai/)
[![Optuna](https://img.shields.io/badge/Optuna-3.0%2B-blueviolet.svg)](https://optuna.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A fully reproducible graph neural network workflow for predicting HOMO–LUMO gaps of quinone derivatives from DFT B3LYP/6-31G\* reference data.**

[Overview](#overview) • [Quick Start](#quick-start) • [Dataset](#dataset) • [Models](#model-architectures) • [Results](#results) • [Reproducibility](#full-reproducibility-guide) • [Limitations](#limitations--suggested-improvements) • [Citation](#citation)

</div>

---

## Overview

This repository provides the complete, reproducible training pipeline for two graph neural network (GNN) architectures — **SchNet** (3-D geometry-aware) and **DMPNN** (2-D message-passing) — retrained on a curated dataset of **25 quinone derivatives** with density functional theory (DFT) B3LYP/6-31G\* HOMO–LUMO gap labels. The workflow includes automated hyperparameter optimisation via [Optuna](https://optuna.org/), stratified 5-fold cross-validation for statistically robust evaluation on a small dataset, and publication-quality figures for model comparison.

This code supports the methodology described in:
> *"Predicting HOMO–LUMO Gaps of Quinone Derivatives with Graph Neural Networks: A Comparative Study of SchNet and DMPNN"* — Task 3 GNN Retraining Report.

**Key findings at a glance:**
| Metric | SchNet (CV Mean ± SD) | DMPNN (CV Mean ± SD) |
|---|---|---|
| Test RMSE (eV) | **0.1383 ± 0.0422** | 0.1930 ± 0.1021 |
| Test MAE (eV) | **0.1138 ± 0.0296** | 0.1559 ± 0.0950 |
| Test R² | **0.9009 ± 0.0628** | 0.8047 ± 0.1727 |
| Test Pearson r | **0.9822 ± 0.0127** | 0.9616 ± 0.0102 |
| Pooled Test RMSE (eV) | **0.1434** | 0.2135 |

> **SchNet outperforms DMPNN** on all cross-validated metrics, demonstrating that 3-D geometric information provides a meaningful inductive bias for frontier-orbital-gap prediction in conjugated quinone systems.

---

## Repository Structure

```
quinone-gnn/
│
├── 📄 quinone_dataset.csv              # 25 quinones with DFT HOMO–LUMO gaps, HOMO, LUMO, family
├── 📄 quinone_split.json               # Fixed 70/15/15 train/val/test split indices
│
├── 🐍 t1optuna.py                      # SchNet Optuna HPO (Step 1 — run before schnet.py)
├── 🐍 schnet.py                        # SchNet training, evaluation, CV, and plots
├── 🐍 DMPNN_pred.py                    # DMPNN Optuna HPO + training, evaluation, CV, and plots
│
├── 📓 quinone_gnn_workflow.ipynb       # End-to-end interactive Jupyter notebook
│
├── 📊 best_quinone_schnet_params.json  # Optuna-tuned SchNet hyperparameters
├── 📊 best_quinone_dmpnn_params.json   # Optuna-tuned DMPNN hyperparameters
│
├── 📁 results/                         # Output CSVs: metrics, predictions, CV summaries
│   ├── schnet_metrics.csv
│   ├── dmpnn_metrics.csv
│   ├── cv_summary_table.csv            # SchNet 5-fold CV summary
│   ├── cv_summary_table_dmpnn.csv      # DMPNN 5-fold CV summary
│   ├── cv_fold_metrics.csv
│   ├── cv_fold_metrics_dmpnn.csv
│   ├── cv_predictions_all.csv
│   ├── cv_predictions_all_dmpnn.csv
│   ├── schnet_model.pt                 # Trained SchNet model checkpoint
│   └── dmpnn_model.pt                  # Trained DMPNN model checkpoint
│
├── 📁 plots/                           # Publication-quality figures (300 DPI PNG)
│   ├── loss_curve_schnet.png
│   ├── loss_curve_dmpnn.png
│   ├── test_correlation_schnet.png
│   ├── test_correlation_dmpnn.png
│   ├── cv_rmse_barplot.png             # SchNet per-fold RMSE bar chart
│   ├── cv_rmse_barplot_dmpnn.png       # DMPNN per-fold RMSE bar chart
│   ├── cv_summary_table.png            # SchNet CV summary table figure
│   ├── cv_summary_table_dmpnn.png      # DMPNN CV summary table figure
│   └── test_SchNet_vs_DMPNN.png        # Combined side-by-side comparison
│
├── 📄 report_quinone_gnn.md            # Methodology & findings report (Markdown)
├── 📄 requirements.txt                 # Python package dependencies
├── 📄 setup_env.sh                     # Automated conda/venv environment setup
├── 📄 CITATION.cff                     # Machine-readable citation file
├── 📄 LICENSE                          # MIT License
└── 📄 CONTRIBUTING.md                  # Contribution guidelines
```

---

## Quick Start

### Option A — Automated environment setup (recommended)

```bash
git clone https://github.com/Bib569/quinone-gnn.git
cd quinone-gnn
bash setup_env.sh          # Creates conda env 'quinone_gnn' or pip venv .venv
conda activate quinone_gnn  # (or: source .venv/bin/activate)
```

### Option B — Manual pip install

```bash
pip install torch>=2.0.0 schnetpack>=2.0.0 ase>=3.22.0 \
    dgl>=1.0.0 dgllife>=0.3.2 optuna>=3.0.0 rdkit>=2023.3.1 \
    scikit-learn>=1.2.0 scipy>=1.10.0 numpy>=1.24.0 \
    pandas>=2.0.0 matplotlib>=3.7.0 seaborn>=0.12.0 jupyterlab>=4.0.0
```

### Run the full pipeline

```bash
# ── SchNet ──────────────────────────────────────────────────────────────────
# Step 1: Hyperparameter optimisation (saves best_quinone_schnet_params.json)
python t1optuna.py --n_trials 30 --seed 42

# Step 2: Train, evaluate, run 5-fold CV, generate all plots
python schnet.py --use_optuna_params --cv_folds 5 --seed 42

# ── DMPNN ───────────────────────────────────────────────────────────────────
# Step 3: HPO + training + 5-fold CV (self-contained; runs independently)
python DMPNN_pred.py --n_trials 30 --cv_folds 5 --seed 42

# ── Notebook (interactive, end-to-end) ─────────────────────────────────────
jupyter lab quinone_gnn_workflow.ipynb
```

> **Expected runtime:** ~5–15 min per model on CPU (30 Optuna trials × 25 molecules).  
> **GPU acceleration:** Detected automatically via `torch.cuda.is_available()` — no flags needed.

---

## Dataset

### Source and Composition

The dataset (`quinone_dataset.csv`) contains **25 quinone derivatives** compiled from peer-reviewed computational chemistry literature. All gap values are DFT B3LYP/6-31G\* HOMO–LUMO gaps computed in vacuum.

| Family | Count | Gap Range (eV) | Structural Feature |
|---|---|---|---|
| Benzoquinone | 11 | 3.72 – 4.27 | 6-membered ring, 2 carbonyls |
| Naphthoquinone | 7 | 3.05 – 3.52 | Fused bicyclic, extended π |
| Anthraquinone | 7 | 2.78 – 3.12 | Tricyclic acene, narrowest gap |

**Columns:** `name`, `smiles`, `homo_ev`, `lumo_ev`, `homo_lumo_gap_ev`, `family`, `source`

**Data sources:**
1. Er, S. et al. *Chem. Sci.* **2015**, 6, 885–893.
2. Huskinson, B. et al. *Nature* **2014**, 505, 195–198.
3. Cardona, C. M. et al. *Phys. Chem. Chem. Phys.* **2012**, 14, 14778–14789.
4. Tabor, D. P. et al. *Joule* **2019**, 3, 2465–2477.

### Train / Validation / Test Split

A fixed 70/15/15 split (`quinone_split.json`) was used for single-split training and final model checkpointing:
- **Train (19 molecules):** indices `[15,16,19,20,9,7,17,24,6,10,3,0,21,18,12,5,11,14,23]`
- **Validation (3 molecules):** indices `[2,4,22]`
- **Test (3 molecules):** indices `[1,13,8]`

> For publication-quality evaluation, **stratified 5-fold cross-validation** (see [Validation Strategy](#validation-strategy)) supersedes single-split metrics.

---

## Model Architectures

### SchNet — 3-D Continuous-Filter Convolutional Network

SchNet operates directly on **atomic numbers and 3-D Cartesian coordinates**, making it sensitive to molecular geometry without requiring handcrafted features.

**Input construction:**
- SMILES → 3-D conformer via RDKit ETKDGv3 (random seed 42)
- MMFF force-field geometry optimisation (max 500 iterations)
- Stored as ASE `Atoms` objects in a SchNetPack `ASEAtomsData` database

**Architecture (`PureSchNetModel`):**
```
Atom embeddings (Z → n_atom_basis)
    ↓
Gaussian radial basis functions (n_rbf, cutoff Å)
    ↓
n_interactions × SchNet interaction blocks
  [continuous-filter convolution + dense residual]
    ↓
Mean pooling over atom embeddings
    ↓
MLP readout: [n_atom_basis → n_atom_basis//2 → 1] with SiLU + Dropout
    ↓
Scalar HOMO–LUMO gap (eV)
```

**Training details:**
- Optimiser: Adam with `ReduceLROnPlateau` (factor 0.5, patience `patience//2`)
- Gradient clipping: 1.0
- Early stopping on validation RMSE
- Loss: MSE

---

### DMPNN — Directed Message-Passing Neural Network

DMPNN operates on **2-D molecular graphs** derived directly from SMILES, exploiting chemical topology, bond types, and aromaticity without 3-D conformer generation.

**Input construction:**
- SMILES → DGL bigraph via `dgllife.utils.smiles_to_bigraph`
- **Atom featuriser (74-dim):** `CanonicalAtomFeaturizer` — atomic type (one-hot, 44 elements), degree, formal charge, hybridisation, aromaticity, H-count, ring membership
- **Bond featuriser (12-dim):** `CanonicalBondFeaturizer` — bond type (single/double/triple/aromatic), conjugation, ring membership, stereo

**Architecture (`SimpleMPNNPredictor`):**
```
Atom features (74-dim) + Bond features (12-dim)
    ↓
MPNNGNN backbone (DGLLife):
  node_out_feats, edge_hidden_feats
  num_step_message_passing rounds of directed MP
    ↓
Set2Set readout (num_step_set2set, num_layer_set2set)
  [graph-level permutation-invariant aggregation]
    ↓
MLP head: [2×node_out_feats → node_out_feats → 1]
  LayerNorm + ReLU + Dropout
    ↓
Scalar HOMO–LUMO gap (eV)
```

**Training details:**
- Optimiser: Adam with `ReduceLROnPlateau` (factor 0.5)
- Early stopping on validation RMSE
- Loss: MSE

---

## Hyperparameter Optimisation

Both models used **Optuna** with:
- **Sampler:** Tree-structured Parzen Estimator (TPE)
- **Pruner:** MedianPruner (`n_startup_trials=5`, `n_warmup_steps=10`)
- **Trials:** 30 per model
- **Objective:** Minimise validation RMSE on the HPO non-test subset

### Tuned Hyperparameters — SchNet

| Hyperparameter | Search Range | Optimal Value |
|---|---|---|
| `n_atom_basis` | 32 – 256 | **128** |
| `n_interactions` | 1 – 4 | **2** |
| `n_rbf` | 10 – 50 | **24** |
| `cutoff` (Å) | 3.0 – 8.0 | **5.553** |
| `learning_rate` | 1×10⁻⁴ – 5×10⁻³ | **2.114×10⁻⁴** |
| `batch_size` | {4, 8, 12, 16} | **12** |
| `dropout` | 0.0 – 0.3 | **0.0555** |
| `patience` | 5 – 30 | **20** |
| `max_epochs` | 50 – 200 | **85** |
| Best HPO val RMSE | — | **0.0296 eV** |

### Tuned Hyperparameters — DMPNN

| Hyperparameter | Search Range | Optimal Value |
|---|---|---|
| `node_out_feats` | 32 – 128 | **66** |
| `edge_hidden_feats` | 64 – 256 | **86** |
| `num_step_message_passing` | 3 – 8 | **8** |
| `num_step_set2set` | 2 – 8 | **5** |
| `num_layer_set2set` | 1 – 3 | **1** |
| `dropout` | 0.0 – 0.3 | **0.0254** |
| `learning_rate` | 1×10⁻⁵ – 1×10⁻³ | **8.569×10⁻⁵** |
| `batch_size` | {4, 8, 16} | **8** |
| `epochs` | 30 – 100 | **92** |
| `patience` | 5 – 20 | **12** |
| Best HPO val RMSE | — | **0.0624 eV** |

> HPO parameters are saved to `best_quinone_schnet_params.json` and `best_quinone_dmpnn_params.json` and automatically loaded at training time.

---

## Validation Strategy

### Why Stratified 5-Fold Cross-Validation?

A single 70/15/15 split is insufficient for this dataset for three compounding reasons:

1. **Tiny test set** — only 3 molecules; one outlier completely dominates the RMSE.
2. **Model-selection bias** — validation RMSE guides early stopping, making it optimistically biased (DMPNN single-split: val RMSE = 0.020 eV vs. test RMSE = 0.138 eV — a 6.8× gap).
3. **Family imbalance** — a random split may unevenly distribute benzoquinone / naphthoquinone / anthraquinone classes.

**Stratified 5-fold CV** addresses all three:
- The `family` label is used as the stratification variable via `sklearn.model_selection.StratifiedKFold`.
- Each fold's **test partition is held out entirely** during training, validation, and HPO.
- 20% of the remaining (train+val) pool is reserved as the inner validation set for early stopping only.
- Per-fold and mean ± SD metrics are reported alongside pooled metrics over all 25 molecules.

---

## Results

### Single-Split Metrics (Fixed 70/15/15)

| Model | Split | RMSE (eV) | MAE (eV) | R² | Pearson r |
|---|---|---|---|---|---|
| SchNet | Train | 0.1278 | 0.1073 | 0.9168 | 0.9774 |
| SchNet | Val | 0.0700 | 0.0681 | 0.9810 | 0.9943 |
| **SchNet** | **Test** | **0.0611** | **0.0428** | **0.9659** | **0.9923** |
| DMPNN | Train | 0.1422 | 0.1161 | 0.8968 | 0.9490 |
| DMPNN | Val | 0.0203 | 0.0175 | 0.9984 | 0.9999 |
| DMPNN | Test | 0.1376 | 0.1347 | 0.8272 | 0.9971 |

> DMPNN's exceptionally low validation RMSE (0.020 eV) reflects model-selection bias on a 3-molecule validation set, not genuine generalisation.

### Stratified 5-Fold Cross-Validation — SchNet

| Fold | Train RMSE | Val RMSE | **Test RMSE** | Train R² | Val R² | **Test R²** | Test r |
|---|---|---|---|---|---|---|---|
| Fold 1 | 0.1568 | 0.0633 | 0.0937 | 0.8963 | 0.9768 | 0.9457 | 0.9964 |
| Fold 2 | 0.2048 | 0.0790 | 0.1841 | 0.7916 | 0.9821 | 0.7956 | 0.9618 |
| Fold 3 | 0.1197 | 0.1185 | 0.1620 | 0.9410 | 0.7260 | 0.9058 | 0.9864 |
| Fold 4 | 0.1069 | 0.0622 | 0.0929 | 0.9536 | 0.9742 | 0.9524 | 0.9841 |
| Fold 5 | 0.0973 | 0.0614 | 0.1587 | 0.9525 | 0.9791 | 0.9051 | 0.9823 |
| **Mean ± SD** | 0.1371 ± 0.0441 | 0.0769 ± 0.0244 | **0.1383 ± 0.0422** | 0.9070 ± 0.0686 | 0.9276 ± 0.1128 | **0.9009 ± 0.0628** | **0.9822 ± 0.0127** |
| **Pooled (n=25)** | — | — | **0.1434** | — | — | **0.9065** | — |

### Stratified 5-Fold Cross-Validation — DMPNN

| Fold | Train RMSE | Val RMSE | **Test RMSE** | Train R² | Val R² | **Test R²** | Test r |
|---|---|---|---|---|---|---|---|
| Fold 1 | 0.1986 | 0.0738 | 0.1158 | 0.8336 | 0.9684 | 0.9171 | 0.9636 |
| Fold 2 | 0.1964 | 0.0813 | 0.1836 | 0.8084 | 0.9811 | 0.7969 | 0.9653 |
| Fold 3 | 0.3122 | 0.1280 | **0.3702** | 0.5983 | 0.6804 | 0.5080 | 0.9753 |
| Fold 4 | 0.1321 | 0.0878 | 0.1391 | 0.9292 | 0.9484 | 0.8935 | 0.9487 |
| Fold 5 | 0.1616 | 0.0288 | 0.1562 | 0.8689 | 0.9954 | 0.9081 | 0.9551 |
| **Mean ± SD** | 0.2002 ± 0.0683 | 0.0800 ± 0.0355 | **0.1930 ± 0.1021** | 0.8077 ± 0.1255 | 0.9148 ± 0.1321 | **0.8047 ± 0.1727** | **0.9616 ± 0.0102** |
| **Pooled (n=25)** | — | — | **0.2135** | — | — | **0.7927** | — |

### Figure Gallery

| Figure | Description |
|---|---|
| ![loss curves](loss_curve_combined.png) | **(a)** SchNet and **(b)** DMPNN training/validation MSE loss curves |
| ![CV RMSE SchNet](cv_rmse_barplot_schnet.png) | SchNet per-fold Train/Val/Test RMSE (5-fold stratified CV) |
| ![CV RMSE DMPNN](cv_rmse_barplot_dmpnn.png) | DMPNN per-fold Train/Val/Test RMSE — note Fold 3 instability |
| ![CV table SchNet](cv_summary_table_schnet.png) | SchNet full CV metrics table |
| ![CV table DMPNN](cv_summary_table_dmpnn.png) | DMPNN full CV metrics table |
| ![correlation](cv_correlation_with_train_inset.png) | **(a)** SchNet vs **(b)** DMPNN — predicted vs calculated HOMO–LUMO gap, with training inset |

---

## Full Reproducibility Guide

### Step-by-Step

```bash
# 0. Clone and set up environment
git clone https://github.com/Bib569/quinone-gnn.git
cd quinone-gnn
bash setup_env.sh
conda activate quinone_gnn

# 1. SchNet — Optuna HPO
python t1optuna.py \
    --dataset quinone_dataset.csv \
    --n_trials 30 \
    --seed 42
# Outputs: best_quinone_schnet_params.json

# 2. SchNet — Final training + evaluation + 5-fold CV
python schnet.py \
    --dataset quinone_dataset.csv \
    --use_optuna_params \
    --cv_folds 5 \
    --seed 42
# Outputs: results/schnet_metrics.csv, results/schnet_model.pt
#          results/cv_summary_table.csv, results/cv_fold_metrics.csv
#          plots/loss_curve_schnet.png, plots/test_correlation_schnet.png
#          plots/cv_rmse_barplot.png, plots/cv_summary_table.png

# 3. DMPNN — Optuna HPO + training + evaluation + 5-fold CV
python DMPNN_pred.py \
    --dataset quinone_dataset.csv \
    --n_trials 30 \
    --cv_folds 5 \
    --seed 42
# Outputs: best_quinone_dmpnn_params.json
#          results/dmpnn_metrics.csv, results/dmpnn_model.pt
#          results/cv_summary_table_dmpnn.csv, results/cv_fold_metrics_dmpnn.csv
#          plots/loss_curve_dmpnn.png, plots/test_correlation_dmpnn.png
#          plots/cv_rmse_barplot_dmpnn.png, plots/cv_summary_table_dmpnn.png
#          plots/test_SchNet_vs_DMPNN.png  (combined comparison)
```

### HPC / SLURM

SLURM submission scripts are provided for cluster execution:

```bash
# SchNet HPO
sbatch sub.sh           # Runs t1optuna.py --n_trials 30

# DMPNN HPO + training
sbatch sub2.sh          # Runs DMPNN_pred.py
```

Adjust `--partition`, `--ntasks-per-node`, and `--job-name` as needed for your HPC environment.

### Seed Pinning for Exact Reproduction

All random operations are seeded via `--seed 42`:
- PyTorch: `torch.manual_seed(seed)` + `torch.cuda.manual_seed_all(seed)`
- NumPy: `np.random.seed(seed)`
- RDKit conformer: `ETKDGv3.randomSeed = seed`
- Optuna: `TPESampler(seed=seed)`
- StratifiedKFold: `random_state=seed`

### Environment

| Component | Version |
|---|---|
| Python | ≥ 3.9 |
| PyTorch | ≥ 2.0.0 |
| SchNetPack | ≥ 2.0.0 |
| ASE | ≥ 3.22.0 |
| DGL | ≥ 1.0.0 |
| DGLLife | ≥ 0.3.2 |
| Optuna | ≥ 3.0.0 |
| RDKit | ≥ 2023.3.1 |
| scikit-learn | ≥ 1.2.0 |
| NumPy | ≥ 1.24.0 |
| Pandas | ≥ 2.0.0 |
| Matplotlib | ≥ 3.7.0 |

---

## Strengths and Limitations

### Strengths

| Aspect | Detail |
|---|---|
| **Geometry-aware representation** | SchNet encodes 3-D atomic positions, capturing orbital overlap and conjugation length inherently — no hand-engineered features required |
| **Stratified CV on small data** | Family-stratified 5-fold CV provides unbiased generalisation estimates even at n=25 |
| **Automated HPO** | Optuna TPE + MedianPruner finds strong hyperparameter configurations efficiently with early stopping of unpromising trials |
| **Reproducibility** | Fixed seeds, split JSON, and saved parameter JSONs enable bit-exact reproduction |
| **Dual architecture comparison** | 3-D (SchNet) vs. 2-D (DMPNN) comparison isolates the contribution of geometric information |
| **Publication-quality outputs** | All figures saved at 300 DPI with consistent style; metrics tables in both CSV and PNG formats |
| **HPC-ready** | SLURM scripts included for cluster deployment |

### Limitations

| Limitation | Impact | Suggested Improvement |
|---|---|---|
| **Dataset size (n=25)** | All models are statistically underpowered; fold-to-fold variance is high (DMPNN Fold 3: RMSE = 0.370 eV) | Expand dataset to ≥200 quinones from public DFT databases (QM9, Harvard Clean Energy Project) |
| **Vacuum DFT only** | B3LYP/6-31G\* gaps in vacuum; solvation, temperature, and vibrational effects ignored | Include implicit solvent (PCM) or thermal corrections; compare with hybrid functionals (M06-2X, ωB97X-D) |
| **Single conformer per molecule** | RDKit ETKDG generates one conformer; SchNet predictions may vary with conformer ensemble | Conformer ensemble averaging; use lowest-energy DFT-optimised geometry |
| **No descriptor augmentation** | Pure graph/geometry representation; no global molecular descriptors (LogP, TPSA, MW) | Augment DMPNN node features with RDKit or Mordred global descriptors; test descriptor-only baselines (RF, SVR) |
| **DMPNN fold instability** | Fold 3 DMPNN test RMSE = 0.370 eV suggests poor family-representative splitting for that fold | Increase dataset diversity; use nested CV for HPO within each fold |
| **Free-tier computational limits** | 25 molecules × 30 Optuna trials is tractable on CPU; larger expansions require GPU | GPU training is auto-detected; pre-save Optuna studies for incremental trial resumption |
| **Fixed HPO split for DMPNN** | DMPNN HPO uses internal random 80/20 resplits, not stratified CV splits | Use the same stratified CV structure inside the Optuna objective for DMPNN |
| **No uncertainty quantification** | Point predictions only; no confidence intervals on individual molecule predictions | Implement MC Dropout or deep ensembles for per-molecule prediction uncertainty |

### Suggested Modifications to Overcome Limitations

1. **Expand the dataset:** Query the [Harvard Clean Energy Project Database](http://molecularspace.org/) or [QM9](http://quantum-machine.org/datasets/) for additional quinone-family structures. Even 50–100 molecules would substantially stabilise CV metrics.

2. **Add descriptor baselines:** Train a random forest or Gaussian process on RDKit fingerprints (ECFP4, MACCS) and global descriptors as a chemoinformatics benchmark. This also tests whether deep representations are strictly necessary at n=25.

3. **Conformer ensembles for SchNet:** Generate 5–10 RDKit conformers per molecule and average SchNet predictions across the ensemble, or train on augmented conformer data to improve robustness.

4. **Nested cross-validation:** Implement a nested CV loop (outer 5-fold for evaluation, inner 3-fold for HPO per outer fold) to eliminate all optimism bias from hyperparameter selection at the cost of ×3–5 compute.

5. **Transfer learning:** Pre-train SchNet on QM9 (~130k small organic molecules, B3LYP/6-31G\* properties) and fine-tune on the 25 quinones. This is the most impactful single improvement for low-data regimes.

6. **Uncertainty quantification:** Replace single-model predictions with a deep ensemble of 5 models trained with different seeds, reporting mean ± SD per molecule.

---

## Output Files Reference

| File | Description |
|---|---|
| `results/schnet_metrics.csv` | Train/Val/Test RMSE, MAE, R², Pearson r (single split) |
| `results/dmpnn_metrics.csv` | Same for DMPNN |
| `results/cv_summary_table.csv` | SchNet per-fold + Mean±SD + Pooled CV metrics |
| `results/cv_summary_table_dmpnn.csv` | Same for DMPNN |
| `results/cv_fold_metrics.csv` | SchNet numeric per-fold metrics (no aggregation) |
| `results/cv_fold_metrics_dmpnn.csv` | Same for DMPNN |
| `results/cv_predictions_all.csv` | SchNet pooled CV predictions (all 25 molecules) |
| `results/cv_predictions_all_dmpnn.csv` | Same for DMPNN |
| `results/schnet_model.pt` | Final trained SchNet model checkpoint |
| `results/dmpnn_model.pt` | Final trained DMPNN model checkpoint |
| `plots/loss_curve_schnet.png` | Train/val MSE loss curve (SchNet) |
| `plots/loss_curve_dmpnn.png` | Train/val MSE loss curve (DMPNN) |
| `plots/test_correlation_schnet.png` | Test scatter + linear regression fit + 95% CI |
| `plots/test_correlation_dmpnn.png` | Same for DMPNN |
| `plots/cv_rmse_barplot.png` | SchNet grouped RMSE bar chart per CV fold |
| `plots/cv_rmse_barplot_dmpnn.png` | Same for DMPNN |
| `plots/cv_summary_table.png` | SchNet CV summary table (publication figure) |
| `plots/cv_summary_table_dmpnn.png` | Same for DMPNN |
| `plots/test_SchNet_vs_DMPNN.png` | Side-by-side SchNet vs DMPNN correlation comparison |

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@software{quinone_gnn_2026,
  author    = {Bib569},
  title     = {{Quinone GNN}: Graph Neural Networks for HOMO–LUMO Gap
               Prediction of Quinone Derivatives},
  year      = {2026},
  url       = {https://github.com/Bib569/quinone-gnn},
  note      = {SchNet + DMPNN with Optuna HPO and stratified 5-fold CV
               on DFT B3LYP/6-31G* quinone dataset (n=25)}
}
```

Please also cite the underlying models and data sources:

```bibtex
@inproceedings{schutt2017schnet,
  title     = {SchNet: A continuous-filter convolutional neural network
               for modeling quantum interactions},
  author    = {Sch{\"u}tt, Kristof T and Kindermans, Pieter-Jan and
               Felix, Huziel E Sauceda and Chmiela, Stefan and
               Tkatchenko, Alexandre and M{\"u}ller, Klaus-Robert},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017}
}

@article{yang2019dmpnn,
  title   = {Analyzing Learned Molecular Representations for Property Prediction},
  author  = {Yang, Kevin and Swanson, Kyle and Jin, Wengong and
             Coley, Connor and Eiden, Philipp and Gao, Hua and
             Guzman-Perez, Angel and Hopper, Timothy and Kelley,
             Brian and Mathea, Miriam and others},
  journal = {J. Chem. Inf. Model.},
  volume  = {59},
  number  = {8},
  pages   = {3370--3388},
  year    = {2019}
}

@article{er2015quinone,
  title   = {Computational design of molecules for an all-quinone
             redox flow battery},
  author  = {Er, S{\"u}leyman and de Wijs, Gilles A and Brocks, Geert},
  journal = {Chem. Sci.},
  volume  = {6},
  number  = {2},
  pages   = {885--893},
  year    = {2015}
}

@article{huskinson2014metal,
  title   = {A metal-free organic–inorganic aqueous flow battery},
  author  = {Huskinson, Brian and Marshak, Michael P and Suh, Changwon
             and Er, S{\"u}leyman and Gerber, Michael R and
             Galvin, Christopher J and Chen, Xudong and Aspuru-Guzik,
             Al\'an and Gordon, Roy G and Aziz, Michael J},
  journal = {Nature},
  volume  = {505},
  number  = {7482},
  pages   = {195--198},
  year    = {2014}
}

@article{akiba2019optuna,
  title   = {Optuna: A Next-generation Hyperparameter Optimization Framework},
  author  = {Akiba, Takuya and Sano, Shotaro and Yanase, Toshihiro and
             Ohta, Tomohiro and Koyama, Masanori},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference
               on Knowledge Discovery \& Data Mining},
  pages   = {2623--2631},
  year    = {2019}
}
```

---

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on:
- Adding new quinone structures to the dataset
- Implementing additional GNN architectures
- Extending the Optuna search space
- Improving conformer generation quality

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

The dataset (`quinone_dataset.csv`) aggregates values from published literature (cited above). Users are responsible for compliance with the original data sources' terms.

---

<div align="center">

**Developed for Task 3 GNN Retraining · DFT B3LYP/6-31G\* quinone benchmark · Stratified 5-fold CV**

*SchNet (3-D) outperforms DMPNN (2-D) on this dataset — geometry matters for frontier-orbital prediction.*

</div>
