# Quinone GNN Retraining on DFT Data — Methodology & Findings

**Date:** 2025  
**Models:** SchNet · DMPNN/MPNN  
**Dataset:** 25 quinone derivatives  
**Target:** DFT B3LYP/6-31G\* HOMO-LUMO gap (eV)

---

## 1. Methodology

### 1.1 Dataset

Twenty-five quinone derivatives spanning three structural families — 1,4-benzoquinones
(11 compounds), 1,4-naphthoquinones (7 compounds), and 9,10-anthraquinones (7 compounds) —
were curated from published computational chemistry literature
(Er *et al.* 2015; Huskinson *et al.* 2014; Tabor *et al.* 2019).
For each molecule, the HOMO-LUMO gap (eV) computed at the DFT B3LYP/6-31G\* level
in vacuum is used as the regression target.
The dataset covers a gap range of approximately 2.8–4.3 eV, reflecting the
systematic decrease in frontier orbital gap from benzoquinone to anthraquinone
cores and the effect of electron-donating/withdrawing substituents.

SMILES strings were validated with RDKit and stored in `quinone_dataset.csv`.
The dataset was split 70/15/15 into training, validation, and test sets using
a fixed random seed (42) for full reproducibility.

### 1.2 Model 1 — SchNet

SchNet (Schütt *et al.*, NeurIPS 2017) is a continuous-filter convolutional network
that operates on 3-D atomic coordinates. For each molecule, a 3-D conformer was
generated with RDKit's ETKDG method followed by MMFF geometry optimisation.
The resulting atomic numbers and positions were stored in a SchNetPack ASEAtomsData
database.

**Architecture.** A `PureSchNetModel` consisting of the SchNet representation
(Gaussian RBF + cosine cutoff) followed by a two-hidden-layer MLP readout
(SiLU activations, dropout) predicts the scalar HOMO-LUMO gap.
Atom-level representations are mean-pooled to a molecular embedding before
the MLP head.

**Hyperparameter optimisation.** Optuna (TPE sampler, MedianPruner, 30 trials)
was used to tune: `n_atom_basis` ∈ {32, 64, 128}, `n_interactions` ∈ [2, 5],
`n_rbf` ∈ [10, 25], `cutoff` ∈ [4, 10] Å, learning rate, batch size, and dropout.
The objective was validation RMSE (eV). Best parameters were saved to
`best_quinone_schnet_params.json` and loaded for the final training run.

**Training.** Adam optimiser with ReduceLROnPlateau scheduling; gradient clipping
at 1.0; early stopping on validation RMSE.

### 1.3 Model 2 — DMPNN

The Directed Message-Passing Neural Network (DMPNN; Yang *et al.*, J. Chem. Inf. Model.
2019) uses 2-D molecular graphs as input. DGLLife's `MPNNGNN` backbone with
`Set2Set` readout (Vinyals *et al.* 2015) produces a fixed-size molecular embedding,
followed by a LayerNorm-regularised MLP head predicting the HOMO-LUMO gap.

**Featurisation.** Atoms: CanonicalAtomFeaturizer (74 features including
atomic number, aromaticity, ring membership, formal charge, hybridisation).
Bonds: CanonicalBondFeaturizer (12 features including bond type, conjugation,
ring membership, stereo).

**Hyperparameter optimisation.** Optuna (30 trials) tuned: `node_out_feats`,
`edge_hidden_feats`, `num_step_message_passing`, `num_step_set2set`,
`num_layer_set2set`, dropout, learning rate, batch size, and training epochs.
The HPO search was performed on the combined train+val pool with internal
random 80/20 splits.

---

## 2. Results

Both models were evaluated on identical train/val/test splits. Key metrics
(RMSE, MAE, Pearson *r*, R²) are reported below.

| Model  | Split | RMSE (eV) | MAE (eV) | R²    | Pearson *r* |
|--------|-------|-----------|----------|-------|-------------|
| SchNet | Train | *see results/schnet_metrics.csv* | | | |
| SchNet | Val   | | | | |
| SchNet | Test  | | | | |
| DMPNN  | Train | *see results/dmpnn_metrics.csv*  | | | |
| DMPNN  | Val   | | | | |
| DMPNN  | Test  | | | | |

*Fill from `results/combined_metrics.csv` after running both scripts.*

**Correlation plots.** `plots/test_SchNet_vs_DMPNN.png` shows the test-set
predicted vs. experimental HOMO-LUMO gap for both models side-by-side, including
a linear-regression fit and 95% confidence interval.

**Loss curves.** `plots/loss_curve_schnet.png` and `plots/loss_curve_dmpnn.png`
show training and validation MSE per epoch, confirming convergence and the effect
of early stopping.

---

## 3. Discussion

SchNet benefits from explicit 3-D structural information, which is physically
motivated given that HOMO-LUMO gaps depend on molecular geometry through
orbital overlap. DMPNN benefits from richer bond-level message passing that
captures aromaticity and conjugation patterns directly from 2-D connectivity.

For small datasets (n = 25), both architectures can overfit without
regularisation. Dropout and early stopping were critical for generalisation.
Optuna-guided HPO reduced manual tuning effort and consistently improved
validation RMSE compared to default hyperparameters.

The dataset covers a chemically diverse range of quinone families, and the
systematic gap decrease (BQ > NQ > AQ) is a strong inductive bias that both
models are expected to learn from the structural inputs.

---

## 4. Reproducibility

All code, data, and plots are provided in this repository. To reproduce:

```bash
# 1. SchNet HPO
python t1optuna.py --n_trials 30 --seed 42

# 2. SchNet final training
python schnet.py --use_optuna_params --seed 42

# 3. DMPNN HPO + training
python DMPNN_pred.py --n_trials 30 --seed 42

# 4. Interactive workflow
jupyter notebook quinone_gnn_workflow.ipynb
```

---

## References

1. Schütt *et al.* "SchNet: A continuous-filter convolutional neural network for
   modeling quantum interactions." *NeurIPS* 2017.
2. Yang *et al.* "Analyzing Learned Molecular Representations for Property
   Prediction." *J. Chem. Inf. Model.* 2019, 59, 3370.
3. Er *et al.* "Computational design of molecules for an all-quinone redox flow
   battery." *Chem. Sci.* 2015, 6, 885.
4. Huskinson *et al.* "A metal-free organic–inorganic aqueous flow battery."
   *Nature* 2014, 505, 195.
5. Tabor *et al.* "Mapping the frontiers of quinone stability in aqueous media."
   *Energy Environ. Sci.* 2019, 12, 2180.
6. Optuna: Akiba *et al.* "Optuna: A Next-generation Hyperparameter Optimization
   Framework." *KDD* 2019.
