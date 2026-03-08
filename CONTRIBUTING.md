# Contributing to Quinone GNN

Thank you for your interest in contributing. This document explains how to
extend the workflow, add data, or improve the models.

---

## Ways to Contribute

### 1. Expand the Dataset

The most impactful contribution is adding more quinone molecules with validated
DFT HOMO–LUMO gaps.

**Requirements for new entries:**
- Canonical SMILES string (RDKit-valid)
- DFT-level label: B3LYP/6-31G\* HOMO–LUMO gap in eV, computed in vacuum
- Source: peer-reviewed publication or validated public database (QM9, HCEPDB)
- Family classification: `benzoquinone`, `naphthoquinone`, `anthraquinone`, or new class
- Literature DOI or database URL in the `source` column

**Format** — add rows to `quinone_dataset.csv` with columns:
```
name, smiles, homo_ev, lumo_ev, homo_lumo_gap_ev, family, source
```

**Validation:** Run `python -c "from rdkit import Chem; ..."` to verify SMILES
validity before submitting.

---

### 2. Add a New GNN Architecture

To add a third model (e.g. DimeNet++, PaiNN, GIN, EGNN):

1. Create a new script `<modelname>_pred.py` following the structure of
   `schnet.py` or `DMPNN_pred.py`:
   - Argument parser with `--dataset`, `--seed`, `--cv_folds`, `--n_trials`
   - Optuna HPO function saving best params to `best_quinone_<model>_params.json`
   - `run_cv()` with `StratifiedKFold` on `family` labels
   - Save metrics to `results/<model>_metrics.csv`
   - Save plots to `plots/` at 300 DPI

2. Add the model to `quinone_gnn_workflow.ipynb` (new section, mirroring
   sections 3–5).

3. Update the `README.md` results tables to include the new model.

---

### 3. Improve Hyperparameter Search

The current Optuna search space is defined in `t1optuna.py` (SchNet) and inside
`DMPNN_pred.py` (`objective()` function).

To extend the search space:
- Add `trial.suggest_*()` calls in the respective `objective()` function
- Ensure the new parameter is passed through to model construction
- Update the hyperparameter tables in `README.md`

---

### 4. Improve Conformer Generation (SchNet)

The current pipeline uses a single RDKit ETKDGv3 conformer per molecule.
To implement ensemble averaging:

1. Modify `smiles_to_atoms()` in `schnet.py` to return a list of `Atoms` objects
2. Average SchNet predictions across the conformer ensemble at inference
3. Add a `--n_conformers` argument to `schnet.py`

---

### 5. Bug Fixes and Code Quality

- Fix any bugs found in the training or evaluation logic
- Improve logging messages or add tqdm progress bars
- Add unit tests in a `tests/` directory

---

## Pull Request Guidelines

1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes. Ensure:
   - All scripts remain runnable with `python <script>.py --seed 42`
   - Existing results CSVs and plots are not deleted
   - New dependencies are added to `requirements.txt`

3. Test the pipeline end-to-end on the existing dataset before submitting.

4. Open a pull request with a clear description of:
   - What was changed
   - Why the change is beneficial
   - Any new results or plots generated

---

## Code Style

- Follow PEP 8 for Python code
- Use descriptive variable names consistent with the existing codebase
- Keep functions focused and documented with docstrings
- Log important steps via the existing `logger` setup

---

## Reporting Issues

Open a GitHub Issue with:
- Python version and OS
- Full error traceback
- The exact command that caused the error
- Contents of `requirements.txt` or `conda list` output

---

## Questions

Open a GitHub Discussion or Issue with the `question` label.
