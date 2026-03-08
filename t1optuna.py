"""
t1optuna.py — Optuna Hyperparameter Optimisation for SchNet on Quinone DFT Data
================================================================================
Trains a pure SchNet model (no external descriptors) on 25 quinone derivatives
to predict DFT B3LYP/6-31G* HOMO-LUMO gaps (eV).  Optuna tunes architecture
and training hyperparameters; the best params are saved to
best_quinone_schnet_params.json for use by schnet.py.

Usage:
    python t1optuna.py [--dataset quinone_dataset.csv] [--n_trials 30] [--seed 42]
"""

import argparse, json, logging, os, sys, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.metrics import mean_squared_error
from datetime import datetime
import optuna
import schnetpack as spk
import schnetpack.transform as trn

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
def setup_logging():
    os.makedirs("optuna_logs", exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = f"optuna_logs/optuna_schnet_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Log: {log}")
    return logger

logger = setup_logging()

# ── Constants ─────────────────────────────────────────────────────────────────
ATOMIC_NUM = {
    "H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
    "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
    "K":19,"Ca":20,"Br":35,"I":53,
}

# ── 3-D Structure ─────────────────────────────────────────────────────────────
def smiles_to_atoms(smiles: str, seed: int = 42):
    """SMILES → ASE Atoms (RDKit ETKDG 3-D conformer)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
            return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf     = mol.GetConformer()
    syms, pos = [], []
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym not in ATOMIC_NUM:
            continue
        p = conf.GetAtomPosition(atom.GetIdx())
        syms.append(sym); pos.append([p.x, p.y, p.z])
    if not syms:
        return None
    return Atoms(numbers=[ATOMIC_NUM[s] for s in syms], positions=np.array(pos))

# ── Dataset ───────────────────────────────────────────────────────────────────
def load_quinone_dataset(csv_path: str, seed: int = 42):
    df = pd.read_csv(csv_path)
    required = {"smiles", "homo_lumo_gap_ev"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing: {required - set(df.columns)}")
    atoms_list, targets, names = [], [], []
    for _, row in df.iterrows():
        at = smiles_to_atoms(str(row["smiles"]), seed)
        if at is None:
            logger.warning(f"Skip {row.get('name', row['smiles'])}: 3-D embed failed")
            continue
        atoms_list.append(at)
        targets.append(float(row["homo_lumo_gap_ev"]))
        names.append(str(row.get("name", row["smiles"])))
    logger.info(f"Loaded {len(atoms_list)}/{len(df)} molecules")
    return atoms_list, targets, names

def build_schnet_db(atoms_list, targets, db_path: str):
    if os.path.exists(db_path):
        os.remove(db_path)
    db = spk.data.ASEAtomsData.create(
        db_path, distance_unit="Ang",
        property_unit_dict={"homo_lumo_gap": "eV"},
    )
    props = [{"homo_lumo_gap": np.array([t], dtype=np.float32)} for t in targets]
    db.add_systems(props, atoms_list)
    return db

# ── Model ─────────────────────────────────────────────────────────────────────
class PureSchNetModel(torch.nn.Module):
    """SchNet backbone + MLP readout — no external descriptors."""

    def __init__(self, n_atom_basis=64, n_interactions=3, cutoff=6.0,
                 n_rbf=20, dropout=0.0):
        super().__init__()
        self.schnet = spk.representation.SchNet(
            n_atom_basis=n_atom_basis,
            n_interactions=n_interactions,
            radial_basis=spk.nn.GaussianRBF(n_rbf=n_rbf, cutoff=cutoff),
            cutoff_fn=spk.nn.CosineCutoff(cutoff),
        )
        self.head = torch.nn.Sequential(
            torch.nn.Linear(n_atom_basis, max(n_atom_basis // 2, 16)),
            torch.nn.SiLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(max(n_atom_basis // 2, 16), 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        )

    def forward(self, batch):
        # Compute _Rij (pair displacement vectors) required by SchNet in schnetpack 2.x
        if "_Rij" not in batch:
            R = batch["_positions"]
            idx_i = batch["_idx_i"]; idx_j = batch["_idx_j"]
            offsets = batch.get("_offsets",
                               torch.zeros(len(idx_i), 3, device=R.device, dtype=R.dtype))
            batch["_Rij"] = R[idx_j] - R[idx_i] + offsets
        atom_repr = self.schnet(batch)["scalar_representation"]
        idx_m = batch.get("_idx_m")
        if idx_m is None:
            idx_m = torch.zeros(atom_repr.size(0), dtype=torch.long,
                                device=atom_repr.device)
        n_mol = int(idx_m.max().item()) + 1
        mol_repr = torch.zeros(n_mol, atom_repr.size(1), device=atom_repr.device)
        for i in range(n_mol):
            mask = idx_m == i
            if mask.sum() > 0:
                mol_repr[i] = atom_repr[mask].mean(0)
        return self.head(mol_repr).squeeze(-1)

# ── Training helpers ──────────────────────────────────────────────────────────
def make_loaders(db, train_idx, val_idx, batch_size, cutoff):
    tf  = [trn.ASENeighborList(cutoff=cutoff), trn.CastTo32()]
    tds = db.subset(train_idx); tds.transforms = tf
    vds = db.subset(val_idx);   vds.transforms = tf
    bs  = max(2, batch_size)
    return (spk.data.AtomsLoader(tds, batch_size=bs, shuffle=True,  num_workers=0),
            spk.data.AtomsLoader(vds, batch_size=bs, shuffle=False, num_workers=0))

def train_epoch(model, loader, opt, device):
    model.train(); total = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        pred  = model(batch)
        tgt   = batch["homo_lumo_gap"].squeeze(-1)[:pred.shape[0]]
        loss  = F.mse_loss(pred, tgt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); total += loss.item()
    return total / max(len(loader), 1)

@torch.no_grad()
def val_rmse(model, loader, device):
    model.eval(); ps, ts = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        pred  = model(batch)
        tgt   = batch["homo_lumo_gap"].squeeze(-1)[:pred.shape[0]]
        ps.append(pred.cpu()); ts.append(tgt.cpu())
    if not ps:
        return float("inf")
    return float(np.sqrt(mean_squared_error(
        torch.cat(ts).numpy(), torch.cat(ps).numpy())))

# ── Optuna objective ───────────────────────────────────────────────────────────
def objective(trial, db, train_idx, val_idx):
    n_atom_basis   = trial.suggest_categorical("n_atom_basis",   [32, 64, 128])
    n_interactions = trial.suggest_int("n_interactions",          2, 5)
    n_rbf          = trial.suggest_int("n_rbf",                  10, 25)
    cutoff         = trial.suggest_float("cutoff",                4.0, 10.0)
    lr             = trial.suggest_float("lr",                    1e-5, 1e-3, log=True)
    batch_size     = trial.suggest_categorical("batch_size",      [4, 8, 12])
    dropout        = trial.suggest_float("dropout",               0.0, 0.3)
    patience       = trial.suggest_int("patience",                5, 20)
    max_epochs     = trial.suggest_int("max_epochs",              30, 100)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = PureSchNetModel(n_atom_basis, n_interactions, cutoff, n_rbf, dropout).to(device)
    try:
        tl, vl = make_loaders(db, train_idx, val_idx, batch_size, cutoff)
    except Exception as e:
        logger.warning(f"Trial {trial.number}: loader error: {e}")
        return float("inf")

    opt  = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=max(1, patience // 2), factor=0.5)
    best, no_imp = float("inf"), 0
    for epoch in range(max_epochs):
        train_epoch(model, tl, opt, device)
        rmse = val_rmse(model, vl, device)
        sched.step(rmse)
        if rmse < best:
            best = rmse; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= patience:
            break
        trial.report(rmse, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
    return best

# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",  default="quinone_dataset.csv")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--db",       default="quinone_schnet.db")
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    logger.info("=" * 70)
    logger.info("SchNet Optuna HPO — Quinone HOMO-LUMO Gap")
    logger.info("=" * 70)

    atoms_list, targets, names = load_quinone_dataset(args.dataset, args.seed)
    n = len(atoms_list)

    db = build_schnet_db(atoms_list, targets, args.db)
    logger.info(f"SchNet DB ready: {len(db)} entries @ {args.db}")

    # 70 / 15 / 15 split
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    nte = max(2, int(n * 0.15))
    nva = max(2, int(n * 0.15))
    train_idx = idx[:n - nte - nva].tolist()
    val_idx   = idx[n - nte - nva : n - nte].tolist()
    test_idx  = idx[n - nte:].tolist()
    logger.info(f"Split: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test")

    with open("quinone_split.json", "w") as f:
        json.dump({"train_idx": train_idx, "val_idx": val_idx,
                   "test_idx": test_idx, "db_path": args.db}, f)

    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study   = optuna.create_study(direction="minimize", pruner=pruner, sampler=sampler,
                                  study_name="schnet_quinone_homo_lumo")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    study.optimize(lambda t: objective(t, db, train_idx, val_idx),
                   n_trials=args.n_trials, show_progress_bar=True)

    best = study.best_params.copy()
    best.update(best_val_rmse=study.best_value,
                optimization_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                total_trials=len(study.trials),
                train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                db_path=args.db)

    with open("best_quinone_schnet_params.json", "w") as f:
        json.dump(best, f, indent=2)

    logger.info("=" * 70)
    logger.info(f"Best Val RMSE : {study.best_value:.4f} eV")
    for k, v in study.best_params.items():
        logger.info(f"  {k:22s}: {v}")
    logger.info("Saved  best_quinone_schnet_params.json")
    logger.info("Next:  python schnet.py --use_optuna_params")

    study.trials_dataframe().to_csv("optuna_logs/optuna_trials.csv", index=False)


if __name__ == "__main__":
    main()
