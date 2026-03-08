"""
schnet.py — SchNet Training for Quinone HOMO-LUMO Gap Prediction
=================================================================
Loads best hyperparameters from Optuna (best_quinone_schnet_params.json) or
falls back to sensible defaults, trains a PureSchNetModel, evaluates on
train/val/test splits, and generates publication-quality plots.

Usage:
    python schnet.py [--dataset quinone_dataset.csv] [--use_optuna_params]
                     [--epochs 200] [--seed 42]
"""

import argparse, json, logging, os, sys, warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy import stats
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import schnetpack as spk
import schnetpack.transform as trn

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
def setup_logging():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = f"logs/schnet_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log), logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ── Constants ─────────────────────────────────────────────────────────────────
ATOMIC_NUM = {
    "H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
    "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
    "K":19,"Ca":20,"Br":35,"I":53,
}

# ── 3-D Structure ─────────────────────────────────────────────────────────────
def smiles_to_atoms(smiles: str, seed: int = 42):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3(); params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
            return None
    AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    conf = mol.GetConformer()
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
    atoms_list, targets, names, families = [], [], [], []
    for _, row in df.iterrows():
        at = smiles_to_atoms(str(row["smiles"]), seed)
        if at is None:
            logger.warning(f"Skip {row.get('name', row['smiles'])}")
            continue
        atoms_list.append(at)
        targets.append(float(row["homo_lumo_gap_ev"]))
        names.append(str(row.get("name", row["smiles"])))
        families.append(str(row.get("family", "unknown")))
    logger.info(f"Loaded {len(atoms_list)}/{len(df)} molecules")
    return atoms_list, targets, names, families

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
    def __init__(self, n_atom_basis=64, n_interactions=3, cutoff=6.0,
                 n_rbf=20, dropout=0.0):
        super().__init__()
        self.schnet = spk.representation.SchNet(
            n_atom_basis=n_atom_basis, n_interactions=n_interactions,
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
        mol_r = torch.zeros(n_mol, atom_repr.size(1), device=atom_repr.device)
        for i in range(n_mol):
            mask = idx_m == i
            if mask.sum() > 0:
                mol_r[i] = atom_repr[mask].mean(0)
        return self.head(mol_r).squeeze(-1)

# ── Data loaders ─────────────────────────────────────────────────────────────
def make_loader(db, indices, batch_size, cutoff, shuffle=False):
    tf = [trn.ASENeighborList(cutoff=cutoff), trn.CastTo32()]
    ds = db.subset(indices); ds.transforms = tf
    return spk.data.AtomsLoader(ds, batch_size=max(2, batch_size),
                                 shuffle=shuffle, num_workers=0)

# ── Train / eval steps ────────────────────────────────────────────────────────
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
def predict_all(model, loader, device):
    model.eval(); ps, ts = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if torch.is_tensor(v)}
        pred  = model(batch)
        tgt   = batch["homo_lumo_gap"].squeeze(-1)[:pred.shape[0]]
        ps.append(pred.cpu()); ts.append(tgt.cpu())
    return torch.cat(ps).numpy(), torch.cat(ts).numpy()

def compute_metrics(y_true, y_pred, label=""):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    r, p = pearsonr(y_true, y_pred)
    logger.info(f"{label:8s}  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  r={r:.4f}")
    return dict(split=label, RMSE=rmse, MAE=mae, R2=r2, Pearson_r=float(r), Pearson_p=float(p))

# ── Stratified K-Fold Cross-Validation ───────────────────────────────────────
def run_cv(atoms_list, targets, families, params, n_folds=5, seed=42):
    """
    Stratified k-fold CV — honest evaluation for small datasets.

    Each fold:
      - Test  : ~n/k molecules, stratified by family (never used for training or selection)
      - Val   : 20 % of the remaining data, used only for early stopping
      - Train : the rest
    Outputs per-fold + mean±std train/val/test RMSE, MAE, R² to CSV and publication plots.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_squared_error as _mse, r2_score as _r2,                                 mean_absolute_error as _mae

    le      = LabelEncoder()
    fam_int = le.fit_transform(families)
    skf     = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_records = []       # one dict per fold: all 9 metrics
    all_true, all_pred = [], []
    all_train_true, all_train_pred = [], []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold, (tv_idx, test_idx) in enumerate(skf.split(range(len(atoms_list)), fam_int)):
        logger.info(f"  Fold {fold+1}/{n_folds}  "
                    f"train+val={len(tv_idx)}  test={len(test_idx)}")

        # inner val split: 20% of tv_idx for early stopping (NOT the test fold)
        rng     = np.random.default_rng(seed + fold)
        tv_shuf = rng.permutation(tv_idx)
        n_val   = max(2, int(len(tv_shuf) * 0.20))
        val_idx   = tv_shuf[:n_val].tolist()
        train_idx = tv_shuf[n_val:].tolist()
        test_idx  = test_idx.tolist()

        db_path = f"quinone_schnet_fold{fold}.db"
        db = build_schnet_db(atoms_list, targets, db_path)

        cutoff = params["cutoff"]; bs = params["batch_size"]
        train_loader = make_loader(db, train_idx, bs, cutoff, shuffle=True)
        val_loader   = make_loader(db, val_idx,   bs, cutoff)
        test_loader  = make_loader(db, test_idx,  bs, cutoff)

        model = PureSchNetModel(params["n_atom_basis"], params["n_interactions"],
                                params["cutoff"], params["n_rbf"],
                                params["dropout"]).to(device)
        opt   = torch.optim.Adam(model.parameters(), lr=params["lr"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=max(1, params["patience"] // 2), factor=0.5)

        best_val, best_state, no_imp = float("inf"), None, 0
        for epoch in range(params["max_epochs"]):
            train_epoch(model, train_loader, opt, device)
            vp, vt = predict_all(model, val_loader, device)
            vrmse  = float(np.sqrt(np.mean((vp - vt) ** 2)))
            sched.step(vrmse)
            if vrmse < best_val:
                best_val   = vrmse
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp     = 0
            else:
                no_imp += 1
            if no_imp >= params["patience"]:
                break

        if best_state:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # ── Evaluate all three splits with the best model ─────────────────────
        def _metrics(loader):
            p, t = predict_all(model, loader, device)
            return dict(
                RMSE=float(np.sqrt(_mse(t, p))),
                MAE =float(_mae(t, p)),
                r   =float(np.corrcoef(t, p)[0, 1]),
                R2  =float(_r2(t, p)),
            )

        m_tr = _metrics(train_loader)
        m_va = _metrics(val_loader)
        m_te = _metrics(test_loader)

        logger.info(f"  → Train RMSE={m_tr['RMSE']:.4f}  Val RMSE={m_va['RMSE']:.4f}  "
                    f"Test RMSE={m_te['RMSE']:.4f}")

        fold_records.append({
            "Fold"      : f"Fold {fold+1}",
            "Train_RMSE": m_tr["RMSE"], "Val_RMSE": m_va["RMSE"], "Test_RMSE": m_te["RMSE"],
            "Train_MAE" : m_tr["MAE"],  "Val_MAE" : m_va["MAE"],  "Test_MAE" : m_te["MAE"],
            "Train_R2"  : m_tr["R2"],   "Val_R2"  : m_va["R2"],   "Test_R2"  : m_te["R2"],
            "Train_r"   : m_tr["r"],   "Val_r"   : m_va["r"],   "Test_r"   : m_te["r"],
        })

        tp, tt = predict_all(model, test_loader, device)
        all_true.extend(tt.tolist()); all_pred.extend(tp.tolist())
        tp_tr, tt_tr = predict_all(model, train_loader, device)
        all_train_true.extend(tt_tr.tolist()); all_train_pred.extend(tp_tr.tolist())

        os.remove(db_path)

    # ── Build summary dataframe with mean ± std rows ──────────────────────────
    df_folds = pd.DataFrame(fold_records)
    metric_cols = [c for c in df_folds.columns if c != "Fold"]

    means = df_folds[metric_cols].mean()
    stds  = df_folds[metric_cols].std(ddof=1)

    # ± notation row for the table
    mean_std_row = {"Fold": "Mean ± Std"}
    for c in metric_cols:
        mean_std_row[c] = f"{means[c]:.4f} ± {stds[c]:.4f}"

    # Pooled over all N molecules
    t_all = np.array(all_true); p_all = np.array(all_pred)
    pooled_row = {
        "Fold"      : f"Pooled (n={len(t_all)})",
        "Train_RMSE": "—", "Val_RMSE": "—",
        "Test_RMSE" : f"{float(np.sqrt(_mse(t_all, p_all))):.4f}",
        "Train_MAE" : "—", "Val_MAE" : "—",
        "Test_MAE"  : f"{float(_mae(t_all, p_all)):.4f}",
        "Train_R2"  : "—", "Val_R2"  : "—",
        "Test_R2"   : f"{float(_r2(t_all, p_all)):.4f}",
    }

    # Numeric CSV - one row per fold, clean
    df_folds.to_csv("results/cv_fold_metrics.csv", index=False)

    # Publication CSV: folds + Mean±Std + Pooled rows
    pub_rows = [
        {c: (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c])
         for c in ["Fold"] + metric_cols}
        for _, row in df_folds.iterrows()
    ]
    pub_rows.append(mean_std_row)
    pub_rows.append(pooled_row)
    pub_df = pd.DataFrame(pub_rows, columns=["Fold"] + metric_cols)
    pub_df.to_csv("results/cv_summary_table.csv", index=False)
    logger.info("Saved results/cv_summary_table.csv")

    # Predictions
    pd.DataFrame({"true": all_true, "predicted": all_pred}).to_csv(
        "results/cv_predictions_all.csv", index=False)
    pd.DataFrame({"true": all_train_true, "predicted": all_train_pred}).to_csv(
        "results/cv_predictions_train.csv", index=False)

    # ── Log table ─────────────────────────────────────────────────────────────
    logger.info("=" * 80)
    logger.info(f"{'STRATIFIED ' + str(n_folds) + '-FOLD CV — TRAIN / VAL / TEST':^80}")
    logger.info("=" * 80)
    hdr = f"{'':12s} {'Train':>22s}  {'Val':>22s}  {'Test':>22s}"
    sub = f"{'':12s} {'RMSE':>6s} {'MAE':>7s} {'R²':>7s}   {'RMSE':>6s} {'MAE':>7s} {'R²':>7s}   {'RMSE':>6s} {'MAE':>7s} {'R²':>7s}"
    logger.info(hdr); logger.info(sub); logger.info("-" * 80)
    for rec in fold_records:
        logger.info(f"  {rec['Fold']:10s}  "
                    f"{rec['Train_RMSE']:6.4f} {rec['Train_MAE']:7.4f} {rec['Train_R2']:7.4f}   "
                    f"{rec['Val_RMSE']:6.4f} {rec['Val_MAE']:7.4f} {rec['Val_R2']:7.4f}   "
                    f"{rec['Test_RMSE']:6.4f} {rec['Test_MAE']:7.4f} {rec['Test_R2']:7.4f}")
    logger.info("-" * 80)
    logger.info(f"  {'Mean':10s}  "
                f"{means['Train_RMSE']:6.4f} {means['Train_MAE']:7.4f} {means['Train_R2']:7.4f}   "
                f"{means['Val_RMSE']:6.4f} {means['Val_MAE']:7.4f} {means['Val_R2']:7.4f}   "
                f"{means['Test_RMSE']:6.4f} {means['Test_MAE']:7.4f} {means['Test_R2']:7.4f}")
    logger.info(f"  {'Std':10s}  "
                f"{stds['Train_RMSE']:6.4f} {stds['Train_MAE']:7.4f} {stds['Train_R2']:7.4f}   "
                f"{stds['Val_RMSE']:6.4f} {stds['Val_MAE']:7.4f} {stds['Val_R2']:7.4f}   "
                f"{stds['Test_RMSE']:6.4f} {stds['Test_MAE']:7.4f} {stds['Test_R2']:7.4f}")
    logger.info(f"  Pooled (n={len(t_all)})  "
                f"Test RMSE={float(np.sqrt(_mse(t_all,p_all))):.4f}  "
                f"MAE={float(_mae(t_all,p_all)):.4f}  R²={float(_r2(t_all,p_all)):.4f}")
    logger.info("=" * 80)

    # ── Publication plots ──────────────────────────────────────────────────────
    plot_cv_table(fold_records, means, stds, t_all, p_all, n_folds)
    plot_cv_bar(fold_records, means, stds, n_folds)
    plot_correlation(t_all, p_all,
                     f"{n_folds}-Fold CV — all {len(t_all)} molecules",
                     "#C77DFF", "plots/cv_correlation_schnet.png")

    return fold_records, t_all, p_all


def plot_cv_table(fold_records, means, stds, t_all, p_all, n_folds,
                  save_path="plots/cv_summary_table.png"):
    """Publication-quality table: per-fold + Mean±Std + Pooled for Train/Val/Test."""
    from sklearn.metrics import mean_squared_error as _mse, r2_score as _r2,                                 mean_absolute_error as _mae
    set_pub_style()

    # Build display rows
    col_labels = ["", "Train RMSE", "Val RMSE", "Test RMSE",
                       "Train MAE",  "Val MAE",  "Test MAE",
                       "Train R²",   "Val R²",   "Test R²"]
    rows = []
    for rec in fold_records:
        rows.append([
            rec["Fold"],
            f"{rec['Train_RMSE']:.4f}", f"{rec['Val_RMSE']:.4f}", f"{rec['Test_RMSE']:.4f}",
            f"{rec['Train_MAE']:.4f}",  f"{rec['Val_MAE']:.4f}",  f"{rec['Test_MAE']:.4f}",
            f"{rec['Train_R2']:.4f}",   f"{rec['Val_R2']:.4f}",   f"{rec['Test_R2']:.4f}",
        ])
    rows.append([
        "Mean ± Std",
        f"{means['Train_RMSE']:.4f}±{stds['Train_RMSE']:.4f}",
        f"{means['Val_RMSE']:.4f}±{stds['Val_RMSE']:.4f}",
        f"{means['Test_RMSE']:.4f}±{stds['Test_RMSE']:.4f}",
        f"{means['Train_MAE']:.4f}±{stds['Train_MAE']:.4f}",
        f"{means['Val_MAE']:.4f}±{stds['Val_MAE']:.4f}",
        f"{means['Test_MAE']:.4f}±{stds['Test_MAE']:.4f}",
        f"{means['Train_R2']:.4f}±{stds['Train_R2']:.4f}",
        f"{means['Val_R2']:.4f}±{stds['Val_R2']:.4f}",
        f"{means['Test_R2']:.4f}±{stds['Test_R2']:.4f}",
    ])
    pooled_rmse = float(np.sqrt(_mse(t_all, p_all)))
    pooled_mae  = float(_mae(t_all, p_all))
    pooled_r2   = float(_r2(t_all, p_all))
    rows.append([
        f"Pooled (n={len(t_all)})",
        "—", "—", f"{pooled_rmse:.4f}",
        "—", "—", f"{pooled_mae:.4f}",
        "—", "—", f"{pooled_r2:.4f}",
    ])

    n_rows = len(rows); n_cols = len(col_labels)
    fig, ax = plt.subplots(figsize=(14, 0.55 * (n_rows + 2)))
    ax.axis("off")

    tbl = ax.table(cellText=rows, colLabels=col_labels,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.9)

    # Colour scheme
    HEADER_CLR  = "#1B4F8A"   # dark navy
    FOLD_CLR    = "#FFFFFF"
    ALT_CLR     = "#EEF4FB"
    MEAN_CLR    = "#D0E8FF"   # light blue highlight
    POOL_CLR    = "#FFF3CD"   # warm yellow
    TXT_WHITE   = "white"
    TXT_BLACK   = "black"

    # Group header colours (Train / Val / Test)
    GROUP_CLRS  = {"Train": "#2D6A9F", "Val": "#E07B00", "Test": "#6A1FAB"}

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#AAAAAA"); cell.set_linewidth(0.6)

        if r == 0:
            label = col_labels[c]
            if "Train" in label:
                cell.set_facecolor(GROUP_CLRS["Train"])
            elif "Val" in label:
                cell.set_facecolor(GROUP_CLRS["Val"])
            elif "Test" in label:
                cell.set_facecolor(GROUP_CLRS["Test"])
            else:
                cell.set_facecolor(HEADER_CLR)
            cell.set_text_props(color=TXT_WHITE, weight="bold")
        elif r == n_rows - 1:          # Pooled
            cell.set_facecolor(POOL_CLR)
            cell.set_text_props(weight="bold")
        elif r == n_rows - 2:          # Mean ± Std
            cell.set_facecolor(MEAN_CLR)
            cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor(ALT_CLR)
        else:
            cell.set_facecolor(FOLD_CLR)

        # Bold the fold-label column
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")

    ax.set_title(
        f"SchNet - Quinone HOMO-LUMO Gap  |  "
        f"Stratified {n_folds}-Fold Cross-Validation Results",
        fontweight="bold", fontsize=11, pad=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {save_path}")


def plot_cv_bar(fold_records, means, stds, n_folds,
                save_path="plots/cv_rmse_barplot.png"):
    """Grouped bar chart: Train / Val / Test RMSE per fold + Mean with error bars."""
    set_pub_style()

    fold_labels = [rec["Fold"] for rec in fold_records] + ["Mean"]
    train_vals  = [rec["Train_RMSE"] for rec in fold_records] + [means["Train_RMSE"]]
    val_vals    = [rec["Val_RMSE"]   for rec in fold_records] + [means["Val_RMSE"]]
    test_vals   = [rec["Test_RMSE"]  for rec in fold_records] + [means["Test_RMSE"]]

    # error bars only on the "Mean" bar
    err_train = [0] * n_folds + [stds["Train_RMSE"]]
    err_val   = [0] * n_folds + [stds["Val_RMSE"]]
    err_test  = [0] * n_folds + [stds["Test_RMSE"]]

    x   = np.arange(len(fold_labels))
    w   = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))

    clr_tr = "#2D6A9F"; clr_va = "#E07B00"; clr_te = "#6A1FAB"

    b1 = ax.bar(x - w, train_vals, w, label="Train",
                color=clr_tr, edgecolor="black", linewidth=0.6,
                yerr=err_train, capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))
    b2 = ax.bar(x,     val_vals,   w, label="Val",
                color=clr_va, edgecolor="black", linewidth=0.6,
                yerr=err_val,   capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))
    b3 = ax.bar(x + w, test_vals,  w, label="Test",
                color=clr_te, edgecolor="black", linewidth=0.6,
                yerr=err_test,  capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))

    # value labels on bars
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    # shade the "Mean" group
    ax.axvspan(x[-1] - 0.45, x[-1] + 0.45, color="#F0F0F0", zorder=0)
    ax.axvline(x[-1] - 0.45, color="#AAAAAA", linewidth=0.8, linestyle="--")

    ax.set_xticks(x); ax.set_xticklabels(fold_labels, fontsize=10)
    ax.set_ylabel("RMSE (eV)", fontsize=11)
    ax.set_xlabel("Cross-Validation Fold", fontsize=11)
    ax.set_title(
        "SchNet - Quinone HOMO-LUMO Gap\n"
        f"Train / Val / Test RMSE per Fold  ({n_folds}-Fold Stratified CV)",
        fontweight="bold")
    ax.legend(frameon=True, edgecolor="black", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, max(max(train_vals), max(val_vals), max(test_vals)) * 1.18)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {save_path}")



# ── Publication plots ─────────────────────────────────────────────────────────
PLT_STYLE = dict(dpi=300, bbox_inches="tight")

def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.linewidth": 1.2, "axes.edgecolor": "black",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 4, "ytick.major.size": 4,
        "figure.dpi": 150,
    })

def plot_loss_curve(train_losses, val_losses, save_path="plots/loss_curve_schnet.png"):
    set_pub_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, "b-",  lw=1.8, label="Train MSE")
    ax.plot(epochs, val_losses,   "r--", lw=1.8, label="Val MSE")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss (eV²)")
    ax.set_title("SchNet Training Loss — Quinone HOMO-LUMO Gap", fontweight="bold")
    ax.legend(frameon=True, edgecolor="black")
    ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path, **PLT_STYLE)
    plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_correlation(y_true, y_pred, label, color, save_path):
    """Single correlation panel (scatter + LR fit + 95% CI)."""
    set_pub_style()
    fig, ax = plt.subplots(figsize=(5.5, 5.0))

    # scatter
    ax.scatter(y_true, y_pred, c=color, edgecolors="black", s=70,
               linewidths=0.5, alpha=0.85, label="Predictions", zorder=3)

    # LR fit + 95% CI
    lr = LinearRegression().fit(y_true.reshape(-1, 1), y_pred)
    x_line = np.linspace(y_true.min(), y_true.max(), 200)
    y_line = lr.predict(x_line.reshape(-1, 1))
    se  = np.std(y_pred - y_true) / np.sqrt(len(y_true))
    ci  = stats.t.ppf(0.975, df=len(y_true) - 1) * se
    ax.plot(x_line, y_line, color=color, lw=2.0, label="LR fit")
    ax.fill_between(x_line, y_line - ci, y_line + ci, color=color, alpha=0.20, label="CI (95 %)")

    # metrics annotation
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)
    txt  = f"r = {r:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}"
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, fontsize=10,
            va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey", lw=0.8))

    ax.set_xlabel("DFT HOMO-LUMO gap (eV)")
    ax.set_ylabel("Predicted HOMO-LUMO gap (eV)")
    ax.set_title(f"TEST  •  SchNet  [{label}]", fontweight="bold")
    ax.legend(frameon=True, edgecolor="black", fontsize=9)
    ax.grid(True, ls="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(save_path, **PLT_STYLE)
    plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_schnet_vs_dmpnn(y_true_s, y_pred_s, y_true_d, y_pred_d,
                          save_path="plots/test_SchNet_vs_DMPNN.png"):
    """Side-by-side SchNet vs DMPNN correlation plot — mirrors reference image."""
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=False)
    specs = [
        (y_true_s, y_pred_s, "#C77DFF", "SchNet"),
        (y_true_d, y_pred_d, "#80B918", "DMPNN"),
    ]
    for ax, (yt, yp, col, name) in zip(axes, specs):
        ax.scatter(yt, yp, c=col, edgecolors="black", s=70,
                   linewidths=0.5, alpha=0.85, zorder=3)
        lr   = LinearRegression().fit(yt.reshape(-1, 1), yp)
        xl   = np.linspace(yt.min(), yt.max(), 200)
        yl   = lr.predict(xl.reshape(-1, 1))
        se   = np.std(yp - yt) / np.sqrt(len(yt))
        ci   = stats.t.ppf(0.975, df=len(yt) - 1) * se
        ax.plot(xl, yl, color=col, lw=2.0, label="LR fit")
        ax.fill_between(xl, yl - ci, yl + ci, color=col, alpha=0.20, label="CI (95 %)")
        r, _  = pearsonr(yt, yp)
        rmse  = np.sqrt(mean_squared_error(yt, yp))
        mae   = mean_absolute_error(yt, yp)
        txt   = f"r = {r:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}"
        ax.text(0.97, 0.05, txt, transform=ax.transAxes, fontsize=9,
                va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey", lw=0.8))
        ax.set_xlabel("Experimental HOMO-LUMO gap (eV)")
        ax.set_ylabel("Predicted HOMO-LUMO gap (eV)")
        ax.set_title(f"TEST  •  {name}", fontweight="bold")
        handles = [
            mpatches.Patch(color=col, label="LR fit"),
            mpatches.Patch(color=col, alpha=0.3, label="CI (95 %)"),
        ]
        ax.legend(handles=handles, frameon=True, edgecolor="black", fontsize=9)
        ax.grid(True, ls="--", alpha=0.35)
    fig.suptitle("SchNet vs DMPNN — Quinone HOMO-LUMO Gap Prediction",
                 fontweight="bold", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, **PLT_STYLE)
    plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_metrics_table(metrics_list, save_path="plots/metrics_table_schnet.png"):
    set_pub_style()
    df = pd.DataFrame(metrics_list)[["split", "RMSE", "MAE", "R2", "Pearson_r"]]
    df.columns = ["Split", "RMSE (eV)", "MAE (eV)", "R²", "Pearson r"]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.axis("off")
    tbl = ax.table(
        cellText=[[row["Split"],
                   f"{row['RMSE (eV)']:.4f}",
                   f"{row['MAE (eV)']:.4f}",
                   f"{row['R²']:.4f}",
                   f"{row['Pearson r']:.4f}"]
                  for _, row in df.iterrows()],
        colLabels=list(df.columns),
        cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(11)
    tbl.scale(1.0, 1.8)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2D6A9F"); cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#EAF1FB")
        cell.set_edgecolor("black"); cell.set_linewidth(0.5)
    ax.set_title("SchNet — Metrics on Quinone HOMO-LUMO Gap",
                 fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(save_path, **PLT_STYLE)
    plt.close(fig)
    logger.info(f"Saved {save_path}")

# ── Main ───────────────────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    n_atom_basis=64, n_interactions=3, cutoff=6.0, n_rbf=20,
    dropout=0.0, lr=5e-4, batch_size=8, patience=15, max_epochs=150,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",          default="quinone_dataset.csv")
    parser.add_argument("--use_optuna_params", action="store_true")
    parser.add_argument("--epochs",           type=int, default=None)
    parser.add_argument("--seed",             type=int, default=42)
    parser.add_argument("--db",               default="quinone_schnet.db")
    parser.add_argument("--split_json",       default="quinone_split.json")
    parser.add_argument("--cv_folds",         type=int, default=5,
                        help="Stratified k-fold CV (0 or 1 = single split only)")
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)

    logger.info("=" * 70)
    logger.info("SchNet — Quinone HOMO-LUMO Gap Training")
    logger.info("=" * 70)

    # Load hyperparameters
    params = DEFAULT_PARAMS.copy()
    if args.use_optuna_params and os.path.exists("best_quinone_schnet_params.json"):
        with open("best_quinone_schnet_params.json") as f:
            hp = json.load(f)
        for k in DEFAULT_PARAMS:
            if k in hp:
                params[k] = hp[k]
        logger.info("Using Optuna-tuned hyperparameters")
    else:
        logger.info("Using default hyperparameters (run t1optuna.py first for tuned params)")
    if args.epochs:
        params["max_epochs"] = args.epochs
    logger.info(f"Params: {params}")

    # Load dataset
    atoms_list, targets, names, families = load_quinone_dataset(args.dataset, args.seed)
    n = len(atoms_list)

    # ── Honest evaluation via stratified k-fold CV ────────────────────────────
    if args.cv_folds > 1:
        logger.info(f"Running {args.cv_folds}-fold stratified CV for honest evaluation ...")
        run_cv(atoms_list, targets, families, params,
               n_folds=args.cv_folds, seed=args.seed)
        logger.info("CV complete. Now training final model on the fixed train/val/test split ...")
        logger.info("(Final model metrics below are from the SINGLE split — "
                    "use CV metrics above for publication.)")

    # Build or reuse SchNet DB
    db_path = args.db
    if not os.path.exists(db_path):
        logger.info(f"Building SchNet DB: {db_path}")
        db = build_schnet_db(atoms_list, targets, db_path)
    else:
        logger.info(f"Reusing existing DB: {db_path}")
        db = spk.data.ASEAtomsData(db_path)

    # Load or create split
    if os.path.exists(args.split_json):
        with open(args.split_json) as f:
            sp = json.load(f)
        train_idx, val_idx, test_idx = sp["train_idx"], sp["val_idx"], sp["test_idx"]
        logger.info(f"Loaded split from {args.split_json}")
    else:
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(n)
        nte = max(2, int(n * 0.15))
        nva = max(2, int(n * 0.15))
        train_idx = idx[:n - nte - nva].tolist()
        val_idx   = idx[n - nte - nva : n - nte].tolist()
        test_idx  = idx[n - nte:].tolist()
    logger.info(f"Split: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test")

    # Build loaders
    cutoff = params["cutoff"]; bs = params["batch_size"]
    train_loader = make_loader(db, train_idx, bs, cutoff, shuffle=True)
    val_loader   = make_loader(db, val_idx,   bs, cutoff)
    test_loader  = make_loader(db, test_idx,  bs, cutoff)

    # Build model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = PureSchNetModel(params["n_atom_basis"], params["n_interactions"],
                              params["cutoff"], params["n_rbf"],
                              params["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {n_params:,}")

    opt   = torch.optim.Adam(model.parameters(), lr=params["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, patience=params["patience"] // 2, factor=0.5, verbose=False)

    # Training loop
    train_losses, val_losses = [], []
    best_val, best_state, no_imp = float("inf"), None, 0
    logger.info(f"Training for up to {params['max_epochs']} epochs ...")
    for epoch in range(1, params["max_epochs"] + 1):
        tl = train_epoch(model, train_loader, opt, device)
        vp, vt = predict_all(model, val_loader, device)
        vl = float(np.mean((vp - vt) ** 2))
        vrmse = float(np.sqrt(vl))
        train_losses.append(tl); val_losses.append(vl)
        sched.step(vrmse)
        if vrmse < best_val:
            best_val = vrmse; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch:4d} | Train MSE {tl:.4f} | Val RMSE {vrmse:.4f}")
        if no_imp >= params["patience"]:
            logger.info(f"Early stop at epoch {epoch}")
            break

    # Load best weights
    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Save model
    torch.save({"model_state": model.state_dict(), "params": params,
                "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx},
               "results/schnet_model.pt")

    # Evaluate all splits
    metrics_list = []
    all_preds = {}
    for split_name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
        ypred, ytrue = predict_all(model, loader, device)
        m = compute_metrics(ytrue, ypred, split_name)
        metrics_list.append(m)
        all_preds[split_name] = (ytrue, ypred)

    # Save results CSV
    res_df = pd.DataFrame(metrics_list)
    res_df.to_csv("results/schnet_metrics.csv", index=False)
    logger.info("Saved results/schnet_metrics.csv")

    # Save predictions
    for sn, (yt, yp) in all_preds.items():
        pd.DataFrame({"true": yt, "predicted": yp}).to_csv(
            f"results/schnet_predictions_{sn.lower()}.csv", index=False)

    # Save DMPNN-compatible predictions for the joint plot (if DMPNN results exist)
    np.save("results/schnet_test_true.npy", all_preds["Test"][0])
    np.save("results/schnet_test_pred.npy", all_preds["Test"][1])

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_loss_curve(train_losses, val_losses)
    plot_correlation(*all_preds["Test"], "Test set",
                     "#C77DFF", "plots/test_correlation_schnet.png")
    plot_metrics_table(metrics_list)

    # Joint SchNet vs DMPNN comparison plot (if DMPNN results available)
    if os.path.exists("results/dmpnn_test_true.npy") and \
       os.path.exists("results/dmpnn_test_pred.npy"):
        yt_d = np.load("results/dmpnn_test_true.npy")
        yp_d = np.load("results/dmpnn_test_pred.npy")
        plot_schnet_vs_dmpnn(*all_preds["Test"], yt_d, yp_d)

    logger.info("=" * 70)
    logger.info("SchNet training complete. Outputs in results/ and plots/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
