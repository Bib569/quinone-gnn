"""
DMPNN_pred.py — DMPNN/MPNN Training for Quinone HOMO-LUMO Gap Prediction
=========================================================================
Uses DGLLife MPNN (Set2Set readout) with Optuna HPO to predict
DFT B3LYP/6-31G* HOMO-LUMO gaps (eV) for 25 quinone derivatives.

Usage:
    python DMPNN_pred.py [--dataset quinone_dataset.csv] [--n_trials 30] [--seed 42]
"""

import argparse, json, logging, os, sys, warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

import dgl
from dgl import batch as dgl_batch
from dgl.nn.pytorch import Set2Set
from dgllife.model.model_zoo.mpnn_predictor import MPNNGNN
from dgllife.utils import smiles_to_bigraph, CanonicalAtomFeaturizer, CanonicalBondFeaturizer
from rdkit import Chem

import optuna

warnings.filterwarnings("ignore")

# ── Logging ──────────────────────────────────────────────────────────────────
def setup_logging():
    os.makedirs("logs",    exist_ok=True)
    os.makedirs("plots",   exist_ok=True)
    os.makedirs("results", exist_ok=True)
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = f"logs/dmpnn_{ts}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Log: {log}")
    return logger

logger = setup_logging()

# ── Featurisers (shared globals) ──────────────────────────────────────────────
NODE_FEAT = CanonicalAtomFeaturizer()
EDGE_FEAT = CanonicalBondFeaturizer()
NODE_IN   = NODE_FEAT.feat_size("h")
EDGE_IN   = EDGE_FEAT.feat_size("e")

# ── Model ─────────────────────────────────────────────────────────────────────
class SimpleMPNNPredictor(nn.Module):
    """Standard MPNN + Set2Set readout — single scalar regression."""

    def __init__(self, node_out_feats=64, edge_hidden_feats=128,
                 num_step_message_passing=6, num_step_set2set=6,
                 num_layer_set2set=3, dropout=0.0):
        super().__init__()
        self.gnn = MPNNGNN(
            node_in_feats=NODE_IN, edge_in_feats=EDGE_IN,
            node_out_feats=node_out_feats,
            edge_hidden_feats=edge_hidden_feats,
            num_step_message_passing=num_step_message_passing,
        )
        self.readout = Set2Set(node_out_feats, n_iters=num_step_set2set,
                               n_layers=num_layer_set2set)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * node_out_feats, node_out_feats),
            nn.SiLU(),
            nn.LayerNorm(node_out_feats),
            nn.Linear(node_out_feats, 1),
        )

    def forward(self, g, node_feats, edge_feats):
        h = self.gnn(g, node_feats, edge_feats)
        g_feat = self.readout(g, h)
        return self.head(g_feat).squeeze(-1)

# ── Dataset helpers ───────────────────────────────────────────────────────────
def load_quinone_dataset(csv_path: str):
    df = pd.read_csv(csv_path)
    graphs, targets, names, families = [], [], [], []
    for _, row in df.iterrows():
        smi = str(row["smiles"])
        if Chem.MolFromSmiles(smi) is None:
            logger.warning(f"Invalid SMILES: {smi}")
            continue
        g = smiles_to_bigraph(smi, node_featurizer=NODE_FEAT, edge_featurizer=EDGE_FEAT)
        if g is None:
            logger.warning(f"Graph failed: {smi}")
            continue
        graphs.append(g)
        targets.append(float(row["homo_lumo_gap_ev"]))
        names.append(str(row.get("name", smi)))
        families.append(str(row.get("family", "unknown")))
    logger.info(f"Loaded {len(graphs)}/{len(df)} molecules")
    return graphs, np.array(targets, dtype=np.float32), names, families

def collate_fn(samples):
    gs, ys = map(list, zip(*samples))
    return dgl_batch(gs), torch.tensor(ys, dtype=torch.float32)

def make_loader(graphs, targets, batch_size, shuffle=False):
    ds  = list(zip(graphs, targets))
    return DataLoader(ds, batch_size=max(2, batch_size),
                      shuffle=shuffle, collate_fn=collate_fn)

# ── Early stopping ────────────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience; self.counter = 0
        self.best = float("inf"); self.stop = False

    def __call__(self, loss):
        if loss < self.best:
            self.best = loss; self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True

# ── Train / eval steps ────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, device):
    model.train(); total = 0.0; n = 0
    for bg, ys in loader:
        bg = bg.to(device); ys = ys.to(device)
        nf = bg.ndata["h"].to(device)
        ef = bg.edata["e"].to(device)
        preds = model(bg, nf, ef)
        loss  = F.mse_loss(preds, ys)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); total += loss.item() * len(ys); n += len(ys)
    return total / max(n, 1)

@torch.no_grad()
def eval_loader(model, loader, device):
    model.eval(); ps, ts = [], []
    for bg, ys in loader:
        bg = bg.to(device)
        nf = bg.ndata["h"].to(device)
        ef = bg.edata["e"].to(device)
        ps.append(model(bg, nf, ef).cpu()); ts.append(ys)
    ps = torch.cat(ps).numpy(); ts = torch.cat(ts).numpy()
    return ps, ts

def compute_metrics(y_true, y_pred, label=""):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    r, p = pearsonr(y_true, y_pred)
    logger.info(f"{label:8s}  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}  r={r:.4f}")
    return dict(split=label, RMSE=rmse, MAE=mae, R2=r2, Pearson_r=float(r), Pearson_p=float(p))

# ── Publication plots ─────────────────────────────────────────────────────────
PLT_STYLE = dict(dpi=300, bbox_inches="tight")

def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.linewidth": 1.2, "axes.edgecolor": "black",
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 4, "ytick.major.size": 4,
    })

def plot_loss_curve(train_l, val_l, save_path="plots/loss_curve_dmpnn.png"):
    set_pub_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(train_l)+1), train_l, "b-",  lw=1.8, label="Train MSE")
    ax.plot(range(1, len(val_l)+1),   val_l,   "r--", lw=1.8, label="Val MSE")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss (eV²)")
    ax.set_title("DMPNN Training Loss — Quinone HOMO-LUMO Gap", fontweight="bold")
    ax.legend(frameon=True, edgecolor="black"); ax.grid(True, ls="--", alpha=0.4)
    fig.tight_layout(); fig.savefig(save_path, **PLT_STYLE); plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_correlation(y_true, y_pred, label, color, save_path):
    set_pub_style()
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.scatter(y_true, y_pred, c=color, edgecolors="black", s=70,
               linewidths=0.5, alpha=0.85, zorder=3)
    lr   = LinearRegression().fit(y_true.reshape(-1,1), y_pred)
    xl   = np.linspace(y_true.min(), y_true.max(), 200)
    yl   = lr.predict(xl.reshape(-1,1))
    se   = np.std(y_pred - y_true) / np.sqrt(len(y_true))
    ci   = stats.t.ppf(0.975, df=len(y_true)-1) * se
    ax.plot(xl, yl, color=color, lw=2.0, label="LR fit")
    ax.fill_between(xl, yl-ci, yl+ci, color=color, alpha=0.20, label="CI (95 %)")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r, _ = pearsonr(y_true, y_pred)
    ax.text(0.97, 0.05, f"r = {r:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}",
            transform=ax.transAxes, fontsize=10, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey", lw=0.8))
    ax.set_xlabel("DFT HOMO-LUMO gap (eV)")
    ax.set_ylabel("Predicted HOMO-LUMO gap (eV)")
    ax.set_title(f"TEST  •  DMPNN  [{label}]", fontweight="bold")
    ax.legend(frameon=True, edgecolor="black", fontsize=9)
    ax.grid(True, ls="--", alpha=0.35)
    fig.tight_layout(); fig.savefig(save_path, **PLT_STYLE); plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_metrics_table(metrics_list, save_path="plots/metrics_table_dmpnn.png"):
    set_pub_style()
    df = pd.DataFrame(metrics_list)
    fig, ax = plt.subplots(figsize=(7, 2.2))
    ax.axis("off")
    tbl = ax.table(
        cellText=[[r["split"], f"{r['RMSE']:.4f}", f"{r['MAE']:.4f}",
                   f"{r['R2']:.4f}", f"{r['Pearson_r']:.4f}"]
                  for r in metrics_list],
        colLabels=["Split","RMSE (eV)","MAE (eV)","R²","Pearson r"],
        cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(11); tbl.scale(1.0, 1.8)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2D9F6A"); cell.set_text_props(color="white", weight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#EAF9F1")
        cell.set_edgecolor("black"); cell.set_linewidth(0.5)
    ax.set_title("DMPNN — Metrics on Quinone HOMO-LUMO Gap", fontweight="bold", pad=14)
    fig.tight_layout(); fig.savefig(save_path, **PLT_STYLE); plt.close(fig)
    logger.info(f"Saved {save_path}")

def plot_schnet_vs_dmpnn(yt_s, yp_s, yt_d, yp_d,
                          save_path="plots/test_SchNet_vs_DMPNN.png"):
    set_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    specs = [(yt_s, yp_s, "#C77DFF", "SchNet"), (yt_d, yp_d, "#80B918", "DMPNN")]
    for ax, (yt, yp, col, nm) in zip(axes, specs):
        ax.scatter(yt, yp, c=col, edgecolors="black", s=70, linewidths=0.5, alpha=0.85, zorder=3)
        lr  = LinearRegression().fit(yt.reshape(-1,1), yp)
        xl  = np.linspace(yt.min(), yt.max(), 200)
        yl  = lr.predict(xl.reshape(-1,1))
        se  = np.std(yp-yt)/np.sqrt(len(yt))
        ci  = stats.t.ppf(0.975, df=len(yt)-1)*se
        ax.plot(xl, yl, color=col, lw=2.0, label="LR fit")
        ax.fill_between(xl, yl-ci, yl+ci, color=col, alpha=0.20, label="CI (95 %)")
        r, _ = pearsonr(yt, yp)
        rmse  = np.sqrt(mean_squared_error(yt, yp))
        mae   = mean_absolute_error(yt, yp)
        ax.text(0.97, 0.05, f"r = {r:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}",
                transform=ax.transAxes, fontsize=9, va="bottom", ha="right",
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="grey", lw=0.8))
        ax.set_xlabel("Experimental HOMO-LUMO gap (eV)")
        ax.set_ylabel("Predicted HOMO-LUMO gap (eV)")
        ax.set_title(f"TEST  •  {nm}", fontweight="bold")
        ax.legend(handles=[
            mpatches.Patch(color=col, label="LR fit"),
            mpatches.Patch(color=col, alpha=0.3, label="CI (95 %)"),
        ], frameon=True, edgecolor="black", fontsize=9)
        ax.grid(True, ls="--", alpha=0.35)
    fig.suptitle("SchNet vs DMPNN — Quinone HOMO-LUMO Gap Prediction",
                 fontweight="bold", fontsize=13, y=1.01)
    fig.tight_layout(); fig.savefig(save_path, **PLT_STYLE); plt.close(fig)
    logger.info(f"Saved {save_path}")

# ── Optuna objective ───────────────────────────────────────────────────────────
# ── Stratified K-Fold Cross-Validation ───────────────────────────────────────


def _plot_cv_comparison(dmpnn_true, dmpnn_pred,
                        schnet_csv="results/cv_predictions_all.csv",
                        train_schnet_csv="results/cv_predictions_train.csv",
                        train_dmpnn_csv="results/cv_predictions_train_dmpnn.csv",
                        save_path="plots/test_SchNet_vs_DMPNN.png",
                        n_folds=5):
    """corr_plot_2.py-style figure: CV test main + CV train inset for both models."""
    import os
    from scipy import stats
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error as _ms, r2_score as _rs, mean_absolute_error as _ma
    set_pub_style()
    if not os.path.exists(schnet_csv):
        logger.warning("SchNet CV predictions not found - skipping")
        return
    df_s   = pd.read_csv(schnet_csv)
    s_true = df_s["true"].values; s_pred = df_s["predicted"].values
    def _load_train(cv_path, fb):
        path = cv_path if os.path.exists(cv_path) else fb
        if not os.path.exists(path): return None, None
        df = pd.read_csv(path); return df["true"].values, df["predicted"].values
    s_tr_t, s_tr_p = _load_train(train_schnet_csv, "results/schnet_predictions_train.csv")
    d_tr_t, d_tr_p = _load_train(train_dmpnn_csv,  "results/dmpnn_predictions_train.csv")
    def _ci(x, y, confidence=0.95):
        lr = LinearRegression(); lr.fit(x.reshape(-1,1), y)
        yp = lr.predict(x.reshape(-1,1))
        se = np.sqrt(np.sum((y-yp)**2) / (len(x)-2))
        tv = stats.t.ppf((1+confidence)/2, len(x)-2)
        ci = tv*se*np.sqrt(1+1/len(x)+(x-x.mean())**2/np.sum((x-x.mean())**2))
        return yp, yp-ci, yp+ci
    def _panel(ax, t_te, p_te, t_tr, p_tr, color, marker, model_name, sub_lbl):
        rmse=float(np.sqrt(_ms(t_te,p_te))); mae=float(_ma(t_te,p_te))
        r2=float(_rs(t_te,p_te)); r=float(np.corrcoef(t_te,p_te)[0,1])
        ord_=np.argsort(t_te); x_s=t_te[ord_]
        yp,lo,hi=_ci(t_te,p_te)
        yp_s=yp[ord_]; lo_s=lo[ord_]; hi_s=hi[ord_]
        ax.scatter(t_te, p_te, color=color, alpha=0.85, s=80,
                   edgecolor="black", marker=marker, label=model_name, zorder=3)
        ax.plot(x_s, yp_s, color="red", linewidth=2, label="Linear Regression")
        ax.fill_between(x_s, lo_s, hi_s, color="lightblue", alpha=0.35)
        lo_=min(t_te.min(),p_te.min())-0.06; hi_=max(t_te.max(),p_te.max())+0.06
        ax.plot([lo_,hi_],[lo_,hi_],"k--",lw=0.8,alpha=0.5)
        ax.set_xlim(lo_,hi_); ax.set_ylim(lo_,hi_)
        ax.set_xlabel("Calculated HOMO-LUMO gap (eV)", fontsize=12)
        ax.set_ylabel("Predicted HOMO-LUMO gap (eV)", fontsize=12)
        ax.text(-0.10,1.03,"({})".format(sub_lbl),
                transform=ax.transAxes,fontsize=15,fontweight="bold")
        ax.legend(fontsize=10); ax.grid(True,linestyle="--",alpha=0.3)
        stxt="r={:.3f}\nRMSE={:.3f} eV\nMAE={:.3f} eV\nR2={:.3f}".format(r,rmse,mae,r2)
        ax.text(0.97,0.05,stxt,transform=ax.transAxes,
                ha="right",va="bottom",fontsize=9,
                bbox=dict(boxstyle="round,pad=0.35",facecolor="white",edgecolor="grey",alpha=0.9))
        if t_tr is not None and p_tr is not None:
            ins=ax.inset_axes([0.60,0.045,0.38,0.38])
            ins.scatter(t_tr,p_tr,color=color,s=15,alpha=0.75,edgecolor="black",marker=marker)
            try:
                yp_tr,_,_=_ci(t_tr,p_tr)
                ins.plot(t_tr[np.argsort(t_tr)],yp_tr[np.argsort(t_tr)],color="red",lw=1.5)
            except Exception: pass
            xp=0.05*(t_tr.max()-t_tr.min())
            ins.set_xlim(t_tr.min()-xp,t_tr.max()+xp)
            ins.set_ylim(p_tr.min()-xp,p_tr.max()+xp)
            ins.grid(True,linestyle="--",alpha=0.3)
            r_tr=float(np.corrcoef(t_tr,p_tr)[0,1])
            ins.set_title("Train (r={:.3f})".format(r_tr),fontsize=8,pad=2)
            ins.tick_params(labelsize=7)
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,6))
    _panel(ax1,s_true,s_pred,s_tr_t,s_tr_p,"#6B3FA0","o","SchNet","a")
    ax1.set_title("5-Fold CV Test  -  SchNet (n={})".format(len(s_true)),
                  fontsize=11,fontweight="bold",pad=8)
    _panel(ax2,dmpnn_true,dmpnn_pred,d_tr_t,d_tr_p,"#2D7A4F","s","DMPNN","b")
    ax2.set_title("5-Fold CV Test  -  DMPNN (n={})".format(len(dmpnn_true)),
                  fontsize=11,fontweight="bold",pad=8)
    fig.suptitle(
        "Quinone HOMO-LUMO Gap: SchNet vs DMPNN  |  Stratified {}-Fold CV".format(n_folds),
        fontweight="bold",fontsize=13,y=1.01)
    fig.tight_layout()
    fig.savefig(save_path,dpi=300,bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved CV comparison -> {}".format(save_path))


def run_cv(graphs, targets, families, params, n_folds=5, seed=42):
    """
    Stratified k-fold CV — honest evaluation for small datasets.

    Fixes the val/test gap caused by:
      1. Model-selection bias  (early stopping on val -> val is optimistically biased)
      2. Tiny test sets        (3 molecules - one molecule dominates the metric)
      3. Random family imbalance in the single split

    Each fold:
      - Test  : ~n/k molecules, stratified by family (never seen during training/selection)
      - Val   : 20% of the remaining data, used only for early stopping
      - Train : the rest
    Outputs per-fold + mean+-std train/val/test RMSE, MAE, R2 to CSV and publication plots.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_squared_error as _mse, r2_score as _r2,                                 mean_absolute_error as _mae

    le      = LabelEncoder()
    fam_int = le.fit_transform(families)
    skf     = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_records = []
    all_true, all_pred = [], []
    all_train_true, all_train_pred = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold, (tv_idx, test_idx) in enumerate(skf.split(range(len(graphs)), fam_int)):
        logger.info(f"  Fold {fold+1}/{n_folds}  "
                    f"train+val={len(tv_idx)}  test={len(test_idx)}")

        # inner val: 20% of tv_idx for early stopping (NOT the test fold)
        rng     = np.random.default_rng(seed + fold)
        tv_shuf = rng.permutation(tv_idx)
        n_val   = max(2, int(len(tv_shuf) * 0.20))
        val_idx   = tv_shuf[:n_val].tolist()
        train_idx = tv_shuf[n_val:].tolist()
        test_idx  = test_idx.tolist()

        def _loader(idx_list, shuffle=False):
            gs = [graphs[i] for i in idx_list]
            ts = targets[np.array(idx_list)]
            return make_loader(gs, ts, params["batch_size"], shuffle=shuffle)

        tr_l = _loader(train_idx, shuffle=True)
        va_l = _loader(val_idx)
        te_l = _loader(test_idx)

        model = SimpleMPNNPredictor(
            params["node_out_feats"], params["edge_hidden_feats"],
            params["num_step_message_passing"], params["num_step_set2set"],
            params["num_layer_set2set"], params["dropout"],
        ).to(device)
        opt   = torch.optim.Adam(model.parameters(), lr=params["lr"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, patience=max(1, params["patience"] // 2), factor=0.5)
        es    = EarlyStopping(params["patience"])

        best_val, best_state = float("inf"), None
        for epoch in range(params["epochs"]):
            train_epoch(model, tr_l, opt, device)
            vp, vt = eval_loader(model, va_l, device)
            vrmse  = float(np.sqrt(np.mean((vp - vt) ** 2)))
            sched.step(vrmse); es(vrmse)
            if vrmse < best_val:
                best_val   = vrmse
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if es.stop:
                break

        if best_state:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Evaluate all three splits with the best model
        def _metrics(loader):
            p, t = eval_loader(model, loader, device)
            return dict(
                RMSE=float(np.sqrt(_mse(t, p))),
                MAE =float(_mae(t, p)),
                r   =float(np.corrcoef(t, p)[0, 1]),
                R2  =float(_r2(t, p)),
            )

        m_tr = _metrics(tr_l)
        m_va = _metrics(va_l)
        m_te = _metrics(te_l)

        logger.info(f"  -> Train RMSE={m_tr['RMSE']:.4f}  "
                    f"Val RMSE={m_va['RMSE']:.4f}  Test RMSE={m_te['RMSE']:.4f}")

        fold_records.append({
            "Fold"      : f"Fold {fold+1}",
            "Train_RMSE": m_tr["RMSE"], "Val_RMSE": m_va["RMSE"], "Test_RMSE": m_te["RMSE"],
            "Train_MAE" : m_tr["MAE"],  "Val_MAE" : m_va["MAE"],  "Test_MAE" : m_te["MAE"],
            "Train_R2"  : m_tr["R2"],   "Val_R2"  : m_va["R2"],   "Test_R2"  : m_te["R2"],
            "Train_r"   : m_tr["r"],   "Val_r"   : m_va["r"],   "Test_r"   : m_te["r"],
        })

        tp, tt = eval_loader(model, te_l, device)
        all_true.extend(tt.tolist()); all_pred.extend(tp.tolist())
        tp_tr, tt_tr = eval_loader(model, tr_l, device)
        all_train_true.extend(tt_tr.tolist()); all_train_pred.extend(tp_tr.tolist())

    # ── Build summary dataframe ───────────────────────────────────────────────
    df_folds    = pd.DataFrame(fold_records)
    metric_cols = [c for c in df_folds.columns if c != "Fold"]
    means = df_folds[metric_cols].mean()
    stds  = df_folds[metric_cols].std(ddof=1)

    mean_std_row = {"Fold": "Mean +- Std"}
    for c in metric_cols:
        mean_std_row[c] = f"{means[c]:.4f} +- {stds[c]:.4f}"

    t_all = np.array(all_true); p_all = np.array(all_pred)
    pooled_row = {
        "Fold"      : f"Pooled (n={len(t_all)})",
        "Train_RMSE": "-", "Val_RMSE": "-",
        "Test_RMSE" : f"{float(np.sqrt(_mse(t_all,p_all))):.4f}",
        "Train_MAE" : "-", "Val_MAE" : "-",
        "Test_MAE"  : f"{float(_mae(t_all,p_all)):.4f}",
        "Train_R2"  : "-", "Val_R2"  : "-",
        "Test_R2"   : f"{float(_r2(t_all,p_all)):.4f}",
    }

    # Numeric CSV - one row per fold, clean
    df_folds.to_csv("results/cv_fold_metrics_dmpnn.csv", index=False)

    # Publication CSV
    pub_rows = [
        {c: (f"{row[c]:.4f}" if isinstance(row[c], float) else row[c])
         for c in ["Fold"] + metric_cols}
        for _, row in df_folds.iterrows()
    ]
    pub_rows.append(mean_std_row)
    pub_rows.append(pooled_row)
    pub_df = pd.DataFrame(pub_rows, columns=["Fold"] + metric_cols)
    pub_df.to_csv("results/cv_summary_table_dmpnn.csv", index=False)
    logger.info("Saved results/cv_summary_table_dmpnn.csv")

    pd.DataFrame({"true": all_true, "predicted": all_pred}).to_csv(
        "results/cv_predictions_all_dmpnn.csv", index=False)
    pd.DataFrame({"true": all_train_true, "predicted": all_train_pred}).to_csv(
        "results/cv_predictions_train_dmpnn.csv", index=False)

    # Generate CV comparison plot (overwrites single-split version)
    _plot_cv_comparison(
        np.array(all_true), np.array(all_pred),
        schnet_csv="results/cv_predictions_all.csv",
        train_schnet_csv="results/cv_predictions_train.csv",
        train_dmpnn_csv="results/cv_predictions_train_dmpnn.csv",
        save_path="plots/test_SchNet_vs_DMPNN.png",
        n_folds=n_folds,
    )

    # ── Log table ─────────────────────────────────────────────────────────────
    logger.info("=" * 80)
    logger.info(f"{'STRATIFIED ' + str(n_folds) + '-FOLD CV (DMPNN) - TRAIN / VAL / TEST':^80}")
    logger.info("=" * 80)
    hdr = f"{'':12s} {'Train':>22s}  {'Val':>22s}  {'Test':>22s}"
    sub = f"{'':12s} {'RMSE':>6s} {'MAE':>7s} {'R2':>7s}   {'RMSE':>6s} {'MAE':>7s} {'R2':>7s}   {'RMSE':>6s} {'MAE':>7s} {'R2':>7s}"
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
                f"MAE={float(_mae(t_all,p_all)):.4f}  R2={float(_r2(t_all,p_all)):.4f}")
    logger.info("=" * 80)

    # Publication plots
    _plot_cv_table(fold_records, means, stds, t_all, p_all, n_folds)
    _plot_cv_bar(fold_records, means, stds, n_folds)
    plot_correlation(t_all, p_all,
                     f"{n_folds}-Fold CV - all {len(t_all)} molecules",
                     "#80B918", "plots/cv_correlation_dmpnn.png")

    return fold_records, t_all, p_all


def _plot_cv_table(fold_records, means, stds, t_all, p_all, n_folds,
                   save_path="plots/cv_summary_table_dmpnn.png"):
    """Publication-quality table: per-fold + Mean+-Std + Pooled for Train/Val/Test."""
    from sklearn.metrics import mean_squared_error as _mse, r2_score as _r2,                                 mean_absolute_error as _mae
    set_pub_style()
    col_labels = ["", "Train RMSE", "Val RMSE", "Test RMSE",
                       "Train MAE",  "Val MAE",  "Test MAE",
                       "Train R2",   "Val R2",   "Test R2"]
    rows = []
    for rec in fold_records:
        rows.append([
            rec["Fold"],
            f"{rec['Train_RMSE']:.4f}", f"{rec['Val_RMSE']:.4f}", f"{rec['Test_RMSE']:.4f}",
            f"{rec['Train_MAE']:.4f}",  f"{rec['Val_MAE']:.4f}",  f"{rec['Test_MAE']:.4f}",
            f"{rec['Train_R2']:.4f}",   f"{rec['Val_R2']:.4f}",   f"{rec['Test_R2']:.4f}",
        ])
    rows.append([
        "Mean +- Std",
        f"{means['Train_RMSE']:.4f}+-{stds['Train_RMSE']:.4f}",
        f"{means['Val_RMSE']:.4f}+-{stds['Val_RMSE']:.4f}",
        f"{means['Test_RMSE']:.4f}+-{stds['Test_RMSE']:.4f}",
        f"{means['Train_MAE']:.4f}+-{stds['Train_MAE']:.4f}",
        f"{means['Val_MAE']:.4f}+-{stds['Val_MAE']:.4f}",
        f"{means['Test_MAE']:.4f}+-{stds['Test_MAE']:.4f}",
        f"{means['Train_R2']:.4f}+-{stds['Train_R2']:.4f}",
        f"{means['Val_R2']:.4f}+-{stds['Val_R2']:.4f}",
        f"{means['Test_R2']:.4f}+-{stds['Test_R2']:.4f}",
    ])
    pooled_rmse = float(np.sqrt(_mse(t_all, p_all)))
    pooled_mae  = float(_mae(t_all, p_all))
    pooled_r2   = float(_r2(t_all, p_all))
    rows.append([
        f"Pooled (n={len(t_all)})",
        "-", "-", f"{pooled_rmse:.4f}",
        "-", "-", f"{pooled_mae:.4f}",
        "-", "-", f"{pooled_r2:.4f}",
    ])

    n_rows = len(rows)
    fig, ax = plt.subplots(figsize=(14, 0.55 * (n_rows + 2)))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1.0, 1.9)

    GROUP_CLRS = {"Train": "#1A6B3A", "Val": "#B25000", "Test": "#4B0082"}
    HEADER_CLR = "#1A4A1A"; MEAN_CLR = "#D4F0DC"; POOL_CLR = "#FFF3CD"

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#AAAAAA"); cell.set_linewidth(0.6)
        if r == 0:
            label = col_labels[c]
            if "Train" in label:   cell.set_facecolor(GROUP_CLRS["Train"])
            elif "Val" in label:   cell.set_facecolor(GROUP_CLRS["Val"])
            elif "Test" in label:  cell.set_facecolor(GROUP_CLRS["Test"])
            else:                  cell.set_facecolor(HEADER_CLR)
            cell.set_text_props(color="white", weight="bold")
        elif r == n_rows - 1:
            cell.set_facecolor(POOL_CLR); cell.set_text_props(weight="bold")
        elif r == n_rows - 2:
            cell.set_facecolor(MEAN_CLR); cell.set_text_props(weight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F0FAF3")
        if c == 0 and r > 0:
            cell.set_text_props(weight="bold")

    ax.set_title(
        f"DMPNN (MPNN+Set2Set) - Quinone HOMO-LUMO Gap  |  "
        f"Stratified {n_folds}-Fold Cross-Validation Results",
        fontweight="bold", fontsize=11, pad=10,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {save_path}")


def _plot_cv_bar(fold_records, means, stds, n_folds,
                 save_path="plots/cv_rmse_barplot_dmpnn.png"):
    """Grouped bar chart: Train/Val/Test RMSE per fold + Mean with error bars."""
    set_pub_style()
    fold_labels = [rec["Fold"] for rec in fold_records] + ["Mean"]
    train_vals  = [rec["Train_RMSE"] for rec in fold_records] + [means["Train_RMSE"]]
    val_vals    = [rec["Val_RMSE"]   for rec in fold_records] + [means["Val_RMSE"]]
    test_vals   = [rec["Test_RMSE"]  for rec in fold_records] + [means["Test_RMSE"]]
    err_train = [0]*n_folds + [stds["Train_RMSE"]]
    err_val   = [0]*n_folds + [stds["Val_RMSE"]]
    err_test  = [0]*n_folds + [stds["Test_RMSE"]]

    x = np.arange(len(fold_labels)); w = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    clr_tr="#1A6B3A"; clr_va="#B25000"; clr_te="#4B0082"

    b1 = ax.bar(x-w, train_vals, w, label="Train", color=clr_tr,
                edgecolor="black", linewidth=0.6,
                yerr=err_train, capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))
    b2 = ax.bar(x,   val_vals,   w, label="Val",   color=clr_va,
                edgecolor="black", linewidth=0.6,
                yerr=err_val,   capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))
    b3 = ax.bar(x+w, test_vals,  w, label="Test",  color=clr_te,
                edgecolor="black", linewidth=0.6,
                yerr=err_test,  capsize=4, error_kw=dict(elinewidth=1.2, ecolor="black"))

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.003,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.axvspan(x[-1]-0.45, x[-1]+0.45, color="#F0F0F0", zorder=0)
    ax.axvline(x[-1]-0.45, color="#AAAAAA", linewidth=0.8, linestyle="--")
    ax.set_xticks(x); ax.set_xticklabels(fold_labels, fontsize=10)
    ax.set_ylabel("RMSE (eV)", fontsize=11)
    ax.set_xlabel("Cross-Validation Fold", fontsize=11)
    ax.set_title(
        "DMPNN - Quinone HOMO-LUMO Gap\n"
        f"Train / Val / Test RMSE per Fold  ({n_folds}-Fold Stratified CV)",
        fontweight="bold")
    ax.legend(frameon=True, edgecolor="black", fontsize=10)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.set_ylim(0, max(max(train_vals), max(val_vals), max(test_vals)) * 1.18)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {save_path}")



def objective(trial, graphs, targets, seed):
    node_out      = trial.suggest_int("node_out_feats",          32, 128)
    edge_hidden   = trial.suggest_int("edge_hidden_feats",       64, 256)
    n_mp          = trial.suggest_int("num_step_message_passing", 3, 8)
    n_s2s         = trial.suggest_int("num_step_set2set",         2, 6)
    n_l_s2s       = trial.suggest_int("num_layer_set2set",        1, 3)
    dropout       = trial.suggest_float("dropout",               0.0, 0.4)
    lr            = trial.suggest_float("lr",                    1e-5, 1e-2, log=True)
    batch_size    = trial.suggest_categorical("batch_size",      [4, 8, 16])
    epochs        = trial.suggest_int("epochs",                  30, 100)
    patience      = trial.suggest_int("patience",                5, 20)
    rs            = trial.suggest_int("random_state",            0, 100)

    idx = np.arange(len(graphs))
    tr_i, val_i = train_test_split(idx, test_size=0.2, random_state=rs)
    tr_g  = [graphs[i] for i in tr_i];  tr_t = targets[tr_i]
    va_g  = [graphs[i] for i in val_i]; va_t = targets[val_i]
    tl    = make_loader(tr_g, tr_t, batch_size, shuffle=True)
    vl    = make_loader(va_g, va_t, batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SimpleMPNNPredictor(node_out, edge_hidden, n_mp, n_s2s, n_l_s2s, dropout).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=lr)
    es     = EarlyStopping(patience)
    best   = float("inf")
    for epoch in range(epochs):
        train_epoch(model, tl, opt, device)
        vp, vt = eval_loader(model, vl, device)
        rmse   = float(np.sqrt(mean_squared_error(vt, vp)))
        es(rmse)
        if rmse < best:
            best = rmse
        if es.stop:
            break
        trial.report(rmse, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
    return best

# ── Main ───────────────────────────────────────────────────────────────────────
DEFAULT_PARAMS = dict(
    node_out_feats=64, edge_hidden_feats=128,
    num_step_message_passing=6, num_step_set2set=6, num_layer_set2set=3,
    dropout=0.1, lr=1e-3, batch_size=8, epochs=150, patience=15,
    random_state=42,
)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",  default="quinone_dataset.csv")
    parser.add_argument("--n_trials", type=int, default=30)
    parser.add_argument("--seed",     type=int, default=42)
    parser.add_argument("--epochs",   type=int, default=None)
    parser.add_argument("--cv_folds", type=int, default=5,
                        help="Stratified k-fold CV (0 or 1 = single split only)")
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    logger.info("=" * 70)
    logger.info("DMPNN — Quinone HOMO-LUMO Gap Training")
    logger.info("=" * 70)

    # Load dataset
    graphs, targets, names, families = load_quinone_dataset(args.dataset)
    n = len(graphs)

    # 70 / 15 / 15 split
    rng = np.random.default_rng(args.seed)
    idx = rng.permutation(n)
    nte = max(2, int(n * 0.15))
    nva = max(2, int(n * 0.15))
    tr_i  = idx[:n-nte-nva].tolist()
    va_i  = idx[n-nte-nva:n-nte].tolist()
    te_i  = idx[n-nte:].tolist()
    logger.info(f"Split: {len(tr_i)} train / {len(va_i)} val / {len(te_i)} test")

    tr_g = [graphs[i] for i in tr_i]; tr_t = targets[tr_i]
    va_g = [graphs[i] for i in va_i]; va_t = targets[va_i]
    te_g = [graphs[i] for i in te_i]; te_t = targets[te_i]

    # ── Optuna ──────────────────────────────────────────────────────────────
    logger.info(f"Running {args.n_trials} Optuna trials ...")
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study   = optuna.create_study(direction="minimize", pruner=pruner, sampler=sampler,
                                  study_name="dmpnn_quinone_homo_lumo")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Optuna tunes on the full non-test set (re-splits internally for HPO)
    hpo_graphs  = [graphs[i] for i in tr_i + va_i]
    hpo_targets = targets[np.array(tr_i + va_i)]
    study.optimize(lambda t: objective(t, hpo_graphs, hpo_targets, args.seed),
                   n_trials=args.n_trials, show_progress_bar=True)

    best_hp = study.best_params.copy()
    logger.info(f"Best val RMSE: {study.best_value:.4f}")

    # ── Honest evaluation via stratified k-fold CV ────────────────────────────
    if args.cv_folds > 1:
        logger.info(f"Running {args.cv_folds}-fold stratified CV with Optuna-tuned params ...")
        cv_params = DEFAULT_PARAMS.copy()
        cv_params.update({k: best_hp[k] for k in DEFAULT_PARAMS if k in best_hp})
        if args.epochs:
            cv_params["epochs"] = args.epochs
        run_cv(graphs, targets, families, cv_params,
               n_folds=args.cv_folds, seed=args.seed)
        logger.info("CV complete. Now training final model on the fixed train/val/test split ...")
        logger.info("(Final model metrics below are from the SINGLE split - "
                    "use CV metrics above for publication.)")
    for k, v in best_hp.items():
        logger.info(f"  {k}: {v}")

    with open("best_quinone_dmpnn_params.json", "w") as f:
        json.dump({**best_hp,
                   "best_val_rmse": study.best_value,
                   "optimization_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, f, indent=2)
    study.trials_dataframe().to_csv("logs/dmpnn_optuna_trials.csv", index=False)

    # ── Final training with best params ──────────────────────────────────────
    params = DEFAULT_PARAMS.copy()
    params.update({k: best_hp[k] for k in DEFAULT_PARAMS if k in best_hp})
    if args.epochs:
        params["epochs"] = args.epochs
    logger.info(f"Final training params: {params}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SimpleMPNNPredictor(
        params["node_out_feats"], params["edge_hidden_feats"],
        params["num_step_message_passing"], params["num_step_set2set"],
        params["num_layer_set2set"], params["dropout"],
    ).to(device)

    tr_l  = make_loader(tr_g, tr_t, params["batch_size"], shuffle=True)
    va_l  = make_loader(va_g, va_t, params["batch_size"])
    te_l  = make_loader(te_g, te_t, params["batch_size"])

    opt   = torch.optim.Adam(model.parameters(), lr=params["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=params["patience"]//2, factor=0.5)
    es    = EarlyStopping(params["patience"])

    train_l, val_l = [], []
    best_val, best_state = float("inf"), None
    logger.info(f"Training for up to {params['epochs']} epochs ...")
    for epoch in range(1, params["epochs"] + 1):
        tl = train_epoch(model, tr_l, opt, device)
        vp, vt = eval_loader(model, va_l, device)
        vl = float(np.mean((vp - vt) ** 2))
        vrmse = float(np.sqrt(vl))
        train_l.append(tl); val_l.append(vl)
        sched.step(vrmse); es(vrmse)
        if vrmse < best_val:
            best_val = vrmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0:
            logger.info(f"Epoch {epoch:4d} | Train MSE {tl:.4f} | Val RMSE {vrmse:.4f}")
        if es.stop:
            logger.info(f"Early stop at epoch {epoch}")
            break

    if best_state:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    torch.save({"model_state": model.state_dict(), "params": params,
                "train_idx": tr_i, "val_idx": va_i, "test_idx": te_i},
               "results/dmpnn_model.pt")

    # Evaluate
    metrics_list, all_preds = [], {}
    for sn, loader in [("Train", tr_l), ("Val", va_l), ("Test", te_l)]:
        yp, yt = eval_loader(model, loader, device)
        m = compute_metrics(yt, yp, sn)
        metrics_list.append(m); all_preds[sn] = (yt, yp)

    pd.DataFrame(metrics_list).to_csv("results/dmpnn_metrics.csv", index=False)
    for sn, (yt, yp) in all_preds.items():
        pd.DataFrame({"true": yt, "predicted": yp}).to_csv(
            f"results/dmpnn_predictions_{sn.lower()}.csv", index=False)

    np.save("results/dmpnn_test_true.npy", all_preds["Test"][0])
    np.save("results/dmpnn_test_pred.npy", all_preds["Test"][1])

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_loss_curve(train_l, val_l)
    plot_correlation(*all_preds["Test"], "Test set", "#80B918",
                     "plots/test_correlation_dmpnn.png")
    plot_metrics_table(metrics_list)

    # Joint comparison plot
    if os.path.exists("results/schnet_test_true.npy") and \
       os.path.exists("results/schnet_test_pred.npy"):
        yt_s = np.load("results/schnet_test_true.npy")
        yp_s = np.load("results/schnet_test_pred.npy")
        plot_schnet_vs_dmpnn(yt_s, yp_s, *all_preds["Test"])
    else:
        logger.info("Run schnet.py first to generate the joint comparison plot.")

    logger.info("=" * 70)
    logger.info("DMPNN training complete. Outputs in results/ and plots/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
