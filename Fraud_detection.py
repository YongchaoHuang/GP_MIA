# -*- coding: utf-8 -*-
"""GP-MIA-Fraud Detection.ipynb
"""

pip install gpytorch openml xgboost seaborn torch

# ==== GP-MIA on Credit Card Fraud (XGBoost) ====

import os, random, numpy as np, pandas as pd
from dataclasses import dataclass
from typing import Tuple, List
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, classification_report, confusion_matrix
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Repro
random.seed(42); np.random.seed(42)

@dataclass
class Cfg:
    label_col: str = "Class"
    # Balanced working set: all positives + equal number of negatives
    test_size: float = 0.2      # split of balanced working set
    valid_size: float = 0.25    # of train portion (train -> train/valid)
    # XGBoost
    xgb_max_depth: int = 5
    xgb_eta: float = 0.1
    xgb_subsample: float = 0.9
    xgb_colsample_bytree: float = 0.9
    xgb_n_estimators: int = 250
    tree_method: str = "hist"
    # GP-MIA dataset-level batches
    batch_size: int = 128       # samples per dataset "D" for features
    n_member_batches: int = 80
    n_nonmember_batches: int = 80
    n_val_member_batches: int = 40
    n_val_nonmember_batches: int = 40
    # Tiny warm-start to measure prediction-shift (extra trees)
    finetune_extra_rounds: int = 10
    # Output
    out_dir: str = "figs/fraud_mia"

cfg = Cfg()
os.makedirs(cfg.out_dir, exist_ok=True)

# -------------------------
# Load & downsample dataset
# -------------------------
def load_creditcard() -> pd.DataFrame:
    print("Downloading dataset from OpenML: 'creditcard' …")
    ds = fetch_openml(name="creditcard", version=1, as_frame=True)
    df = ds.frame.copy()
    if 'Class' not in df.columns:
        target_name = ds.target if isinstance(ds.target, str) else df.columns[-1]
        df = df.rename(columns={target_name: 'Class'})
    df['Class'] = df['Class'].astype(int)
    # Drop any non-numeric (shouldn't exist here)
    for c in list(df.columns):
        if c != 'Class' and not np.issubdtype(df[c].dtype, np.number):
            df.drop(columns=[c], inplace=True)
    return df

df = load_creditcard()
print("Data shape:", df.shape)
print("Positives:", int(df['Class'].sum()), "Negatives:", int((1-df['Class']).sum()))

# Build a balanced working set: all positives + equal number of negatives
pos_df = df[df[cfg.label_col] == 1]
neg_df = df[df[cfg.label_col] == 0].sample(n=len(pos_df), random_state=42, replace=False)
work_df = pd.concat([pos_df, neg_df], axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)
print("Balanced working set:", work_df.shape, " (pos,neg) =",
      (int(work_df[cfg.label_col].sum()), int((1-work_df[cfg.label_col]).sum())))

# ---------------------
# Train/valid/test split
# ---------------------
temp_df, test_df = train_test_split(
    work_df, test_size=cfg.test_size, stratify=work_df[cfg.label_col], random_state=42
)
train_df, valid_df = train_test_split(
    temp_df, test_size=cfg.valid_size, stratify=temp_df[cfg.label_col], random_state=42
)
print(f"Split sizes: train={len(train_df)}, valid={len(valid_df)}, test={len(test_df)}")

# ----------------
# Train XGBoost clf
# ----------------
def train_xgb(train_df: pd.DataFrame, valid_df: pd.DataFrame, cfg: Cfg):
    X_tr = train_df.drop(columns=[cfg.label_col]).values
    y_tr = train_df[cfg.label_col].values.astype(int)
    X_va = valid_df.drop(columns=[cfg.label_col]).values
    y_va = valid_df[cfg.label_col].values.astype(int)

    # Balanced working set -> spw ~ 1.0, but keep general form
    pos = float(y_tr.sum()); neg = float(len(y_tr) - y_tr.sum())
    spw = (neg / max(1.0, pos))

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        max_depth=cfg.xgb_max_depth,
        eta=cfg.xgb_eta,
        subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample_bytree,
        n_estimators=cfg.xgb_n_estimators,
        tree_method=cfg.tree_method,
        random_state=42,
        scale_pos_weight=spw,
        n_jobs=-1
    )
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model

print("Training XGBoost…")
xgb_model = train_xgb(train_df, valid_df, cfg)

# ---------------------------
# Utilities for feature build
# ---------------------------
scaler_X = StandardScaler().fit(train_df.drop(columns=[cfg.label_col]).values)

def clip01(p, eps=1e-6):
    return np.clip(p, eps, 1.0 - eps)

def probs_logits_entropy(model, Xs):
    proba = model.predict_proba(Xs)[:, 1]
    p = clip01(proba)
    logits = np.log(p/(1-p))
    ent = -(p*np.log(p) + (1-p)*np.log(1-p))
    return p, logits, ent

def dataset_stats(Xs):
    # summarize dataset mean/var as single scalars (same spirit as your TODO)
    mean_feat = Xs.mean(axis=0)
    var_feat  = Xs.var(axis=0)
    mean_stat = np.mean(np.abs(mean_feat))  # mean |mean|
    var_stat  = np.mean(var_feat)           # mean variance
    return mean_stat, var_stat

def compute_dataset_features(model, X, y, finetune_extra_rounds=10):
    """
    Common GP-MIA features at the dataset level (no sensitivity features):
      1) accuracy on D
      2) average entropy on D
      3) perturbation magnitude: mean absolute logit shift on D after tiny warm-start
      4) mean |feature mean| on standardized inputs
      5) mean feature variance on standardized inputs
    """
    # Standardize inputs for stats and stable logits
    Xs = scaler_X.transform(X)

    # Base predictions
    p0, logit0, ent = probs_logits_entropy(model, Xs)
    acc = (p0 >= 0.5).astype(int) == y
    acc_mean = float(acc.mean())
    ent_mean = float(ent.mean())

    # Dataset stats
    mean_stat, var_stat = dataset_stats(Xs)

    # Tiny warm-start: add a few trees trained on this dataset
    if finetune_extra_rounds > 0:
        booster = model.get_booster()
        new_estimators = model.get_params().get('n_estimators', cfg.xgb_n_estimators) + finetune_extra_rounds
        model_ft = xgb.XGBClassifier(**{**model.get_params(), 'n_estimators': new_estimators})
        model_ft.fit(Xs, y, xgb_model=booster, verbose=False)
        _, logit1, _ = probs_logits_entropy(model_ft, Xs)
        shift = float(np.mean(np.abs(logit1 - logit0)))
    else:
        shift = 0.0

    # Feature vector
    return np.array([acc_mean, ent_mean, shift, mean_stat, var_stat], dtype=np.float64)

# ---------------------------------------------
# Build member & non-member dataset-batch lists
# ---------------------------------------------
def make_balanced_batches(df_source: pd.DataFrame, n_batches: int, batch_size: int, label_col: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build balanced mini-datasets (each contains both classes) to avoid degenerate batches."""
    df_pos = df_source[df_source[label_col] == 1]
    df_neg = df_source[df_source[label_col] == 0]
    # Ensure we can sample
    k_pos = max(1, batch_size // 2)
    k_neg = batch_size - k_pos
    batches = []
    for _ in range(n_batches):
        pos_s = df_pos.sample(n=min(k_pos, len(df_pos)), replace=(len(df_pos) < k_pos), random_state=np.random.randint(10**6))
        neg_s = df_neg.sample(n=min(k_neg, len(df_neg)), replace=(len(df_neg) < k_neg), random_state=np.random.randint(10**6))
        batch = pd.concat([pos_s, neg_s], axis=0).sample(frac=1.0, random_state=np.random.randint(10**6))
        X = batch.drop(columns=[label_col]).values
        y = batch[label_col].values.astype(int)
        batches.append((X, y))
    return batches

member_batches_tr = make_balanced_batches(train_df, cfg.n_member_batches, cfg.batch_size, cfg.label_col)
nonmember_batches_tr = make_balanced_batches(test_df,  cfg.n_nonmember_batches, cfg.batch_size, cfg.label_col)

member_batches_va = make_balanced_batches(valid_df, cfg.n_val_member_batches, cfg.batch_size, cfg.label_col)
nonmember_batches_va = make_balanced_batches(test_df,  cfg.n_val_nonmember_batches, cfg.batch_size, cfg.label_col)

# -----------------------
# Extract GP-MIA features
# -----------------------
def extract_feature_matrix(batches: List[Tuple[np.ndarray, np.ndarray]]):
    feats = []
    for Xb, yb in batches:
        feats.append(compute_dataset_features(xgb_model, Xb, yb, finetune_extra_rounds=cfg.finetune_extra_rounds))
    return np.vstack(feats)

print("Extracting features …")
X_mem_tr  = extract_feature_matrix(member_batches_tr)
X_non_tr  = extract_feature_matrix(nonmember_batches_tr)
X_mem_va  = extract_feature_matrix(member_batches_va)
X_non_va  = extract_feature_matrix(nonmember_batches_va)

y_mem_tr = np.ones(X_mem_tr.shape[0], dtype=int)
y_non_tr = np.zeros(X_non_tr.shape[0], dtype=int)
y_mem_va = np.ones(X_mem_va.shape[0], dtype=int)
y_non_va = np.zeros(X_non_va.shape[0], dtype=int)

X_tr = np.vstack([X_mem_tr, X_non_tr])
y_tr = np.concatenate([y_mem_tr, y_non_tr])

X_va = np.vstack([X_mem_va, X_non_va])
y_va = np.concatenate([y_mem_va, y_non_va])

# Standardize GP features
feat_scaler = StandardScaler().fit(X_tr)
X_tr_std = feat_scaler.transform(X_tr)
X_va_std = feat_scaler.transform(X_va)

# -------------
# GP classifier
# -------------
kernel = 1.0 * RBF(length_scale=np.ones(X_tr_std.shape[1])) + WhiteKernel(noise_level=1e-3)
gpc = GaussianProcessClassifier(kernel=kernel, random_state=42, max_iter_predict=200)

print("Training GP classifier …")
gpc.fit(X_tr_std, y_tr)

# -----------
# Evaluation
# -----------
prob_va = gpc.predict_proba(X_va_std)[:, 1]
auroc = roc_auc_score(y_va, prob_va)
aupr  = average_precision_score(y_va, prob_va)
fpr, tpr, thr = roc_curve(y_va, prob_va)
i1 = np.searchsorted(fpr, 0.01, side="right") - 1
tpr_at_1 = tpr[i1] if i1 >= 0 else 0.0

print(f"Validation AUROC: {auroc:.4f}")
print(f"Validation AUPR : {aupr:.4f}")
print(f"TPR @ FPR 1%    : {tpr_at_1:.4f}")

pred05 = (prob_va >= 0.5).astype(int)
print("\n=== Confusion Matrix @ 0.5 ===")
cm = confusion_matrix(y_va, pred05)
print(cm)
print(classification_report(y_va, pred05, digits=4))

# ----------
# Visuals
# ----------
# (1.1) GP prob distribution
plt.figure(figsize=(6,4))
plt.hist(prob_va[y_va==1], bins=20, alpha=0.6, label="Members")
plt.hist(prob_va[y_va==0], bins=20, alpha=0.6, label="Non-members")
plt.xlabel("GP membership probability")
plt.ylabel("Count")
plt.title("Distribution of GP predictions (validation)")
plt.legend()
p1 = os.path.join(cfg.out_dir, "gp_pred_distribution.png")
plt.tight_layout(); plt.savefig(p1, dpi=160); plt.show()
print("Saved:", p1)

# (1.2) GP prob distribution with KDE (validation set)
plt.figure(figsize=(6, 4))
colors = sns.color_palette("husl", 2)  # Two groups: members vs non-members
# Members
sns.kdeplot(prob_va[y_va == 1], shade=True, color=colors[0], label="Members")
mean_mem = np.mean(prob_va[y_va == 1])
plt.axvline(mean_mem, color=colors[0], linestyle="--", alpha=0.7)
plt.text(mean_mem, plt.ylim()[1] * 0.9, f"{mean_mem:.2f}",
         color=colors[0], ha="center", va="top", fontsize=8)
# Non-members
sns.kdeplot(prob_va[y_va == 0], shade=True, color=colors[1], label="Non-members")
mean_non = np.mean(prob_va[y_va == 0])
plt.axvline(mean_non, color=colors[1], linestyle="--", alpha=0.7)
plt.text(mean_non, plt.ylim()[1] * 0.8, f"{mean_non:.2f}",
         color=colors[1], ha="center", va="top", fontsize=8)
plt.xlabel("Membership Probability")
plt.ylabel("Density")
plt.title("Distribution of Predicted Membership Probabilities (validation)")
plt.legend(loc="upper center")
plt.xlim(0, 1)
plt.tight_layout()
p1 = os.path.join(cfg.out_dir, "gp_pred_distribution.png")
plt.savefig(p1, dpi=160)
plt.show()
print("Saved:", p1)

# (2) PCA of GP features (validation)
pca = PCA(n_components=2, random_state=42)
X_va_2d = pca.fit_transform(X_va_std)
plt.figure(figsize=(5,4))
plt.scatter(X_va_2d[y_va==1,0], X_va_2d[y_va==1,1], s=16, alpha=0.75, label="Members")
plt.scatter(X_va_2d[y_va==0,0], X_va_2d[y_va==0,1], s=16, alpha=0.75, label="Non-members")
plt.xlabel("PC1"); plt.ylabel("PC2")
plt.title("Validation GP feature space (PCA)")
plt.legend()
p2 = os.path.join(cfg.out_dir, "gp_feature_pca.png")
plt.tight_layout(); plt.savefig(p2, dpi=160); plt.show()
print("Saved:", p2)
