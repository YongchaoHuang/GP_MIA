# -*- coding: utf-8 -*-
"""GP-MIA-LM.ipynb
"""

import math, random, os, numpy as np, torch
from dataclasses import dataclass
from typing import List
from datasets import load_dataset
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, get_cosine_schedule_with_warmup
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

# ------------------------
# Configuration (defaults)
# ------------------------
@dataclass
class Cfg:
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.1
    batch_size: int = 32
    train_steps: int = 300
    warmup_steps: int = 60
    lr: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    train_size: int = 30000
    valid_size: int = 10000
    test_size: int  = 10000
    seq_len: int = 128
    n_members: int = 800
    n_nonmembers: int = 800
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

cfg = Cfg()

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

set_seed(cfg.seed)

# ------------------------
# Data preparation
# ------------------------
def chunk_tokens(tok_ids: List[int], seq_len: int):
    n = (len(tok_ids) // seq_len) * seq_len
    tok_ids = tok_ids[:n]
    return [tok_ids[i:i+seq_len] for i in range(0, n, seq_len)]

def prepare_data(cfg: Cfg, tok):
    ds = load_dataset(cfg.dataset_name, cfg.dataset_config)
    def tok_concat(name, max_tokens):
        text = "\n\n".join(ds[name]["text"])
        ids = tok(text, add_special_tokens=False)["input_ids"][:max_tokens]
        return chunk_tokens(ids, cfg.seq_len)
    return tok_concat("train", cfg.train_size), tok_concat("validation", cfg.valid_size), tok_concat("test", cfg.test_size)

class SeqDS(torch.utils.data.Dataset):
    def __init__(self, chunks): self.chunks = chunks
    def __len__(self): return len(self.chunks)
    def __getitem__(self, i): return torch.tensor(self.chunks[i], dtype=torch.long)

tok = AutoTokenizer.from_pretrained("gpt2")
if tok.pad_token_id is None: tok.pad_token = tok.eos_token

train_chunks, valid_chunks, test_chunks = prepare_data(cfg, tok)
coll = lambda b: (torch.stack(b)[:, :-1], torch.stack(b)[:, 1:])
tr_loader = DataLoader(SeqDS(train_chunks), batch_size=cfg.batch_size, shuffle=True, drop_last=True, collate_fn=coll)
va_loader = DataLoader(SeqDS(valid_chunks), batch_size=cfg.batch_size, shuffle=False, drop_last=True, collate_fn=coll)
te_loader = DataLoader(SeqDS(test_chunks),  batch_size=cfg.batch_size, shuffle=False, drop_last=True, collate_fn=coll)

# ------------------------
# Model building
# ------------------------
def build_model(cfg: Cfg, tok):
    cfg_hf = GPT2Config(
        vocab_size=tok.vocab_size, n_positions=cfg.seq_len, n_ctx=cfg.seq_len, n_embd=cfg.n_embd,
        n_layer=cfg.n_layer, n_head=cfg.n_head, resid_pdrop=cfg.dropout, embd_pdrop=cfg.dropout,
        attn_pdrop=cfg.dropout, bos_token_id=tok.bos_token_id or 0, eos_token_id=tok.eos_token_id or 0)
    return GPT2LMHeadModel(cfg_hf)

model = build_model(cfg, tok).to(cfg.device)

def eval_lm(cfg: Cfg, model, loader):
    device = cfg.device; model.eval(); losses = []
    with torch.no_grad():
        for (inp, tgt) in loader:
            out = model(input_ids=inp.to(device), labels=tgt.to(device)); losses.append(out.loss.item())
    return float(np.mean(losses))

def train_lm(cfg: Cfg, model, tr_loader, va_loader):
    device = cfg.device; model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = get_cosine_schedule_with_warmup(opt, cfg.warmup_steps, cfg.train_steps)
    best = 1e9; steps = 0
    while steps < cfg.train_steps:
        for (inp, tgt) in tr_loader:
            model.train()
            inp, tgt = inp.to(device), tgt.to(device)
            out = model(input_ids=inp, labels=tgt)
            loss = out.loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step(); sch.step(); steps += 1
            if steps % 100 == 0:
                vl = eval_lm(cfg, model, va_loader)
                if vl < best: best = vl; torch.save(model.state_dict(), "tiny_lm_lite.pt")
                print(f"step {steps}/{cfg.train_steps}  train {loss.item():.3f}  val {vl:.3f}")
            if steps >= cfg.train_steps: break
    model.load_state_dict(torch.load("tiny_lm_lite.pt", map_location=device)); return model

model = train_lm(cfg, model, tr_loader, va_loader)

# ------------------------
# Feature extraction
# ------------------------
@torch.no_grad()
def seq_stats(cfg: Cfg, model, inp, tgt):
    device = cfg.device; model.eval()
    out = model(input_ids=inp.to(device), labels=tgt.to(device))
    logits = out.logits; log_probs = logits.log_softmax(-1)
    true_lp = log_probs.gather(-1, tgt.to(device).unsqueeze(-1)).squeeze(-1)
    nll = -true_lp.mean(1); ppl = nll.exp()
    probs = log_probs.exp(); ent = -(probs * log_probs).sum(-1).mean(1)
    max_other = logits.clone(); max_other.scatter_(-1, tgt.to(device).unsqueeze(-1), float("-inf"))
    max_other, _ = max_other.max(-1)
    logit_true = logits.gather(-1, tgt.to(device).unsqueeze(-1)).squeeze(-1)
    margin = (logit_true - max_other).mean(1)
    return nll.cpu().numpy(), ent.cpu().numpy(), margin.cpu().numpy(), ppl.cpu().numpy()

def grad_norm_lastlayer(cfg: Cfg, model, inp, tgt):
    device = cfg.device; model.eval()
    B = inp.size(0); vals = []
    for i in range(B):
        model.zero_grad(set_to_none=True)
        out = model(input_ids=inp[i:i+1].to(device), labels=tgt[i:i+1].to(device))
        loss = out.loss; loss.backward()
        gw = model.transformer.ln_f.weight.grad; gb = model.transformer.ln_f.bias.grad
        g2 = 0.0
        if gw is not None: g2 += (gw.detach()**2).sum().item()
        if gb is not None: g2 += (gb.detach()**2).sum().item()
        vals.append(math.sqrt(g2))
        model.zero_grad(set_to_none=True)
    return np.array(vals, dtype=np.float32)

def collect_pairs(loader, N):
    Xs, Ys = [], []
    for (inp, tgt) in loader:
        Xs.append(inp); Ys.append(tgt)
        if sum(x.size(0) for x in Xs) >= N: break
    X = torch.cat(Xs, 0)[:N]; Y = torch.cat(Ys, 0)[:N]
    return X, Y

mem_X, mem_Y = collect_pairs(tr_loader, cfg.n_members)
non_X, non_Y = collect_pairs(te_loader, cfg.n_nonmembers)

def extract_features(X, Y):
    feats = []; B = cfg.batch_size
    for i in range(0, X.size(0), B):
        inp, tgt = X[i:i+B], Y[i:i+B]
        if inp.size(0) < B: break
        nll, ent, margin, ppl = seq_stats(cfg, model, inp, tgt)
        gnorm = grad_norm_lastlayer(cfg, model, inp, tgt)
        for j in range(inp.size(0)):
            feats.append([float(nll[j]), float(ent[j]), float(margin[j]), float(ppl[j]), float(gnorm[j])])
    return np.array(feats, dtype=np.float32)

print("Extracting features (members)...")
X_mem = extract_features(mem_X, mem_Y)
print("Extracting features (non-members)...")
X_non = extract_features(non_X, non_Y)

# ------------------------
# GP training
# ------------------------
y_mem = np.ones(X_mem.shape[0], dtype=int); y_non = np.zeros(X_non.shape[0], dtype=int)
X_all = np.vstack([X_mem, X_non]); y_all = np.concatenate([y_mem, y_non])

scaler = StandardScaler(); X_all_std = scaler.fit_transform(X_all)
idx = np.arange(X_all_std.shape[0]); np.random.shuffle(idx)
split = int(0.8 * len(idx)); tr_idx, va_idx = idx[:split], idx[split:]
X_tr, y_tr = X_all_std[tr_idx], y_all[tr_idx]; X_va, y_va = X_all_std[va_idx], y_all[va_idx]

kernel = 1.0 * RBF(length_scale=np.ones(X_tr.shape[1])) + WhiteKernel(noise_level=1e-3)
gpc = GaussianProcessClassifier(kernel=kernel, random_state=cfg.seed, max_iter_predict=150)
gpc.fit(X_tr, y_tr)

prob_va = gpc.predict_proba(X_va)[:,1]
auroc = roc_auc_score(y_va, prob_va); aupr = average_precision_score(y_va, prob_va)
fpr, tpr, thr = roc_curve(y_va, prob_va); i1 = np.searchsorted(fpr, 0.01, side="right") - 1
tpr_at_1 = tpr[i1] if i1 >= 0 else 0.0
print(f"Validation AUROC: {auroc:.4f}\nValidation AUPR : {aupr:.4f}\nTPR @ FPR 1%    : {tpr_at_1:.4f}")
print("Done.")

from sklearn.metrics import confusion_matrix, classification_report, precision_recall_curve
import numpy as np
import matplotlib.pyplot as plt

# --- pick thresholds ---
# 1) default 0.5
thr_default = 0.5

# 2) threshold that achieves FPR <= 1%
#    (we already computed i1 earlier)
thr_fpr1 = thr[i1] if i1 >= 0 else 1.0  # fallback to 1.0 (predict all non-member) if something odd

# 3) Youden's J (maximize TPR - FPR)
j_idx = np.argmax(tpr - fpr)
thr_j = thr[j_idx]

def report_at_threshold(name, th):
    y_hat = (prob_va >= th).astype(int)
    cm = confusion_matrix(y_va, y_hat, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()
    print(f"\n=== Confusion Matrix @ {name} (threshold={th:.4f}) ===")
    print(cm)
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(classification_report(y_va, y_hat, target_names=["non-member","member"], digits=4))

report_at_threshold("Default 0.5", thr_default)
report_at_threshold("FPR<=1%", thr_fpr1)
report_at_threshold("Youden J", thr_j)

# --- Plot 1: Histogram of predicted membership probabilities ---
plt.figure(figsize=(6.0, 4.0))
plt.hist(prob_va[y_va==1], bins=30, alpha=0.6, density=True, label="member")
plt.hist(prob_va[y_va==0], bins=30, alpha=0.6, density=True, label="non-member")
plt.xlabel("Predicted membership probability")
plt.ylabel("Density")
plt.title("Distribution of GP predictions")
plt.legend()
plt.tight_layout()
plt.show()

# --- Plot 2: ROC curve ---
plt.figure(figsize=(5.2, 4.2))
plt.plot(fpr, tpr, lw=2, label=f"ROC (AUROC={auroc:.3f})")
plt.plot([0,1], [0,1], 'k--', lw=1)
# mark FPR=1% point
if i1 >= 0:
    plt.scatter([fpr[i1]], [tpr[i1]], s=40, label=f"TPR@1%FPR={tpr[i1]:.3f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC curve")
plt.legend()
plt.tight_layout()
plt.show()

# --- Plot 3: Precision–Recall curve ---
prec, rec, thr_pr = precision_recall_curve(y_va, prob_va)
plt.figure(figsize=(5.2, 4.2))
plt.plot(rec, prec, lw=2, label=f"PR (AUPR={aupr:.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall curve")
plt.legend()
plt.tight_layout()
plt.show()

# === 2D feature-space visualization (PCA on validation set) ===
# Assumes these already exist from your previous cell:
#   X_tr, y_tr, X_va, y_va  (train/validation split of standardized features)

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Fit PCA on training features (avoid peeking at validation), then transform both
pca = PCA(n_components=2, random_state=42)
pca.fit(X_tr)
Z_tr = pca.transform(X_tr)
Z_va = pca.transform(X_va)

# Plot VALIDATION set only (this is what you evaluated on)
plt.figure(figsize=(6.2, 5.2))
mask_mem = (y_va == 1)
mask_non = (y_va == 0)

plt.scatter(Z_va[mask_non, 0], Z_va[mask_non, 1], s=24, alpha=0.75, label="non-member", edgecolor='none')
plt.scatter(Z_va[mask_mem, 0], Z_va[mask_mem, 1], s=24, alpha=0.75, label="member", edgecolor='none')

evr = pca.explained_variance_ratio_
plt.xlabel(f"PC1 ({evr[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
plt.title("Validation feature space (PCA)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
plt.savefig("feature_space_pca_validation.png", dpi=200)
plt.show()

print("Saved: feature_space_pca_validation.png")
