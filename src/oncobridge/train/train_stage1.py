"""Train OncoBridge-CMT on TCGA pan-cancer classification (Stage 1,
Section 2.5 of the paper).

Usage:
    python -m oncobridge.train.train_stage1 --config configs/stage1.yaml
"""

from __future__ import annotations

import argparse
import copy
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from oncobridge.data.datasets import MultiOmicsDataset
from oncobridge.models.backbone import OncoBridgeCMT

MODALITIES = ("mrna", "cnv", "mut", "meth")
SCALER_TYPE = {"mrna": "standard", "cnv": "maxabs", "mut": "none", "meth": "none"}


def select_and_scale_genes(X_full, split_indices, coverage: float, max_k: int, scaler_type: str):
    """Variance-based auto-k gene selection, fit on the training split only.

    Genes are ranked by training-set variance; k is the minimum count
    whose cumulative variance covers `coverage` of the total (capped at
    `max_k`). Each modality is then scaled according to its own
    statistics: standardized for mRNA, max-abs scaled for CNV (which
    preserves the diploid zero), and left unscaled for the already
    bounded mutation and methylation layers.
    """
    tr_idx, vl_idx, te_idx = split_indices
    X_tr_raw, X_vl_raw = X_full[tr_idx], X_full[vl_idx]
    X_te_raw = X_full[te_idx] if te_idx is not None else None

    variances = VarianceThreshold(threshold=0.0).fit(X_tr_raw).variances_
    sorted_var = np.sort(variances)[::-1]
    cumsum = np.cumsum(sorted_var)
    auto_k = int(np.searchsorted(cumsum, coverage * sorted_var.sum())) + 1
    k = min(auto_k, max_k)

    top_idx = np.argsort(variances)[::-1][:k]
    X_tr, X_vl = X_tr_raw[:, top_idx], X_vl_raw[:, top_idx]
    X_te = X_te_raw[:, top_idx] if X_te_raw is not None else None

    if scaler_type == "standard":
        scaler = StandardScaler()
    elif scaler_type == "maxabs":
        scaler = MaxAbsScaler()
    else:
        scaler = None

    if scaler is not None:
        X_tr = scaler.fit_transform(X_tr).astype(np.float32)
        X_vl = scaler.transform(X_vl).astype(np.float32)
        X_te = scaler.transform(X_te).astype(np.float32) if X_te is not None else None
    else:
        X_tr, X_vl = X_tr.astype(np.float32), X_vl.astype(np.float32)
        X_te = X_te.astype(np.float32) if X_te is not None else None

    return X_tr, X_vl, X_te, k


def mixup(mrna, cnv, mut, meth, labels, alpha: float, device):
    """Mixup across all four modalities with a single shared blend weight
    (Equation 15), applied to half of training batches."""
    dist = torch.distributions.Beta(torch.tensor(alpha, device=device), torch.tensor(alpha, device=device))
    lam = dist.sample().item()
    perm = torch.randperm(labels.size(0), device=device)
    return (
        lam * mrna + (1 - lam) * mrna[perm],
        lam * cnv + (1 - lam) * cnv[perm],
        lam * mut + (1 - lam) * mut[perm],
        lam * meth + (1 - lam) * meth[perm],
        labels, labels[perm], lam,
    )


def run_epoch(model, loader, criterion, optimizer, amp_scaler, cfg, device, is_train, scheduler=None):
    model.train() if is_train else model.eval()
    total_loss = total_correct = total_n = 0
    grad_accum = cfg["grad_accum"] if is_train else 1

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    for step, (mrna, cnv, mut, meth, labels) in enumerate(loader):
        mrna, cnv, mut, meth = (t.to(device, non_blocking=True) for t in (mrna, cnv, mut, meth))
        labels = labels.to(device, non_blocking=True)

        do_mixup = is_train and cfg["use_mixup"] and torch.rand(1).item() < cfg["mixup_prob"]

        with torch.cuda.amp.autocast(enabled=cfg["use_amp"]):
            if do_mixup:
                xm, xc, xu, xe, ya, yb, lam = mixup(mrna, cnv, mut, meth, labels, cfg["mixup_alpha"], device)
                out = model(xm, xc, xu, xe)
                loss = (lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)) / grad_accum
            else:
                out = model(mrna, cnv, mut, meth)
                loss = criterion(out, labels) / grad_accum

        if is_train:
            amp_scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or step + 1 == len(loader):
                amp_scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                amp_scaler.step(optimizer)
                amp_scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        total_loss += loss.item() * grad_accum
        preds = out.argmax(1)
        if do_mixup:
            soft_correct = lam * preds.eq(ya).float() + (1 - lam) * preds.eq(yb).float()
            total_correct += soft_correct.sum().item()
        else:
            total_correct += preds.eq(labels).sum().item()
        total_n += labels.size(0)

    return total_loss / len(loader), 100.0 * total_correct / total_n


@torch.no_grad()
def evaluate(model, loader, device, use_amp: bool):
    model.eval()
    all_preds, all_labels = [], []
    for mrna, cnv, mut, meth, labels in loader:
        mrna, cnv, mut, meth = (t.to(device) for t in (mrna, cnv, mut, meth))
        with torch.cuda.amp.autocast(enabled=use_amp):
            out = model(mrna, cnv, mut, meth)
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
    preds, labels = np.array(all_preds), np.array(all_labels)
    return {
        "accuracy": accuracy_score(labels, preds) * 100,
        "weighted_f1": f1_score(labels, preds, average="weighted"),
        "macro_f1": f1_score(labels, preds, average="macro"),
        "mcc": matthews_corrcoef(labels, preds),
    }


def main(cfg: dict) -> None:
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mrna_df = pd.read_parquet(cfg["mrna_path"])
    cnv_df = pd.read_parquet(cfg["cnv_path"])
    mut_df = pd.read_parquet(cfg["mut_path"])
    meth_df = pd.read_parquet(cfg["meth_path"])
    label_df = pd.read_parquet(cfg["label_path"])

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(label_df["_primary_disease"])

    X = {
        "mrna": mrna_df.values.astype(np.float32),
        "cnv": cnv_df.values.astype(np.float32),
        "mut": mut_df.values.astype(np.float32),
        "meth": meth_df.values.astype(np.float32),
    }
    del mrna_df, cnv_df, mut_df, meth_df

    if cfg["balanced_classes_only"]:
        counts = np.bincount(y)
        keep = np.where(counts >= cfg["min_samples_per_class"])[0]
        mask = np.isin(y, keep)
        for m in X:
            X[m] = X[m][mask]
        y = LabelEncoder().fit_transform(y[mask])
        label_encoder.classes_ = label_encoder.classes_[keep]
    cfg["num_classes"] = len(label_encoder.classes_)

    idx = np.arange(len(y))
    if cfg["use_test_set"]:
        tr_idx, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=cfg["seed"])
        vl_idx, te_idx = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=cfg["seed"])
    else:
        tr_idx, vl_idx = train_test_split(idx, test_size=0.20, stratify=y, random_state=cfg["seed"])
        te_idx = None

    max_k = {"mrna": cfg["mrna_max_k"], "cnv": cfg["cnv_max_k"], "mut": cfg["mut_max_k"], "meth": cfg["meth_max_k"]}
    processed, gene_counts = {}, {}
    for m in MODALITIES:
        tr, vl, te, k = select_and_scale_genes(X[m], (tr_idx, vl_idx, te_idx), cfg["auto_k_coverage"], max_k[m], SCALER_TYPE[m])
        processed[m] = (tr, vl, te)
        gene_counts[m] = k
        cfg[f"num_{m}_genes"] = k
    del X

    class_weights = compute_class_weight("balanced", classes=np.unique(y[tr_idx]), y=y[tr_idx])
    class_weights = np.clip(class_weights, None, cfg["max_class_weight"])
    class_weights_t = torch.FloatTensor(class_weights).to(device)

    def make_loader(split_key: str, shuffle: bool) -> DataLoader:
        split_pos = {"tr": 0, "vl": 1, "te": 2}[split_key]
        split_idx = {"tr": tr_idx, "vl": vl_idx, "te": te_idx}[split_key]

        def get(m):
            arr = processed[m][split_pos]
            return arr if arr is not None else processed[m][1]

        ds = MultiOmicsDataset(get("mrna"), get("cnv"), get("mut"), get("meth"), y[split_idx])
        return DataLoader(
            ds, batch_size=cfg["batch_size"], shuffle=shuffle, num_workers=cfg["num_workers"],
            pin_memory=True, persistent_workers=cfg["num_workers"] > 0, drop_last=shuffle,
        )

    train_loader = make_loader("tr", shuffle=True)
    val_loader = make_loader("vl", shuffle=False)
    test_loader = make_loader("te", shuffle=False) if te_idx is not None else None

    model = OncoBridgeCMT(cfg).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=cfg["label_smoothing"])
    optimizer = optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.999), fused=(device.type == "cuda"))

    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg["grad_accum"]))
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"], total_steps=total_steps, pct_start=cfg["warmup_frac"],
        anneal_strategy="cos", div_factor=10.0, final_div_factor=1000.0,
    )
    amp_scaler = torch.cuda.amp.GradScaler(enabled=cfg["use_amp"])

    best_val_acc = 0.0
    patience_count = 0
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, amp_scaler, cfg, device, is_train=True, scheduler=scheduler)
        with torch.no_grad():
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, amp_scaler, cfg, device, is_train=False)

        print(f"epoch {epoch:>4} | train_loss {train_loss:.4f} acc {train_acc:.2f}% | val_loss {val_loss:.4f} acc {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_count = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, cfg["checkpoint_path"])
        else:
            patience_count += 1
            if patience_count >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch}. Best val accuracy: {best_val_acc:.2f}%")
                break

    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device, cfg["use_amp"])
    print(f"Final validation: {val_metrics}")
    if test_loader is not None:
        test_metrics = evaluate(model, test_loader, device, cfg["use_amp"])
        print(f"Final test: {test_metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        main(yaml.safe_load(f))
