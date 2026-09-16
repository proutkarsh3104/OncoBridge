"""Metrics and auxiliary losses shared by Stage 2 training and evaluation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score


def pairwise_ranking_loss(preds: torch.Tensor, targets: torch.Tensor, drug_ids: torch.Tensor, margin: float = 0.10) -> torch.Tensor:
    """Hinge-based ranking loss within each drug in the batch (used only
    for drug-cold training, Section 2.5).

    For every pair (i, j) that shares a drug where target[j] > target[i]
    (j is more resistant), the loss penalizes pred[i] >= pred[j] with
    ReLU(pred_i - pred_j + margin). MSE alone does not directly reward
    correct within-drug ranking, which is what AUROC — the primary
    drug-cold metric — actually measures.
    """
    device = preds.device
    total_loss = torch.zeros(1, device=device)
    n_valid = 0

    for drug_id in torch.unique(drug_ids):
        mask = (drug_ids == drug_id).nonzero(as_tuple=True)[0]
        if mask.numel() < 2:
            continue
        dp, dt = preds[mask], targets[mask]
        valid_pairs = (dt.unsqueeze(0) - dt.unsqueeze(1)) > 0
        if valid_pairs.sum() == 0:
            continue
        pair_loss = F.relu((dp.unsqueeze(1) - dp.unsqueeze(0) + margin)[valid_pairs]).mean()
        total_loss = total_loss + pair_loss
        n_valid += 1

    return total_loss / max(n_valid, 1)


def compute_metrics(preds, targets, drug_ids, id_to_drug: dict[int, str], min_drug_samples: int = 5) -> dict:
    """Global and per-drug Pearson/Spearman/AUROC, RMSE, and R^2 (Section 2.6).

    Per-drug AUROC treats the below-median-IC50 half of a drug's samples
    as "sensitive" and scores whether predictions rank them correctly.
    """
    preds = np.asarray(preds, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    pearson_r, _ = pearsonr(preds, targets)
    spearman_r, _ = spearmanr(preds, targets)
    rmse = float(np.sqrt(mean_squared_error(targets, preds)))
    r2 = float(r2_score(targets, preds))

    per_drug = {}
    for drug_id in np.unique(drug_ids):
        mask = drug_ids == drug_id
        if mask.sum() < min_drug_samples:
            continue
        dp, dt = preds[mask], targets[mask]
        name = id_to_drug.get(int(drug_id), f"drug_{drug_id}")

        drug_pcc = float(pearsonr(dp, dt)[0]) if len(np.unique(dt)) > 1 else 0.0
        drug_scc = float(spearmanr(dp, dt)[0]) if len(np.unique(dt)) > 1 else 0.0

        median = np.median(dt)
        labels = (dt < median).astype(int)
        if len(np.unique(labels)) < 2:
            auroc = np.nan
        else:
            try:
                auroc = float(roc_auc_score(labels, -dp))
            except ValueError:
                auroc = np.nan

        per_drug[name] = {
            "pearson": drug_pcc,
            "spearman": drug_scc,
            "auroc": auroc,
            "n_samples": int(mask.sum()),
            "median_ic50": float(median),
        }

    pcc_vals = [v["pearson"] for v in per_drug.values()]
    scc_vals = [v["spearman"] for v in per_drug.values()]
    auroc_vals = [v["auroc"] for v in per_drug.values() if not np.isnan(v["auroc"])]

    return {
        "pearson": float(pearson_r),
        "spearman": float(spearman_r),
        "rmse": rmse,
        "r2": r2,
        "avg_drug_pearson": float(np.mean(pcc_vals)) if pcc_vals else 0.0,
        "avg_drug_spearman": float(np.mean(scc_vals)) if scc_vals else 0.0,
        "avg_drug_auroc": float(np.mean(auroc_vals)) if auroc_vals else np.nan,
        "n_drugs_evaluated": len(per_drug),
        "n_drugs_auroc_valid": len(auroc_vals),
        "per_drug": per_drug,
    }


def checkpoint_metric(metrics: dict, split_mode: str) -> float:
    """Scalar used to decide whether a checkpoint is the new best.

    Drug-cold checkpoints on avg-per-drug AUROC, since that is the
    split's primary evaluation metric; warm and cell-cold checkpoint on
    global Pearson. A NaN AUROC (a validation batch with too few
    same-drug pairs) maps to -inf so it can never look like an improvement.
    """
    if split_mode == "drug_cold":
        value = metrics["avg_drug_auroc"]
        return value if not np.isnan(value) else -np.inf
    return metrics["pearson"]
