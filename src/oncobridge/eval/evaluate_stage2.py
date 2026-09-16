"""Evaluation utilities for the Stage 2 drug-response model: standard
test-set scoring, the drug-cold Tanimoto similarity ensemble, and a
modality ablation study.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def get_module(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def tanimoto_similarity(fps_a: np.ndarray, fps_b: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity between two fingerprint matrices.

    T(a, b) = (a . b) / (||a||^2 + ||b||^2 - a . b)

    Works for both binary and count-valued fingerprints.
    """
    a, b = fps_a.astype(np.float64), fps_b.astype(np.float64)
    dot = a @ b.T
    norm_a = np.sum(a**2, axis=1, keepdims=True)
    norm_b = np.sum(b**2, axis=1, keepdims=True)
    denom = np.maximum(norm_a + norm_b.T - dot, 1e-9)
    return (dot / denom).astype(np.float32)


def tanimoto_ensemble(
    model,
    tokenizer,
    ic50_test: pd.DataFrame,
    ic50_train: pd.DataFrame,
    omics_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    smiles_map: dict[str, str],
    morgan_fp_matrix: np.ndarray,
    drug_to_morgan_idx: dict[str, int],
    raw_preds: np.ndarray,
    device,
    max_len: int,
    top_k: int = 5,
    threshold: float = 0.20,
    blend_weight: float = 0.40,
    infer_batch_size: int = 128,
) -> np.ndarray:
    """Blend drug-cold predictions with predictions for structurally
    similar training drugs (used only for the drug-cold split).

    Each cold test drug X is compared by ECFP4 Tanimoto similarity to
    every training drug. For the top-k training drugs above `threshold`,
    the model's predictions for (test cell line, that training drug) are
    computed and combined by a similarity-weighted average, then blended
    with the raw prediction:

        blended = (1 - w) * raw + w * sum_i[ sim_i / sum(sim) * pred_i ]

    Structurally similar drugs likely share a mechanism of action, so
    borrowing the model's (well-calibrated) predictions for them gives
    the cold drug a more informed baseline than its own, never-trained-on
    embedding alone.
    """
    mrna_arr, cnv_arr, mut_arr, meth_arr = omics_arrays
    model = get_module(model)
    model.eval()

    test_drug_names = ic50_test["DRUG_NAME"].values
    test_drugs = [d for d in ic50_test["DRUG_NAME"].unique() if d in drug_to_morgan_idx]
    train_drugs = [d for d in sorted(ic50_train["DRUG_NAME"].unique()) if d in drug_to_morgan_idx]

    if not test_drugs or not train_drugs:
        return raw_preds.copy()

    test_fps = morgan_fp_matrix[[drug_to_morgan_idx[d] for d in test_drugs]]
    train_fps = morgan_fp_matrix[[drug_to_morgan_idx[d] for d in train_drugs]]
    sim_matrix = tanimoto_similarity(test_fps, train_fps)

    blended = raw_preds.copy()
    cl_idx_col = ic50_test["cl_idx"].values.astype(int)

    for i, cold_drug in enumerate(test_drugs):
        sim_row = sim_matrix[i]
        above_threshold = sim_row >= threshold
        if not above_threshold.any():
            continue

        candidates = np.where(above_threshold)[0]
        top_idx = candidates[np.argsort(sim_row[candidates])[::-1]][:top_k]
        top_sims = sim_row[top_idx]
        top_drugs = [train_drugs[j] for j in top_idx]
        weights = top_sims / top_sims.sum()

        cold_mask = test_drug_names == cold_drug
        cold_cl_idxs = cl_idx_col[cold_mask]
        ensemble_pred = np.zeros(cold_mask.sum(), dtype=np.float64)

        for train_drug, weight in zip(top_drugs, weights):
            smiles = smiles_map.get(train_drug, "C") or "C"
            encoded = tokenizer(smiles, max_length=max_len, padding="max_length", truncation=True, return_tensors="pt")
            ids_1 = encoded["input_ids"].to(device)
            mask_1 = encoded["attention_mask"].to(device)
            fp_1 = torch.from_numpy(morgan_fp_matrix[drug_to_morgan_idx[train_drug]]).float().unsqueeze(0).to(device)

            preds_for_drug = []
            for start in range(0, len(cold_cl_idxs), infer_batch_size):
                batch_cl = cold_cl_idxs[start : start + infer_batch_size]
                n = len(batch_cl)
                mrna_b = torch.from_numpy(mrna_arr[batch_cl]).to(device)
                cnv_b = torch.from_numpy(cnv_arr[batch_cl]).to(device)
                mut_b = torch.from_numpy(mut_arr[batch_cl]).to(device)
                meth_b = torch.from_numpy(meth_arr[batch_cl]).to(device)
                with torch.no_grad():
                    pred = model(
                        mrna_b, cnv_b, mut_b, meth_b,
                        ids_1.expand(n, -1), mask_1.expand(n, -1), fp_1.expand(n, -1),
                    ).squeeze(1)
                preds_for_drug.append(pred.cpu().numpy())

            ensemble_pred += float(weight) * np.concatenate(preds_for_drug)

        blended[cold_mask] = (1.0 - blend_weight) * raw_preds[cold_mask] + blend_weight * ensemble_pred

    return blended


ABLATION_CONFIGS = [
    ("all_modalities", []),
    ("no_mrna", ["mrna"]),
    ("no_cnv", ["cnv"]),
    ("no_mutation", ["mut"]),
    ("no_methylation", ["meth"]),
    ("mrna_only", ["cnv", "mut", "meth"]),
    ("mrna_cnv_only", ["mut", "meth"]),
    ("mrna_mutation_only", ["cnv", "meth"]),
    ("no_methylation_only", ["meth"]),
]


def ablation_eval(model, loader, device, id_to_drug: dict, zero_modalities: list[str] | None = None) -> dict:
    """Run the test set with selected modalities zeroed out, to measure
    each modality's marginal contribution to prediction quality."""
    from oncobridge.train.metrics import compute_metrics  # local import avoids a cycle at module load time

    model.eval()
    all_preds, all_targets, all_drug_ids = [], [], []
    zero_modalities = zero_modalities or []

    with torch.no_grad():
        for batch in loader:
            mrna, cnv = batch["mrna"].to(device), batch["cnv"].to(device)
            mut, meth = batch["mut"].to(device), batch["meth"].to(device)
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            morgan_fp = batch["morgan_fp"].to(device)
            ic50 = batch["ic50"].to(device)

            if "mrna" in zero_modalities:
                mrna = torch.zeros_like(mrna)
            if "cnv" in zero_modalities:
                cnv = torch.zeros_like(cnv)
            if "mut" in zero_modalities:
                mut = torch.zeros_like(mut)
            if "meth" in zero_modalities:
                meth = torch.zeros_like(meth)

            pred = model(mrna, cnv, mut, meth, input_ids, attn_mask, morgan_fp).squeeze(1)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(ic50.cpu().numpy())
            all_drug_ids.append(batch["drug_idx"].numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    drug_ids = np.concatenate(all_drug_ids)
    return compute_metrics(preds, targets, drug_ids, id_to_drug)


def run_ablation_study(model, loader, device, id_to_drug: dict) -> pd.DataFrame:
    """Run every configuration in ABLATION_CONFIGS and return a results table."""
    rows = []
    for name, zero_mods in ABLATION_CONFIGS:
        metrics = ablation_eval(model, loader, device, id_to_drug, zero_mods)
        rows.append(
            {
                "setting": name,
                "avg_drug_pearson": round(metrics["avg_drug_pearson"], 4),
                "global_pearson": round(metrics["pearson"], 4),
                "rmse": round(metrics["rmse"], 4),
                "r2": round(metrics["r2"], 4),
                "avg_drug_auroc": round(metrics["avg_drug_auroc"], 4) if not np.isnan(metrics["avg_drug_auroc"]) else None,
            }
        )
    return pd.DataFrame(rows)
