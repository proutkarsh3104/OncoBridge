"""Train the Stage 2 drug-response model on top of the frozen (then
partially unfrozen) OncoBridge-CMT backbone (Section 2.5 of the paper).

Trains in two phases:
  1. Backbone fully frozen; only the drug encoder, cross-attention
     fusion, and regression head are updated.
  2. The backbone's cross-modal attention layers, gated fusion, and the
     last N transformer layers of each modality encoder are unfrozen
     and fine-tuned at a much lower learning rate than the newly added
     modules, so the transferred representation adapts without losing
     the cancer-type structure learned in Stage 1.

Usage:
    python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split warm
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from oncobridge.data.datasets import DrugResponseDataset
from oncobridge.models.backbone import OncoBridgeCMT
from oncobridge.models.drug_response import OncoBridgeDrugResponse
from oncobridge.train.metrics import checkpoint_metric, compute_metrics, pairwise_ranking_loss


def load_split_data(cfg: dict, split_mode: str):
    mrna_df = pd.read_parquet(cfg["path_mrna"])
    cnv_df = pd.read_parquet(cfg["path_cnv"])
    mut_df = pd.read_parquet(cfg["path_mut"])
    meth_df = pd.read_parquet(cfg["path_meth"])

    with open(cfg["path_smiles"]) as f:
        smiles_map = json.load(f)
    with open(cfg["path_drug2idx"]) as f:
        drug2idx = json.load(f)
    id_to_drug = {int(i): d for d, i in drug2idx.items()}

    morgan_fp_matrix = np.load(cfg["path_morgan_fp"]).astype(np.float32)
    with open(cfg["path_morgan_fp_order"]) as f:
        morgan_fp_order = json.load(f)
    drug_to_morgan_idx = {d: i for i, d in enumerate(morgan_fp_order)}

    all_cell_lines = sorted(mrna_df.index.tolist())
    cl_to_idx = {cl: i for i, cl in enumerate(all_cell_lines)}
    mrna_arr = mrna_df.loc[all_cell_lines].values.astype(np.float32)
    cnv_arr = cnv_df.loc[all_cell_lines].values.astype(np.float32)
    mut_arr = mut_df.loc[all_cell_lines].values.astype(np.float32)
    meth_arr = meth_df.loc[all_cell_lines].values.astype(np.float32)

    def load_and_map(path: str) -> pd.DataFrame:
        df = pd.read_parquet(path)
        df["cl_idx"] = df["ModelID"].map(cl_to_idx)
        df["drug_idx"] = df["DRUG_NAME"].map(drug2idx)
        df = df.dropna(subset=["cl_idx", "drug_idx"])
        df["cl_idx"] = df["cl_idx"].astype(int)
        df["drug_idx"] = df["drug_idx"].astype(int)
        return df

    split_paths = cfg["split_paths"][split_mode]
    splits = {k: load_and_map(v) for k, v in split_paths.items()}

    return {
        "omics": (mrna_arr, cnv_arr, mut_arr, meth_arr),
        "smiles_map": smiles_map,
        "id_to_drug": id_to_drug,
        "morgan": (morgan_fp_matrix, drug_to_morgan_idx),
        "splits": splits,
    }


def make_loader(df, data: dict, cfg: dict, tokenizer, shuffle: bool, batch_size_mult: int = 1) -> DataLoader:
    mrna_arr, cnv_arr, mut_arr, meth_arr = data["omics"]
    fp_matrix, fp_idx = data["morgan"]
    ds = DrugResponseDataset(
        df, mrna_arr, cnv_arr, mut_arr, meth_arr,
        data["smiles_map"], tokenizer, fp_matrix, fp_idx,
        max_len=cfg["chemberta_max_len"],
    )
    return DataLoader(
        ds, batch_size=cfg["batch_size"] * batch_size_mult, shuffle=shuffle,
        num_workers=cfg["num_workers"], pin_memory=True,
        persistent_workers=cfg["num_workers"] > 0, drop_last=shuffle,
    )


def run_epoch(model, loader, optimizer, amp_scaler, cfg, device, is_train, scheduler=None, split_mode="warm"):
    model.train() if is_train else model.eval()
    criterion = nn.MSELoss()
    total_loss, n_samples = 0.0, 0
    all_preds, all_targets, all_drug_ids = [], [], []

    if is_train:
        optimizer.zero_grad()

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for step, batch in enumerate(loader):
            mrna = batch["mrna"].to(device, non_blocking=True)
            cnv = batch["cnv"].to(device, non_blocking=True)
            mut = batch["mut"].to(device, non_blocking=True)
            meth = batch["meth"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(device, non_blocking=True)
            morgan_fp = batch["morgan_fp"].to(device, non_blocking=True)
            ic50 = batch["ic50"].to(device, non_blocking=True)
            drug_ids = batch["drug_idx"].to(device, non_blocking=True)
            batch_size = ic50.size(0)

            with torch.cuda.amp.autocast(enabled=cfg["use_amp"]):
                pred = model(mrna, cnv, mut, meth, input_ids, attn_mask, morgan_fp).squeeze(1)
                mse_loss = criterion(pred, ic50)

                if is_train and split_mode == "drug_cold":
                    rank_loss = pairwise_ranking_loss(pred, ic50, drug_ids)
                    loss = (mse_loss + cfg["ranking_loss_weight"] * rank_loss) / cfg["grad_accum"]
                else:
                    loss = mse_loss / cfg["grad_accum"]

            if is_train:
                amp_scaler.scale(loss).backward()
                if (step + 1) % cfg["grad_accum"] == 0:
                    amp_scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg["clip_grad"])
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    optimizer.zero_grad()
                    if scheduler is not None:
                        scheduler.step()

            total_loss += loss.item() * cfg["grad_accum"] * batch_size
            n_samples += batch_size
            all_preds.append(pred.detach().cpu().numpy())
            all_targets.append(ic50.detach().cpu().numpy())
            all_drug_ids.append(drug_ids.detach().cpu().numpy())

    return total_loss / n_samples, np.concatenate(all_preds), np.concatenate(all_targets), np.concatenate(all_drug_ids)


def get_module(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def train_phase1(model, train_loader, val_loader, cfg, device, split_mode, id_to_drug):
    """Phase 1: backbone frozen; only drug encoder, fusion, and
    regression head are trained."""
    m = get_module(model)
    param_groups = [
        {"params": m.drug_encoder.parameters(), "lr": cfg["stage1_lr"] * 0.1},
        {"params": m.fusion.parameters(), "lr": cfg["stage1_lr"]},
        {"params": m.regression_head.parameters(), "lr": cfg["stage1_lr"]},
    ]
    optimizer = optim.AdamW(param_groups, weight_decay=cfg["stage1_wd"])

    total_steps = math.ceil(len(train_loader) / cfg["grad_accum"]) * cfg["stage1_epochs"]
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[cfg["stage1_lr"] * 0.1, cfg["stage1_lr"], cfg["stage1_lr"]],
        total_steps=total_steps, pct_start=cfg["warmup_frac"],
        anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0,
    )
    amp_scaler = torch.cuda.amp.GradScaler(enabled=cfg["use_amp"])

    best_ckpt_val = -np.inf
    patience = 0

    for epoch in range(1, cfg["stage1_epochs"] + 1):
        train_loss, *_ = run_epoch(model, train_loader, optimizer, amp_scaler, cfg, device, True, scheduler, split_mode)
        val_loss, vp, vt, vd = run_epoch(model, val_loader, optimizer, amp_scaler, cfg, device, False, split_mode=split_mode)
        val_metrics = compute_metrics(vp, vt, vd, id_to_drug)

        print(f"[phase1 {epoch:02d}/{cfg['stage1_epochs']}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} pcc={val_metrics['pearson']:.4f} rmse={val_metrics['rmse']:.4f}")

        ckpt_val = checkpoint_metric(val_metrics, split_mode)
        if ckpt_val > best_ckpt_val:
            best_ckpt_val, patience = ckpt_val, 0
            torch.save(get_module(model).state_dict(), cfg["checkpoint_path"])
        else:
            patience += 1
            if patience >= cfg["stage1_patience"]:
                print(f"Phase 1 early stopping at epoch {epoch}")
                break

    print(f"Phase 1 complete. Best checkpoint metric = {best_ckpt_val:.4f}")


def train_phase2(model, train_loader, val_loader, cfg, device, split_mode, id_to_drug):
    """Phase 2: unfreeze the backbone's cross-modal layers, gated fusion,
    and the last N transformer layers of each modality encoder, and
    fine-tune everything jointly at differentiated learning rates."""
    get_module(model).load_state_dict(torch.load(cfg["checkpoint_path"], map_location=device))
    get_module(model).freeze_backbone = False

    backbone = get_module(model).backbone
    for p in backbone.cross_layers.parameters():
        p.requires_grad = True
    for p in backbone.fusion.parameters():
        p.requires_grad = True

    n_unfreeze = cfg["stage2_unfreeze_mod_layers"]
    modality_enc_params = []
    for enc_name in ("mrna_enc", "cnv_enc", "mut_enc", "meth_enc"):
        enc = getattr(backbone, enc_name)
        n_layers = len(enc.transformer.layers)
        for i, layer in enumerate(enc.transformer.layers):
            if i >= n_layers - n_unfreeze:
                for p in layer.parameters():
                    p.requires_grad = True
                modality_enc_params.extend(layer.parameters())
        for p in enc.norm.parameters():
            p.requires_grad = True
        modality_enc_params.extend(enc.norm.parameters())

    seen_ids = set()
    unique_mod_params = [p for p in modality_enc_params if id(p) not in seen_ids and not seen_ids.add(id(p))]

    m = get_module(model)
    optimizer = optim.AdamW(
        [
            {"params": list(m.regression_head.parameters()), "lr": cfg["stage2_lr_head"]},
            {"params": list(m.fusion.parameters()), "lr": cfg["stage2_lr_head"]},
            {"params": list(backbone.cross_layers.parameters()), "lr": cfg["stage2_lr_cross"]},
            {"params": list(backbone.fusion.parameters()), "lr": cfg["stage2_lr_cross"]},
            {"params": [p for p in m.drug_encoder.encoder.parameters() if p.requires_grad], "lr": cfg["stage2_lr_cbert"]},
            {
                "params": (
                    list(m.drug_encoder.smiles_proj.parameters())
                    + list(m.drug_encoder.morgan_proj.parameters())
                    + list(m.drug_encoder.fusion_proj.parameters())
                ),
                "lr": cfg["stage2_lr_proj"],
            },
            {"params": unique_mod_params, "lr": cfg["stage2_lr_mod_enc"]},
        ],
        weight_decay=cfg["stage2_wd"],
    )

    total_steps = math.ceil(len(train_loader) / cfg["grad_accum"]) * cfg["stage2_epochs"]
    max_lrs = [
        cfg["stage2_lr_head"], cfg["stage2_lr_head"], cfg["stage2_lr_cross"],
        cfg["stage2_lr_cross"], cfg["stage2_lr_cbert"], cfg["stage2_lr_proj"], cfg["stage2_lr_mod_enc"],
    ]
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, total_steps=total_steps, pct_start=cfg["warmup_frac"],
        anneal_strategy="cos", div_factor=10.0, final_div_factor=100.0,
    )
    amp_scaler = torch.cuda.amp.GradScaler(enabled=cfg["use_amp"])

    best_ckpt_val = -np.inf
    patience = 0

    for epoch in range(1, cfg["stage2_epochs"] + 1):
        train_loss, *_ = run_epoch(model, train_loader, optimizer, amp_scaler, cfg, device, True, scheduler, split_mode)
        val_loss, vp, vt, vd = run_epoch(model, val_loader, optimizer, amp_scaler, cfg, device, False, split_mode=split_mode)
        val_metrics = compute_metrics(vp, vt, vd, id_to_drug)

        print(f"[phase2 {epoch:02d}/{cfg['stage2_epochs']}] train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} pcc={val_metrics['pearson']:.4f} rmse={val_metrics['rmse']:.4f}")

        ckpt_val = checkpoint_metric(val_metrics, split_mode)
        if ckpt_val > best_ckpt_val:
            best_ckpt_val, patience = ckpt_val, 0
            torch.save(get_module(model).state_dict(), cfg["checkpoint_path"])
        else:
            patience += 1
            if patience >= cfg["stage2_patience"]:
                print(f"Phase 2 early stopping at epoch {epoch}")
                break

    print(f"Phase 2 complete. Best checkpoint metric = {best_ckpt_val:.4f}")


def main(cfg: dict, split_mode: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_split_data(cfg, split_mode)

    tokenizer = AutoTokenizer.from_pretrained(cfg["chemberta_model"])
    train_loader = make_loader(data["splits"]["train"], data, cfg, tokenizer, shuffle=True)
    val_loader = make_loader(data["splits"]["val"], data, cfg, tokenizer, shuffle=False, batch_size_mult=2)
    test_loader = make_loader(data["splits"]["test"], data, cfg, tokenizer, shuffle=False, batch_size_mult=2)

    backbone = OncoBridgeCMT(cfg).to(device)
    ckpt = torch.load(cfg["backbone_checkpoint"], map_location=device, weights_only=False)
    state_dict = ckpt if not isinstance(ckpt, dict) or "state_dict" not in ckpt else ckpt["state_dict"]
    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    backbone.load_state_dict(state_dict, strict=False)

    for p in backbone.parameters():
        p.requires_grad = False
    backbone.classifier = nn.Identity()

    model = OncoBridgeDrugResponse(backbone=backbone, cfg=cfg).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    train_phase1(model, train_loader, val_loader, cfg, device, split_mode, data["id_to_drug"])
    train_phase2(model, train_loader, val_loader, cfg, device, split_mode, data["id_to_drug"])

    get_module(model).load_state_dict(torch.load(cfg["checkpoint_path"], map_location=device))
    _, tp, tt, td = run_epoch(model, test_loader, None, torch.cuda.amp.GradScaler(enabled=False), cfg, device, is_train=False, split_mode=split_mode)
    test_metrics = compute_metrics(tp, tt, td, data["id_to_drug"])
    print(f"[{split_mode}] test: pearson={test_metrics['pearson']:.4f} "
          f"rmse={test_metrics['rmse']:.4f} r2={test_metrics['r2']:.4f} "
          f"avg_drug_auroc={test_metrics['avg_drug_auroc']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["warm", "cell_cold", "drug_cold"], default="warm")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    cfg["checkpoint_path"] = cfg["checkpoint_path_template"].format(split=args.split)
    main(cfg, args.split)
