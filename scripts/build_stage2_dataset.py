"""Build the full Stage 2 (GDSC2/CCLE) dataset: load, align, split, scale,
and precompute Morgan fingerprints.

Usage:
    python scripts/build_stage2_dataset.py --config configs/stage2_data.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import yaml

from oncobridge.data.fingerprints import compute_morgan_fingerprints, save_fingerprints
from oncobridge.data.gdsc_ccle_preprocessing import (
    align_cell_lines,
    fetch_smiles,
    load_ccle_cnv,
    load_ccle_methylation,
    load_ccle_mrna,
    load_ccle_mutation,
    load_cell_line_metadata,
    load_gdsc2_ic50,
)
from oncobridge.data.splits import make_cell_cold_split, make_drug_cold_split, make_warm_split, scale_modality


def main(cfg: dict) -> None:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg["tcga_gene_lists"]) as f:
        tcga_genes = json.load(f)

    ic50 = load_gdsc2_ic50(cfg["sanger_csv"], cfg["min_samples_per_drug"], cfg["min_samples_per_cellline"])
    drug_names = sorted(ic50["DRUG_NAME"].unique())

    smiles_map = fetch_smiles(drug_names, cfg["smiles_cache_path"])
    valid_drug_names = sorted(d for d, s in smiles_map.items() if s is not None)
    ic50 = ic50[ic50["DRUG_NAME"].isin(valid_drug_names)].copy()

    model_df = load_cell_line_metadata(cfg["model_csv"])
    ic50 = ic50.merge(model_df, left_on="COSMIC_ID", right_on="COSMICID", how="inner")
    drug2idx = {d: i for i, d in enumerate(valid_drug_names)}
    ic50["drug_idx"] = ic50["DRUG_NAME"].map(drug2idx)
    valid_model_ids = set(ic50["ModelID"].unique())

    mrna = load_ccle_mrna(cfg["mrna_csv"], tcga_genes["mrna"], valid_model_ids)
    cnv = load_ccle_cnv(cfg["cnv_csv"], tcga_genes["cnv"], valid_model_ids)
    mut = load_ccle_mutation(cfg["mut_csv"], tcga_genes["mut"], valid_model_ids)
    meth = load_ccle_methylation(cfg["meth_txt"], cfg["model_csv"], tcga_genes["meth"], valid_model_ids)

    mrna, cnv, mut, meth, ic50 = align_cell_lines(ic50, mrna, cnv, mut, meth)
    cell_lines = mrna.index.tolist()

    # Splits
    warm_tr, warm_vl, warm_te = make_warm_split(ic50, cfg["warm_val_frac"], cfg["warm_test_frac"], cfg["seed"])

    cancer_types = ic50.drop_duplicates("ModelID").set_index("ModelID")["OncotreePrimaryDisease"].to_dict()
    cc_tr, cc_vl, cc_te, cl_cell_train = make_cell_cold_split(ic50, cell_lines, cancer_types, cfg["cell_cold_frac"], cfg["seed"])

    dc_tr, dc_vl, dc_te = make_drug_cold_split(ic50, valid_drug_names, smiles_map, cfg["drug_cold_frac"], cfg["seed"])

    # Scale strictly on cl_cell_train (a subset of every split's training cell lines).
    mrna_scaled, scaler_mrna = scale_modality(mrna, cl_cell_train, "standard")
    cnv_scaled, scaler_cnv = scale_modality(cnv, cl_cell_train, "maxabs")
    mut_scaled, _ = scale_modality(mut, cl_cell_train, "none")
    meth_scaled, _ = scale_modality(meth, cl_cell_train, "none")

    # Save omics + splits
    mrna_scaled.to_parquet(out_dir / "ccle_mrna_scaled.parquet")
    cnv_scaled.to_parquet(out_dir / "ccle_cnv_scaled.parquet")
    mut_scaled.to_parquet(out_dir / "ccle_mut_scaled.parquet")
    meth_scaled.to_parquet(out_dir / "ccle_meth_scaled.parquet")

    for name, df in [
        ("split_warm_tr", warm_tr), ("split_warm_vl", warm_vl), ("split_warm_te", warm_te),
        ("split_cc_tr", cc_tr), ("split_cc_vl", cc_vl), ("split_cc_te", cc_te),
        ("split_dc_tr", dc_tr), ("split_dc_vl", dc_vl), ("split_dc_te", dc_te),
    ]:
        df.to_parquet(out_dir / f"{name}.parquet", index=False)

    with open(out_dir / "drug_smiles.json", "w") as f:
        json.dump({d: smiles_map[d] for d in valid_drug_names}, f, indent=2)
    with open(out_dir / "drug2idx.json", "w") as f:
        json.dump(drug2idx, f)

    joblib.dump(scaler_mrna, out_dir / "scaler_mrna.pkl")
    joblib.dump(scaler_cnv, out_dir / "scaler_cnv.pkl")

    fp_matrix, fp_order, failed = compute_morgan_fingerprints(
        valid_drug_names, smiles_map, cfg.get("fp_radius", 2), cfg.get("fp_nbits", 1024)
    )
    save_fingerprints(fp_matrix, fp_order, str(out_dir))

    print(f"Wrote Stage 2 dataset to {out_dir}")
    print(f"  Cell lines: {len(cell_lines)} | Drugs: {len(valid_drug_names)} (FP failed: {len(failed)})")
    print(f"  Warm:      train={len(warm_tr):,} val={len(warm_vl):,} test={len(warm_te):,}")
    print(f"  Cell-cold: train={len(cc_tr):,} val={len(cc_vl):,} test={len(cc_te):,}")
    print(f"  Drug-cold: train={len(dc_tr):,} val={len(dc_vl):,} test={len(dc_te):,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        main(yaml.safe_load(f))
