"""PyTorch datasets for both stages.

`MultiOmicsDataset` serves Stage 1: one tumor per item, four aligned
omics vectors and a cancer-type label.

`DrugResponseDataset` serves Stage 2: one cell line and drug pair per
item, the four omics vectors of the cell line plus a tokenized SMILES
string and a precomputed Morgan fingerprint for the drug.

Both are the classes used by the notebooks in `notebooks/` that produced
the published results.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class MultiOmicsDataset(Dataset):
    """Stage 1: four omics matrices and an integer cancer-type label.

    Each matrix has one row per tumor, already gene-selected and scaled
    by `oncobridge.train.train_stage1.select_and_scale_genes`.
    """

    def __init__(self, mrna, cnv, mut, meth, labels):
        self.mrna = torch.FloatTensor(mrna)
        self.cnv = torch.FloatTensor(cnv)
        self.mut = torch.FloatTensor(mut)
        self.meth = torch.FloatTensor(meth)
        self.labels = torch.LongTensor(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.mrna[idx],
            self.cnv[idx],
            self.mut[idx],
            self.meth[idx],
            self.labels[idx],
        )


class DrugResponseDataset(Dataset):
    """Stage 2: a cell line and drug pair with its measured ln(IC50).

    `df` holds one row per pair with the columns `cl_idx` (row index into
    the omics arrays), `drug_idx`, `DRUG_NAME` and `ic50_value`. A drug
    with no fingerprint entry falls back to row 0 of the matrix, which is
    a valid fingerprint.
    """

    def __init__(
        self,
        df,
        mrna_arr,
        cnv_arr,
        mut_arr,
        meth_arr,
        smiles_map: dict,
        tokenizer,
        morgan_fp_matrix: np.ndarray,
        drug_to_morgan_idx: dict,
        max_len: int = 512,
    ):
        self.cl_idx = df["cl_idx"].values.astype(np.int32)
        self.drug_idx = df["drug_idx"].values.astype(np.int64)
        self.ic50 = df["ic50_value"].values.astype(np.float32)
        self.drug_names = df["DRUG_NAME"].values
        self.mrna_arr = mrna_arr
        self.cnv_arr = cnv_arr
        self.mut_arr = mut_arr
        self.meth_arr = meth_arr
        self.smiles_map = smiles_map
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.morgan_fp_matrix = morgan_fp_matrix
        self.drug_to_morgan_idx = drug_to_morgan_idx

    def __len__(self) -> int:
        return len(self.ic50)

    def __getitem__(self, idx):
        ci = int(self.cl_idx[idx])
        drug_name = self.drug_names[idx]

        enc = self.tokenizer(
            self.smiles_map.get(drug_name, "C") or "C",
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        fp_row = self.drug_to_morgan_idx.get(drug_name, 0)

        return {
            "mrna": torch.from_numpy(self.mrna_arr[ci].copy()),
            "cnv": torch.from_numpy(self.cnv_arr[ci].copy()),
            "mut": torch.from_numpy(self.mut_arr[ci].copy()),
            "meth": torch.from_numpy(self.meth_arr[ci].copy()),
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "morgan_fp": torch.from_numpy(self.morgan_fp_matrix[fp_row].copy()),
            "ic50": torch.tensor(self.ic50[idx]),
            "drug_idx": torch.tensor(int(self.drug_idx[idx])),
        }
