# Notebooks

The notebooks that produced the published results, with their outputs kept. They ran on Kaggle,
except where a README says otherwise, so their paths point at Kaggle datasets. The package in
`src/` is the same model and the same training loops as a library; these notebooks are the record of
what ran.

## 01_preprocessing

| Notebook | What it builds |
|---|---|
| `tcga_multiomics_preprocessing.ipynb` | The Stage 1 dataset: loads the five TCGA tables, maps methylation probes to genes in chunks, intersects patients and genes across all four layers, and writes the aligned matrices and labels |
| `gdsc2_ccle_preprocessing_and_splits.ipynb` | The Stage 2 dataset: GDSC2 dose response to ln(IC50), SMILES from PubChem, the four CCLE omics layers aligned to the TCGA gene panels, the warm, cell-cold and drug-cold splits, the scalers fitted on training cell lines, and the Morgan fingerprints |

## 02_stage1

| Notebook | What it is |
|---|---|
| `stage1_22class_reported_run.ipynb` | **The run the paper reports.** 22 cancer types, seed 42, held-out test accuracy 95.83%, weighted F1 0.9581, macro F1 0.9488, MCC 0.9560, best validation accuracy 94.73% |
| `stage1_22class_main.ipynb` | The same configuration run on Kaggle. Its log prints a test accuracy 0.09 points below the 95.83% above, which is the size of the evaluation noise: Stage 1 scoring is non-deterministic at about ±0.1 accuracy points under mixed precision across two GPUs |
| `stage1_22class_no_test_split.ipynb` | The 80 / 20 variant, with no held-out test set |
| `stage1_32class.ipynb`, `stage1_32class_class_weighted.ipynb` | All 32 cancer types that carry four omics layers, including the ten with fewer than 100 tumors |

## 03_stage2

`stage2_warm_split.ipynb`, `stage2_cell_cold_split.ipynb` and `stage2_drug_cold_split.ipynb` are the
Stage 2 runs as first submitted: early stopping on, checkpoints chosen on pooled validation
correlation, and no seed set. The results the paper now reports come from the same recipe run to its
full budget with checkpoints chosen on within-drug validation correlation and an explicit seed, in
[experiment 09](../experiments/09_stage2_three_splits_three_seeds/). Both protocols are specified in
[docs/stage2-training-specification.md](../docs/stage2-training-specification.md).

## 04_ablations

| Folder | What it varies |
|---|---|
| `modality/22class/`, `modality/32class/` | Which omics layers the model receives: mRNA alone, then with copy number, then with mutation, then all four |
| `class_count/` | The minimum tumors per cancer type, which sets how many classes the task has: 22 classes at a 100-tumor cut-off, 28 at a 50-tumor cut-off, each with and without a held-out test set |
| `stage1_gene_analysis.ipynb` | Gene-level analysis of the trained Stage 1 model |
| `stage2_ablation.ipynb` | The Stage 2 modality ablation |

The 22-class arm of `class_count/` is the reported run, kept in `02_stage1/` as
`stage1_22class_reported_run.ipynb`.
