# OncoBridge

A two-stage multi-omics cross-modal transformer for pan-cancer classification and drug response prediction.

OncoBridge first learns a cancer representation from four TCGA molecular layers (mRNA expression, copy number, somatic mutation, DNA methylation), then transfers that representation, frozen, to predict drug sensitivity (IC50) on GDSC2 cell lines. Stage 1 reaches 95.83% test accuracy across 22 cancer types; Stage 2 reaches a Pearson correlation of 0.9423 on the warm-start split and 0.9368 on the cell-cold split.

## Repository structure

```
configs/                        YAML configs for every pipeline stage
src/oncobridge/
  data/
    tcga_preprocessing.py       Stage 1: load, clean, align TCGA omics tables
    gdsc_ccle_preprocessing.py  Stage 2: load, clean, align GDSC2/CCLE tables
    splits.py                   warm / cell-cold / drug-cold splitting + leakage-safe scaling
    fingerprints.py             ECFP4 Morgan fingerprint precomputation
    datasets.py                 PyTorch Dataset classes
  models/
    backbone.py                 OncoBridge-CMT: the four-modality cross-modal transformer
    drug_response.py            Stage 2 drug encoder + cross-attention fusion + regression head
  train/
    train_stage1.py             Stage 1 training entry point
    train_stage2.py             Stage 2 two-phase training entry point
    metrics.py                  Pearson/Spearman/AUROC metrics, pairwise ranking loss
  eval/
    evaluate_stage2.py          Test-set evaluation, Tanimoto ensemble, modality ablation
scripts/
  build_stage2_dataset.py       End-to-end Stage 2 data pipeline (load -> align -> split -> scale -> fingerprints)
```

## Setup

```bash
git clone https://github.com/proutkarsh3104/OncoBridge.git
cd OncoBridge
pip install -e .
```

Requires Python >= 3.10 and a CUDA GPU for training at the batch sizes used in the paper (CPU works for small-scale testing).

## Data

Stage 1 uses TCGA Pan-Cancer multi-omics tables downloaded from [UCSC Xena](https://xenabrowser.net/datapages/):
phenotype/labels, batch-effect-normalized mRNA (Illumina HiSeq RNA-Seq V2), Gistic2-thresholded copy number, non-silent somatic mutation calls, and Illumina HumanMethylation450 beta values with the accompanying probe-to-gene map.

Stage 2 uses GDSC2 dose-response data and CCLE omics downloaded from the [DepMap portal](https://depmap.org/portal/): the Sanger dose-response table, cell-line metadata, and mRNA/CNV/mutation/methylation (RRBS) tables. Drug SMILES are resolved from PubChem.

None of this data is redistributed in this repository — download it from the sources above and point the configs in `configs/` at your local copies.

## Usage

**1. Build the Stage 1 dataset** (aligns TCGA omics tables to a common patient/gene panel):

```bash
python -m oncobridge.data.tcga_preprocessing --config configs/stage1_data.yaml
```

**2. Train the Stage 1 backbone** (OncoBridge-CMT, pan-cancer classification):

```bash
python -m oncobridge.train.train_stage1 --config configs/stage1.yaml
```

**3. Build the Stage 2 dataset** (aligns GDSC2/CCLE to the TCGA gene space, generates the three evaluation splits, precomputes Morgan fingerprints):

```bash
python scripts/build_stage2_dataset.py --config configs/stage2_data.yaml
```

**4. Train the Stage 2 drug-response model** on any of the three splits:

```bash
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split warm
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split cell_cold
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split drug_cold
```

Each config in `configs/` has placeholder paths (`/path/to/...`) — fill these in with your local data and checkpoint locations before running.

## Method summary

- **Stage 1 (OncoBridge-CMT).** Each modality is encoded independently (per-gene importance gate -> token projection -> strided-CNN compression -> pre-norm transformer), exchanged through four layers of cross-modal attention, and fused via a softmax gate into a 1,920-dim patient embedding classified into 22 cancer types.
- **Stage 2.** The Stage 1 encoder is frozen and reused as a cell-line encoder. Drugs are encoded by a dual-branch module combining ChemBERTa-77M SMILES embeddings with 1,024-bit ECFP4 Morgan fingerprints. A cross-attention layer fuses the drug query with the five patient-embedding tokens, and a small MLP regresses ln(IC50). Training runs in two phases: backbone frozen, then partially unfrozen (cross-modal layers, gated fusion, and the last two transformer layers of each modality encoder) at a much lower learning rate.
- **Evaluation.** Three splits probe different generalization regimes: warm-start (random pairs), cell-cold (held-out cell lines), and drug-cold (held-out Bemis-Murcko scaffold clusters, so test drugs are structurally novel). Drug-cold training adds an auxiliary pairwise ranking loss; drug-cold inference optionally blends predictions with a Tanimoto-similarity ensemble over structurally related training drugs.

## Citation

If you use this code, please cite:

> Tiwari, U., Nenavath, H., Verma, H.K. *OncoBridge: A Two-Stage Multi-Omics Cross-Modal Transformer for Pan-Cancer Classification and Drug Response Prediction.*

## License

MIT — see `LICENSE`.
