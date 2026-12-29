# Reproducing the results

## 1. Install

```bash
git clone https://github.com/proutkarsh3104/OncoBridge.git
cd OncoBridge
pip install -e .
```

Python 3.10 or later. Training at the batch sizes used in the paper needs a CUDA GPU; both stages
ran on two Tesla T4s. CPU works for reading the code and for small-scale testing.

## 2. Get the data

Download the public tables listed in [data-sources.md](data-sources.md). Nothing is redistributed
here.

## 3. Build the Stage 1 dataset

Run `notebooks/01_preprocessing/tcga_multiomics_preprocessing.ipynb` with the paths in
`configs/stage1_data.yaml` pointed at your copies of the Xena tables. It writes one parquet file per
omics layer plus the label table. Reading the 450K methylation matrix is the slow step; the notebook
takes it in chunks of 10,000 probes.

## 4. Train Stage 1

Fill in the paths at the top of `configs/stage1.yaml`, then:

```bash
python -m oncobridge.train.train_stage1 --config configs/stage1.yaml
```

The config is the one the paper used: 140 epochs, batch 64 with 8 accumulation steps, AdamW with
weight decay 3 × 10⁻⁴, one-cycle schedule peaking at 2 × 10⁻⁴ after 15% warm-up, label smoothing
0.05, mixup on half of training batches, and cancer types filtered to those with at least 100
tumors. Gene selection and every scaler are fitted on the training split alone, inside
`select_and_scale_genes`.

About 8 hours on two Tesla T4s. The run prints per-epoch train and validation accuracy, then the
final validation and test metrics.

Two things to expect. Evaluation is non-deterministic at about ±0.1 accuracy points under mixed
precision across two GPUs, so one checkpoint scored twice can differ in the second decimal. And
across three stratified splits Stage 1 scores 95.46% ± 0.48, so a single run lands somewhere in
that range; the per-seed figures are in
[experiment 05](../experiments/05_stage1_repeated_splits_three_seeds/).

## 5. Build the Stage 2 dataset

Run `notebooks/01_preprocessing/gdsc2_ccle_preprocessing_and_splits.ipynb` with the paths in
`configs/stage2_data.yaml` filled in. It needs the gene lists the Stage 1 backbone was trained on,
so that the cell-line omics are aligned to exactly the same panels. It writes the scaled omics
tables, the SMILES map, the Morgan fingerprints and the three split files.

The splits are built before any scaler is fitted, so that the scalers see training cell lines only.
Drug-cold holds out whole Bemis-Murcko scaffold clusters, so its test drugs are structurally new.

## 6. Train Stage 2

```bash
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split warm
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split cell_cold
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split drug_cold
```

`backbone_checkpoint` in the config points at the Stage 1 checkpoint from step 4. Training runs in
two phases, about 100 minutes per split on two T4s. The full specification, including which modules
each phase trains and the two checkpoint-selection rules, is in
[stage2-training-specification.md](stage2-training-specification.md).

`configs/stage2.yaml` carries the early-stopping settings of the submitted runs. To reproduce the
figures the paper now reports, set both patience values past the epoch budget so that early stopping
never fires, and select the checkpoint on within-drug validation correlation. The notebooks in
[experiment 09](../experiments/09_stage2_three_splits_three_seeds/) do exactly that, and are the
closest thing to a one-command reproduction of the reported Stage 2 numbers.

## 7. Reproduce one experiment

Each folder under `experiments/` holds the notebook or script as it ran and the result files it
produced. Several carry the script that rebuilds their summary tables from the stored predictions,
which needs no GPU:

```bash
python experiments/09_stage2_three_splits_three_seeds/results/cross_seed/build_cross_seed_summary.py
python experiments/10_pretraining_vs_random_init_three_seeds/results/paired_tests/paired_per_drug_tests.py
python experiments/06_fusion_designs_average_and_mlp/results/mcnemar_vs_full_model.py
python experiments/08_gene_order_permutation_stage1/results/mcnemar_vs_main_run.py
python experiments/11_stage1_external_validation_cptac3/results/orderings/summarise_orderings.py
```

Each writes its output beside the saved copy of what it produced when it was first run, so the two
can be compared. The scripts carry the absolute paths of the machine they ran on; edit the paths at
the top before running them elsewhere.
