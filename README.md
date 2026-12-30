# OncoBridge

**A transferable cross-modal multi-omics framework for pan-cancer classification and drug-response prediction.**

OncoBridge learns one representation of a tumor from four molecular layers — mRNA expression, copy
number, somatic mutation and DNA methylation — and uses it for two tasks. Stage 1 classifies 22
TCGA cancer types from that representation. Stage 2 transfers the same encoder to cell lines and
predicts the response to a drug, given the drug's structure, as ln(IC50).

This repository holds the code, the notebooks that produced the published results, and the thirteen
controls run for the revision of the manuscript, each with its result files and its own README.

```
src/oncobridge/     the model and the training loops as a package
configs/            the settings used in the paper
notebooks/          preprocessing, Stage 1, Stage 2 and the ablations, as they ran
experiments/        thirteen controls and checks, with results and figures
results/            the summary tables, gathered in one place
docs/               data sources, how to reproduce each stage, the Stage 2 specification
```

- [docs/reproducing.md](docs/reproducing.md) — install, build the datasets, train both stages
- [docs/data-sources.md](docs/data-sources.md) — every public table used, and what the cohorts reduce to
- [experiments/README.md](experiments/README.md) — what each experiment asked and what it showed

## The framework

**Stage 1, OncoBridge-CMT (82.7M parameters).** Each modality is encoded on its own: a per-gene
sigmoid gate, a projection of every gene value to a token, a strided 1D convolution that compresses
the token sequence, and a pre-norm transformer over the result. Four layers of cross-modal attention
then let each modality attend over the tokens of the other three. A softmax gate fuses the four
class tokens into one patient embedding, which a small classifier maps to 22 cancer types. Because
the fusion weights are per-sample, they can be read back to see which layer the model drew on for a
given tumor.

**Stage 2, drug response.** The Stage 1 encoder is reused as a cell-line encoder. Drugs are encoded
by two branches, a ChemBERTa-77M embedding of the SMILES string and a 1,024-bit ECFP4 Morgan
fingerprint, concatenated into one drug embedding. A cross-attention layer lets the drug attend over
the five tokens of the cell-line embedding, and an MLP regresses ln(IC50). Training runs in two
phases: the encoder is held fixed while the new modules learn, then its cross-modal layers, its
fusion gate and the last two transformer layers of each modality encoder are unfrozen at much lower
learning rates. Phase 2 trains 45,139,077 parameters.

**Three evaluation settings.** Warm-start holds out random cell line and drug pairs. Cell-cold holds
out whole cell lines, so the test cell lines are unseen. Drug-cold holds out whole Bemis-Murcko
scaffold clusters, so the test drugs are structurally new.

The model predicts cancer type and IC50 values. It does not recommend therapy, and the repository
makes no gene-to-drug causal claim.

## Results

### Stage 1, pan-cancer classification

22 cancer types, 7,341 tumors with all four layers, split 5,138 / 1,101 / 1,102 at seed 42. No
patient appears in more than one partition. Metrics are on the 1,102 held-out tumors.

| | Test accuracy | Weighted F1 | Macro F1 | MCC |
|---|---|---|---|---|
| Reported run (seed 42) | **95.83%** | 0.9581 | 0.9488 | 0.9560 |
| Mean over three stratified splits (seeds 42, 101, 202) | 95.46% ± 0.48 | 0.9543 ± 0.0054 | 0.9454 ± 0.0053 | 0.9522 ± 0.0051 |

The three-run spread is [experiment 05](experiments/05_stage1_repeated_splits_three_seeds/); the
reported figure is the highest of the three and sits inside the spread. Evaluation is
non-deterministic at about ±0.1 accuracy points under mixed precision across two GPUs, so one
checkpoint scored twice can differ in the second decimal.

### Stage 1 on an independent cohort

The same model, unchanged and not retrained, scored on **1,344 CPTAC-3 primary tumors** from a
different consortium, on different platforms and from different sites. Figures are the mean over
four cohort orderings.

| Label set | Accuracy | Macro F1 | Chance |
|---|---|---|---|
| The nine cancer types CPTAC-3 contains | **89.04% ± 0.52** | 0.836 ± 0.013 | 11% |
| All 22 trained types | 78.33% ± 0.19 | 0.802 ± 0.010 | 4.5% |

The two rows differ in which answers the model is allowed to give, from the same forward pass. Of
the errors in the 22-way setting, 76% are assignments to cancer types the cohort does not contain.
Two controls separate the change of cohort from the change of data-processing route:
[experiment 12](experiments/12_processing_route_control_717_patients/) re-derives 717 TCGA patients
through the external route, and [experiment 13](experiments/13_matched_pipeline_control_440_patients/)
puts the same 440 patients through both routes. Details and the full harmonization procedure are in
[experiment 11](experiments/11_stage1_external_validation_cptac3/).

### Stage 2, drug response

One protocol across all three settings, three seeds each. Within-drug metrics are computed inside
each drug with at least 5 test pairs and averaged over drugs.

| Setting | Drugs | Pooled PCC | Drug-mean baseline, pooled PCC | Within-drug PCC | Within-drug AUROC |
|---|---|---|---|---|---|
| Warm-start | 60 | 0.945 ± 0.001 | 0.932 | **0.391 ± 0.025** | **0.655 ± 0.028** |
| Cell-cold | 71 | 0.936 ± 0.003 | 0.939 | 0.229 ± 0.017 | 0.604 ± 0.013 |
| Drug-cold | 11 | 0.138 ± 0.086 | — | 0.246 ± 0.018 | 0.632 ± 0.010 |

The baseline column is a lookup that predicts each drug's training-mean ln(IC50) for every cell
line, with no cell-line information at all. It reaches a pooled correlation close to the model's,
because a correlation pooled over cell line and drug pairs largely measures which drug a pair
concerns: across training pairs the per-drug mean responses have a standard deviation of 2.27
against 0.69 for the per-cell-line means. Pooled figures are therefore reported with that baseline
beside them. The within-drug columns are where cell-line-level skill shows: the baseline has no
within-drug correlation by construction, and an AUROC of 0.5. The drug-cold setting rests on eleven
drugs. Measurements: [experiment 09](experiments/09_stage2_three_splits_three_seeds/) and
[experiment 02](experiments/02_data_checks_splits_baselines_missingness/).

### What pretraining on TCGA contributes

The same Stage 2 model, trained from the TCGA-pretrained encoder and from random initialization at
an identical budget, three seeds an arm, warm split:

| Arm | Within-drug PCC | Within-drug AUROC |
|---|---|---|
| TCGA-pretrained | **0.3906 ± 0.0248** | 0.6550 ± 0.0279 |
| Randomly initialized | 0.2793 ± 0.0279 | 0.6061 ± 0.0144 |

The seed ranges do not overlap on within-drug PCC: the weakest pretrained seed scores 0.3691 against
0.3101 for the strongest randomly initialized one. Paired across the 60 drugs, seed-mean against
seed-mean, the difference is +0.111 at p = 0.0036, and all nine seed pairings favor pretraining. The
AUROC difference is directional only. Both arms read the same TCGA-selected gene panel, so the
control is free of pretrained weights while remaining TCGA-informed through the panel. This is
measured on cell lines seen during Stage 2 training.
[Experiment 10](experiments/10_pretraining_vs_random_init_three_seeds/).

### How much of the encoder Stage 2 should adapt

Warm split, seed 42, one run per arm, checkpoints chosen on within-drug validation correlation:

| Phase 2 trains | Within-drug PCC | Within-drug AUROC | Trainable parameters |
|---|---|---|---|
| Nothing in the encoder | 0.3319 | 0.6334 | 2,542,721 |
| **Part of the encoder (the reported model)** | **0.4177** | **0.6842** | 45,139,077 |
| The whole model | 0.3498 | 0.6361 | 83,479,600 |

Paired across 60 drugs, partial adaptation is ahead of both at p = 0.0066 and p = 0.0090.
[Experiment 07](experiments/07_finetuning_depth_frozen_partial_full/).

### What the controls say about the architecture

Three components were tested by replacing them, each at one seed per arm on the Stage 1 task.

- **The per-gene gate.** Replacing it with the identity gives 96.19% against 95.83% with it. Each arm
  is one run and the gap is well inside the 0.48-point spread across seeds, so no difference is
  established: Stage 1's accuracy does not depend on the gate. What the gate does provide is a
  per-gene importance vector that can be read off the trained model, and a readout of it is in
  [experiment 03](experiments/03_gene_gate_control_stage1/).
- **The fusion design.** Average fusion gives 96.10% and an MLP 96.01% against 95.83% for the
  cross-modal attention, paired McNemar p = 0.73 and 0.86 over the same 1,102 tumors. All four
  designs sit within 0.9 accuracy points with nothing significant, so Stage 1 is robust to how the
  layers are combined. The attention-based design is kept for what it exposes: its fusion weights
  are near one-hot and the layer each tumor routes to follows its cancer type.
  [Experiment 06](experiments/06_fusion_designs_average_and_mlp/).
- **Gene order.** Permuting every modality's gene columns gives 94.83% against 95.83%, paired
  p = 0.17, so the strided convolution does not rely on the order genes happen to sit in.
  [Experiment 08](experiments/08_gene_order_permutation_stage1/).

### Data checks

Patient independence, per-modality missingness and the effect of fitting every imputation fill on
the training split alone are measured in
[experiment 02](experiments/02_data_checks_splits_baselines_missingness/) and
[experiment 04](experiments/04_imputation_train_only_fill_check/). The published pipeline computes
mRNA gene means and methylation probe medians across all samples; recomputing every fill from the
5,138 training tumors alone selects exactly the same genes and moves the standardized input by
0.0001 standard deviations on average, with no entry past a tenth of a standard deviation.

## Quick start

```bash
git clone https://github.com/proutkarsh3104/OncoBridge.git
cd OncoBridge
pip install -e .

# fill in the paths in configs/, then
python -m oncobridge.train.train_stage1 --config configs/stage1.yaml
python -m oncobridge.train.train_stage2 --config configs/stage2.yaml --split warm
```

Python 3.10 or later, and a CUDA GPU for training. No omics data is redistributed here; download it
from the public sources in [docs/data-sources.md](docs/data-sources.md). Trained checkpoints are
hosted on Kaggle and each experiment's README names the kernel that holds its own.

The preprocessing that builds both datasets lives in `notebooks/01_preprocessing/`, which is the code
that produced the data used in the paper. Full instructions, including how to reproduce the reported
Stage 2 protocol and how to rebuild any experiment's summary tables without a GPU, are in
[docs/reproducing.md](docs/reproducing.md).

## Citation

> Tiwari, U., Nenavath, H., Verma, H.K. *OncoBridge: a transferable cross-modal multi-omics framework for pan-cancer classification and drug-response prediction.*

## License

MIT — see [LICENSE](LICENSE).
