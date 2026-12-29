# Stage 2 training specification

Everything below is read out of the notebooks and run logs in `notebooks/03_stage2/` and
`experiments/`, and matches `configs/stage2.yaml`.

## Optimizer and schedule, both phases

| Item | Value |
|---|---|
| Optimizer | AdamW, one parameter group per module with its own learning rate |
| Schedule | `OneCycleLR`, cosine annealing, `pct_start` 0.10, `div_factor` 10, `final_div_factor` 100 |
| Batch size | 32, with 4 gradient-accumulation steps |
| Precision | mixed precision, gradient clipping at 1.0 |
| Loss | mean squared error on ln(IC50). Drug-cold training adds a within-drug pairwise hinge ranking loss, weight 0.30 and margin 0.10 |

## Phase 1 — backbone frozen

| Item | Value |
|---|---|
| Trainable | drug encoder, cross-attention fusion, regression head, and ChemBERTa blocks 6 to 11: **2,542,721 parameters** |
| Budget | 25 epochs |
| Peak learning rate | 5 × 10⁻⁴, with the ChemBERTa group at one tenth of it |
| Weight decay | 1 × 10⁻⁴ |

## Phase 2 — partial unfreezing

| Item | Value |
|---|---|
| Trainable | the above plus the backbone's cross-modal layers, its gated fusion, and the last 2 transformer layers of each modality encoder: **45,139,077 parameters** |
| Budget | 30 epochs |
| Peak learning rates | head 1 × 10⁻⁴, cross-modal 5 × 10⁻⁵, ChemBERTa 2 × 10⁻⁵, projections 1 × 10⁻⁴, modality-encoder layers 5 × 10⁻⁶ |
| Weight decay | 1 × 10⁻⁴ |

The phase-2 count is what the paper's reported Stage 2 model trains;
[experiment 07](../experiments/07_finetuning_depth_frozen_partial_full/) also runs a fully frozen
arm (2,542,721 trainable) and a fully unfrozen one (83,479,600 trainable) for comparison.

## Checkpoint selection

Two protocols appear in this repository and the difference matters when comparing numbers.

- **As submitted** (`notebooks/03_stage2/`): early stopping on, patience 7 in phase 1 and 10 in
  phase 2, monitoring pooled validation Pearson correlation. No seed was set.
- **As reported after the revision** (every experiment folder): early stopping off, both phases run
  the full 25 + 30 epochs, and the reported checkpoint is the epoch with the best **within-drug**
  validation Pearson correlation. Every run sets an explicit seed. The pooled-selection numbers are
  saved alongside, so either rule can be read off the result files.

Selected phase-2 epochs under the reported protocol are listed per run in
`experiments/09_stage2_three_splits_three_seeds/results/cross_seed/stage2_matched_per_seed.csv`.

## Drug encoder

`DeepChem/ChemBERTa-77M-MLM`, loaded from its public pretrained checkpoint, maximum SMILES length
512. The embedding layer and the first 6 transformer blocks are frozen; the upper 6 blocks are
fine-tuned, at 5 × 10⁻⁵ in phase 1 and 2 × 10⁻⁵ in phase 2. The second branch projects a 1,024-bit
ECFP4 Morgan fingerprint, radius 2. Each branch projects to 192 dimensions and the two are
concatenated into the 384-dimensional drug embedding.

## Metrics

Defined in `src/oncobridge/train/metrics.py` and used unchanged by every run.

- **Pooled** Pearson and Spearman correlation, RMSE and R² over all test pairs.
- **Within-drug** Pearson and Spearman: computed inside each drug that has at least 5 test pairs,
  then averaged unweighted over drugs. Warm scores 60 drugs, cell-cold 71, drug-cold 11.
- **Within-drug AUROC**: within each drug, the cell lines below that drug's median ln(IC50) are the
  sensitive class, and the metric asks whether the predictions rank them above the rest.

Pooled and within-drug figures answer different questions on this task. A lookup that predicts each
drug's training mean for every cell line, with no cell-line information at all, reaches pooled
Pearson 0.932 on warm and 0.939 on cell-cold, and has no within-drug correlation by construction.
Pooled figures are therefore reported with that baseline beside them;
[experiment 02](../experiments/02_data_checks_splits_baselines_missingness/) has the measurement.
