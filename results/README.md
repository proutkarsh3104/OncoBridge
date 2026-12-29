# Results tables

Copies of the summary tables the experiments produced, gathered here so the main numbers can be read
without opening each experiment folder. Every file is a copy of the one named under "Source", which
is where the script that builds it also lives.

| File | What it holds | Source |
|---|---|---|
| `stage1_three_runs.csv` | Stage 1 test metrics for seeds 42, 101 and 202, with the mean, SD and 95% interval across the three | [experiment 05](../experiments/05_stage1_repeated_splits_three_seeds/) |
| `stage2_by_split.csv` | Stage 2 pooled and within-drug metrics per split, mean and SD over three seeds | [experiment 09](../experiments/09_stage2_three_splits_three_seeds/) |
| `stage2_per_seed.csv` | The same, one row per split and seed, with the selected phase-2 epoch | [experiment 09](../experiments/09_stage2_three_splits_three_seeds/) |
| `stage2_baselines.csv` | Pooled metrics for the drug-mean, drug-only, cell-mean and global-mean baselines on the warm and cell-cold test sets | [experiment 02](../experiments/02_data_checks_splits_baselines_missingness/) |
| `pretraining_control_by_seed.csv` | Within-drug PCC and AUROC for the pretrained and randomly initialized arms, per seed | [experiment 10](../experiments/10_pretraining_vs_random_init_three_seeds/) |
| `finetuning_depth.csv` | Frozen, partial and full fine-tuning under both checkpoint-selection rules, with trainable parameter counts | [experiment 07](../experiments/07_finetuning_depth_frozen_partial_full/) |
| `finetuning_depth_paired_tests.csv` | Paired per-drug tests between those three arms | [experiment 07](../experiments/07_finetuning_depth_frozen_partial_full/) |
| `external_validation_cptac3.csv` | CPTAC-3 accuracy and macro F1 for each of the four cohort orderings, with the mean and SD | [experiment 11](../experiments/11_stage1_external_validation_cptac3/) |

Per-drug tables, per-class tables, prediction arrays and run logs are in each experiment's own
`results/` folder.
