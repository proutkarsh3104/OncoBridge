# Experiments

Thirteen controls and checks run for the revision of the OncoBridge manuscript. Each folder holds
the notebook or script exactly as it ran, its result files, its figures, and a README saying what
the experiment was, what it showed and what the caveats are.

Numbering follows the order the experiments were executed. Trained checkpoints are not in this
repository: they stay on Kaggle, and each README names the kernel that holds them.

| # | Experiment | Question | In one line |
|---|---|---|---|
| [01](01_pretraining_vs_random_init_warm_seed42/) | Pretraining control, warm split, seed 42 | Does the Stage 2 result need the pretrained encoder? | Superseded by run 10, which repeats it at the reported protocol with three seeds an arm |
| [02](02_data_checks_splits_baselines_missingness/) | Split independence, baselines, missingness | Are the splits clean, and what does a baseline with no cell-line information score? | 7,912 samples carry 7,912 distinct patients, no patient spans a split; a drug-mean lookup reaches pooled PCC 0.932 warm and 0.939 cell-cold; missingness measured per modality |
| [03](03_gene_gate_control_stage1/) | Gene-importance gate removed | Does Stage 1 accuracy depend on the gate? | 96.19% without the gate against 95.83% with it, one seed an arm, so the gap is not established and accuracy does not depend on the gate. The companion readout shows every trained gate at its initialization value |
| [04](04_imputation_train_only_fill_check/) | Imputation fitted on training samples alone | How far does the input move if every fill value is recomputed from the training split? | The selected gene sets are identical and the standardized input moves 0.0001 SD on average, with no entry past 0.1 SD |
| [05](05_stage1_repeated_splits_three_seeds/) | Stage 1 on three stratified splits | What is the run-to-run spread of Stage 1? | 95.46% ± 0.48 test accuracy over seeds 42, 101 and 202; the reported figure is the highest of the three and sits inside the spread |
| [06](06_fusion_designs_average_and_mlp/) | Average and MLP fusion | Does the cross-modal attention carry Stage 1's accuracy? | Four fusion designs within 0.9 accuracy points, paired McNemar p = 0.73 and 0.86, so no design is distinguishable. The readout shows near one-hot fusion weights that follow cancer type |
| [07](07_finetuning_depth_frozen_partial_full/) | Frozen, partial and full fine-tuning | How much of the transferred encoder should Stage 2 adapt? | Partial fine-tuning reaches within-drug PCC 0.4177 against 0.3319 frozen and 0.3498 full, paired across 60 drugs at p = 0.0066 and 0.0090, and trains 45,139,077 parameters in phase 2 |
| [08](08_gene_order_permutation_stage1/) | Gene columns permuted | Does the strided convolution rely on gene order? | 94.83% permuted against 95.83%, paired p = 0.17 on the same 1,102 tumors, so gene order is not what the convolution exploits |
| [09](09_stage2_three_splits_three_seeds/) | **Stage 2, the reported results** | What does Stage 2 score on each split? | One protocol on warm, cell-cold and drug-cold at three seeds each. Within-drug PCC / AUROC: warm 0.391 / 0.655, cell-cold 0.229 / 0.604, drug-cold 0.246 / 0.632 over eleven drugs |
| [10](10_pretraining_vs_random_init_three_seeds/) | Pretraining control at the reported protocol | Does TCGA pretraining improve drug-response prediction? | Within-drug PCC 0.3906 ± 0.0248 pretrained against 0.2793 ± 0.0279 randomly initialized, three seeds an arm, seed ranges apart, paired across 60 drugs at p = 0.0036. Warm split |
| [11](11_stage1_external_validation_cptac3/) | **Stage 1 external validation** | Does Stage 1 hold on a cohort from another consortium? | 1,344 CPTAC-3 tumors score 89.04 ± 0.52% among the nine cancer types the cohort contains and 78.33 ± 0.19% over all 22, macro F1 0.802 ± 0.010, as the mean over four cohort orderings |
| [12](12_processing_route_control_717_patients/) | Processing-route control, 717 patients | How much of the external drop is the data-processing route? | 717 TCGA patients re-derived through the external route score 86.33% over 22 classes and 94.98% over the nine types, alike in training-split and test-split members |
| [13](13_matched_pipeline_control_440_patients/) | Matched-pipeline control, 440 patients | The same patients through both routes | 99.77% through the original pipeline against 86.82% through the external one, isolating the processing route at 13.0 points on the 22-class scale |

## Conventions

- `notebook/` or `scripts/`: the code as it ran. Scripts that ran outside Kaggle carry the absolute
  paths of the machine they ran on.
- `results/`: metrics, per-item CSVs, result JSON, prediction arrays and the full run log. Every
  table in a README can be recomputed from these files, and several folders carry the script that
  does it.
- `figures/`: the figures a run produced, at the resolution the notebook saved them.
- Every seed count is stated. Where an experiment has one seed an arm, its README says that the
  difference is not established.
