# Data sources

No omics data is redistributed in this repository. Every table below is public and is downloaded
from the source named. Paths in `configs/` are placeholders; point them at your local copies.

## Stage 1 — TCGA Pan-Cancer, from UCSC Xena

Download from <https://xenabrowser.net/datapages/>, dataset group "TCGA Pan-Cancer (PANCAN)".

| Layer | File |
|---|---|
| Phenotype and labels | `TCGA_phenotype_denseDataOnlyDownload.tsv` |
| mRNA expression | `EBAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena` (batch-effect adjusted, log2) |
| Copy number | `Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes` |
| Somatic mutation | `mc3.v0.2.8.PUBLIC.nonsilentGene.xena` (non-silent gene-level calls) |
| DNA methylation | `jhu-usc.edu_PANCAN_HumanMethylation450.betaValue_whitelisted.tsv` |
| Methylation probe map | `probeMap_illuminaMethyl450_hg19_GPL16304_TCGAlegacy` |

The methylation matrix is about 41 GB, so the preprocessing notebook reads it in chunks of 10,000
probes and averages probes to gene level as it goes.

**What the cohort reduces to.** Intersecting the five tables on the 15-character TCGA barcode leaves
7,912 tumors across 32 cancer types and 17,574 genes shared by all layers. Keeping cancer types with
at least 100 tumors leaves **22 types and 7,341 tumors**, split 70 / 15 / 15 into **5,138 train,
1,101 validation and 1,102 test** at seed 42. A low-variance filter takes the gene pool to 15,816,
from which variance-coverage selection takes the per-modality panels of 8,011 mRNA, 3,500 copy
number, 2,500 mutation and 6,000 methylation genes.

Patient independence: those 7,912 samples carry 7,912 distinct 12-character patient identifiers, so
no patient appears twice and none spans two partitions. Measured in
[experiment 02](../experiments/02_data_checks_splits_baselines_missingness/).

## Stage 2 — GDSC2 and CCLE, from DepMap

Download from <https://depmap.org/portal/data_page/>.

| Table | File |
|---|---|
| Dose response | `sanger-dose-response.csv`, filtered to GDSC2 |
| Cell-line metadata | `Model.csv` |
| mRNA expression | `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` |
| Copy number | `OmicsCNGeneWGS.csv` |
| Somatic mutation | `OmicsSomaticMutationsMatrixDamaging.csv` |
| DNA methylation | `CCLE_RRBS_TSS_1kb_20180614.txt` |

Drug SMILES are resolved from PubChem by compound name and cached; see
`notebooks/01_preprocessing/gdsc2_ccle_preprocessing_and_splits.ipynb`.

**What the pairs reduce to.** 118,908 GDSC2 measurements give 23,739 unique cell line and drug
pairs. Keeping drugs with at least 50 measured cell lines and cell lines with at least 10 measured
drugs leaves 22,239 pairs over 86 drugs and 703 cell lines; SMILES are found for 74 of the 86 drugs,
leaving 19,010 pairs. Intersecting with the four CCLE omics layers leaves **9,967 pairs over 74
drugs and 388 cell lines**, which is what Stage 2 trains on.

The target is the **natural logarithm of IC50 in µM**: the file reports log2(IC50), which is
multiplied by ln 2. No target value is clipped or winsorized.

Of the 388 cell lines, 311 carry all four measured layers. Methylation coverage is partial for the
rest.

## External validation — CPTAC-3, from the GDC

Open-access files for the 1,344 CPTAC-3 primary tumors used in
[experiment 11](../experiments/11_stage1_external_validation_cptac3/), pulled from
<https://portal.gdc.cancer.gov/> by the scripts in that folder: STAR gene counts as log2(TPM + 1),
EPIC and EPIC v2 methylation beta values, ASCAT copy-number calls from whole-genome sequencing, and
masked somatic MAFs. The harmonization steps that map these onto the TCGA-trained panels are
specified in that experiment's README.

## Trained weights

Checkpoints are not in this repository. The Stage 1 backbone used by every Stage 2 run and by the
external validation is the Kaggle model `proutkarshtiwari/oncobridgev7-95-74acc`, file
`oncobridge_v7_best.pt`, about 331 MB. Each experiment README names the kernel that produced its own
checkpoints.
