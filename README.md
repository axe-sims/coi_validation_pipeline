# coi_validation_pipeline
A reproducible research pipeline used to construct balanced genomic datasets for the automated validation of Cytochrome c Oxidase I (COI) sequences. This workflow automates the retrieval, filtering, and splitting of sequence data to train and evaluate supervised machine learning models

This repository contains the Snakemake workflows and Python scripts necessary to:

- Retrieve sequence data from major databases, including MetaCOXI, MIDORI2, and NCBI RefSeq.
- Generate synthetic NUMT sequences to serve as highly homologous "hard negatives."
- Train and optimize several supervised machine learning architectures.
- Evaluate model performance and conduct biological error analyses.
- Perform large-scale external inference assessments.

## Repository Structure

```text
coi_validation_pipeline/
├── scripts/
│   ├── augment_merge.py
│   ├── balance_lengths.py
│   ├── calculate_orfs.py
│   ├── compile_logs.py
│   ├── create_cv_folds.py
│   ├── download_coi_midori2.py
│   ├── download_metacoxi.py
│   ├── download_non_coi_midori2.py
│   ├── download_non_mit_ncbi.py
│   ├── eda_analysis.py
│   ├── ensemble_evaluation_report.py
│   ├── ensemble_model.py
│   ├── extract_features.py
│   ├── final_model_training.py
│   ├── gb_model_evaluation_report.py
│   ├── generate_numts.py
│   ├── generate_prediction_report.py
│   ├── get_taxonomy.py
│   ├── match_class_balance.py
│   ├── merge_csv.py
│   ├── merge_fasta.py
│   ├── model_selection_cv.py
│   ├── nn_model_evaluation_report.py
│   ├── predict_new_data.py
│   ├── rf_model_evaluation_report.py
│   ├── train_test_split.py
│   ├── tuned_cv.py
│   └── xgb_model_evaluation_report.py
├── environment.yml
├── LICENSE
├── README.md
└── Snakefile
```

## Setup

Clone the repository and create the required Conda environment:

```bash
git clone [https://github.com/axe-sims/coi_validation_pipeline.git](https://github.com/axe-sims/coi_validation_pipeline.git)
cd coi_validation_pipeline
conda env create -f environment.yml
conda activate coxi_pipeline
```

## Usage

Before executing the pipeline, open the Snakefile and replace the your.email@example.com placeholder at the top with your actual email address. Next, run the pipeline locally using an allocated number of cores (e.g., 10).

```bash
snakemake --cores 10
```
