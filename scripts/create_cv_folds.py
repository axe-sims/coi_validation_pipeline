"""
=============================================================================
Stratified K-Fold Cross-Validation Splitter
=============================================================================
This script creates fold for cross-validation with a stratified split. It
takes a single compressed CSV dataset and outputs pairs of compressed 
train/test CSVs for each fold into a designated output directory.

Basic usage:
    python create_cv_folds.py -i Train_Feat_Cleaned.csv.gz -o results/cv_folds -k 10

"""

import argparse
import pandas as pd
import os
import gzip 
from sklearn.model_selection import StratifiedKFold

def create_cv_folds(input_csv, out_dir, n_splits=10):
    """
    Loads a compressed dataset, splits it into k stratified folds, 
    and saves the train/test splits as individual compressed CSVs.
    """
    # creates the output directory if it doesn't exist yet
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading '{input_csv}' for {n_splits}-fold cross-validation...")
    df = pd.read_csv(input_csv)

    if 'Label' not in df.columns:
        raise ValueError("Error: The dataset must contain a 'Label' column for stratified splitting.")

    X = df.drop(columns=['Label'])
    y = df['Label']

    # shuffle=True: data is randomized before splitting
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    print(f"Generating {n_splits} folds...")
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        train_fold = df.iloc[train_idx]
        test_fold = df.iloc[test_idx]

        train_path = os.path.join(out_dir, f"fold_{fold}_train.csv.gz")
        test_path = os.path.join(out_dir, f"fold_{fold}_test.csv.gz")

        train_fold.to_csv(train_path, index=False, compression='gzip')
        test_fold.to_csv(test_path, index=False, compression='gzip')
        
        print(f"Saved Fold {fold}: {len(train_fold):,} train | {len(test_fold):,} test")

    print(f"\nDone. Saved {n_splits * 2} compressed files to '{out_dir}/'\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Stratified K-Folds for Cross Validation from compressed data")
    parser.add_argument("-i", "--input", required=True, help="Input CSV.gz file")
    parser.add_argument("-o", "--outdir", required=True, help="Output directory to save the folds")
    parser.add_argument("-k", "--folds", type=int, default=10, help="Number of folds (default: 10)")
    
    args = parser.parse_args()
    
    create_cv_folds(args.input, args.outdir, args.folds)