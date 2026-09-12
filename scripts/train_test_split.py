"""
=============================================================================
Train/Test Splitting 
=============================================================================
This script automates the partitioning of a compressed FASTA file into 
training and testing subsets.

Basic usage:
    python split_fasta.py -i Balanced_Combined.fasta.gz -tr Train_Set.fasta.gz -te Test_Set.fasta.gz -s 0.1

"""

import argparse
import gzip  
from Bio import SeqIO
from sklearn.model_selection import train_test_split

def split_fasta_data(input_file, train_output, test_output, test_size):
    """Splits a compressed FASTA file into training and test sets."""
    
    print(f"Loading '{input_file}'...")

    with gzip.open(input_file, "rt") as handle:
        all_records = list(SeqIO.parse(handle, "fasta"))
    
    print(f"Loaded {len(all_records):,} sequences.")

    # split data
    train_set, test_set = train_test_split(
        all_records, 
        test_size=test_size, 
        random_state=42, 
        shuffle=True
    )

    print(f"Saving {len(train_set):,} Training sequences to '{train_output}'...")
    with gzip.open(train_output, "wt") as train_handle:
        SeqIO.write(train_set, train_handle, "fasta")

    print(f"Saving {len(test_set):,} Test sequences to '{test_output}'...")
    with gzip.open(test_output, "wt") as test_handle:
        SeqIO.write(test_set, test_handle, "fasta")

    print("Done. Train/test split complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split a FASTA.gz file into Train and Test sets.")    
    parser.add_argument("-i", "--input", required=True, help="The input FASTA.gz file to split")
    parser.add_argument("-tr", "--train", required=True, help="Path to save the training set FASTA.gz")
    parser.add_argument("-te", "--test", required=True, help="Path to save the test set FASTA.gz")
    parser.add_argument("-s", "--size", type=float, default=0.1, help="Proportion of the dataset for the test split")    
    args = parser.parse_args()
    
    split_fasta_data(args.input, args.train, args.test, args.size)