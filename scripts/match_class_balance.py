"""
=============================================================================
Dataset Size Balancing 
=============================================================================
This script balances the total sequence count between two independent 
FASTA files by downsampling the majority class to match the minority class.

Basic usage:
    python match_balance.py \
        -f1 Positives.fasta.gz \
        -f2 Negatives.fasta.gz \
        -o1 Balanced_Positives.fasta.gz \
        -o2 Balanced_Negatives.fasta.gz \
        -s 42

"""

import argparse
import random
import gzip
from Bio import SeqIO

def match_balance(fasta1, fasta2, out1, out2, seed=42):
    random.seed(seed)
    
    print(f"Loading {fasta1}...")
    with gzip.open(fasta1, "rt") as f1:
        records1 = list(SeqIO.parse(f1, "fasta"))
        
    print(f"Loading {fasta2}...")
    with gzip.open(fasta2, "rt") as f2:
        records2 = list(SeqIO.parse(f2, "fasta"))
        
    count1, count2 = len(records1), len(records2)
    min_count = min(count1, count2)
    
    print(f"Dataset 1: {count1:,} sequences")
    print(f"Dataset 2: {count2:,} sequences")
    print(f"Balancing both to match the minority class: {min_count:,} sequences")
    
    # downsample the larger dataset to the size of the smaller one
    if count1 > min_count:
        print("Subsampling Dataset 1...")
        records1 = random.sample(records1, min_count)
    if count2 > min_count:
        print("Subsampling Dataset 2...")
        records2 = random.sample(records2, min_count)
        
    # shuffle the final data 
    random.shuffle(records1)
    random.shuffle(records2)
        
    # save the balanced files
    print("Saving final balanced files...")
    with gzip.open(out1, "wt") as o1:
        SeqIO.write(records1, o1, "fasta")
        
    with gzip.open(out2, "wt") as o2:
        SeqIO.write(records2, o2, "fasta")
        
    print("Completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Balances the number of sequences between two FASTA files.")
    parser.add_argument("-f1", "--fasta1", required=True, help="First FASTA file (e.g., Positives)")
    parser.add_argument("-f2", "--fasta2", required=True, help="Second FASTA file (e.g., Negatives)")
    parser.add_argument("-o1", "--out1", required=True, help="Balanced output 1")
    parser.add_argument("-o2", "--out2", required=True, help="Balanced output 2")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed for reproducibility")
    
    args = parser.parse_args()
    match_balance(args.fasta1, args.fasta2, args.out1, args.out2, args.seed)