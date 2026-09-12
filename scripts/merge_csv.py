"""
=============================================================================
Dataset CSV Merging 
=============================================================================
This script merges two compressed CSV files (typically corresponding 
to positive and negative feature datasets) into a single combined dataset.

Basic usage:
    python merge_csvs.py --pos Train_Feat_Pos.csv.gz --neg Train_Feat_Neg.csv.gz --out Train_Feat_Combined.csv.gz

"""

import argparse
import gzip
import sys

def merge_csvs(pos_file, neg_file, out_file):
    print(f"Merging Positives: {pos_file}")
    print(f"Merging Negatives: {neg_file}")
    
    try:
        with gzip.open(out_file, 'wt', encoding='utf-8') as f_out:
            
            # writing positives file
            with gzip.open(pos_file, 'rt', encoding='utf-8') as f_pos:
                for line in f_pos:
                    f_out.write(line)
                    
            # writing without the header of the negatives file
            with gzip.open(neg_file, 'rt', encoding='utf-8') as f_neg:
                header_skipped = False
                for line in f_neg:
                    if not header_skipped:
                        header_skipped = True
                        continue
                    f_out.write(line)
                    
        print(f"Success. Files merged to: {out_file}\n")
        
    except Exception as e:
        print(f"Error during merge: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Safely merge two gzipped CSVs.")
    parser.add_argument("--pos", required=True, help="Positive CSV file")
    parser.add_argument("--neg", required=True, help="Negative CSV file")
    parser.add_argument("--out", required=True, help="Output merged CSV file")
    args = parser.parse_args()

    merge_csvs(args.pos, args.neg, args.out)