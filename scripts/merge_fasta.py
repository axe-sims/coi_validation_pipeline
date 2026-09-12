"""
=============================================================================
FASTA Files Merging 
=============================================================================
This script merges multiple compressed FASTA files (.gz) into a single 
combined output file.

Basic usage:
    python augment_merge.py -i file1.fasta.gz file2.fasta.gz -o combined.fasta.gz

"""

import shutil
import argparse
import os
import gzip  

def merge_fasta_files(input_files, output_file):
    """Merges compressed FASTA files into a single compressed output file."""
    print(f"Combining {len(input_files)} files into '{output_file}'...")
    
    # open the output file with gzip 
    with gzip.open(output_file, "wt", encoding="utf-8") as out:
        for fasta_in in input_files:
            if not os.path.exists(fasta_in):
                print(f"Warning: Could not find '{fasta_in}'. Skipping...")
                continue
                
            print(f"Merging {fasta_in}...")
            # open each input file
            with gzip.open(fasta_in, "rt", encoding="utf-8") as f_in:
                shutil.copyfileobj(f_in, out)
            
            # safety newline in case the last sequence didn't have one
            out.write("\n")

    print("\nMerge complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge multiple FASTA files (.gz).")    
    parser.add_argument("-i", "--inputs", nargs='+', required=True, help="List of input FASTA.gz files to merge")
    parser.add_argument("-o", "--output", required=True, help="Path to the final output FASTA.gz file")    
    args = parser.parse_args()
    
    merge_fasta_files(args.inputs, args.output)