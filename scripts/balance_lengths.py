"""
=============================================================================
2D Stratified Sequence Balancing 
=============================================================================
This script performs a 2D stratified downsampling of a FASTA dataset to ensure
it is balanced across both taxonomic diversity and sequence length.

It reads an input FASTA and a corresponding taxonomy CSV, and groups every
sequence into a 2D bucket (e.g., "Arthropoda + 600-700bp"). It then randomly 
downsamples overrepresented buckets to a maximum limit (--target_per_bin), 
while keeping all sequences from underrepresented buckets.

Leftover (discarded) sequences can be saved to a separate file for later 
inference testing, and a detailed Markdown summary report of the sampling 
process is generated.

Basic usage:
    python balance_lengths.py --input raw.fasta.gz --taxa_csv taxa.csv.gz --output balanced.fasta.gz --group_by_rank Class --target_per_bin 1000 --summary_report report.md

"""

import argparse
import random
import os
import sys
import gzip
import csv
from collections import defaultdict
from Bio import SeqIO

def load_taxa_mapping(taxa_csv, rank="Phylum"):
    """Creates a dictionary mapping Sequence ID -> Taxonomic Rank."""
    print(f"Loading taxonomy index from {taxa_csv}...")
    print(f"Extracting '{rank}' for 2D Stratification...")
    
    id_to_taxon = {}
    
    with gzip.open(taxa_csv, "rt") as f:
        reader = csv.DictReader(f)
        if rank not in reader.fieldnames:
            print(f"Error: Rank '{rank}' not found. Available: {reader.fieldnames}")
            sys.exit(1)
            
        for row in reader:
            id_to_taxon[row['Header']] = row[rank]
            
    print(f"Mapped {len(id_to_taxon):,} sequence IDs to their {rank}.")
    return id_to_taxon

def balance_stratified(args):
    # loading taxonomy mapping
    id_to_taxon = load_taxa_mapping(args.taxa_csv, args.group_by_rank)
    
    # nested dictionary: {Taxon: {Length Bin: [IDs]}}
    stratified_bins = defaultdict(lambda: defaultdict(list))
    
    bin_size = args.max_cap / args.num_bins
    skipped_len = 0
    skipped_missing_taxa = 0
    total_parsed = 0
    
    print(f"\nPass 1: Analyzing sequence lengths and building 2D buckets from {args.input}...")
    
    # read lengths and assign to bins
    handle = gzip.open(args.input, "rt") if args.input.endswith('.gz') else open(args.input, "r")
    
    for record in SeqIO.parse(handle, "fasta"):
        total_parsed += 1
        
        taxon = id_to_taxon.get(record.id)
        if not taxon:
            skipped_missing_taxa += 1
            continue
            
        seq_len = len(record.seq)
        if seq_len < args.min_len:
            skipped_len += 1
            continue
            
        # determine length bin
        bin_idx = int(seq_len // bin_size)
        if bin_idx >= args.num_bins - 1:
            bin_label = f">={int((args.num_bins - 1) * bin_size)}bp"
        else:
            bin_label = f"{int(bin_idx * bin_size)}-{int((bin_idx + 1) * bin_size) - 1}bp"
            
        stratified_bins[taxon][bin_label].append(record.id)
        
    handle.close()
    
    print(f"Parsed {total_parsed:,} sequences.")
    if skipped_len > 0: print(f"Skipped {skipped_len:,} too short (<{args.min_len}bp).")
    if skipped_missing_taxa > 0: print(f"Skipped {skipped_missing_taxa:,} missing from taxa CSV.")

    # sampling the buckets
    ids_to_keep = set()
    
    # markdown report
    report_lines = [
        f"# 2D Stratification Summary Report",
        f"- **Input File:** {args.input}",
        f"- **Grouping Rank:** {args.group_by_rank}",
        f"- **Target per Bin:** {args.target_per_bin}",
        f"\n---\n"
    ]
    
    print(f"\nPass 2: Sampling max {args.target_per_bin} sequences per (Taxon + Length) bucket...")
    
    # sorting key for length bins so the table is readable
    def bin_sort_key(b_label):
        return int(b_label.split('-')[0].replace('>=', '').replace('bp', ''))

    for taxon, length_dict in sorted(stratified_bins.items()):
        taxon_orig_total = 0
        taxon_kept_total = 0
        
        report_lines.append(f"### {taxon}")
        report_lines.append("| Length Bin | Original Count | Kept Count | Downsampled? |")
        report_lines.append("|---|---:|---:|:---:|")
        
        for b_label in sorted(length_dict.keys(), key=bin_sort_key):
            ids = length_dict[b_label]
            orig_count = len(ids)
            taxon_orig_total += orig_count
            
            if orig_count <= args.target_per_bin:
                ids_to_keep.update(ids)
                kept_count = orig_count
                downsampled_flag = ""
            else:
                sampled = random.sample(ids, args.target_per_bin)
                ids_to_keep.update(sampled)
                kept_count = args.target_per_bin
                downsampled_flag = "YES"
                
            taxon_kept_total += kept_count
            
            # add row to markdown table
            report_lines.append(f"| {b_label} | {orig_count:,} | {kept_count:,} | {downsampled_flag} |")
            
        report_lines.append(f"\n**Total for {taxon}:** Original = {taxon_orig_total:,} | Kept = {taxon_kept_total:,}\n")
        print(f"  - {taxon}: Kept {taxon_kept_total:,} sequences (out of {taxon_orig_total:,}) across {len(length_dict)} length bins.")

    # write the report file
    if args.summary_report:
        os.makedirs(os.path.dirname(os.path.abspath(args.summary_report)), exist_ok=True)
        with open(args.summary_report, "w", encoding="utf-8") as f:
            f.write("\n".join(report_lines))
        print(f"\n[+] Detailed markdown report saved to: {args.summary_report}")
        
    # free RAM
    del stratified_bins
    del id_to_taxon
    
    print(f"\nFinal Dataset Size: {len(ids_to_keep):,} sequences.")
    print(f"Extracting sequences...")

    # extract the actual DNA sequences
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    
    in_handle = gzip.open(args.input, "rt") if args.input.endswith('.gz') else open(args.input, "r")
    out_handle = gzip.open(args.output, "wt") if args.output.endswith('.gz') else open(args.output, "w")
    
    # check if user wants to save the discarded sequences
    if args.out_discarded:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_discarded)), exist_ok=True)
        discard_handle = gzip.open(args.out_discarded, "wt") if args.out_discarded.endswith('.gz') else open(args.out_discarded, "w")

    extracted_count = 0
    discarded_count = 0
    
    for record in SeqIO.parse(in_handle, "fasta"):
        if record.id in ids_to_keep:
            SeqIO.write(record, out_handle, "fasta")
            extracted_count += 1
        else:
            if args.out_discarded:
                SeqIO.write(record, discard_handle, "fasta")
            discarded_count += 1
            
    in_handle.close()
    out_handle.close()
    
    print(f"\nSuccess. Extracted {extracted_count:,} stratified sequences to {args.output}.")
    
    if args.out_discarded:
        discard_handle.close()
        print(f"Saved {discarded_count:,} leftover sequences to {args.out_discarded}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="2D Stratified Balancing: Balances sequences across both Taxonomy and Length.") 
    parser.add_argument("--input", required=True, help="Input FASTA (.gz)")
    parser.add_argument("--output", required=True, help="Output balanced FASTA (.gz)")
    parser.add_argument("--taxa_csv", required=True, help="Path to your generated Taxa CSV index")
    parser.add_argument("--out_discarded", type=str, required=False, help="Path to save the leftover sequences")
    parser.add_argument("--group_by_rank", type=str, default="Phylum", help="Taxonomic rank to group by (e.g., Phylum, Class, Order)")
    parser.add_argument("--num_bins", type=int, default=16, help="Number of length bins")
    parser.add_argument("--max_cap", type=int, default=1600, help="Max length ceiling")
    parser.add_argument("--min_len", type=int, default=300, help="Minimum sequence length")
    parser.add_argument("--target_per_bin", type=int, default=1000, help="Max sequences to keep PER Rank PER Length Bin")
    parser.add_argument("--summary_report", type=str, required=False, help="Optional: Path to output a Markdown (.md) or Text (.txt) summary of bin distributions.")
    
    args = parser.parse_args()
    balance_stratified(args)