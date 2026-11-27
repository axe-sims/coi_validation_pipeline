"""
=============================================================================
Dataset Augmentation and Merging 
=============================================================================
This script generates smaller fragments from a source FASTA file to ensure 
the final dataset has an evenly distributed range of sequence lengths. 

It divides sequence lengths into "bins" (300-400bp, 400-500bp, etc) and 
extracts random chunks from longer sequences until every bin reaches the 
specified '--target_count'. 

It scans the required '--existing' dataset to count the unique sequences 
already present in each bin, checks for duplicate headers and sequences across 
inputs and generated fragments, and extracts random chunks from longer 
sequences in the source file until every bin reaches '--target_count'. 

Basic Usage:
    python augment_merge.py -i source.fasta.gz --existing current_data.fasta.gz -o balanced_data.fasta.gz --target_count 1000

"""

import argparse
import random
import os
import sys
import gzip
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

def get_fasta_header(record):
    desc = (record.description or "").strip()
    return desc if desc else record.id.strip()

def generate_binned_fragments(args):
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Random seed set to: {args.seed}")

    bin_step = (args.max_len - args.min_len) // args.num_bins
    bins = []
    
    for i in range(args.num_bins):
        b_min = args.min_len + (i * bin_step)
        b_max = b_min + bin_step - 1 if i < args.num_bins - 1 else args.max_len
        bins.append({
            'label': f"{b_min}-{b_max}bp",
            'min': b_min,
            'max': b_max,
            'count': 0, 
            'full': False
        })
        
    print(f"Target limit: {args.target_count} sequences per bin.")

    all_final_records = []
    seen_headers = set()
    seen_seqs = set()

    existing_scanned = 0
    existing_dup_headers = 0
    existing_dup_seqs = 0
    
    # scan and deduplicate the existing dataset before counting bins
    print(f"\nScanning existing dataset: {args.existing}")
    handle = gzip.open(args.existing, "rt") if args.existing.endswith('.gz') else open(args.existing, "r")

    for record in SeqIO.parse(handle, "fasta"):
        existing_scanned += 1
        header = get_fasta_header(record)
        seq_str = str(record.seq).upper()

        if header in seen_headers:
            existing_dup_headers += 1
            continue

        if seq_str in seen_seqs:
            existing_dup_seqs += 1

        seen_headers.add(header)
        seen_seqs.add(seq_str)
        all_final_records.append(record)

        seq_length = len(record.seq)
        for b in bins:
            if b['min'] <= seq_length <= b['max']:
                b['count'] += 1
                if b['count'] >= args.target_count:
                    b['full'] = True
                break
    handle.close()

    if existing_dup_headers > 0:
        print(f"  [!] Removed {existing_dup_headers} duplicate headers found in existing dataset.")

    print("\nCurrent Bin Status (Before Fragmentation)")
    for b in bins:
        status = "FULL (Skipping)" if b['full'] else "Needs more"
        print(f"  - Bin {b['label']}: {b['count']} seqs | {status}")

    print(f"\nExtracting new fragments from source: {args.input}")
    if args.exclude_tag:
        print(f"Excluding sequences containing '{args.exclude_tag}' in their ID.")

    handle = gzip.open(args.input, "rt") if args.input.endswith('.gz') else open(args.input, "r")

    source_seen_headers = set()
    source_dup_headers = 0
    seqs_processed = 0
    new_fragments_count = 0
    frag_dup_headers_avoided = 0
    frag_dup_seqs = 0
    short_seqs_skipped = 0
    long_seqs_skipped = 0 
    excluded_seqs_skipped = 0
    
    for record in SeqIO.parse(handle, "fasta"):
        # skip sequences that contain the exclude tag (NUMTs)
        if args.exclude_tag and args.exclude_tag in record.id:
            excluded_seqs_skipped += 1
            continue

        source_header = get_fasta_header(record)
        if source_header in source_seen_headers:
            source_dup_headers += 1
            continue
        source_seen_headers.add(source_header)

        seq_length = len(record.seq)
        
        if seq_length < args.source_threshold:
            short_seqs_skipped += 1
            continue
            
        if seq_length > args.max_source_len:
            long_seqs_skipped += 1
            continue
            
        seqs_processed += 1
        
        for _ in range(args.attempts_per_seq):
            # only look at bins that still need sequences
            valid_bins = [b for b in bins if not b['full'] and seq_length >= b['min']]
            
            if not valid_bins:
                break 
                
            chosen_bin = random.choice(valid_bins)
            frag_len = random.randint(chosen_bin['min'], min(seq_length, chosen_bin['max']))
            
            start_idx = random.randint(0, seq_length - frag_len)
            end_idx = start_idx + frag_len
            fragment_seq = record.seq[start_idx:end_idx]
            
            # injecting the FRAG tag before the taxonomy string
            if "###" in record.id:
                acc_part, tax_part = record.id.split("###", 1)
                new_id = f"{acc_part}_FRAG_{start_idx}-{end_idx}bp###{tax_part}"
            else:
                new_id = f"{record.id}_FRAG_{start_idx}-{end_idx}bp"

            # prevent duplicate fragment headers from entering bins or final output
            if new_id in seen_headers:
                frag_dup_headers_avoided += 1
                continue

            frag_seq_str = str(fragment_seq).upper()
            if frag_seq_str in seen_seqs:
                frag_dup_seqs += 1
                
            # preventing Biopython from duplicating the header string
            frag_record = SeqRecord(fragment_seq, id=new_id, description="")
            
            seen_headers.add(new_id)
            seen_seqs.add(frag_seq_str)
            all_final_records.append(frag_record)
            chosen_bin['count'] += 1
            new_fragments_count += 1
            
            if chosen_bin['count'] >= args.target_count:
                chosen_bin['full'] = True
                print(f"Bin {chosen_bin['label']} is now FULL. ({args.target_count} seqs)")
                
        if all(b['full'] for b in bins):
            print("\nSuccess: All fragment bins have reached their target. Stopping early.")
            break

    handle.close()

    # final integrity assertion before writing
    final_headers = [get_fasta_header(r) for r in all_final_records]
    remaining_dup_headers = len(final_headers) - len(set(final_headers))
    assert remaining_dup_headers == 0, f"Duplicate headers detected before saving: {remaining_dup_headers}"

    print("\n" + "-" * 50)
    print("Saving Merged Dataset...")
    random.shuffle(all_final_records)

    if all_final_records:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        if args.output.endswith('.gz'):
            with gzip.open(args.output, "wt") as out_handle: 
                SeqIO.write(all_final_records, out_handle, "fasta")
        else:
            with open(args.output, "w") as out_handle:
                SeqIO.write(all_final_records, out_handle, "fasta")
                
        print(f"Existing Records Scanned  : {existing_scanned}")
        print(f"Existing Unique Retained  : {len(all_final_records) - new_fragments_count}")
        print(f"New Fragments Generated   : {new_fragments_count}")
        print(f"Total Unique in Output    : {len(all_final_records)}")
        print(f"Skipped (Excluded Tag)    : {excluded_seqs_skipped}")
        print(f"Skipped (Too Short)       : {short_seqs_skipped}")
        print(f"Skipped (Too Long)        : {long_seqs_skipped}")
        print("-" * 50)
        print("Duplicate Audit:")
        print(f"  - Duplicate headers removed from --existing : {existing_dup_headers}")
        print(f"  - Duplicate headers skipped in --input      : {source_dup_headers}")
        print(f"  - Duplicate fragment headers avoided        : {frag_dup_headers_avoided}")
        print(f"  - Remaining duplicate headers in output     : {remaining_dup_headers}")
        print(f"  - Identical sequences (different headers)   : {existing_dup_seqs + frag_dup_seqs}")
        print("-" * 50)
        print(f"Saved cleanly to: {args.output}")

    else:
        print("Warning: No records to save.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Complete the dataset with fragments until targets are met.")    
    parser.add_argument("-i", "--input", required=True, help="Source FASTA to extract fragments from")
    parser.add_argument("-e", "--existing", required=True, help="Existing FASTA to count and merge with")
    parser.add_argument("-o", "--output", required=True, help="Output merged FASTA file")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--source_threshold", type=int, default=1000, help="Only pull from sequences longer than this (default: 1000)")
    parser.add_argument("--max_source_len", type=int, default=1650, help="Skip source sequences longer than this (default: 1650)")
    parser.add_argument("--min_len", type=int, default=300, help="Min fragment length (default: 300)")
    parser.add_argument("--max_len", type=int, default=1600, help="Max fragment length (default: 1600)")
    parser.add_argument("--num_bins", type=int, default=13, help="Number of length categories (default: 13)")
    parser.add_argument("--target_count", type=int, help="Target limit per bin")
    parser.add_argument("--attempts_per_seq", type=int, default=3, help="Max fragments to extract per source seq (default: 3)")
    parser.add_argument("--exclude_tag", type=str, default="_NUMT_", help="Do not use sequences containing this tag as sources for fragments (default: _NUMT_)")

    args = parser.parse_args()
    
    if args.min_len >= args.max_len:
        print("Error: --min_len must be smaller than --max_len.")
        sys.exit(1)

    if args.target_count is None:
        print("Error: --target_count is required!")
        sys.exit(1)

    generate_binned_fragments(args)