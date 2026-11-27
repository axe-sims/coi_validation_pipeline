"""
=============================================================================
NCBI RefSeq Nuclear Sequences Download 
=============================================================================
This script downloads non-mitochondrial nuclear sequences from the NCBI 
GenBank (RefSeq) database.

It queries NCBI using the Entrez API to fetch mRNA sequences of a specific 
length (200-2000bp) while explicitly filtering OUT mitochondrial genes 
already downloaded by the MIDORI2 and MetaCOXI scripts
(e.g., srRNA, Cytb, ND1, COII). 

It also extracts the taxonomic lineage for each sequence, and adds the tag 
'>Negatives_Non_Mit|' to the FASTA header. It generates a Quality Control 
(QC) report detailing sequence lengths and GenBank accession types.

Basic usage:
    python download_non_mit_ncbi.py -o data/raw/Non_Mit_Negatives.fasta.gz -e "your.email@example.com" -t 1500000 -r reports/RefSeq_QC_Report.txt

"""

import os
import time
import argparse
import random
import gzip  
from Bio import Entrez, SeqIO

def audit_refseq_download(fasta_file, report_file):
    """Audits the downloaded FASTA file and saves a QC report."""
    print(f"\nGenerating QC Report for '{fasta_file}'")
    
    total_seqs = 0
    prefixes = {"NM_": 0, "XM_": 0, "Other": 0}
    lengths = []
    
    sample_headers = []
    current_len = 0
    
    try:
        with gzip.open(fasta_file, 'rt', encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                if line.startswith('>'):
                    if total_seqs > 0:
                        lengths.append(current_len)
                    
                    current_len = 0
                    total_seqs += 1
                    
                    # prefix check
                    if 'NM_' in line: prefixes["NM_"] += 1
                    elif 'XM_' in line: prefixes["XM_"] += 1
                    else: prefixes["Other"] += 1
                        
                    # random sample of headers (approx 1 in every 100,000)
                    if random.random() < 0.00001:
                        sample_headers.append(line)
                        
                else:
                    current_len += len(line)
                    
            if total_seqs > 0:
                lengths.append(current_len)

        min_len = min(lengths) if lengths else 0
        max_len = max(lengths) if lengths else 0
        avg_len = sum(lengths) / len(lengths) if lengths else 0
        
        # building the report text
        report = []
        report.append(f"Report of downloaded RefSeq sequences: {fasta_file}")
        report.append("-" * 60)
        report.append(f"Total Sequences: {total_seqs:,}")
        report.append("\nSequence Lengths (Target: 200 - 2000 bp):")
        report.append(f"  Minimum: {min_len:,} bp")
        report.append(f"  Maximum: {max_len:,} bp")
        report.append(f"  Average: {avg_len:,.0f} bp")
        
        report.append("\nSequence Types:")
        for prefix, count in prefixes.items():
            percentage = (count/total_seqs)*100 if total_seqs > 0 else 0
            report.append(f"  {prefix}: {count:,} ({percentage:.1f}%)")
            
        report.append("\nRandom Header Sample:")
        for header in sample_headers[:20]: # print up to 20 random headers
            report.append(f"  {header[:90]}...") 
            
        full_report_text = "\n".join(report)
        
        # print to terminal
        print(full_report_text)
        
        # save to file 
        os.makedirs(os.path.dirname(os.path.abspath(report_file)), exist_ok=True)
        with open(report_file, 'w', encoding='utf-8') as f_out:
            f_out.write(full_report_text)
            
        print(f"\nQC Report saved successfully to: {report_file}")
            
    except FileNotFoundError:
        print(f"Error: Could not find '{fasta_file}'.")


def download_and_tag_refseq(output_file, email, total_to_download, batch_size=1000):
    """Downloads GenBank records from NCBI, extracts taxonomy, and tags their FASTA headers."""
    if os.path.exists(output_file):
        print(f"Found existing file '{output_file}'. Skipping NCBI download.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    temp_output = f"{output_file}.tmp"
    Entrez.email = email 
    
    query = (
        '("RefSeq"[Filter] AND "mRNA"[Filter] AND (200[SLEN] : 2000[SLEN])) '
        'NOT ("srRNA"[Gene] OR "12S"[Gene] OR "lrRNA"[Gene] OR "16S"[Gene] '
        'OR "ATP6"[Gene] OR "ATP8"[Gene] OR "Cytb"[Gene] OR "Cytochrome b"[Gene] '
        'OR "COI"[Gene] OR "CO1"[Gene] OR "CO2"[Gene] OR "CO3"[Gene] '
        'OR "ND1"[Gene] OR "ND2"[Gene] OR "ND3"[Gene] OR "ND4"[Gene] '
        'OR "ND4L"[Gene] OR "ND5"[Gene] OR "ND6"[Gene])'
    )

    print("Connecting to NCBI...")
    search_handle = Entrez.esearch(db="nucleotide", term=query, usehistory="y", retmax=0)
    search_results = Entrez.read(search_handle)
    search_handle.close()

    webenv = search_results["WebEnv"]
    query_key = search_results["QueryKey"]
    count = int(search_results["Count"])

    actual_to_download = min(total_to_download, count)
    print(f"Found {count:,} sequences matching criteria. Downloading {actual_to_download:,}...")

    seen_ids = set()

    # writing to a temporary file first so interrupted runs do not create incomplete outputs
    with gzip.open(temp_output, "wt", encoding="utf-8") as out_f:
        for start in range(0, actual_to_download, batch_size):
            current_batch_size = min(batch_size, actual_to_download - start)
            success = False
            attempts = 0
            
            while not success and attempts < 5:
                try:
                    # gb tag to pull taxonomy data
                    fetch_handle = Entrez.efetch(
                        db="nucleotide", rettype="gb", retmode="text",
                        retstart=start, retmax=current_batch_size,
                        webenv=webenv, query_key=query_key
                    )
                    
                    # buffer the entire batch in memory before writing to prevent retry duplicates
                    batch_records = list(SeqIO.parse(fetch_handle, "genbank"))
                    fetch_handle.close()
                    
                    batch_lines = []
                    for record in batch_records:
                        if record.id in seen_ids:
                            continue
                        seen_ids.add(record.id)

                        # extract the lineage list and species name
                        taxonomy = record.annotations.get('taxonomy', [])
                        organism = record.annotations.get('organism', 'Unknown').replace(" ", "_")
                        tax_filtered = [t for t in taxonomy if t not in ['Eukaryota', 'root']]
                        
                        # extracting the last 5 major clades 
                        # (usually Order, Family, Subfamily, Genus) to proxy standard ranks
                        clades = tax_filtered[-5:]
                        
                        # padding with Unknowns to guarantee exactly 5 clades before the Species slot
                        while len(clades) < 5:
                            clades.insert(0, "Unknown")
                             
                        # root(0) ; Euk(1) ; C1(2) ; C2(3) ; C3(4) ; C4(5) ; C5(6) ; Species(7)
                        lineage_string = f"root;Eukaryota;{';'.join(clades)};{organism}"
                        
                        # final header
                        batch_lines.append(f">Negatives_Non_Mit|{record.id}###{lineage_string}\n")
                        batch_lines.append(f"{str(record.seq)}\n")
                    
                    out_f.writelines(batch_lines)
                    
                    current_progress = min(start + current_batch_size, actual_to_download)
                    print(f"Progress: {current_progress:,}/{actual_to_download:,} saved & tagged (unique: {len(seen_ids):,}).")
                    
                    success = True
                    time.sleep(1) 
                    
                except Exception as e:
                    attempts += 1
                    print(f"Error at {start}, retrying ({attempts}/5)... Error details: {e}")
                    time.sleep(10) 

    os.replace(temp_output, output_file)
    print(f"\nTask complete. {len(seen_ids):,} unique sequences saved to {output_file}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and tag RefSeq nuclear sequences from NCBI with taxonomy.")    
    parser.add_argument("-o", "--output", required=True, help="Path to the final output FASTA file (.gz)")
    parser.add_argument("-e", "--email", required=True, help="Your NCBI registered email address")
    parser.add_argument("-t", "--total", type=int, required=True, help="Total sequences to download")
    parser.add_argument("-r", "--report", required=False, help="Path to save the QC report txt file")
    args = parser.parse_args()
    
    # run the download
    download_and_tag_refseq(args.output, args.email, args.total)
    
    # run the audit
    report_name = args.report if args.report else f"{args.output}_QC_Report.txt"
    audit_refseq_download(args.output, report_name)