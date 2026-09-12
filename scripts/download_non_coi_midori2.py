"""
=============================================================================
MIDORI2 Non-COI Mitochondrial Genes Download 
=============================================================================
This script automates the downloading of 14 non-COI mitochondrial gene 
datasets from the MIDORI2 database. 

It also tags every FASTA header with the gene name 
(e.g., '>Negatives_Non_COI_Mit|Gene:Cytb|'). A summary report detailing the 
sequence counts per gene is also generated.

Basic usage:
    python download_non_coi_midori2.py -o data/raw/Midori_NonCOI_Negatives.fasta.gz -s reports/Midori_NonCOI_Download_Summary.txt

"""

import os
import wget
import zipfile
import argparse
import gzip 

def download_and_process_non_coi(output_filename, summary_output=None):
    """Downloads non-COI mitochondrial genes from MIDORI2, tags headers, merges them, and saves a summary report."""
    
    out_dir = os.path.dirname(output_filename) or "."
    
    base_url = "https://www.reference-midori.info/download/Databases/GenBank269_2025-12-09/BLAST/longest/fasta/"
    negative_genes = [
        "srRNA", "lrRNA", "A6", "A8", "Cytb", 
        "CO2", "CO3", "ND1", "ND2", "ND3", 
        "ND4", "ND4L", "ND5", "ND6"
    ]

    print(f"Starting to process files into: {output_filename}\n")
    
    total_negative_count = 0
    file_stats = {}

    # writing to gzipped output
    with gzip.open(output_filename, "wt", encoding="utf-8") as f_out:
        
        for gene in negative_genes:
            zip_filename = f"MIDORI2_LONGEST_NUC_GB269_{gene}_BLAST.fasta.zip"
            zip_path = os.path.join(out_dir, zip_filename)
            url = base_url + zip_filename

            # download zips if they don't exist
            if not os.path.exists(zip_path):
                print(f"Downloading {gene} to {zip_path}...")
                try:
                    wget.download(url, zip_path)
                    print(f"\nSaved {zip_filename}")
                except Exception as e:
                    print(f"\nError downloading {gene}: {e}")
                    continue 
            else:
                print(f"Found existing archive '{zip_filename}' in {out_dir}. Skipping download.")

            # extract, tag and merge
            try:
                gene_count = 0
                with zipfile.ZipFile(zip_path, 'r') as z:
                    file_inside = z.namelist()[0]
                    
                    with z.open(file_inside) as f_in:
                        for line in f_in:
                            text = line.decode('utf-8')
                            
                            if text.startswith(">"):
                                gene_count += 1
                                original_header = text[1:].strip()
                                # tag
                                text = f">Negatives_Non_COI_Mit|Gene:{gene}|{original_header}\n"
                            
                            f_out.write(text)                      
                        f_out.write("\n") 
                
                file_stats[gene] = gene_count
                total_negative_count += gene_count
                
            except Exception as e:
                print(f"Error reading {gene}: {e}")

    # summary report
    report_lines = []
    report_lines.append("Sequence count by gene:")
    for gene, count in file_stats.items():
        report_lines.append(f"{gene:<10} {count:>10,}")
    report_lines.append("-" * 30)
    report_lines.append(f"{'Total':<10} {total_negative_count:>10,}")
    report_lines.append(f"\nAll files tagged and merged into: {output_filename}")

    report_text = "\n".join(report_lines)

    print("\n" + report_text)

    # write report to txt
    if summary_output:
        os.makedirs(os.path.dirname(os.path.abspath(summary_output)), exist_ok=True)
        with open(summary_output, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
        print(f"Summary report saved as '{summary_output}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download, tag, and merge non-COI mitochondrial genes from MIDORI2.")    
    parser.add_argument("-o", "--output", required=True, help="Path to the final output FASTA file (.gz)")    
    parser.add_argument("-s", "--summary", required=False, help="Path to save the summary report (.txt)")
    args = parser.parse_args()
    
    download_and_process_non_coi(args.output, args.summary)