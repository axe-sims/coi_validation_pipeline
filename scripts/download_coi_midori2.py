"""
=============================================================================
MIDORI2 COI Download 
=============================================================================
This script automates the downloading and filtering of the MIDORI2 reference 
database (COI, Longest sequences, GenBank release 269). 

To complement the MetaCOXI database, this script filters OUT all metazoan 
phyla. Sequences are tagged with a 'MIDORI2|' prefix in their FASTA headers. 
A summary report detailing the removed sequence counts by phylum is also 
generated.

Basic usage:
    python download_coi_midori2.py -o data/raw/Midori_COI_Positives.fasta.gz -s reports/Midori_COI_Download_Summary.txt

"""

import os
import wget
import zipfile
import argparse
import gzip  

def download_and_filter_midori2(final_output, summary_output):    
    url = "https://www.reference-midori.info/download/Databases/GenBank269_2025-12-09/BLAST/longest/fasta/MIDORI2_LONGEST_NUC_GB269_CO1_BLAST.fasta.zip"
    out_dir = os.path.dirname(final_output)
    if out_dir == '': out_dir = '.'
    archive = os.path.join(out_dir, "MIDORI2_LONGEST_NUC_GB269_CO1_BLAST.fasta.zip")
    
    # list of metazoan phyla found in the MetaCOXI database, to filter out
    metacoxi_phyla_list = [
        "Arthropoda", "Chordata", "Mollusca", "Platyhelminthes", "Cnidaria", 
        "Echinodermata", "Porifera", "Acanthocephala", "Brachiopoda", "Bryozoa", 
        "Rotifera", "Nemertea", "Annelida", "Hemichordata", "Ctenophora", 
        "Nematoda", "Tardigrada", "Kinorhyncha", "Priapulida", "Onychophora", 
        "Chaetognatha", "Nematomorpha", "Entoprocta", "Gastrotricha", "Sipuncula", 
        "Placozoa", "Dicyemida", "Gnathostomulida", "Xenacoelomorpha", 
        "Cycliophora", "Phoronida"
    ]

    # download the archive if it doesn't already exist
    if not os.path.exists(archive):
        print("Downloading MIDORI2 longest sequences...")
        wget.download(url, archive)
        print(f"\nSuccessfully downloaded: {archive}")
    else:
        print(f"Found existing archive '{archive}'. Skipping download.")

    # extract, filter, and tag sequences
    phylum_counts = {phylum: 0 for phylum in metacoxi_phyla_list}
    non_metazoan_count = 0
    total_sequences = 0

    print(f"\nScanning {archive}...")
    print(f"Saving Non-Metazoans to: {final_output}...")

    # write non-metazoan sequences to gzipped output
    with zipfile.ZipFile(archive, 'r') as z_in, gzip.open(final_output, "wt", encoding="utf-8") as f_out:
        file_inside = z_in.namelist()[0]
        
        with z_in.open(file_inside) as f_in:
            is_metazoan = False 
            
            for line in f_in:
                text = line.decode('utf-8') 
                
                if text.startswith(">"): 
                    total_sequences += 1
                    is_metazoan = False
                    matched_phylum = None
                    
                    for phylum in metacoxi_phyla_list:
                        if phylum in text:
                            matched_phylum = phylum
                            is_metazoan = True
                            break 
            
                    if is_metazoan: 
                        # count but don't write
                        phylum_counts[matched_phylum] += 1 
                    else:
                        # count, tag and write
                        non_metazoan_count += 1 
                        original_header = text[1:].strip() 
                        tagged_header = f">MIDORI2|{original_header}\n"
                        f_out.write(tagged_header)
                
                else:
                    if not is_metazoan: 
                        # only write DNA lines if it's non-metazoan
                        f_out.write(text)

    # summary report
    sorted_counts = sorted(phylum_counts.items(), key=lambda item: item[1], reverse=True)
    
    report_lines = []
    report_lines.append("Sequence Counts by Phylum")
    for phylum, count in sorted_counts:
        if count > 0:
            report_lines.append(f"{phylum:<25} {count:>10,}")

    report_lines.append("\nFinal Summary:")
    report_lines.append(f"{'Total metazoans removed':<25} {sum(phylum_counts.values()):>10,}")
    report_lines.append(f"{'Non-metazoans saved':<25} {non_metazoan_count:>10,}")
    report_lines.append(f"{'Total sequences':<25} {total_sequences:>10,}")

    report_text = "\n".join(report_lines)

    print("\n" + report_text)
    print(f"\nComplete. FASTA saved as '{final_output}'.")

    # write summary to txt file
    if summary_output:
        with open(summary_output, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
        print(f"Summary report saved as '{summary_output}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MIDORI2, filter metazoans, and tag sequences.")
    parser.add_argument("-o", "--output", required=True, help="Path to the final output FASTA file (.gz)")    
    parser.add_argument("-s", "--summary", required=False, help="Path to save the summary report (.txt)")
    args = parser.parse_args()
    
    download_and_filter_midori2(args.output, args.summary)