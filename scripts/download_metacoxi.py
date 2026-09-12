"""
=============================================================================
MetaCOXI Sequence and Metadata Download 
=============================================================================
This script downloads of the MetaCOXI dataset (both the nucleotide sequences 
and the taxonomy metadata) directly from Zenodo.

It also adds a 'MetaCOXI|' tag to every FASTA header. A summary report 
detailing the total number of processed sequences is also generated.

Basic usage:
    python download_metacoxi.py -o data/raw/MetaCOXI_Positives.fasta.gz -s reports/MetaCOXI_Download_Summary.txt -m data/raw/MetaCOXI_Taxonomy_Metadata.tar.gz

"""

import os
import wget
import tarfile
import argparse
import gzip  

def download_and_tag_metacoxi(final_output, summary_output=None, meta_output=None):
    seq_url = "https://zenodo.org/record/6246634/files/MetaCOXI_Seqs_1.tar.gz"
    meta_url = "https://zenodo.org/record/5914001/files/MetaCOXI_Taxonomy_Metadata.tar.gz"
    
    out_dir = os.path.dirname(final_output)
    if out_dir == '': out_dir = '.'
    archive = os.path.join(out_dir, "MetaCOXI_Seqs_1.tar.gz")

    # download metadata if requested
    if meta_output:
        os.makedirs(os.path.dirname(os.path.abspath(meta_output)), exist_ok=True)
        if not os.path.exists(meta_output):
            print("Downloading MetaCOXI Taxonomy Metadata from Zenodo...")
            wget.download(meta_url, meta_output)
            print(f"\nSuccessfully downloaded metadata: {meta_output}\n")
        else:
            print(f"Found existing metadata '{meta_output}'. Skipping download.\n")

    # download sequences
    if not os.path.exists(archive):
        print(f"Downloading MetaCOXI sequences from Zenodo...")
        wget.download(seq_url, archive)
        print(f"\nSuccessfully downloaded sequences: {archive}")
    else:
        print(f"Found existing archive '{archive}'. Skipping sequence download.")

    # extractand add MetaCOXI tag to headers
    print(f"\nExtracting and tagging sequences...")
    print(f"Saving to: {final_output}...")

    with tarfile.open(archive, "r:gz") as tar:
        file_inside_name = tar.getnames()[0]
        
        # writing to gzipped output 
        with tar.extractfile(file_inside_name) as f_in, gzip.open(final_output, "wt", encoding="utf-8") as f_out:
            metacoxi_count = 0
            
            for line in f_in:
                text = line.decode('utf-8')
                
                if text.startswith(">"):
                    metacoxi_count += 1
                    original_header = text[1:].strip()
                    tagged_header = f">MetaCOXI|{original_header}\n"
                    f_out.write(tagged_header)
                else:
                    f_out.write(text)

    # summary report
    report_lines = [
        "MetaCOXI Download Summary",
        "-" * 30,
        f"{'Total sequences tagged:':<25} {metacoxi_count:>10,}",
        f"\nAll sequence files tagged and saved into: {final_output}"
    ]
    if meta_output:
        report_lines.append(f"Metadata downloaded to: {meta_output}")
    
    report_text = "\n".join(report_lines)

    print("\n" + report_text)

    # write summary report to file if requested
    if summary_output:
        os.makedirs(os.path.dirname(os.path.abspath(summary_output)), exist_ok=True)
        with open(summary_output, "w", encoding="utf-8") as f:
            f.write(report_text + "\n")
        print(f"Summary report saved as '{summary_output}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download, extract, and tag MetaCOXI sequences and metadata.")    
    parser.add_argument("-o", "--output", required=True, help="Path to the final output FASTA file (.gz)") 
    parser.add_argument("-s", "--summary", required=False, help="Path to save the summary report (.txt)")   
    parser.add_argument("-m", "--meta", required=False, help="Path to save the downloaded metadata (.tar.gz)")
    args = parser.parse_args()
    
    download_and_tag_metacoxi(args.output, args.summary, args.meta)