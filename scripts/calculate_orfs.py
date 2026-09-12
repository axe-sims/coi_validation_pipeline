"""
=============================================================================
Open Reading Frame (ORF) Calculation 
=============================================================================
This script processes a compressed FASTA file to determine the best 
reading frame (0, 1, or 2) for each nucleotide sequence. 

It counts the occurrences of stop codons in all three forward frames The frame 
with the fewest stop codons is designated as the "best" frame. 

The results (sequence header, full DNA sequence, and best frame integer) 
are exported to a compressed TSV file for NUMT generation.

Basic usage:
    python calculate_orfs.py -i Train_Positives.fasta.gz -o Train_Positives_wORF.tsv.gz

"""

import argparse
import csv
import gzip  
from Bio import SeqIO  

# from ncbi genetic code table, TAA and TAG are the only stop codons for mitDNA
# in vert AGA and AGG are stop codons but in inverts they are Ser, so i will not use them as stop codons for this analysis
stop_codons = ['TAA', 'TAG']

# selecting the best ORF frame for each sequence
def translate_dna(dna_seq):
    """ Helper function to count stop codons in a sequence. """
    stops = 0
    seq_len = len(dna_seq)
    for i in range(0, seq_len - 2, 3):
        codon = dna_seq[i:i+3]
        if codon in stop_codons:
            stops += 1
    return stops

def get_best_frame(dna_seq):
    """ Checks all 3 frames and returns the one with the fewest stop codons. """
    min_stops = float('inf') 
    best_frame = 0    
    for frame in [0, 1, 2]: 
        subseq = dna_seq[frame:]
        stops = translate_dna(subseq)        
        if stops < min_stops:
            min_stops = stops
            best_frame = frame            
    return best_frame

def process_orfs(input_fasta, output_tsv):
    """ Reads a compressed FASTA file, calculates the best ORF, and exports to compressed TSV. """
    print(f"Reading '{input_fasta}' and calculating ORFs...")

    parsed_data = []

    with gzip.open(input_fasta, "rt") as f_in:
        # parsing the FASTA file using Bio.SeqIO
        for record in SeqIO.parse(f_in, "fasta"):
            full_seq = str(record.seq).upper()
            best_frame = get_best_frame(full_seq)
            # keeping the header, full sequence, and best frame in a list for TSV output
            parsed_data.append([record.description, full_seq, best_frame])

    print(f"Successfully processed {len(parsed_data):,} sequences.")

    print(f"Saving data to '{output_tsv}'...")
    with gzip.open(output_tsv, "wt", newline='', encoding="utf-8") as f_out:
        writer = csv.writer(f_out, delimiter='\t')
        
        # adding header row
        writer.writerow(["Header", "Sequence", "Best_Frame"]) 
        writer.writerows(parsed_data)

    print("ORF checking and saving complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the best ORF frame for sequences in a compressed FASTA file.")
    parser.add_argument("-i", "--input", required=True, help="Path to the input FASTA.gz file")
    parser.add_argument("-o", "--output", required=True, help="Path to the output TSV.gz file")
    args = parser.parse_args()
    
    process_orfs(args.input, args.output)