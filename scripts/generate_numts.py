"""
=============================================================================
Synthetic NUMT Generation 
=============================================================================
This script generates synthetic Nuclear Mitochondrial DNA (NUMT) sequences 
from valid COI sequences. 

It reads a pre-calculated TSV containing sequences and their best Open 
Reading Frames (ORFs). It then systematically introduces biological errors 
designed to break functional translation, including:
  1. Non-synonymous base substitutions (forcing amino acid changes).
  2. Premature mitochondrial stop codons (TAA, TAG).
  3. Frameshift mutations (insertions and deletions not divisible by 3).

The specific mutations applied to each sequence are appended to its FASTA 
header for full traceability.

Basic usage:
    python generate_numts.py -i Train_Positives_wORF.tsv.gz -o Synthetic_NUMTs.fasta.gz -p 0.5 -s 42

"""

import argparse
import csv
import random
import gzip  

# invertebrate mitochondrial translation table
CODON_TABLE = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'M', 'ATG': 'M',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'TGT': 'C', 'TGC': 'C', 'TGA': 'W', 'TGG': 'W',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'S', 'AGG': 'S',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G'
}

def generate_synthetic_numts(input_tsv, output_fasta, percentage=0.5, seed=42):
    """Generates synthetic NUMTs"""
    
    random.seed(seed)
    print(f"Random seed set to: {seed}")

    stop_codons = ['TAA', 'TAG']
    dna_bases = ['A', 'T', 'C', 'G'] 

    print(f"Reading '{input_tsv}'...")

    # open tsv
    with gzip.open(input_tsv, "rt", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter='\t')
        header_row = next(reader, None) 
        sequences = list(reader)

    total_seqs = len(sequences)
    target_count = int(total_seqs * percentage)
    print(f"Loaded {total_seqs:,} pre-processed sequences.")

    selected_indices = random.sample(range(total_seqs), target_count) 
    print(f"Generating {target_count:,} NUMTs...")

    # open fasta
    with gzip.open(output_fasta, "wt", encoding="utf-8") as f_out:
        for i, idx in enumerate(selected_indices):
            header = sequences[idx][0]
            seq = sequences[idx][1]
            frame = int(sequences[idx][2]) 
            
            seq_list = list(seq)
            length = len(seq_list)
            
            if length < 60: continue 
            
            error_log = ""
            
            # applying point mutations to all sequences (2% to 5% substitution rate)
            sub_rate = random.uniform(0.02, 0.05)
            num_subs = int(length * sub_rate)
            
            sub_positions = random.sample(range(length), num_subs)
            for pos in sub_positions:
                current_base = seq_list[pos]
                codon_start = frame + ((pos - frame) // 3) * 3
                
                if pos < frame or codon_start + 3 > length:
                    possible_new_bases = [b for b in dna_bases if b != current_base]
                    seq_list[pos] = random.choice(possible_new_bases)
                    continue

                orig_codon = "".join(seq_list[codon_start:codon_start+3])
                orig_aa = CODON_TABLE.get(orig_codon, '?')
                codon_idx = pos - codon_start 
                
                valid_non_syn_bases = []
                for b in dna_bases:
                    if b == current_base: continue
                    mut_codon_list = list(orig_codon)
                    mut_codon_list[codon_idx] = b
                    mut_codon = "".join(mut_codon_list)
                    
                    if CODON_TABLE.get(mut_codon, '?') != orig_aa:
                        valid_non_syn_bases.append(b)
                
                if valid_non_syn_bases:
                    seq_list[pos] = random.choice(valid_non_syn_bases)
                else:
                    possible_new_bases = [b for b in dna_bases if b != current_base]
                    seq_list[pos] = random.choice(possible_new_bases)
                    
            error_log = f"SUBSTITUTIONS_{num_subs}bp_({sub_rate*100:.1f}%)"
            
            # applying additional mutations 
            start_bound = int(length * 0.2)
            end_bound = int(length * 0.8)
            
            mutation_chance = random.random()

            if mutation_chance < 0.30:
                # 30% chance for a premature stop codon
                offset = (start_bound - frame) % 3
                if offset != 0:
                    start_bound += (3 - offset)
                    
                valid_indices = [x for x in range(start_bound, end_bound - 2, 3)]
                if valid_indices:
                    pos = random.choice(valid_indices)
                    stop_codon = random.choice(stop_codons)
                    seq_list[pos:pos+3] = list(stop_codon)
                    error_log += f"_and_STOP_inserted_at_{pos}"
                
            elif mutation_chance < 0.50:
                # 20% chance for a deletion
                del_len = random.choice([1, 2, 4, 5])
                if length * 0.8 > length * 0.2: 
                     pos = random.randint(start_bound, end_bound)
                else:
                     pos = int(length/2) 
                del seq_list[pos:pos+del_len]
                error_log += f"_and_DELETION_{del_len}bp_at_{pos}"

            elif mutation_chance < 0.70:
                # 20% chance for an insertion
                ins_len = random.choice([1, 2, 4, 5])
                inserted_bases = [random.choice(dna_bases) for _ in range(ins_len)]
                if length * 0.8 > length * 0.2:
                     pos = random.randint(start_bound, end_bound) 
                else:
                     pos = int(length/2)
                seq_list[pos:pos] = inserted_bases 
                error_log += f"_and_INSERTION_{ins_len}bp_at_{pos}"

            # if mutation_chance >= 0.70 (the remaining 30%), it only gets substitutions.
            mutated_seq = "".join(seq_list)
            
            raw_orig_id = header.lstrip('>')  
            numt_suffix = f"_NUMT_{error_log}"
            
            if "###" in raw_orig_id:
                # for midori2 origin
                base_id, taxonomy_string = raw_orig_id.split("###", 1)
                new_header = f">{base_id}{numt_suffix}###{taxonomy_string}"
            else:
                # for metacoxi origin
                new_header = f">{raw_orig_id}{numt_suffix}"

            f_out.write(f"{new_header}\n{mutated_seq}\n")

    print(f"\nGeneration complete.")
    print(f"Saved {target_count:,} sequences to '{output_fasta}'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic NUMTs from positive data.")    
    parser.add_argument("-i", "--input", required=True, help="Input TSV.gz file with ORF frames")
    parser.add_argument("-o", "--output", required=True, help="Output FASTA.gz file for the generated NUMTs")
    parser.add_argument("-p", "--percentage", type=float, default=0.5, help="Proportion of input data to mutate")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed for reproducibility")    
    args = parser.parse_args()
    
    generate_synthetic_numts(args.input, args.output, args.percentage, args.seed)