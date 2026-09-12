"""
=============================================================================
Taxonomy Extraction 
=============================================================================
This script parses FASTA headers from mixed sequence databases (MIDORI2, 
NCBI RefSeq, and MetaCOXI) and extracts a standardized 6-tier taxonomic 
lineage (Phylum through Species).

Basic usage:
    python extract_taxonomy.py \
        --input data/raw/MetaCOXI_Positives.fasta.gz \
        --output data/taxonomy/MetaCOXI_Taxa.csv.gz \
        --meta data/raw/MetaCOXI_Taxonomy_Metadata.tar.gz

"""

import csv
import argparse
import gzip
import os
import tarfile
import pandas as pd
from Bio import SeqIO

def scrub_taxon(elem):
    """Removes database prefixes and numeric suffixes uniformly."""
    elem = str(elem).strip()
    prefixes = [
        "superkingdom_", "kingdom_", "phylum_", "subphylum_", 
        "class_", "subclass_", "order_", "suborder_", 
        "family_", "subfamily_", "genus_", "species_"
    ]
    
    # scrub text prefixes ('phylum_Chordata' -> 'Chordata')
    scrubbing = True
    while scrubbing:
        scrubbing = False
        for prefix in prefixes:
            if elem.lower().startswith(prefix):
                elem = elem[len(prefix):] 
                scrubbing = True
                break
                
    # scrub numeric suffixes ('Eukaryota_1' -> 'Eukaryota')
    if "_" in elem and elem.split("_")[-1].isdigit():
        elem = elem.rsplit("_", 1)[0]
        
    return elem if elem else "Unknown"

def extract_taxonomy_from_header(header_str, metacoxi_lookup):
    """Parses taxonomy from either MIDORI2 native strings or MetaCOXI metadata maps."""
    header = str(header_str).strip()
    lineage = ["Unknown"] * 6
    
    # midori2 and ncbi
    if "###" in header:
        _, midori_lineage = header.split("###", 1)
        raw_elements = midori_lineage.split(";")
        
        # grab standard ranks (usually positions 2-7)
        standard_elements = raw_elements[2:8] if len(raw_elements) >= 8 else raw_elements[2:]
        while len(standard_elements) < 6:
            standard_elements.append("Unknown")
            
        lineage = standard_elements

    # metacoxi 
    elif "MetaCOXI" in header:
        if "|" in header:
            accession_part = header.split("|")[1].strip()
        else:
            accession_part = header.replace("MetaCOXI_", "").strip()
            
        # strips away _FRAG_ or _NUMT_ tags to find the root Zenodo accession ID
        clean_acc_id = accession_part.split("_FRAG_")[0].split("_NUMT_")[0].strip()
        
        if clean_acc_id in metacoxi_lookup:
            meta = metacoxi_lookup[clean_acc_id]
            lineage = [
                str(meta.get('Phylum', 'Unknown')),
                str(meta.get('Class', 'Unknown')),
                str(meta.get('Order', 'Unknown')),
                str(meta.get('Family', 'Unknown')),
                str(meta.get('Genus', 'Unknown')),
                str(meta.get('Species', 'Unknown'))
            ]            
            
    return [scrub_taxon(rank) for rank in lineage]

def run_taxonomy_extraction(input_fasta, out_taxonomy, meta_path):
    """Loads metadata and extracts taxonomy for a single file."""
        
    with tarfile.open(meta_path, "r:gz") as tar:
        meta_file_member = next(m for m in tar.getmembers() if m.isfile() and m.name.endswith(('.txt', '.tsv', '.csv')))
        with tar.extractfile(meta_file_member) as f:
            meta_df = pd.read_csv(f, sep='\t', encoding='latin1', on_bad_lines='skip', low_memory=False, quoting=csv.QUOTE_NONE)
            
    meta_df.fillna("Unknown", inplace=True) 
    
    # clean invisible spaces
    meta_df['Accession'] = meta_df['Accession'].astype(str).str.strip()  
    metacoxi_lookup = meta_df.set_index('Accession')[['Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']].to_dict('index')
    headers = ['Header', 'Phylum', 'Class', 'Order', 'Family', 'Genus', 'Species']

    with gzip.open(input_fasta, "rt") as fasta_handle, gzip.open(out_taxonomy, 'wt', newline='') as tax_file:
        tax_writer = csv.DictWriter(tax_file, fieldnames=headers)
        tax_writer.writeheader()
        
        for record in SeqIO.parse(fasta_handle, "fasta"):
            tax_ranks = extract_taxonomy_from_header(record.id, metacoxi_lookup)
            tax_writer.writerow({
                'Header': record.id,
                'Phylum': tax_ranks[0], 'Class': tax_ranks[1], 'Order': tax_ranks[2],
                'Family': tax_ranks[3], 'Genus': tax_ranks[4], 'Species': tax_ranks[5]
            })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-m", "--meta", default="data/raw/MetaCOXI_Taxonomy_Metadata.tar.gz")
    args = parser.parse_args()
    
    run_taxonomy_extraction(args.input, args.output, args.meta)