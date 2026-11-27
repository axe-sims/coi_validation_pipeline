"""
=============================================================================
Exploratory Data Analysis (EDA) and Preprocessing 
=============================================================================
This script performs comprehensive exploratory data analysis and automated 
feature selection on the extracted sequence features and taxonomy metadata. 

It generates various visualizations, performs a collinearity analysis 
using Pearson correlation, automatically dropping highly correlated numerical 
features (r > 0.95). A detailed Markdown report summarizing the dataset is 
generated.

Basic usage:
    python eda_analysis.py --train_in Train_Feat.csv.gz --test_in Test_Feat.csv.gz \
        --train_meta_in Train_Taxa.csv.gz --test_meta_in Test_Taxa.csv.gz \
        --train_out Train_Feat_Cleaned.csv.gz --test_out Test_Feat_Cleaned.csv.gz \
        --report_out EDA_Report.md [plus plot arguments...]

"""

import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns
import math
import os
import gzip
import re

def run_full_preprocessing(train_in, test_in, train_meta_in, test_meta_in, train_out, test_out, report_out, plot_class, plot_feat, plot_kmers, plot_taxa, plot_corr):
    print("Loading numerical features...")
    train_feat_df = pd.read_csv(train_in).drop_duplicates(subset=['Header'])
    test_feat_df = pd.read_csv(test_in).drop_duplicates(subset=['Header'])
    original_feat_cols = list(train_feat_df.columns)
    
    print("Loading taxonomy metadata...")
    train_meta_df = pd.read_csv(train_meta_in).drop_duplicates(subset=['Header'])
    test_meta_df = pd.read_csv(test_meta_in).drop_duplicates(subset=['Header'])
    
    # extracting sequence origins based on header tags
    print("Extracting sequence origins...")
    def get_origin(header):
        header_str = str(header).upper()
        if 'NEGATIVES_NON_COI_MIT' in header_str or 'MIDORI' in header_str: 
            return 'MIDORI2'
        elif 'NEGATIVES_NON_MIT' in header_str: 
            return 'NCBI'
        elif 'METACOXI' in header_str: 
            return 'MetaCOXI'
        else: 
            return 'Other'

    train_feat_df['Origin'] = train_feat_df['Header'].apply(get_origin)
    test_feat_df['Origin'] = test_feat_df['Header'].apply(get_origin)
    
    # basic checks (using original deduplicated feature data)
    null_count_train = train_feat_df.isnull().sum().sum()
    null_count_test = test_feat_df.isnull().sum().sum()
    
    dist_train = train_feat_df['Label'].value_counts(normalize=True) * 100
    dist_test = test_feat_df['Label'].value_counts(normalize=True) * 100
    
    origin_dist_train = train_feat_df['Origin'].value_counts()
    origin_dist_test = test_feat_df['Origin'].value_counts()

    # correlation analysis (numerical) 
    numeric_train = train_feat_df.select_dtypes(include=[np.number]).drop(columns=['Label'], errors='ignore') 
    
    corr_matrix_train = numeric_train.corr() 
    corr_matrix_abs = corr_matrix_train.abs()
    
    # identify highly correlated features (threshold > 0.95)
    upper = corr_matrix_abs.where(np.triu(np.ones(corr_matrix_abs.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]

    # feature correlation with label 
    label_corrs_train = train_feat_df.select_dtypes(include=[np.number]).corr()['Label'].drop('Label', errors='ignore')
    top_label_corrs_tr = label_corrs_train.reindex(label_corrs_train.abs().sort_values(ascending=False).index).head(10)
    label_corr_str_tr = "\n".join([f"{i+1}. {feat:<20} r = {r_val:>7.4f}" for i, (feat, r_val) in enumerate(top_label_corrs_tr.items())])

    # correlation heatmap for highly correlated features 
    print("Generating Highly Correlated Features Heatmap...")
    vis_threshold = 0.90 
    corr_matrix_abs_diag0 = corr_matrix_abs.copy()
    np.fill_diagonal(corr_matrix_abs_diag0.values, 0)
    high_corr_cols = corr_matrix_abs_diag0.columns[(corr_matrix_abs_diag0 > vis_threshold).any()]
    
    if len(high_corr_cols) > 1:
        high_corr_matrix = corr_matrix_train.loc[high_corr_cols, high_corr_cols]
        
        fig_width = max(12, len(high_corr_cols) * 0.6)
        plt.figure(figsize=(fig_width, fig_width * 0.8))
        
        mask = np.triu(np.ones_like(high_corr_matrix, dtype=bool))
        show_numbers = True if len(high_corr_cols) <= 18 else False
        
        sns.heatmap(high_corr_matrix, mask=mask, annot=show_numbers, cmap='magma', fmt=".2f", 
                    vmin=-1, vmax=1, square=True, linewidths=.5, 
                    annot_kws={"size": 9}, cbar_kws={"shrink": .8})
        
        plt.title(f'Feature Correlation Heatmap (Pearson r > {vis_threshold}) [TRAIN]', fontsize=16, fontweight='bold', pad=20)
        
        plt.xticks(rotation=45, ha='right', fontsize=10)
        plt.yticks(rotation=0, fontsize=10)
        plt.tight_layout()
        
        plt.savefig(plot_corr, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved correlation heatmap for {len(high_corr_cols)} features.")
    else:
        print("Not enough highly correlated features to generate a heatmap.")

    # class distribution plots (using original deduplicated feature data)
    print("Generating Class Distribution Plots...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True) 
    sns.set_theme(style="whitegrid")
    
    sns.countplot(data=train_feat_df, x='Label', color="#C3B1E1", edgecolor='gray', linewidth=2, ax=axes[0])
    axes[0].set_title('Class Distribution in Training Set', fontsize=14, fontweight='bold')
    axes[0].bar_label(axes[0].containers[0], fmt='%d', label_type='edge', padding=5, fontsize=12) 
    
    sns.countplot(data=test_feat_df, x='Label', color="#F7DC6F", edgecolor='gray', linewidth=2, ax=axes[1])
    axes[1].set_title('Class Distribution in Test Set', fontsize=14, fontweight='bold')
    axes[1].bar_label(axes[1].containers[0], fmt='%d', label_type='edge', padding=5, fontsize=12) 
    
    axes[0].margins(y=0.1) 
    plt.tight_layout()
    plt.savefig(plot_class)
    plt.close()

    # feature distribution plots 
    print("Generating Feature Density Plots...")
    all_numeric_features = [col for col in numeric_train.columns]
    features_to_plot = [col for col in all_numeric_features if not re.fullmatch(r'[ACGT]{2,}', col.upper())]
    existing_features = [f for f in features_to_plot if f in train_feat_df.columns]
    
    if existing_features:
        num_features = len(existing_features)
        num_rows = math.ceil(num_features / 2)
        fig, axes = plt.subplots(nrows=num_rows, ncols=2, figsize=(14, 4 * num_rows))
        axes = axes.flatten() 

        for i, feature in enumerate(existing_features):
            sns.kdeplot(data=train_feat_df, x=feature, hue='Label', fill=True, common_norm=False, alpha=0.5, ax=axes[i], palette='viridis')
            axes[i].set_title(f'Distribution of {feature} by Class')

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        plt.savefig(plot_feat)
        plt.close()

    # k-mer distribution plots (top 20 by correlation)
    print("Generating K-mer Density Plots...")
    kmer_features = [col for col in all_numeric_features if re.fullmatch(r'[ACGT]{2,}', col.upper()) and col in train_feat_df.columns]
    
    if kmer_features:
        kmer_corrs = label_corrs_train[label_corrs_train.index.isin(kmer_features)].abs().sort_values(ascending=False)
        top_kmers = kmer_corrs.head(20).index.tolist()
        
        num_kmers = len(top_kmers)
        num_rows = math.ceil(num_kmers / 2)
        fig, axes = plt.subplots(nrows=num_rows, ncols=2, figsize=(14, 4 * num_rows))
        
        if num_rows == 1:
            axes = axes.flatten() if num_kmers > 1 else np.array([axes])
        else:
            axes = axes.flatten()
            
        for i, feature in enumerate(top_kmers):
            sns.kdeplot(data=train_feat_df, x=feature, hue='Label', fill=True, common_norm=False, alpha=0.5, ax=axes[i], palette='viridis')
            axes[i].set_title(f'Distribution of Top K-mer: {feature}')

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])
        plt.tight_layout()
        plt.savefig(plot_kmers)
        plt.close()

    # taxonomic bias & origin analysis (using merged taxonomy metadata)
    print("Merging features and metadata using 'Header' for taxonomic analysis...")
    train_taxa_df = pd.merge(train_feat_df, train_meta_df, on='Header', how='inner')
    
    print("Performing Taxonomic & Origin Analysis...")
    taxa_cols = ['Phylum', 'Class', 'Order', 'Family', 'Genus']
    available_taxa = [col for col in taxa_cols if col in train_taxa_df.columns]
    
    plural_map = {'Phylum': 'Phyla', 'Class': 'Classes', 'Order': 'Orders', 'Family': 'Families', 'Genus': 'Genera'}
    origin_color_map = {'MIDORI2': "#7C29AD", 'NCBI': "#E16060", 'MetaCOXI': "#C7C22D", 'Other': "#C6B9B9"}
    label_colors = ['#31688E', '#35B779'] 
    
    taxa_md_tables = ""
    
    if available_taxa:
        fig, axes = plt.subplots(len(available_taxa), 2, figsize=(22, 7 * len(available_taxa)))
        if len(available_taxa) == 1: 
            axes = np.array([axes]) 
            
        for i, rank in enumerate(available_taxa):
            rank_plural = plural_map.get(rank, rank + 's')
            
            group_stats = train_taxa_df.groupby(rank)['Label'].agg(['count', 'mean']).reset_index()
            group_stats.rename(columns={'count': 'Total_Sequences', 'mean': 'Pos_Rate'}, inplace=True)
            group_stats['Neg_Rate'] = 1.0 - group_stats['Pos_Rate']
            group_stats = group_stats.sort_values(by='Total_Sequences', ascending=False)
            
            taxa_md_tables += f"### Top 15 represented {rank_plural}\n"
            taxa_md_tables += f"| {rank} | Total Sequences | % COI (Label 1) | % Not-COI (Label 0) |\n"
            taxa_md_tables += "|---|---|---|---|\n"
            for _, row in group_stats.head(15).iterrows():
                taxa_md_tables += f"| {row[rank]} | {row['Total_Sequences']:,} | {row['Pos_Rate']:.1%} | {row['Neg_Rate']:.1%} |\n"
            taxa_md_tables += "\n"

            top_cats = group_stats.head(15)[rank].tolist()
            plot_df = train_taxa_df[train_taxa_df[rank].isin(top_cats)].copy()

            # sequence label distribution
            cross_tab_label = pd.crosstab(plot_df[rank], plot_df['Label'], normalize='index') * 100
            cross_tab_label = cross_tab_label.reindex(top_cats) 
            
            cross_tab_label.plot(kind='barh', stacked=True, color=label_colors, ax=axes[i, 0], edgecolor='black')
            axes[i, 0].set_title(f'Target Label Distribution across Top 15 {rank_plural}', fontsize=14, fontweight='bold')
            axes[i, 0].set_xlabel('Percentage (%)', fontsize=12)
            axes[i, 0].set_ylabel(rank, fontsize=12)
            axes[i, 0].legend(title='Label', labels=['0 (Not-COI)', '1 (COI)'], loc='upper right')
            
            for j, cat in enumerate(top_cats):
                count = group_stats[group_stats[rank] == cat]['Total_Sequences'].values[0]
                axes[i, 0].text(102, j, f"n={count:,}", va='center', fontsize=10, color='gray')

            # sequence origin distribution
            cross_tab_origin = pd.crosstab(plot_df[rank], plot_df['Origin'], normalize='index') * 100
            cross_tab_origin = cross_tab_origin.reindex(top_cats)
            
            mapped_origin_colors = [origin_color_map.get(col, '#D3D3D3') for col in cross_tab_origin.columns]
            cross_tab_origin.plot(kind='barh', stacked=True, color=mapped_origin_colors, ax=axes[i, 1], edgecolor='black')
            axes[i, 1].set_title(f'Sequence Origin Distribution across Top 15 {rank_plural}', fontsize=14, fontweight='bold')
            axes[i, 1].set_xlabel('Percentage (%)', fontsize=12)
            axes[i, 1].set_ylabel('') 
            axes[i, 1].legend(title='Source DB', loc='center left', bbox_to_anchor=(1.0, 0.5))

        plt.tight_layout()
        plt.savefig(plot_taxa, dpi=300, bbox_inches='tight')
        plt.close()

    # dropping highly correlated features
    print(f"Dropping {len(to_drop)} highly correlated numerical features...")
    cols_to_keep = [col for col in original_feat_cols if col not in to_drop] 
    
    train_final_df = train_feat_df[cols_to_keep] 
    test_final_df = test_feat_df[cols_to_keep]

    print("Saving final cleaned & compressed CSVs...")
    train_final_df.to_csv(train_out, index=False, compression='gzip')
    test_final_df.to_csv(test_out, index=False, compression='gzip')

    # markdown report generation
    print("Generating Markdown Report...")
    def get_rel_path(target_filepath): 
        md_dir = os.path.dirname(report_out)
        if not md_dir: md_dir = "." 
        return os.path.relpath(target_filepath, md_dir)

    class_img = get_rel_path(plot_class)
    feat_img = get_rel_path(plot_feat)
    kmers_img = get_rel_path(plot_kmers)
    taxa_img = get_rel_path(plot_taxa) if available_taxa else None
    corr_img = get_rel_path(plot_corr) if len(high_corr_cols) > 1 else None 
    
    if to_drop:
        dropped_features_str = ", ".join(to_drop)
    else:
        dropped_features_str = "None"

    with open(report_out, "w", encoding="utf-8") as f:
        f.write("# EDA & Preprocessing Report\n\n")
        f.write("## 1. Dataset Overview\n\n")
        f.write(f"- **Total Sequences Processed**: {len(train_feat_df) + len(test_feat_df):,}\n")
        f.write(f"- **Missing Values Found (Train)**: {null_count_train}\n")
        f.write(f"- **Missing Values Found (Test)**: {null_count_test}\n\n")
        
        f.write("### Sequence Origin Breakdown (Training Set)\n")
        f.write("```text\n")
        f.write(f"{origin_dist_train.to_string()}\n")
        f.write("```\n\n")

        f.write("### Sequence Origin Breakdown (Test Set)\n")
        f.write("```text\n")
        f.write(f"{origin_dist_test.to_string()}\n")
        f.write("```\n\n")
        
        f.write("## Class Distribution\n\n")
        f.write("**Training Set**:\n```text\n")
        f.write(f"{dist_train.to_string()}\n```\n")
        f.write("**Test Set**:\n```text\n")
        f.write(f"{dist_test.to_string()}\n```\n\n")
        f.write(f"![Class Distribution]({class_img})\n\n")
        
        if available_taxa:
            f.write("## Taxonomic Bias & Origin Analysis\n\n")
            if taxa_img:
                f.write(f"![Taxonomic Composition]({taxa_img})\n\n")
            f.write(taxa_md_tables)
                
        f.write("## Feature Correlation & Selection\n\n")
        f.write("### Top Features Correlated with Label\n")
        f.write("```text\n")
        f.write(label_corr_str_tr + "\n")
        f.write("```\n\n")
        
        if corr_img:
            f.write("### Collinearity Analysis\n")
            f.write(f"![Highly Correlated Features]({corr_img})\n\n")
            
        f.write(f"**Dropped {len(to_drop)} highly correlated features**\n")
        f.write(f"> {dropped_features_str}\n\n")
        
        if existing_features:
            f.write("## Feature Distributions\n\n")
            f.write(f"![Feature Distributions]({feat_img})\n\n")
            
        if kmer_features:
            f.write("## Top 20 K-mer Distributions\n\n")
            f.write(f"![K-mer Distributions]({kmers_img})\n\n")
            
    print("EDA Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_in", required=True)
    parser.add_argument("--test_in", required=True)
    parser.add_argument("--train_meta_in", required=True)
    parser.add_argument("--test_meta_in", required=True)
    parser.add_argument("--train_out", required=True)
    parser.add_argument("--test_out", required=True)
    parser.add_argument("--report_out", required=True)
    parser.add_argument("--plot_class", required=True)
    parser.add_argument("--plot_feat", required=True)
    parser.add_argument("--plot_kmers", required=True) 
    parser.add_argument("--plot_taxa", required=True) 
    parser.add_argument("--plot_corr", required=True) 
    args = parser.parse_args()
    
    run_full_preprocessing(
        args.train_in, args.test_in, 
        args.train_meta_in, args.test_meta_in,
        args.train_out, args.test_out, 
        args.report_out, args.plot_class, args.plot_feat, args.plot_kmers, args.plot_taxa, args.plot_corr
    )