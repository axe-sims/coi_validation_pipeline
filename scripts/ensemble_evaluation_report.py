"""
=============================================================================
Stacking Ensemble Evaluation and Interpretation
=============================================================================
This script performs a comprehensive post-training evaluation of the final 
Stacking Ensemble model. 

All findings, and plots are compiled into a comprehensive Markdown report.

Basic usage:
    python ensemble_evaluation_report.py \
        --preds results/evaluation/Ensemble_Test_Set_Predictions_wProb.csv.gz \
        --test_taxa data/taxonomy/Test_Taxa.csv.gz \
        --out_cm results/evaluation/Ensemble_Plot_CM.png \
        --out_roc results/evaluation/Ensemble_Plot_ROC.png \
        --out_density results/evaluation/Ensemble_Plot_Density.png \
        --out_cutoff results/evaluation/Ensemble_Plot_Cutoff_Tuning.png \
        --out_errors results/evaluation/Ensemble_Plot_Errors.png \
        --out_taxa_errors results/evaluation/Ensemble_Plot_Taxa_Errors.png \
        --out_md reports/Ensemble_Interpretation_Report.md

"""

import argparse
import pandas as pd
import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, precision_recall_curve
from scipy.stats import fisher_exact

def run_ensemble_report(args):
    print(f"Loading Ensemble predictions from {args.preds}...")
    preds_df = pd.read_csv(args.preds)
    
    y_true = preds_df['True_Label']
    y_pred = preds_df['Predicted_Label']
    y_prob = preds_df['COI_Probability']

    print("Loading taxonomy metadata and merging with predictions...")
    taxa_df = pd.read_csv(args.test_taxa)
    preds_df = pd.merge(preds_df, taxa_df, on='Header', how='left')

    print("Generating Standard Evaluation Plots...")
    # CM
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['NON-COI (0)', 'COI (1)'], yticklabels=['NON-COI (0)', 'COI (1)'], annot_kws={"size": 16})
    plt.title('Ensemble Test Set Confusion Matrix')
    plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(args.out_cm, dpi=300)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('Ensemble ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(args.out_roc, dpi=300)
    plt.close()

    # density plot 
    plt.figure(figsize=(8, 5))
    sns.histplot(data=preds_df, x='COI_Probability', hue='True_Label', kde=True, bins=40, palette=['red', 'green'], alpha=0.5)
    plt.yscale('log') 
    plt.title('Ensemble Model Confidence Distribution (Log10 Scale)')
    plt.xlabel('Predicted Probability of Functional COI (Class 1)')
    plt.ylabel('Count (Log10)')
    plt.tight_layout()
    plt.savefig(args.out_density, dpi=300)
    plt.close()

    # decision boundary optimization
    print("Generating Decision Boundary Optimization Plot...")
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions[:-1], 'b--', label='Precision')
    plt.plot(thresholds, recalls[:-1], 'g-', label='Recall')
    plt.plot(thresholds, f1_scores, 'r-', linewidth=2.5, label='F1 Score')
    plt.axvline(x=best_threshold, color='k', linestyle=':', label=f'Best Cutoff ({best_threshold:.2f})')
    plt.xlabel('Probability Threshold')
    plt.ylabel('Score')
    plt.title('Optimization of Decision Boundary (Cutoff)')
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out_cutoff, dpi=300)
    plt.close()

    print("Isolating Errors...")
    fp = preds_df[(preds_df['True_Label'] == 0) & (preds_df['Predicted_Label'] == 1)].copy()
    fn = preds_df[(preds_df['True_Label'] == 1) & (preds_df['Predicted_Label'] == 0)].copy()

    # taxonomic bias in errors
    print("Generating Taxonomic Error Distribution Plot...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True)
    taxa_md_tables = "### Taxonomic Distribution of Errors\n\n"
    
    if not fp.empty and 'Phylum' in fp.columns:
        fp['Taxonomy_Target'] = fp['Phylum'].astype(str) + " / " + fp['Class'].astype(str)
        top_fp_taxa = fp['Taxonomy_Target'].value_counts().nlargest(10).index
        fp_plot_data = fp[fp['Taxonomy_Target'].isin(top_fp_taxa)]
        
        sns.boxplot(data=fp_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[0], color='lightcoral', boxprops=dict(alpha=0.5))
        sns.stripplot(data=fp_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[0], color='darkred', alpha=0.7, size=4, jitter=True)
        axes[0].set_title('Ensemble False Positives: Top 10 Phyla/Classes\n(Probability > 0.5 = Bad Confidence)', fontweight='bold')
        axes[0].set_xlabel('Predicted Probability (Closer to 1.0 = Highly Confident Mistake)')
        axes[0].set_ylabel('')
        
        taxa_md_tables += "#### Most Frequent False Positives by Taxonomy\n"
        taxa_md_tables += "| Phylum / Class | FP Count | Mean Probability (Confidence) |\n|---|---|---|\n"
        for t in top_fp_taxa:
            subset = fp[fp['Taxonomy_Target'] == t]
            taxa_md_tables += f"| {t} | {len(subset)} | {subset['COI_Probability'].mean():.4f} |\n"
        taxa_md_tables += "\n"

    if not fn.empty and 'Phylum' in fn.columns:
        fn['Taxonomy_Target'] = fn['Phylum'].astype(str) + " / " + fn['Class'].astype(str)
        top_fn_taxa = fn['Taxonomy_Target'].value_counts().nlargest(10).index
        fn_plot_data = fn[fn['Taxonomy_Target'].isin(top_fn_taxa)]
        
        sns.boxplot(data=fn_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[1], color='lightgreen', boxprops=dict(alpha=0.5))
        sns.stripplot(data=fn_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[1], color='darkgreen', alpha=0.7, size=4, jitter=True)
        axes[1].set_title('Ensemble False Negatives: Top 10 Phyla/Classes\n(Probability < 0.5 = Bad Confidence)', fontweight='bold')
        axes[1].set_xlabel('Predicted Probability (Closer to 0.0 = Highly Confident Mistake)')
        axes[1].set_ylabel('')
        
        taxa_md_tables += "#### Most Frequent False Negatives by Taxonomy\n"
        taxa_md_tables += "| Phylum / Class | FN Count | Mean Probability (Confidence) |\n|---|---|---|\n"
        for t in top_fn_taxa:
            subset = fn[fn['Taxonomy_Target'] == t]
            taxa_md_tables += f"| {t} | {len(subset)} | {subset['COI_Probability'].mean():.4f} |\n"
        taxa_md_tables += "\n"

    plt.tight_layout()
    plt.savefig(args.out_taxa_errors, dpi=300)
    plt.close()

    print("Generating Error Analysis Bar Plots and running dynamic Enrichment Tests...")
    def categorize_fp(h):
        if 'NUMT' in str(h): return 'NUMT'
        elif 'Negatives_Non_COI_Mit' in str(h): return 'Non-COI Mitochondrial'
        else: return 'Non-COI Nuclear'

    def categorize_db(h): 
        h_str = str(h)
        if 'MIDORI2' in h_str: return 'MIDORI2'
        elif 'MetaCOXI' in h_str: return 'MetaCOXI'
        elif 'BOLD' in h_str: return 'BOLD'
        elif 'NCBI' in h_str or 'GenBank' in h_str: return 'NCBI'
        else: return 'Other Database'

    fp['Sequence_Type'] = pd.Categorical(fp['Header'].apply(categorize_fp) if not fp.empty else [], categories=['NUMT', 'Non-COI Mitochondrial', 'Non-COI Nuclear'])
    
    if not fn.empty:
        fn['Sequence_Type'] = fn['Header'].apply(categorize_db)
    
    true_coi = preds_df[preds_df['True_Label'] == 1].copy()
    true_coi['Database'] = true_coi['Header'].apply(categorize_db)
    
    enrichment_results = []
    unique_dbs = true_coi['Database'].unique()
    
    for db in unique_dbs:
        db_fn = len(true_coi[(true_coi['Database'] == db) & (true_coi['Predicted_Label'] == 0)])
        db_tp = len(true_coi[(true_coi['Database'] == db) & (true_coi['Predicted_Label'] == 1)])
        other_fn = len(true_coi[(true_coi['Database'] != db) & (true_coi['Predicted_Label'] == 0)])
        other_tp = len(true_coi[(true_coi['Database'] != db) & (true_coi['Predicted_Label'] == 1)])
        
        contingency_table = [[db_fn, db_tp], [other_fn, other_tp]]
        _, p_value = fisher_exact(contingency_table, alternative='greater')
        
        enrichment_results.append({
            'Database': db,
            'FN': db_fn,
            'TP': db_tp,
            'Other_FN': other_fn,
            'Other_TP': other_tp,
            'p_value': p_value
        })

    true_non_coi = preds_df[preds_df['True_Label'] == 0].copy()
    true_non_coi['Sequence_Type'] = true_non_coi['Header'].apply(categorize_fp)
    
    fp_enrichment_results = []
    unique_seqs = true_non_coi['Sequence_Type'].dropna().unique()
    
    for seq in unique_seqs:
        seq_fp = len(true_non_coi[(true_non_coi['Sequence_Type'] == seq) & (true_non_coi['Predicted_Label'] == 1)])
        seq_tn = len(true_non_coi[(true_non_coi['Sequence_Type'] == seq) & (true_non_coi['Predicted_Label'] == 0)])
        other_fp = len(true_non_coi[(true_non_coi['Sequence_Type'] != seq) & (true_non_coi['Predicted_Label'] == 1)])
        other_tn = len(true_non_coi[(true_non_coi['Sequence_Type'] != seq) & (true_non_coi['Predicted_Label'] == 0)])
        
        contingency_table = [[seq_fp, seq_tn], [other_fp, other_tn]]
        _, p_value = fisher_exact(contingency_table, alternative='greater')
        
        fp_enrichment_results.append({
            'Sequence_Type': seq,
            'FP': seq_fp,
            'TN': seq_tn,
            'Other_FP': other_fp,
            'Other_TN': other_tn,
            'p_value': p_value
        })

    err_fp = fp['Sequence_Type'].value_counts(dropna=False) if not fp.empty else pd.Series(0, index=['NUMT', 'Non-COI Mitochondrial', 'Non-COI Nuclear'])
    err_fn = fn['Sequence_Type'].value_counts() if not fn.empty else pd.Series(dtype=int)

    fig, axes = plt.subplots(1, 3, figsize=(21, 5)) 
    if not err_fp.empty:
        sns.barplot(x=err_fp.values, y=err_fp.index, palette='Reds_r', ax=axes[0])
        axes[0].bar_label(axes[0].containers[0], padding=3)
    axes[0].set_title('False Positives (By Source)')
    axes[0].set_xlabel('Count')

    if not err_fn.empty:
        sns.barplot(x=err_fn.values, y=err_fn.index, palette='Greens_r', ax=axes[1])
        axes[1].bar_label(axes[1].containers[0], padding=3)
    axes[1].set_title('False Negatives (By Source)')
    axes[1].set_xlabel('Count')

    fp_temp = fp.assign(Error_Type='False Positive') if not fp.empty else fp.copy()
    fn_temp = fn.assign(Error_Type='False Negative') if not fn.empty else fn.copy()
    errors_combined = pd.concat([fp_temp, fn_temp]) if not (fp_temp.empty and fn_temp.empty) else pd.DataFrame()
    
    if not errors_combined.empty:
        sns.violinplot(x='Error_Type', y='COI_Probability', data=errors_combined,
                       palette={'False Positive': 'red', 'False Negative': 'green'},
                       inner='quartile', ax=axes[2])
        sns.stripplot(x='Error_Type', y='COI_Probability', data=errors_combined,
                      color='black', size=3, jitter=0.2, ax=axes[2])
        axes[2].axhline(0.5, color='gray', linestyle='--')
        axes[2].set_title('COI Probability of Misclassifications')
        axes[2].set_ylim(0, 1)
        axes[2].set_ylabel('Model-Predicted Probability')
        axes[2].set_xlabel('')
    else:
        axes[2].set_title('No Misclassifications to Plot')
        axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(args.out_errors, dpi=300)
    plt.close()

    print("Writing Ensemble Markdown Report...")
    def get_rel_path(target_filepath): 
        md_dir = os.path.dirname(args.out_md)
        if not md_dir: md_dir = "." 
        return os.path.relpath(target_filepath, md_dir)

    md = "# Stacking Ensemble Interpretation & Evaluation\n\n"
    md += "## 1. Test Set Performance Metrics\n"
    md += "```text\n"
    md += f"{classification_report(y_true, y_pred)}\n"
    md += "```\n\n"
    
    md += "### Classification Visualizations\n"
    md += f"![Confusion Matrix]({get_rel_path(args.out_cm)})\n"
    md += f"![ROC Curve]({get_rel_path(args.out_roc)})\n"
    md += f"![Density Plot]({get_rel_path(args.out_density)})\n"
    md += f"![Decision Boundary Optimization]({get_rel_path(args.out_cutoff)})\n\n"
    md += f"**Note:** The theoretically optimal probability cutoff based on the maximum F1-Score is **{best_threshold:.4f}**.\n\n"
    
    md += "## 2. Error Breakdown Analysis\n"
    md += f"**Total False Positives:** {len(fp)}\n\n"
    md += f"**Total False Negatives:** {len(fn)}\n\n"
    md += f"![Error Plot]({get_rel_path(args.out_errors)})\n\n"

    md += "### Statistical Enrichment Tests (Database False Negatives)\n"
    md += "A Fisher's Exact Test was conducted for each source database to determine if its sequences are disproportionately represented in False Negatives compared to True Positives.\n\n"
    
    for res in sorted(enrichment_results, key=lambda x: x['p_value']):
        db_name = res['Database']
        pval = res['p_value']
        md += f"#### **{db_name}**\n"
        md += f"- **Contingency Table:** {db_name} (FN: {res['FN']}, TP: {res['TP']}) | All Others (FN: {res['Other_FN']}, TP: {res['Other_TP']})\n"
        md += f"- **p-value:** `{pval:.4e}`\n"
        
        if pval <= 0.05:
            md += f"Significant enrichment ($p \le 0.05$). {db_name} sequences are misclassified as False Negatives at a disproportionately higher rate than expected.\n\n"
        else:
            md += f"No significant enrichment ($p > 0.05$). The number of {db_name} False Negatives is entirely proportional to its overall representation in the dataset.\n\n"

    md += "### Statistical Enrichment Tests (Sequence Type False Positives)\n"
    md += "A Fisher's Exact Test was conducted for each Non-COI sequence type to determine if it is disproportionately represented in False Positives compared to True Negatives.\n\n"
    
    for res in sorted(fp_enrichment_results, key=lambda x: x['p_value']):
        seq_name = res['Sequence_Type']
        pval = res['p_value']
        md += f"#### **{seq_name}**\n"
        md += f"- **Contingency Table:** {seq_name} (FP: {res['FP']}, TN: {res['TN']}) | All Others (FP: {res['Other_FP']}, TN: {res['Other_TN']})\n"
        md += f"- **p-value:** `{pval:.4e}`\n"
        
        if pval <= 0.05:
            md += f"Significant enrichment ($p \le 0.05$). {seq_name} sequences are misclassified as False Positives at a disproportionately higher rate than expected.\n\n"
        else:
            md += f"No significant enrichment ($p > 0.05$). The misclassification rate of {seq_name} sequences is entirely proportional to its overall representation in the negative dataset.\n\n"

    md += "## 3. Taxonomic Bias in Errors\n"
    md += f"![Taxonomic Error Distribution]({get_rel_path(args.out_taxa_errors)})\n\n"
    md += taxa_md_tables

    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write(md)

    print(f"Ensemble Report generated at: {args.out_md}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, help="Predictions CSV generated by the training script")
    parser.add_argument("--test_taxa", required=True, help="Taxonomy metadata for the test set") 
    
    parser.add_argument("--out_cm", required=True)
    parser.add_argument("--out_roc", required=True)
    parser.add_argument("--out_density", required=True)
    parser.add_argument("--out_cutoff", required=True)
    parser.add_argument("--out_errors", required=True)
    parser.add_argument("--out_taxa_errors", required=True) 
    parser.add_argument("--out_md", required=True)
    
    args = parser.parse_args()
    run_ensemble_report(args)