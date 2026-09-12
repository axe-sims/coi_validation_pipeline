"""
=============================================================================
Random Forest Evaluation and Interpretation 
=============================================================================
This script performs a comprehensive post-training evaluation of the optimized 
Random Forest classifier. 

All findings, and plots are compiled into a comprehensive Markdown report.

Basic usage:
    python rf_model_evaluation_report.py \
        --model models/Best_RF_Model.pkl \
        --test_data data/inference/RF_Test_Scaled.csv.gz \
        --preds results/evaluation/RF_Test_Set_Predictions_wProb.csv.gz \
        --test_taxa data/taxonomy/Test_Taxa.csv.gz \
        --params_json models/best_rf_params.json \
        --out_csv results/evaluation/RF_Feature_Importance_Scores.csv \
        --out_imp_plot results/evaluation/RF_Plot_Gini_Importance.png \
        --out_shap results/evaluation/RF_Plot_SHAP_Summary.png \
        --out_pdp results/evaluation/RF_Plot_Partial_Dependence.png \
        --out_cm results/evaluation/RF_Plot_CM.png \
        --out_roc results/evaluation/RF_Plot_ROC.png \
        --out_density results/evaluation/RF_Plot_Density.png \
        --out_cutoff results/evaluation/RF_Plot_Cutoff_Tuning.png \
        --out_errors results/evaluation/RF_Plot_Errors.png \
        --out_taxa_errors results/evaluation/RF_Plot_Taxa_Errors.png \
        --out_md reports/RF_Interpretation_Report.md \
        --out_borderline_csv results/evaluation/RF_Borderline_Sequences.csv \
        --out_borderline_features results/evaluation/RF_Plot_Borderline_Features.png

"""
import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, precision_recall_curve
from sklearn.inspection import PartialDependenceDisplay
from scipy.stats import fisher_exact
import joblib
import os
import json
import shap
import numpy as np

def run_rf_comprehensive_report(args):
    print("Loading Random Forest model and predictions...")
    model = joblib.load(args.model)
    
    with open(args.params_json, 'r') as f:
        best_params = json.load(f)
    
    optimal_cutoff = best_params.get('optimal_cutoff', 0.5)
    key_params = {k: v for k, v in best_params.items() if k != 'optimal_cutoff'}
    print(f"Model parameters: {key_params}")
    print(f"Using Training-Optimized Cutoff: {optimal_cutoff:.4f}")
    
    test_df = pd.read_csv(args.test_data)
    preds_df = pd.read_csv(args.preds)
    
    print("Loading taxonomy metadata and merging with predictions...")
    taxa_df = pd.read_csv(args.test_taxa)
    taxa_df = taxa_df.drop_duplicates(subset=['Header'])
    preds_df = pd.merge(preds_df, taxa_df, on='Header', how='left')
    
    y_true = preds_df['True_Label']
    y_pred = preds_df['Predicted_Label']
    y_prob = preds_df['COI_Probability']

    X_test = test_df.drop(columns=['Header', 'Label', 'Length'], errors='ignore')

    print("Calculating Standard Feature Importance...")
    importances = model.feature_importances_
    feature_names = list(model.feature_names_in_) if hasattr(model, 'feature_names_in_') else list(X_test.columns)[:len(importances)]
    X_test = X_test[feature_names] 
    
    df_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances}).sort_values('Importance', ascending=False)
    df_imp.to_csv(args.out_csv, index=False)

    df_imp_top = df_imp.head(20).sort_values('Importance', ascending=True)
    plt.figure(figsize=(10, 8))
    plt.barh(df_imp_top['Feature'], df_imp_top['Importance'], color='#C3B1E1', edgecolor='black')
    plt.title("Top 20 Features (Mean Decrease in Impurity)", fontsize=16)
    plt.xlabel("Gini Importance")
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(args.out_imp_plot, dpi=300)
    plt.close()

    # shap analysis on full test set
    print(f"Generating SHAP Analysis for the entire test set (N={len(X_test)})...")
    explainer = shap.TreeExplainer(model)
    
    shap_values = explainer.shap_values(X_test, approximate=True, check_additivity=False)
    target_shap_values = shap_values[1] if isinstance(shap_values, list) else (shap_values[:, :, 1] if len(shap_values.shape) == 3 else shap_values)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(target_shap_values, X_test, show=False) 
    plt.title(f"SHAP Summary Plot (Impact on Predicting COI, N={len(X_test)})")
    plt.tight_layout()
    plt.savefig(args.out_shap, dpi=300)
    plt.close()

    print("Generating Partial Dependence Plots...")
    top_6_features = df_imp['Feature'].head(6).tolist()
    
    # subsample for PDP to avoid memory issues (5000)
    pdp_sample_size = min(5000, len(X_test))
    print(f"Subsampling to {pdp_sample_size} sequences specifically for PDP calculation...")
    X_test_pdp = X_test.sample(n=pdp_sample_size, random_state=42)

    fig, ax = plt.subplots(figsize=(15, 10))
    PartialDependenceDisplay.from_estimator(
        estimator=model, 
        X=X_test_pdp, 
        features=top_6_features, 
        grid_resolution=50, 
        ax=ax, 
        line_kw={'color': 'darkorange'}
    )
    plt.suptitle("Partial Dependence of Top 6 Features on COI Prediction", fontsize=16)
    plt.tight_layout()
    plt.savefig(args.out_pdp, dpi=300)
    plt.close()

    print("Generating Standard Evaluation Plots...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=['NON-COI (0)', 'COI (1)'], yticklabels=['NON-COI (0)', 'COI (1)'], annot_kws={"size": 16})
    plt.title('RF Test Set Confusion Matrix')
    plt.ylabel('Actual Label'); plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(args.out_cm, dpi=300)
    plt.close()

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title('RF ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(args.out_roc, dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=preds_df, x='COI_Probability', hue='True_Label', kde=True, bins=40, palette=['red', 'green'], alpha=0.5)
    plt.yscale('log') 
    plt.title('RF Model Confidence Distribution (Log10 Scale)')
    plt.xlabel('Predicted Probability of Functional COI (Class 1)')
    plt.ylabel('Count (Log10)')
    plt.tight_layout()
    plt.savefig(args.out_density, dpi=300)
    plt.close()

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, precisions[:-1], 'b--', label='Test Precision')
    plt.plot(thresholds, recalls[:-1], 'g-', label='Test Recall')
    plt.plot(thresholds, f1_scores, 'r-', linewidth=2.5, label='Test F1 Score')
    plt.axvline(x=optimal_cutoff, color='k', linestyle='-', linewidth=2, label=f'Training Cutoff ({optimal_cutoff:.2f})')
    plt.xlabel('Probability Threshold'); plt.ylabel('Score')
    plt.title('Test Set Performance across Probability Thresholds')
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out_cutoff, dpi=300)
    plt.close()

    print("Isolating Errors...")
    fp = preds_df[(preds_df['True_Label'] == 0) & (preds_df['Predicted_Label'] == 1)].copy()
    fn = preds_df[(preds_df['True_Label'] == 1) & (preds_df['Predicted_Label'] == 0)].copy()

    print("Generating Taxonomic Error Distribution Plot...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharex=True)
    taxa_md_tables = "### Taxonomic Distribution of Errors\n\n"
    
    if not fp.empty and 'Phylum' in fp.columns:
        fp['Taxonomy_Target'] = fp['Phylum'].astype(str) + " / " + fp['Class'].astype(str)
        top_fp_taxa = fp['Taxonomy_Target'].value_counts().nlargest(10).index
        fp_plot_data = fp[fp['Taxonomy_Target'].isin(top_fp_taxa)]
        sns.boxplot(data=fp_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[0], color='lightcoral', boxprops=dict(alpha=0.5))
        sns.stripplot(data=fp_plot_data, y='Taxonomy_Target', x='COI_Probability', ax=axes[0], color='darkred', alpha=0.7, size=4, jitter=True)
        axes[0].set_title(f'False Positives: Top 10 Phyla/Classes\n(Probability > {optimal_cutoff:.2f} = Bad Confidence)', fontweight='bold')
        axes[0].set_xlabel('Predicted Probability (Closer to 1.0 = Highly Confident Mistake)')
        axes[0].set_ylabel('')
        
        taxa_md_tables += "#### Most Frequent False Positives by Taxonomy\n| Phylum / Class | FP Count | Mean Probability (Confidence) |\n|---|---|---|\n"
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
        axes[1].set_title(f'False Negatives: Top 10 Phyla/Classes\n(Probability < {optimal_cutoff:.2f} = Bad Confidence)', fontweight='bold')
        axes[1].set_xlabel('Predicted Probability (Closer to 0.0 = Highly Confident Mistake)')
        axes[1].set_ylabel('')
        
        taxa_md_tables += "#### Most Frequent False Negatives by Taxonomy\n| Phylum / Class | FN Count | Mean Probability (Confidence) |\n|---|---|---|\n"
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
    unique_seqs = true_non_coi['Sequence_Type'].unique()
    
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
    axes[0].set_title('False Positives (By Source)'); axes[0].set_xlabel('Count')

    if not err_fn.empty:
        sns.barplot(x=err_fn.values, y=err_fn.index, palette='Greens_r', ax=axes[1])
        axes[1].bar_label(axes[1].containers[0], padding=3) 
    axes[1].set_title('False Negatives (By Source)'); axes[1].set_xlabel('Count')

    fp_temp = fp.assign(Error_Type='False Positive') if not fp.empty else fp.copy()
    fn_temp = fn.assign(Error_Type='False Negative') if not fn.empty else fn.copy()
    errors_combined = pd.concat([fp_temp, fn_temp]) if not (fp_temp.empty and fn_temp.empty) else pd.DataFrame()
    
    if not errors_combined.empty:
        sns.violinplot(x='Error_Type', y='COI_Probability', data=errors_combined, palette={'False Positive': 'red', 'False Negative': 'green'}, inner='quartile', ax=axes[2])
        sns.stripplot(x='Error_Type', y='COI_Probability', data=errors_combined, color='black', size=3, jitter=0.2, ax=axes[2])
        axes[2].axhline(optimal_cutoff, color='gray', linestyle='--')
        axes[2].set_title('COI Probability of Misclassifications')
        axes[2].set_ylim(0, 1); axes[2].set_ylabel('Model-Predicted COI Probability'); axes[2].set_xlabel('')
    else:
        axes[2].set_title('No Misclassifications to Plot'); axes[2].axis('off')
    plt.tight_layout()
    plt.savefig(args.out_errors, dpi=300)
    plt.close()

    print("Extracting Borderline Misclassifications...")
    has_borderlines = False
    plot_features = []

    if not errors_combined.empty:
        lower_bound, upper_bound = max(0.0, optimal_cutoff - 0.15), min(1.0, optimal_cutoff + 0.15)
        borderline_errors = errors_combined[(errors_combined['COI_Probability'] >= lower_bound) & (errors_combined['COI_Probability'] <= upper_bound)]
        
        if not borderline_errors.empty:
            has_borderlines = True
            os.makedirs(os.path.dirname(os.path.abspath(args.out_borderline_csv)), exist_ok=True)
            borderline_errors[['Header', 'Error_Type', 'COI_Probability']].sort_values(by='COI_Probability').to_csv(args.out_borderline_csv, index=False)
            
            borderline_with_features = borderline_errors.join(X_test)
            plot_features = df_imp['Feature'].head(4).tolist()

            if plot_features:
                num_features = len(plot_features)
                fig, axes = plt.subplots((num_features + 1) // 2, 2, figsize=(14, 5 * ((num_features + 1) // 2)))
                axes = np.array(axes).flatten()

                for i, feature in enumerate(plot_features):
                    sns.boxplot(data=borderline_with_features, x='Error_Type', y=feature, palette={'False Positive': 'red', 'False Negative': 'green'}, ax=axes[i], boxprops=dict(alpha=0.6))
                    sns.stripplot(data=borderline_with_features, x='Error_Type', y=feature, color='black', size=4, jitter=0.2, alpha=0.8, ax=axes[i])
                    axes[i].set_title(f'Borderline Distribution: {feature}'); axes[i].set_ylabel(f'{feature} Value'); axes[i].set_xlabel('')
                for j in range(len(plot_features), len(axes)):
                    if axes[j] is not None: fig.delaxes(axes[j])
                plt.tight_layout()
                plt.savefig(args.out_borderline_features, dpi=300)
                plt.close()

    print("Writing Markdown Report...")
    def get_rel_path(p): return os.path.relpath(p, os.path.dirname(args.out_md) or ".")
    
    md = "# Random Forest Interpretation & Evaluation\n\n"
    if key_params:
        md += "## Best Hyperparameters\n```text\n"
        for k, v in key_params.items(): md += f"{k}: {v}\n"
        md += "```\n\n"
    
    md += "## 1. Feature Interpretability\n"
    md += f"![Standard Importance]({get_rel_path(args.out_imp_plot)})\n"
    md += f"![SHAP Summary]({get_rel_path(args.out_shap)})\n"
    md += f"![Partial Dependence]({get_rel_path(args.out_pdp)})\n*(Full feature metrics in `{get_rel_path(args.out_csv)}`)*\n\n"
    
    md += "## 2. Test Set Performance Metrics\n```text\n"
    md += f"{classification_report(y_true, y_pred)}\n```\n\n"
    md += "### Classification Visualizations\n"
    md += f"![Confusion Matrix]({get_rel_path(args.out_cm)})\n![ROC Curve]({get_rel_path(args.out_roc)})\n![Density Plot]({get_rel_path(args.out_density)})\n"
    md += f"![Decision Boundary Optimization]({get_rel_path(args.out_cutoff)})\n\n**Note:** Evaluated using optimal cutoff: **{optimal_cutoff:.4f}**.\n\n"
    
    md += "## 3. Error Breakdown Analysis\n"
    md += f"**Total False Positives:** {len(fp)}\n\n**Total False Negatives:** {len(fn)}\n\n"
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

    md += "## 4. Taxonomic Bias in Errors\n"
    md += f"![Taxonomic Error Distribution]({get_rel_path(args.out_taxa_errors)})\n\n{taxa_md_tables}"

    if has_borderlines:
        md += f"### Borderline Errors (Uncertainty Zone)\n**Total Borderline Cases (±0.15 from threshold):** {len(borderline_errors)}\n\n"
        if plot_features: md += f"![Borderline Feature Analysis]({get_rel_path(args.out_borderline_features)})\n\n"
        md += f"*(Full list of headers in `{get_rel_path(args.out_borderline_csv)}`)*\n\n"

    with open(args.out_md, 'w', encoding='utf-8') as f: f.write(md)
    print(f"RF Report generated at: {args.out_md}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--test_data", required=True)
    parser.add_argument("--preds", required=True)
    parser.add_argument("--test_taxa", required=True)
    parser.add_argument("--params_json", required=True)    
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_imp_plot", required=True)
    parser.add_argument("--out_shap", required=True)
    parser.add_argument("--out_pdp", required=True)
    parser.add_argument("--out_cm", required=True)
    parser.add_argument("--out_roc", required=True)
    parser.add_argument("--out_density", required=True)
    parser.add_argument("--out_cutoff", required=True)    
    parser.add_argument("--out_errors", required=True)
    parser.add_argument("--out_taxa_errors", required=True)
    parser.add_argument("--out_md", required=True)
    parser.add_argument("--out_borderline_csv", required=True)
    parser.add_argument("--out_borderline_features", required=True)
    run_rf_comprehensive_report(parser.parse_args())