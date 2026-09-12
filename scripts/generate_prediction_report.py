"""
=============================================================================
Inference Report Generation 
=============================================================================
This script generates a summarized Markdown report based on the output of 
the final model prediction pipeline, along with a detailed classification 
report. If run on a "blind" dataset where labels are unknown, 
it skips the metric calculations and simply reports the prediction 
distribution.

Basic usage:
    python generate_report.py --predictions_csv results/inference/Predictions.csv.gz --report_out reports/Inference_Report.md

"""

import argparse
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
import os
import gzip

def generate_report(predictions_csv, report_out):
    if not os.path.exists(predictions_csv):
        print(f"Error: {predictions_csv} not found.")
        return

    print(f"Reading current data from {predictions_csv}...")
    
    df = pd.read_csv(predictions_csv, usecols=['True_Label', 'Predicted_Label', 'COI_Probability'])
    
    total_seqs = len(df)
    total_pred_coi = df['Predicted_Label'].sum()
    total_pred_non_coi = total_seqs - total_pred_coi

    md_content = "# Inference Report\n\n"
    md_content += f"*This report reflects the {total_seqs:,} sequences processed so far.*\n\n"
    
    md_content += "## Current Prediction Breakdown\n\n"
    md_content += f"- **Total Sequences Processed:** {total_seqs:,}\n"
    md_content += f"- **Predicted as True COI (1):** {total_pred_coi:,}\n"
    md_content += f"- **Predicted as Non-COI (0):** {total_pred_non_coi:,}\n\n"

    # check for labels
    df['True_Label_Str'] = df['True_Label'].astype(str).str.strip()
    has_labels = not all(df['True_Label_Str'] == 'Unknown')

    if has_labels:
        print("Ground truth labels detected. Calculating performance metrics...")
        
        # filtering out only the labeled data for metrics
        labeled_df = df[df['True_Label_Str'] != 'Unknown'].copy()
        
        # convert True_Label to numeric
        y_true = pd.to_numeric(labeled_df['True_Label'], errors='coerce')
        valid_mask = y_true.notnull()
        
        y_true = y_true[valid_mask]
        y_pred = labeled_df['Predicted_Label'][valid_mask]
        y_prob = labeled_df['COI_Probability'][valid_mask]
        
        if len(y_true) > 0:
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='weighted')
            
            try:
                roc = roc_auc_score(y_true, y_prob)
                roc_str = f"{roc:.4f}"
            except ValueError:
                roc_str = "N/A (Only one class present in subset)"

            md_content += "## Performance Metrics\n\n"
            md_content += "| Metric | Score |\n|---|---|\n"
            md_content += f"| Accuracy | {acc:.4f} |\n"
            md_content += f"| F1-Score (Weighted) | {f1:.4f} |\n"
            md_content += f"| ROC-AUC | {roc_str} |\n\n"
            
            report_str = classification_report(y_true, y_pred)
            md_content += f"### Detailed Classification Report\n```text\n{report_str}\n```\n\n"
        else:
            md_content += "*(Labels were present but could not be parsed as numeric values.)*\n"
    else:
        print("No true labels found (Blind dataset). Skipping metrics...")
        md_content += "*(No ground truth 'Label' was provided in the input data, so performance metrics like Accuracy could not be calculated.)*\n"

    # saving md report
    with open(report_out, 'w', encoding='utf-8') as f:
        f.write(md_content)

    print(f"Report generated successfully: {report_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_csv", required=True, help="Input CSV.gz from the prediction script")
    parser.add_argument("--report_out", required=True, help="Path to save the Markdown report")
    args = parser.parse_args()
    
    generate_report(args.predictions_csv, args.report_out)