"""
=============================================================================
Cross-Validation and Holdout Model Comparison 
=============================================================================
This script performs a comparative evaluation across six distinct 
classification algorithms (Logistic Regression, Decision Tree, Random 
Forest, HistGradientBoosting, XGBoost, and Neural Network).

Basic usage:
    python compare_models.py \
        --folds_dir results/cv_folds \
        --train_feat data/features/Train_Feat_Cleaned.csv.gz \
        --test_feat data/features/Test_Feat_Cleaned.csv.gz \
        --report_out reports/Model_Comparison_Report.md

"""
import argparse
import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler 

def run_cv_and_test_comparison(folds_dir, train_feat, test_feat, report_out):
    print("Initializing fast, multi-core models...")
    
    models = {
        'LogisticRegression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42, n_jobs=-1),
        'DecisionTree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1),
        'GradientBoosting': HistGradientBoostingClassifier(max_iter=100, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, scale_pos_weight=1, eval_metric='logloss', random_state=42, n_jobs=-1),
        'NeuralNetwork': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42)
    }

    cv_metrics = {name: {'acc': [], 'f1': [], 'roc': []} for name in models.keys()}
    test_metrics = {name: {'acc': 0, 'f1': 0, 'roc': 0} for name in models.keys()}

    # 10 fold cross-validation 
    print("\nRunning 10-Fold CV")
    for fold in range(1, 11):
        print(f"  Processing Fold {fold}/10...")
        
        fold_train = pd.read_csv(os.path.join(folds_dir, f"fold_{fold}_train.csv.gz"))
        fold_test = pd.read_csv(os.path.join(folds_dir, f"fold_{fold}_test.csv.gz"))

        X_train_raw = fold_train.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
        y_train = fold_train['Label']
        X_test_raw = fold_test.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
        y_test = fold_test['Label']

        # scale CV fold
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        for model_name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

            cv_metrics[model_name]['acc'].append(accuracy_score(y_test, y_pred))
            cv_metrics[model_name]['f1'].append(f1_score(y_test, y_pred, average='weighted'))
            cv_metrics[model_name]['roc'].append(roc_auc_score(y_test, y_prob))

    # holdout test set evaluation
    print("\nEvaluating on Final Holdout Test Set")
    print("Loading full datasets...")
    full_train = pd.read_csv(train_feat)
    full_test = pd.read_csv(test_feat)

    X_train_full = full_train.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_train_full = full_train['Label']
    X_test_full = full_test.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_test_full = full_test['Label']

    # fit the sclaler on the full training data and transform both train and test
    print("Scaling full datasets...")
    final_scaler = StandardScaler()
    X_train_full_scaled = final_scaler.fit_transform(X_train_full)
    X_test_full_scaled = final_scaler.transform(X_test_full)

    print("Retraining models on full training data and scoring test set...")
    for model_name, model in models.items():
        model.fit(X_train_full_scaled, y_train_full)
        
        y_pred_test = model.predict(X_test_full_scaled)
        y_prob_test = model.predict_proba(X_test_full_scaled)[:, 1]

        test_metrics[model_name]['acc'] = accuracy_score(y_test_full, y_pred_test)
        test_metrics[model_name]['f1'] = f1_score(y_test_full, y_pred_test, average='weighted')
        test_metrics[model_name]['roc'] = roc_auc_score(y_test_full, y_prob_test)

    # generating markdown report comparing CV vs Test
    print("\nGenerating Report")
    md_content = "# Comprehensive Model Evaluation Report\n\n"
    md_content += "This report compares the 10-Fold Cross-Validation performance against the final unseen Holdout Test Set.\n\n"
    
    # Create a wide table comparing CV vs Test side-by-side
    md_content += "| Model | CV F1 (± std) | **Test F1** | CV ROC-AUC (± std) | **Test ROC-AUC** | CV Acc (± std) | **Test Acc** |\n"
    md_content += "|---|---|---|---|---|---|---|\n"

    best_model_name = ""
    best_test_f1 = 0

    for model_name in models.keys():
        mean_acc = np.mean(cv_metrics[model_name]['acc'])
        std_acc = np.std(cv_metrics[model_name]['acc'])
        mean_f1 = np.mean(cv_metrics[model_name]['f1'])
        std_f1 = np.std(cv_metrics[model_name]['f1'])
        mean_roc = np.mean(cv_metrics[model_name]['roc'])
        std_roc = np.std(cv_metrics[model_name]['roc'])

        t_acc = test_metrics[model_name]['acc']
        t_f1 = test_metrics[model_name]['f1']
        t_roc = test_metrics[model_name]['roc']

        md_content += f"| **{model_name}** | {mean_f1:.4f} ± {std_f1:.4f} | **{t_f1:.4f}** | {mean_roc:.4f} ± {std_roc:.4f} | **{t_roc:.4f}** | {mean_acc:.4f} ± {std_acc:.4f} | **{t_acc:.4f}** |\n"

        # determining the best model based on test F1-score
        if t_f1 > best_test_f1:
            best_test_f1 = t_f1
            best_model_name = model_name

    md_content += f"\n### Final Result\n"
    md_content += f"**Winner based on Final Test Set F1-Score:** {best_model_name} ({best_test_f1:.4f})\n"

    with open(report_out, 'w', encoding='utf-8') as f:
        f.write(md_content)
        
    print(f"Done. CV Model Comparison Report saved to {report_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds_dir", required=True, help="Directory containing the 10 fold CSVs")
    parser.add_argument("--train_feat", required=True, help="Path to the full training features (e.g., Train_Feat_Cleaned.csv.gz)")
    parser.add_argument("--test_feat", required=True, help="Path to the full test features (e.g., Test_Feat_Cleaned.csv.gz)")
    parser.add_argument("--report_out", required=True, help="Path to save the Markdown report")
    
    args = parser.parse_args()
    run_cv_and_test_comparison(args.folds_dir, args.train_feat, args.test_feat, args.report_out)