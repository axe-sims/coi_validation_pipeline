"""
=============================================================================
Optimized Models Cross-Validation and Holdout Comparison 
=============================================================================
This script executes a cross-validation and holdout evaluation 
comparing the four fully tuned base models (Random Forest, HistGradientBoosting, 
XGBoost, and Neural Network) using their optimized hyperparameters loaded directly 
from JSON configuration files.

The results, statistical conclusions, and visualizations are compiled into 
a comprehensive Markdown report.

Basic usage:
    python compare_tuned_models.py \
        --folds_dir results/cv_folds \
        --full_train data/features/Train_Feat_Cleaned.csv.gz \
        --holdout_test data/inference/Test_Scaled.csv.gz \
        --rf_params models/best_rf_params.json \
        --gb_params models/best_gb_params.json \
        --xgb_params models/best_xgb_params.json \
        --nn_params models/best_nn_params.json \
        --report_out reports/Tuned_Model_Comparison_Report.md \
        --plot_out results/evaluation/CV_ROC_Overlay.png

"""

import argparse
import pandas as pd
import numpy as np
import os
import json
import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve, auc
from scipy.stats import t

def load_hyperparameters(filepath):
    """Loads hyperparameters from a JSON file."""
    print(f"Loading optimized parameters from: {filepath}")
    with open(filepath, 'r') as f:
        params = json.load(f)
        # remove optimal_cutoff if present, as it's not a model hyperparameter
        params.pop('optimal_cutoff', None)
        
        if 'hidden_layer_sizes' in params and isinstance(params['hidden_layer_sizes'], list):
            params['hidden_layer_sizes'] = tuple(params['hidden_layer_sizes'])
            
        return params

def nadeau_bengio_ttest(scores_a, scores_b, test_train_ratio):
    """
    Performs the Nadeau and Bengio (2003) corrected resampled paired t-test
    to account for overlapping training sets across k-fold cross-validation.
    """
    diffs = np.asarray(scores_a) - np.asarray(scores_b)
    k = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)

    if np.isclose(var_diff, 0.0):
        if np.isclose(mean_diff, 0.0):
            return np.nan, np.nan
        return np.inf * np.sign(mean_diff), 0.0

    corrected_se = np.sqrt(((1.0 / k) + test_train_ratio) * var_diff)
    t_stat = mean_diff / corrected_se
    p_value = 2.0 * t.sf(np.abs(t_stat), df=k - 1)
    return t_stat, p_value

def run_cv_comparison(args):
    print("Running 10-Fold CV Model Comparison (RF, HistGB, XGBoost, NN)...")
    
    # loading best hyperparameters directly from JSON
    rf_params = load_hyperparameters(args.rf_params)
    gb_params = load_hyperparameters(args.gb_params)
    xgb_params = load_hyperparameters(args.xgb_params)
    nn_params = load_hyperparameters(args.nn_params)

    # force standard configurations 
    rf_params['random_state'] = 42
    rf_params['n_jobs'] = 1
    gb_params['random_state'] = 42
    xgb_params['random_state'] = 42
    xgb_params['n_jobs'] = 1
    nn_params['random_state'] = 42
    nn_params['early_stopping'] = True 
    
    models = {
        'RandomForest': RandomForestClassifier(**rf_params),
        'HistGradientBoosting': HistGradientBoostingClassifier(**gb_params),
        'XGBoost': XGBClassifier(**xgb_params),
        'NeuralNetwork': MLPClassifier(**nn_params)
    }

    cv_metrics = {name: {'acc': [], 'f1': [], 'roc': []} for name in models.keys()}
    oof_data = {name: {'y_true': [], 'y_prob': []} for name in models.keys()}
    fold_ratios = []

    # cross-validation loop
    for fold in range(1, 11):
        print(f"Processing Fold {fold}/10...")
        
        fold_train_path = os.path.join(args.folds_dir, f"fold_{fold}_train.csv.gz")
        fold_test_path = os.path.join(args.folds_dir, f"fold_{fold}_test.csv.gz")
        
        fold_train = pd.read_csv(fold_train_path)
        fold_test = pd.read_csv(fold_test_path)

        X_train_raw = fold_train.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
        y_train = fold_train['Label']
        X_test_raw = fold_test.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
        y_test = fold_test['Label']

        fold_ratios.append(len(y_test) / len(y_train))

        # scaler before folds 
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_raw)
        X_test_scaled = scaler.transform(X_test_raw)

        for model_name, model in models.items():
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            y_prob = model.predict_proba(X_test_scaled)[:, 1]

            # save fold metrics
            cv_metrics[model_name]['acc'].append(accuracy_score(y_test, y_pred))
            cv_metrics[model_name]['f1'].append(f1_score(y_test, y_pred, average='weighted'))
            cv_metrics[model_name]['roc'].append(roc_auc_score(y_test, y_prob))
            
            # save predictions for the global ROC curve
            oof_data[model_name]['y_true'].extend(y_test)
            oof_data[model_name]['y_prob'].extend(y_prob)

    mean_test_train_ratio = float(np.mean(fold_ratios))

    # hold-out test evaluation
    print("\nTraining on Full Training Set and Evaluating on Hold-Out Test Set...")
    full_train_df = pd.read_csv(args.full_train)
    holdout_test_df = pd.read_csv(args.holdout_test)

    X_full_train_raw = full_train_df.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_full_train = full_train_df['Label']
    
    X_holdout_raw = holdout_test_df.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_holdout = holdout_test_df['Label']

    # fit a master scaler on full train, transform the hold-out test set
    print("Applying global scaling for hold-out test evaluation...")
    global_scaler = StandardScaler()
    X_full_train_scaled = global_scaler.fit_transform(X_full_train_raw)
    X_holdout_scaled = global_scaler.transform(X_holdout_raw)

    test_metrics = {name: {} for name in models.keys()}

    for model_name, model in models.items():
        model.fit(X_full_train_scaled, y_full_train)
        y_pred_test = model.predict(X_holdout_scaled)
        y_prob_test = model.predict_proba(X_holdout_scaled)[:, 1]

        test_metrics[model_name]['acc'] = accuracy_score(y_holdout, y_pred_test)
        test_metrics[model_name]['f1'] = f1_score(y_holdout, y_pred_test, average='weighted')
        test_metrics[model_name]['roc'] = roc_auc_score(y_holdout, y_prob_test)

    # plotting ROC curves
    print("Generating ROC Curve Overlay Plot...")
    plt.figure(figsize=(8, 6))
    colors = {
        'RandomForest': 'forestgreen', 
        'HistGradientBoosting': 'royalblue', 
        'XGBoost': 'darkorange',
        'NeuralNetwork': 'crimson'
    }
    
    for model_name, data in oof_data.items():
        fpr, tpr, _ = roc_curve(data['y_true'], data['y_prob'])
        global_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=colors[model_name], lw=2, label=f'{model_name} CV (AUC = {global_auc:.4f})')

    plt.plot([0, 1], [0, 1], color='black', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('10-Fold Cross-Validated ROC Curves')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.plot_out, dpi=300)
    plt.close()

    # markdown report generation
    md_content = "# Tuned Model Evaluation: Cross-Validation vs. Hold-Out Test\n\n"
    
    md_content += "## 1. Global CV ROC Curve Overlay\n"
    md_content += f"![CV ROC Curves]({os.path.basename(args.plot_out)})\n\n"

    # metrics per fold
    md_content += "## 2. Per-Fold Performance Breakdown\n\n"
    for model_name in models.keys():
        md_content += f"### {model_name}\n"
        md_content += "| Fold | Accuracy | F1-Score | AUC |\n"
        md_content += "|---|---|---|---|\n"
        for i in range(10):
            md_content += f"| Fold {i+1} | {cv_metrics[model_name]['acc'][i]:.4f} | {cv_metrics[model_name]['f1'][i]:.4f} | {cv_metrics[model_name]['roc'][i]:.4f} |\n"
        md_content += "\n"
    
    # table
    md_content += "## 3. Performance Comparison (Validation vs. Unseen Test)\n"
    md_content += "A large drop between the `CV Mean` and the `Test Set` indicates the model is overfitting to the training data.\n\n"
    md_content += "| Model | CV Acc (± STD) | Test Acc | CV F1 (± STD) | Test F1 | CV AUC (± STD) | Test AUC |\n"
    md_content += "|---|---|---|---|---|---|---|\n"

    model_f1_means = {}

    for model_name in models.keys():
        mean_acc, std_acc = np.mean(cv_metrics[model_name]['acc']), np.std(cv_metrics[model_name]['acc'])
        mean_f1, std_f1 = np.mean(cv_metrics[model_name]['f1']), np.std(cv_metrics[model_name]['f1'])
        mean_roc, std_roc = np.mean(cv_metrics[model_name]['roc']), np.std(cv_metrics[model_name]['roc'])
        
        test_acc = test_metrics[model_name]['acc']
        test_f1 = test_metrics[model_name]['f1']
        test_roc = test_metrics[model_name]['roc']

        model_f1_means[model_name] = mean_f1

        md_content += f"| **{model_name}** | {mean_acc:.4f} ± {std_acc:.4f} | **{test_acc:.4f}** | {mean_f1:.4f} ± {std_f1:.4f} | **{test_f1:.4f}** | {mean_roc:.4f} ± {std_roc:.4f} | **{test_roc:.4f}** |\n"

    # sorting by CV F1-score
    ranked_models = sorted(model_f1_means.keys(), key=lambda x: model_f1_means[x], reverse=True)
    winner_name = ranked_models[0]

    md_content += f"\n**Winner based on CV F1-Score:** {winner_name}\n"

    print("\nCalculating pairwise statistical significance (Nadeau-Bengio corrected t-tests)...")
    md_content += "\n## 4. Pairwise Statistical Significance (Nadeau-Bengio Corrected Resampled t-tests)\n"
    md_content += f"Comparing the models against each other across all 10 folds using the Nadeau-Bengio variance correction ($n_{{\\text{{test}}}}/n_{{\\text{{train}}}} = {mean_test_train_ratio:.4f}$, $df = 9$) to account for overlapping training sets.\n\n"
    
    for model_A, model_B in itertools.combinations(ranked_models, 2):
        scores_A = cv_metrics[model_A]['f1']
        scores_B = cv_metrics[model_B]['f1']
        
        t_stat, p_value = nadeau_bengio_ttest(scores_A, scores_B, mean_test_train_ratio)
        
        md_content += f"### **{model_A}** vs **{model_B}**\n"
        
        if np.isnan(p_value):
            md_content += "- **t-statistic:** NaN\n"
            md_content += "- **P-value:** NaN (Models produced perfectly identical scores)\n"
            md_content += "- **Conclusion:** The models are perfectly tied.\n\n"
        else:
            md_content += f"- **t-statistic:** {t_stat:.4f}\n"
            md_content += f"- **P-value:** {p_value:.5f}\n"
            if p_value < 0.05:
                md_content += f"- **Conclusion:** The difference is **statistically significant** (p < 0.05). {model_A} mathematically outperforms {model_B}.\n\n"
            else:
                md_content += f"- **Conclusion:** The difference is **NOT statistically significant** (p >= 0.05). They are effectively tied.\n\n"

    with open(args.report_out, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Done. CV & Test Report saved to {args.report_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds_dir", required=True)
    parser.add_argument("--full_train", required=True, help="Path to full CSV with all training data cleaned")
    parser.add_argument("--holdout_test", required=True, help="Path to Test_Scaled_Subset.csv.gz")
    
    parser.add_argument("--rf_params", required=True, help="Path to best_rf_params.json")
    parser.add_argument("--gb_params", required=True, help="Path to best_gb_params.json")
    parser.add_argument("--xgb_params", required=True, help="Path to best_xgb_params.json")
    parser.add_argument("--nn_params", required=True, help="Path to best_nn_params.json")
    
    parser.add_argument("--report_out", required=True)
    parser.add_argument("--plot_out", required=True) 
    args = parser.parse_args()
    
    run_cv_comparison(args)