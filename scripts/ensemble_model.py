"""
=============================================================================
Stacking Ensemble Model Training 
=============================================================================
This script trains the final Stacking Ensemble classifier for COI sequence 
validation. It combines the predictive power of two distinct base models: 
Extreme Gradient Boosting (XGBoost) and a Multi-Layer Perceptron (Neural 
Network), using Logistic Regression as the final meta-classifier.

Basic usage:
    python ensemble_model.py \
        --train_data data/features/Train_Feat_Cleaned.csv.gz \
        --test_data data/features/Test_Feat_Cleaned.csv.gz \
        --out_cols models/Ensemble_expected_cols.pkl \
        --out_scaler models/Ensemble_deployment_scaler.pkl \
        --out_test_scaled data/inference/Ensemble_Test_Scaled.csv.gz \
        --out_model models/Ensemble_Stacking_Model.pkl \
        --out_preds results/evaluation/Ensemble_Test_Set_Predictions_wProb.csv.gz \
        --threads 30

"""

import argparse
import pandas as pd
import numpy as np
import joblib
import gzip
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def run_unified_pipeline(args):

    print("Loading raw Train and Test data...")
    train_df = pd.read_csv(args.train_data)
    test_df = pd.read_csv(args.test_data)

    y_train = train_df['Label'] if 'Label' in train_df.columns else train_df['True_Label']
    y_test = test_df['Label'] if 'Label' in test_df.columns else test_df['True_Label']

    X_train = train_df.drop(columns=['Header', 'Label', 'True_Label', 'Length'], errors='ignore')
    X_test = test_df.drop(columns=['Header', 'Label', 'True_Label', 'Length'], errors='ignore')

    # saving expected columns for deployment
    print("Saving expected columns...")
    expected_cols = list(X_train.columns)
    joblib.dump(expected_cols, args.out_cols)

    print("Fitting Scaler on Training data...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # save scaler for deployment
    print("Saving deployment scaler...")
    joblib.dump(scaler, args.out_scaler)

    # save test features
    print("Saving explicitly scaled test set...")
    X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=expected_cols)

    X_test_scaled_df.insert(0, 'Header', test_df['Header'])
    if 'Length' in test_df.columns:
        X_test_scaled_df.insert(1, 'Length', test_df['Length'])
    X_test_scaled_df['Label'] = y_test.values
    X_test_scaled_df.to_csv(args.out_test_scaled, index=False, compression='gzip')

    # base models
    print(f"Initializing base models with {args.threads} threads...")
    xgb_model = XGBClassifier(eval_metric='logloss', scale_pos_weight=1, random_state=42, n_jobs=args.threads)
    
    nn_model = MLPClassifier(
        hidden_layer_sizes=(100, 50), 
        activation='relu', 
        solver='adam', 
        max_iter=500, 
        early_stopping=True, # prevent overfitting 
        random_state=42
    )

    base_models = [('xgb', xgb_model), ('nn', nn_model)]
    
    # meta model
    meta_model = LogisticRegression(class_weight='balanced', max_iter=1000)

    stacking_ensemble = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_model,
        cv=5,      
        n_jobs=args.threads  
    )

    # training
    print("\nTraining the Stacking Ensemble on scaled data...")
    stacking_ensemble.fit(X_train_scaled, y_train)

    print("Saving final model...")
    joblib.dump(stacking_ensemble, args.out_model)

    # generating predictions on the test set
    print("Generating predictions on the test set...")
    y_pred = stacking_ensemble.predict(X_test_scaled)
    y_prob = stacking_ensemble.predict_proba(X_test_scaled)[:, 1]

    preds_df = pd.DataFrame({
        'Header': test_df['Header'],
        'True_Label': y_test.values,
        'Predicted_Label': y_pred,
        'COI_Probability': y_prob
    })

    print("Saving predictions...")
    preds_df.to_csv(args.out_preds, index=False, compression='gzip')
    print("Pipeline Complete! All artifacts generated.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", required=True, help="Raw Train Features")
    parser.add_argument("--test_data", required=True, help="Raw Test Features")
    parser.add_argument("--out_cols", required=True)
    parser.add_argument("--out_scaler", required=True)
    parser.add_argument("--out_test_scaled", required=True)
    parser.add_argument("--out_model", required=True)
    parser.add_argument("--out_preds", required=True)
    parser.add_argument("--threads", type=int, default=1, help="Number of threads allocated by Snakemake")

    args = parser.parse_args()
    run_unified_pipeline(args)