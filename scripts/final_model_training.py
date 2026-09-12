"""
=============================================================================
Final Model Training and Hyperparameter Tuning 
=============================================================================
This script handles the final training and hyperparameter optimization for 
any of the four standalone base models: XGBoost, Random Forest (RF), 
Histogram-Based Gradient Boosting (GB), and Neural Network (NN).

Basic usage:
    python final_model_training.py \
        --train_in data/features/Train_Feat_Cleaned.csv.gz \
        --test_in data/features/Test_Feat_Cleaned.csv.gz \
        --out_model models/Best_XGBoost_Model.pkl \
        --out_preds results/evaluation/XGBoost_Test_Set_Predictions_wProb.csv.gz \
        --out_test_scaled data/inference/XGBoost_Test_Scaled.csv.gz \
        --out_params models/best_xgb_params.json \
        --model_type XGBoost \
        --n_jobs 10

"""

import argparse
import pandas as pd
import joblib
import os
import json
import numpy as np 
import gc 
from xgboost import XGBClassifier 
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier 
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import f1_score  

def reduce_mem_usage(df):
    """Iterates through columns and downcasts numerical types to save RAM."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == 'float64':
            df[col] = df[col].astype('float32')
        elif col_type == 'int64':
            df[col] = df[col].astype('int32')
    return df

def run_final_training(train_in, test_in, out_model, out_preds, out_test_scaled, out_params, model_type, n_jobs):
    print(f"Loading datasets for Final Tuning...")
    
    # load and downcast
    train_df = pd.read_csv(train_in)
    train_df = reduce_mem_usage(train_df)
    
    test_df = pd.read_csv(test_in)
    test_df = reduce_mem_usage(test_df)

    # extract headers and optional lengths before dropping
    test_headers = test_df[['Header']].copy()
    test_lengths = test_df['Length'].copy() if 'Length' in test_df.columns else None

    # extract raw features and labels
    X_train_raw = train_df.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_train = train_df['Label'].copy()
    
    X_test_raw = test_df.drop(columns=['Header', 'Label', 'Length'], errors='ignore')
    y_test = test_df['Label'].copy()

    # del original df
    del train_df
    del test_df
    gc.collect()

    print("Fitting StandardScaler on training data...")
    scaler = StandardScaler()
    
    X_train = pd.DataFrame(scaler.fit_transform(X_train_raw), columns=X_train_raw.columns).astype('float32')
    del X_train_raw  
    gc.collect()
    
    X_test = pd.DataFrame(scaler.transform(X_test_raw), columns=X_test_raw.columns).astype('float32')
    del X_test_raw 
    gc.collect()

    # saving the deployment scaler to the same directory as the model
    scaler_path = os.path.join(os.path.dirname(out_model), f"{model_type}_deployment_scaler.pkl")
    print(f"Saving final scaler for deployment to {scaler_path}...")
    joblib.dump(scaler, scaler_path)

    # saving column order for deployment 
    expected_cols = list(X_train.columns)
    cols_path = os.path.join(os.path.dirname(out_model), f"{model_type}_expected_cols.pkl")
    print(f"Saving expected columns for deployment to {cols_path}...")
    joblib.dump(expected_cols, cols_path)

    print(f"Saving scaled test features to {out_test_scaled}...")
    test_scaled_df = X_test.copy()
    test_scaled_df.insert(0, 'Header', test_headers['Header'].values)
    test_scaled_df.insert(1, 'Label', y_test.values)
    if test_lengths is not None:
        test_scaled_df.insert(2, 'Length', test_lengths.values)
    test_scaled_df.to_csv(out_test_scaled, index=False, compression='gzip')
    
    del test_scaled_df
    gc.collect()

    print(f"Initiating GridSearchCV for {model_type.upper()}...")
    
    if model_type == 'XGBoost':
        base_model = XGBClassifier(scale_pos_weight=1, eval_metric='logloss', random_state=42, n_jobs=1)
        param_grid = {
            'n_estimators': [100, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 6],
            'subsample': [0.8, 1.0]
        }
    elif model_type == 'RF':
        base_model = RandomForestClassifier(random_state=42, n_jobs=1)
        param_grid = {
            'n_estimators': [100, 300, 500],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        }
    elif model_type == 'GB':
        base_model = HistGradientBoostingClassifier(random_state=42)
        param_grid = {
            'max_iter': [100, 300, 500],       
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 6]
        }
    elif model_type == 'NN':
        # early_stopping to prevent overfitting
        base_model = MLPClassifier(random_state=42, early_stopping=True, max_iter=500)
        param_grid = {
            'hidden_layer_sizes': [(64,), (64, 32), (128, 64, 32)], # 1, 2 and 3 hidden layers
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.01, 0.1], 
            'learning_rate_init': [0.001, 0.01]
        }
    else:
        raise ValueError("Invalid model_type. Choose 'XGBoost', 'RF', 'GB', or 'NN'.")
        
    cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring='f1_weighted',
        cv=cv_splitter,  
        n_jobs=n_jobs, 
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    final_model = grid_search.best_estimator_
    print(f"Best Parameters Found: {grid_search.best_params_}")

    # finding optimal cutoff for F1-Score on training data
    print("Calculating optimal probability cutoff to maximize F1-Score...")
    y_train_prob = final_model.predict_proba(X_train)[:, 1]
    
    best_f1 = 0.0
    best_cutoff = 0.5
    
    # testing thresholds from 0.10 to 0.90 in steps of 0.01
    for threshold in np.arange(0.1, 0.91, 0.01):
        temp_preds = (y_train_prob >= threshold).astype(int)
        score = f1_score(y_train, temp_preds, average='weighted')
        if score > best_f1:
            best_f1 = score
            best_cutoff = float(threshold)

    print(f"-> Optimal Cutoff: {best_cutoff:.2f} (Training F1: {best_f1:.4f})")

    # exporting parameters and cutoff for deployment
    print(f"Saving best hyperparameters AND optimal cutoff to {out_params}...")
    export_data = grid_search.best_params_.copy()
    export_data['optimal_cutoff'] = best_cutoff
    
    with open(out_params, 'w') as json_file:
        json.dump(export_data, json_file, indent=4)

    # predict on test set with optimal cutoff
    print(f"Predicting test set using the optimal cutoff ({best_cutoff:.2f})...")
    
    # get raw probabilities
    y_prob = final_model.predict_proba(X_test)[:, 1]
    
    # applying the dynamic optimal cutoff 
    y_pred = (y_prob >= best_cutoff).astype(int)

    results_df = pd.DataFrame({
        'Header': test_headers['Header'],
        'True_Label': y_test,
        'Predicted_Label': y_pred,
        'COI_Probability': y_prob 
    })

    print(f"Saving predictions to {out_preds}...")
    results_df.to_csv(out_preds, index=False, compression='gzip')

    print(f"Saving trained model to {out_model}...")
    joblib.dump(final_model, out_model)
    print("Training pipeline complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_in", required=True)
    parser.add_argument("--test_in", required=True)
    parser.add_argument("--out_model", required=True)
    parser.add_argument("--out_preds", required=True)
    parser.add_argument("--out_test_scaled", required=True, help="Path to save the scaled test features CSV.gz")
    parser.add_argument("--out_params", required=True, help="Path to save the best hyperparameters as JSON")
    parser.add_argument("--model_type", required=True, choices=["XGBoost", "RF", "GB", "NN"])
    parser.add_argument("--n_jobs", type=int, default=1, help="Number of CPU cores to use for GridSearchCV")
    
    args = parser.parse_args()
    
    run_final_training(
        args.train_in, 
        args.test_in, 
        args.out_model, 
        args.out_preds, 
        args.out_test_scaled,
        args.out_params,
        args.model_type,
        args.n_jobs
    )