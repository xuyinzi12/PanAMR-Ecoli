import os
import time
import copy
import logging
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import LeaveOneGroupOut, RandomizedSearchCV
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score, 
                             precision_score, recall_score, accuracy_score, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from scipy.stats import randint, uniform, loguniform
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

OUTPUT_DIR = 'training_outputs'
REPORTS_DIR = os.path.join(OUTPUT_DIR, 'reports')
MODELS_DIR = os.path.join(OUTPUT_DIR, 'saved_models')
PREDICTIONS_DIR = os.path.join(OUTPUT_DIR, 'raw_predictions')
PARAMS_DIR = os.path.join(OUTPUT_DIR, 'best_parameters')

for d in [REPORTS_DIR, MODELS_DIR, PREDICTIONS_DIR, PARAMS_DIR]:
    os.makedirs(d, exist_ok=True)

FEATURES_PATH = './data/processed/feature_matrix.feather'
LABELS_PATH = './data/raw/phenotype_labels.csv'
CLADES_PATH = './data/raw/clade_assignments.csv'
OUTPUT_CSV_PATH = os.path.join(REPORTS_DIR, 'final_performance_report.csv')
PARAMS_CSV_PATH = os.path.join(PARAMS_DIR, 'all_best_parameters.csv')

RANDOM_STATE = 0
N_ITER_SEARCH = 50

param_dist_lr = {
    'classifier__C': loguniform(1e-3, 1e1), 
    'classifier__class_weight': ['balanced', None]
}

param_dist_rf = {
    'n_estimators': [300, 500], 
    'max_depth': [10, 20, 30, None],   
    'min_samples_split': randint(5, 25),
    'min_samples_leaf': randint(2, 15),   
    'max_features': ['sqrt', 'log2', 0.2], 
    'class_weight': ['balanced', 'balanced_subsample', None]
}

param_dist_lgb = {
    'n_estimators': [300, 500], 
    'learning_rate': loguniform(1e-2, 2e-1),
    'num_leaves': randint(15, 63), 
    'subsample': uniform(0.5, 0.4),    
    'colsample_bytree': uniform(0.4, 0.5), 
    'class_weight': ['balanced', None],
    'min_child_samples': randint(10, 50),
}

param_dist_xgb = {
    'n_estimators': [300, 500], 
    'learning_rate': loguniform(1e-2, 2e-1),
    'max_depth': randint(3, 9), 
    'subsample': uniform(0.5, 0.4),         
    'colsample_bytree': uniform(0.4, 0.5),  
    'gamma': uniform(0, 0.5),            
    'min_child_weight': randint(1, 7), 
}

# --- Functions ---
def load_data():
    """Load and merge features, labels, and clades."""
    df_x = pd.read_feather(FEATURES_PATH)
    df_y = pd.read_csv(LABELS_PATH)
    df_g = pd.read_csv(CLADES_PATH)

    merged = df_x.merge(df_y, on='Sample_ID', how='inner').merge(df_g, on='Sample_ID', how='inner')
    merged.set_index('Sample_ID', inplace=True)
    
    antibiotics = [col for col in df_y.columns if col != 'Sample_ID']
    features = [col for col in df_x.columns if col != 'Sample_ID']
    
    return merged[features], merged[antibiotics], merged['Clade'], antibiotics

def evaluate_nested_cv(base_estimator, param_dist, X, y, groups, model_name, antibiotic):
    logo_outer = LeaveOneGroupOut()
    logo_inner = LeaveOneGroupOut()
    
    oof_true, oof_pred, oof_prob, oof_indices, oof_folds = [], [], [], [], []
    fold_params_list = []
    fold_metrics = []
    total_time = 0

    X_arr, y_arr, groups_arr = X.values, y.values, groups.values
    
    for fold, (train_idx, test_idx) in enumerate(logo_outer.split(X_arr, y_arr, groups=groups_arr)):
        start_time = time.time()
        
        X_train, y_train, groups_train = X_arr[train_idx], y_arr[train_idx], groups_arr[train_idx]
        X_test, y_test = X_arr[test_idx], y_arr[test_idx]
        current_test_clade = groups_arr[test_idx][0]
        
        logging.info(f"[{model_name}] Fold {fold+1}: Test Clade '{current_test_clade}'")

        fold_param_dist = copy.deepcopy(param_dist)
        if model_name == "XGBoost":
            num_neg = (y_train == 0).sum()
            num_pos = (y_train == 1).sum()
            spw = num_neg / num_pos if num_pos > 0 else 1.0
            fold_param_dist['scale_pos_weight'] = [spw, 1.0]

        random_search = RandomizedSearchCV(
            estimator=clone(base_estimator), 
            param_distributions=fold_param_dist, 
            n_iter=N_ITER_SEARCH, 
            cv=logo_inner, 
            scoring='roc_auc', 
            random_state=RANDOM_STATE, 
            n_jobs=3
        )
        
        random_search.fit(X_train, y_train, groups=groups_train)
        best_model = random_search.best_estimator_
        
        best_p = random_search.best_params_
        fold_params_list.append({
            'Antibiotic': antibiotic,
            'Model': model_name,
            'Test_Clade': current_test_clade,
            'Best_Params': str(best_p)
        })
        
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else best_model.decision_function(X_test)
        
        total_time += (time.time() - start_time)
        
        try:
            f_auc = roc_auc_score(y_test, y_prob)
            f_auprc = (average_precision_score(y_test, y_prob) + average_precision_score(1 - y_test, 1 - y_prob)) / 2.0
            fold_metrics.append({'Fold_AUC': f_auc, 'Fold_Macro_AUPRC': f_auprc})
        except ValueError:
            logging.warning(f"Fold '{current_test_clade}' lacks variation for AUC calculation.")

        oof_true.extend(y_test)
        oof_pred.extend(y_pred)
        oof_prob.extend(y_prob)
        oof_indices.extend(test_idx)
        oof_folds.extend([current_test_clade] * len(test_idx))
        
        joblib.dump(best_model, os.path.join(MODELS_DIR, f"{antibiotic}_{model_name}_clade_{current_test_clade}.joblib"))

    oof_true_arr = np.array(oof_true)
    oof_prob_arr = np.array(oof_prob)

    global_auc = roc_auc_score(oof_true_arr, oof_prob_arr)
    global_macro_auprc = (average_precision_score(oof_true_arr, oof_prob_arr) + 
                          average_precision_score(1 - oof_true_arr, 1 - oof_prob_arr)) / 2.0

    mean_fold_auc = np.mean([m['Fold_AUC'] for m in fold_metrics]) if fold_metrics else np.nan
    mean_fold_auprc = np.mean([m['Fold_Macro_AUPRC'] for m in fold_metrics]) if fold_metrics else np.nan

    metrics = {
        'Global_AUC': round(global_auc, 4),
        'Mean_Fold_AUC': round(mean_fold_auc, 4),
        'Global_Macro_AUPRC': round(global_macro_auprc, 4),
        'Mean_Fold_Macro_AUPRC': round(mean_fold_auprc, 4),
        'Global_F1': round(f1_score(oof_true_arr, oof_pred, zero_division=0), 4),
        'Global_Accuracy': round(accuracy_score(oof_true_arr, oof_pred), 4),
        'Global_Precision': round(precision_score(oof_true_arr, oof_pred, zero_division=0), 4),
        'Global_Recall': round(recall_score(oof_true_arr, oof_pred, zero_division=0), 4),
    }

    tn, fp, fn, tp = confusion_matrix(oof_true_arr, oof_pred, labels=[0, 1]).ravel()
    metrics.update({'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn})

    raw_preds_df = pd.DataFrame({
        'Sample_ID': X.index[oof_indices],
        'Test_Clade': oof_folds,
        'True_Label': oof_true,
        'Predicted_Label': oof_pred,
        'Predicted_Proba_Resistant': oof_prob
    })

    return metrics, total_time, raw_preds_df, fold_params_list

def main():
    X_master, Y_master, Groups_master, antibiotics = load_data()
    
    base_search_spaces = {
        "LogisticRegression_L1": param_dist_lr,
        "RandomForest": param_dist_rf,
        "LightGBM": param_dist_lgb,
        "XGBoost": param_dist_xgb,
    }

    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(penalty='l1', solver='liblinear', random_state=RANDOM_STATE, max_iter=1000))
    ])

    base_models = {
        "LogisticRegression_L1": lr_pipeline,
        "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=8),
        "LightGBM": lgb.LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1, n_jobs=8),
        "XGBoost": xgb.XGBClassifier(eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=8),
    }

    results = []
    all_best_params = []

    for antibiotic in antibiotics:
        logging.info(f"Evaluating: {antibiotic}")
        
        y_series = Y_master[antibiotic].dropna()
        if y_series.nunique() < 2:
            logging.warning(f"Skipping {antibiotic}: Insufficient class variation.")
            continue
            
        y_encoded = y_series.astype(str).str.lower().str.contains('resistant').astype(int).values
        X_aligned = X_master.loc[y_series.index]
        groups_aligned = Groups_master.loc[y_series.index]

        for model_name, base_estimator in base_models.items():
            metrics, total_time, raw_preds_df, params_list = evaluate_nested_cv(
                base_estimator=base_estimator, 
                param_dist=base_search_spaces[model_name], 
                X=X_aligned, 
                y=pd.Series(y_encoded), 
                groups=groups_aligned, 
                model_name=model_name, 
                antibiotic=antibiotic
            )
            
            raw_preds_df.to_csv(os.path.join(PREDICTIONS_DIR, f"oof_preds_{antibiotic}_{model_name}.csv"), index=False)
            
            all_best_params.extend(params_list)
            
            results.append({
                'Antibiotic': antibiotic, 
                'Model': model_name, 
                'Eval_Time(s)': round(total_time, 2),
                **metrics
            })
            
            logging.info(f"[{model_name}] Global AUC: {metrics['Global_AUC']:.4f} | Mean Fold AUC: {metrics['Mean_Fold_AUC']:.4f}")

    if results:
        summary_df = pd.DataFrame(results)
        cols_order = ['Antibiotic', 'Model', 'Global_AUC', 'Mean_Fold_AUC', 'Global_Macro_AUPRC', 'Mean_Fold_Macro_AUPRC', 
                      'Global_F1', 'Global_Accuracy', 'Global_Precision', 'Global_Recall', 
                      'TP', 'FP', 'FN', 'TN', 'Eval_Time(s)']
        
        summary_df = summary_df[[col for col in cols_order if col in summary_df.columns]]
        summary_df.to_csv(OUTPUT_CSV_PATH, index=False)
        logging.info(f"Final performance report saved to {OUTPUT_CSV_PATH}")
        
    if all_best_params:
        params_df = pd.DataFrame(all_best_params)
        params_df.to_csv(PARAMS_CSV_PATH, index=False)
        logging.info(f"Best hyperparameters log saved to {PARAMS_CSV_PATH}")

if __name__ == '__main__':
    main()