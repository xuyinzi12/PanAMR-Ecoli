import os
import logging
import warnings
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

INPUT_FEATURES = './data/processed/feature_matrix.feather'
INPUT_LABELS = './data/raw/phenotype_labels.csv'
INPUT_CLADES = './data/raw/clade_assignments.csv'
MODELS_DIR = 'training_outputs/saved_models'

SHAP_OUT_DIR = 'analysis_outputs/oof_shap_results'
os.makedirs(SHAP_OUT_DIR, exist_ok=True)

TARGET_MODEL = 'LightGBM'  
TOP_N_FEATURES = 15
MAX_LABEL_LENGTH = 25 

def load_and_align_data():
    df_x = pd.read_feather(INPUT_FEATURES)
    df_y = pd.read_csv(INPUT_LABELS)
    df_g = pd.read_csv(INPUT_CLADES)

    merged_df = df_x.merge(df_y, on='Sample_ID', how='inner').merge(df_g, on='Sample_ID', how='inner')
    merged_df.set_index('Sample_ID', inplace=True)
    
    antibiotics = [col for col in df_y.columns if col != 'Sample_ID']
    features = [col for col in df_x.columns if col != 'Sample_ID']
    
    return merged_df[features], merged_df[antibiotics], merged_df['Clade'], antibiotics


def compute_oof_shap(X, groups, antibiotic, model_name):
    oof_shap_values = np.zeros(X.shape)
    unique_clades = groups.unique()
    
    for clade in unique_clades:
        test_idx = np.where(groups == clade)[0]
        X_test = X.iloc[test_idx]
        
        model_path = os.path.join(MODELS_DIR, f"{antibiotic}_{model_name}_clade_{clade}.joblib")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing model: {model_path}")
            
        fold_model = joblib.load(model_path)
        explainer = shap.TreeExplainer(fold_model)
        shap_vals = explainer.shap_values(X_test)
        
        # Parse binary classification SHAP structure for LightGBM
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]  
        elif len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]
            
        oof_shap_values[test_idx, :] = shap_vals
        
    return oof_shap_values


def export_shap_results(X, oof_shap_values, antibiotic, model_name):
    # 1. SHAP Summary Dot Plot with truncated labels
    X_plot = X.copy()
    X_plot.columns = [
        col[:MAX_LABEL_LENGTH] + '...' if len(col) > MAX_LABEL_LENGTH else col 
        for col in X.columns
    ]
    
    plt.figure(figsize=(12, 8))
    shap.summary_plot(oof_shap_values, X_plot, max_display=TOP_N_FEATURES, show=False, plot_type="dot")
    plt.title(f'Cross-lineage OOF SHAP: {antibiotic.capitalize()} ({model_name})', pad=20)
    plt.tight_layout()
    
    plot_path = os.path.join(SHAP_OUT_DIR, f'shap_DOTPLOT_{antibiotic}_{model_name}.png')
    plt.savefig(plot_path, format='png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Extract Global Feature Importance (Full Names)
    mean_abs_shap = np.abs(oof_shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature_name': X.columns,  
        'shap_abs_mean': mean_abs_shap
    }).sort_values(by='shap_abs_mean', ascending=False)
    
    top_features_df = importance_df.head(TOP_N_FEATURES).copy()
    top_features_list = top_features_df['feature_name'].tolist()
    
    # 3. Compute Conditional SHAP Expectations
    top_feature_indices = [X.columns.get_loc(f) for f in top_features_list]
    S_top15_array = oof_shap_values[:, top_feature_indices]
    X_top15_values = X[top_features_list].values
    
    count_1 = X_top15_values.sum(axis=0) 
    count_0 = X_top15_values.shape[0] - count_1

    sum_S_when_1 = (S_top15_array * X_top15_values).sum(axis=0)
    sum_S_when_0 = (S_top15_array * (1 - X_top15_values)).sum(axis=0)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        shap_mean_when_1 = np.nan_to_num(sum_S_when_1 / count_1)
        shap_mean_when_0 = np.nan_to_num(sum_S_when_0 / count_0)

    top_features_df['shap_mean_when_1'] = shap_mean_when_1
    top_features_df['shap_mean_when_0'] = shap_mean_when_0
    top_features_df['count_present'] = count_1
    top_features_df['count_absent'] = count_0
    top_features_df['antibiotic'] = antibiotic
    top_features_df['model'] = model_name
    
    return top_features_df


def main():
    logging.info("Starting OOF SHAP analysis...")
    X_master, Y_master, Groups_master, antibiotics = load_and_align_data()
    all_top_features = []
    
    for antibiotic in antibiotics:
        y_series = Y_master[antibiotic].dropna()
        if y_series.nunique() < 2:
            continue
            
        X_aligned = X_master.loc[y_series.index]
        groups_aligned = Groups_master.loc[y_series.index]
        
        try:
            logging.info(f"Processing {antibiotic}...")
            oof_shap_matrix = compute_oof_shap(X_aligned, groups_aligned, antibiotic, TARGET_MODEL)
            top_features_df = export_shap_results(X_aligned, oof_shap_matrix, antibiotic, TARGET_MODEL)
            all_top_features.append(top_features_df)
        except FileNotFoundError:
            logging.warning(f"Skipping {antibiotic}: missing {TARGET_MODEL} model files.")
            continue
            
    if all_top_features:
        summary_df = pd.concat(all_top_features, ignore_index=True)
        final_cols = [
            'antibiotic', 'model', 'feature_name', 'shap_abs_mean',
            'shap_mean_when_1', 'shap_mean_when_0',
            'count_present', 'count_absent'
        ]
        summary_df = summary_df[final_cols]
        
        output_csv_path = os.path.join(SHAP_OUT_DIR, 'OOF_TOP15_features_summary.csv')
        summary_df.to_csv(output_csv_path, index=False, float_format='%.4f')
        logging.info(f"Analysis complete. Summary saved to: {output_csv_path}")

if __name__ == '__main__':
    main()