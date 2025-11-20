import pandas as pd
import os
import glob
import shap
import matplotlib.pyplot as plt
from train_model import analyze_failures

DATA_DIR = "data"
REPORTS_DIR = "reports_raw"

def load_all_data():
    all_files = glob.glob(os.path.join(DATA_DIR, "transfers_*.csv"))
    df_list = []
    for filename in all_files:
        try:
            df = pd.read_csv(filename)
            df_list.append(df)
        except Exception as e:
            print(f"Error reading {filename}: {e}")
    
    if not df_list:
        return None
        
    return pd.concat(df_list, ignore_index=True)

def main():
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)
        
    print("Loading data...")
    df = load_all_data()
    if df is None or df.empty:
        print("No data found.")
        return

    print(f"Total records: {len(df)}")
    
    # Run analysis
    # clf, X_train, X_test, y_train, y_test, feature_names, le_dict = analyze_failures(df)
    results = analyze_failures(df)
    
    # Use Diagnostic model for SHAP
    diag = results['diagnostic']
    clf = diag['model']
    X_train = diag['X_train']
    X_test = diag['X_test']
    feature_names = diag['features']
    y_train = results['y_train']
    y_test = results['y_test']
    le_dict = results['le_dict']
    
    # SHAP Analysis
    print("Running SHAP analysis...")
    # Use a sample of background data for speed if dataset is large
    background = shap.sample(X_train, 100) 
    explainer = shap.TreeExplainer(clf)
    
    # Calculate shap values for test set (sample)
    X_test_sample = shap.sample(X_test, 100)
    shap_values = explainer.shap_values(X_test_sample)
    
    # Summary Plot
    plt.figure()
    # For binary classification, shap_values[1] is usually the positive class
    if isinstance(shap_values, list):
        vals = shap_values[1]
    else:
        vals = shap_values
        
    shap.summary_plot(vals, X_test_sample, feature_names=feature_names, show=False)
    plt.savefig(os.path.join(REPORTS_DIR, "shap_summary.png"), bbox_inches='tight')
    plt.close()
    
    # Feature Importance (MDI)
    importances = clf.feature_importances_
    indices = importances.argsort()[::-1]
    
    with open(os.path.join(REPORTS_DIR, "analysis_summary.txt"), "w") as f:
        f.write("Feature Ranking:\n")
        for f_idx in range(len(feature_names)):
            f.write(f"{feature_names[indices[f_idx]]}: {importances[indices[f_idx]]}\n")
            
    print(f"Analysis complete. Reports saved to {REPORTS_DIR}")

if __name__ == "__main__":
    main()
