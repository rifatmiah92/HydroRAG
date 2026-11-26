"""
Evaluate the impact of deterministic stage-derived discharge on model forecasting performance.
Compares:
  Setting A: WITH deterministic discharge (collinear, r = 1.000000)
  Setting B: WITHOUT deterministic discharge (ablation of redundant proxy)

Evaluates on Catchment US 01 (Ohio) and Catchment Asia 04 (Brahmaputra) across:
- Linear Regression (OLS)
- Ridge Regression
- Random Forest Regressor
- Gradient Boosting
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "datasets", "processed")

def evaluate_basin(proc_file, basin_name):
    path = os.path.join(PROCESSED_DIR, proc_file)
    df = pd.read_csv(path)
    
    # Target
    y = df["target_stage_t24h"].values
    
    # Feature set A: WITH discharge features
    feat_cols_A = [c for c in df.columns if not c.startswith("target_") and c not in ["date"]]
    X_A = df[feat_cols_A].values
    
    # Feature set B: WITHOUT discharge features (drop all discharge* columns)
    feat_cols_B = [c for c in feat_cols_A if "discharge" not in c.lower()]
    X_B = df[feat_cols_B].values
    
    # Chronological 70/15/15 split
    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_idx = slice(0, n_train)
    test_idx = slice(n_train + n_val, n)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=50, random_state=42)
    }
    
    results = []
    
    for mname, model in models.items():
        # Fit A
        model.fit(X_A[train_idx], y[train_idx])
        pred_A = model.predict(X_A[test_idx])
        mae_A = mean_absolute_error(y[test_idx], pred_A)
        rmse_A = root_mean_squared_error(y[test_idx], pred_A)
        r2_A = r2_score(y[test_idx], pred_A)
        # Nash-Sutcliffe Efficiency (NSE) = R^2 against baseline mean
        nse_A = 1.0 - np.sum((y[test_idx] - pred_A)**2) / np.sum((y[test_idx] - np.mean(y[test_idx]))**2)
        
        # Fit B
        model.fit(X_B[train_idx], y[train_idx])
        pred_B = model.predict(X_B[test_idx])
        mae_B = mean_absolute_error(y[test_idx], pred_B)
        rmse_B = root_mean_squared_error(y[test_idx], pred_B)
        r2_B = r2_score(y[test_idx], pred_B)
        nse_B = 1.0 - np.sum((y[test_idx] - pred_B)**2) / np.sum((y[test_idx] - np.mean(y[test_idx]))**2)
        
        results.append({
            "model": mname,
            "mae_with_Q": round(mae_A, 4),
            "mae_without_Q": round(mae_B, 4),
            "mae_delta": round(mae_B - mae_A, 4),
            "nse_with_Q": round(nse_A, 4),
            "nse_without_Q": round(nse_B, 4),
            "nse_delta": round(nse_B - nse_A, 4)
        })
        
    print(f"\n{'='*70}\nEVALUATION: {basin_name}\n{'='*70}")
    print(f"Features: With Q = {len(feat_cols_A)} cols | Without Q = {len(feat_cols_B)} cols")
    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    return results

def main():
    res1 = evaluate_basin("catchment_us_01_ohio_processed_features.csv", "Ohio River Basin (Humid Continental)")
    res2 = evaluate_basin("catchment_asia_04_brahmaputra_processed_features.csv", "Brahmaputra River Basin (Tropical Monsoon)")

if __name__ == "__main__":
    main()
