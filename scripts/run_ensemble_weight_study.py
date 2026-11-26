#!/usr/bin/env python3
"""
scripts/run_ensemble_weight_study.py

Controlled Empirical Evaluation of Ensemble Architectures, Blending Weights,
and Base Model Contributions across all Five HydroRAG Catchments.

Configurations Evaluated:
  1. Historical Fixed: [0.40 HGB, 0.30 ET, 0.20 HydroRAGNet, 0.10 MLP]
  2. Uniform / Equal:  [0.25 HGB, 0.25 ET, 0.25 HydroRAGNet, 0.25 MLP]
  3. Validation-Optimized Non-negative Convex: argmin ||y_val - Y_val @ w||^2 s.t. sum(w)=1, w >= 0 (frozen before test)
  4. Matched Numerical-Only: [0.40 HGB, 0.30 ET, 0.20 Kratzert LSTM, 0.10 MLP]
  5. Tree-Only Ensemble: [0.5714 HGB, 0.4286 ET, 0.00 Neural, 0.00 MLP]
  6. Wolpert Stacking Meta-Learner (Ridge fitted on validation predictions)
  7. OLS Linear Stacking (Unconstrained linear combination fitted on validation)
  8. Base Model: Histogram Gradient Boosting (HGB) alone
  9. Base Model: Extra Trees (ET) alone
  10. Base Model: Multi-Layer Perceptron (Deep MLP) alone
  11. Base Model: Kratzert LSTM alone
  12. Base Model: HydroRAGNet (Multimodal) alone
  13. Baseline: Ridge Regression (L2)
  14. Baseline: Autoregressive Lag-1 Persistence (y_t)

Outputs:
  - results/ENSEMBLE_WEIGHT_RESULTS.csv
  - ENSEMBLE_WEIGHT_RESULTS.csv
  - results/ensemble_weight_sensitivity_summary.json
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, LinearRegression

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.lstm_model import HydrologicalLSTM
from src.hydrorag_net import HydroRAGNet
from src.train_models import (
    compute_hydrology_metrics,
    compute_diebold_mariano_test,
    compute_wilcoxon_significance,
    build_hydrorag_variant
)

BASIN_CONFIGS = [
    {
        "id": "catchment_us_01_ohio",
        "name": "Ohio River Basin",
        "regime": "Humid Continental",
        "file": "catchment_us_01_ohio_processed_features.csv",
        "basin_key": "ohio"
    },
    {
        "id": "catchment_us_02_colorado",
        "name": "Upper Colorado River Basin",
        "regime": "Semi-Arid Snowmelt",
        "file": "catchment_us_02_colorado_processed_features.csv",
        "basin_key": "colorado"
    },
    {
        "id": "catchment_eu_03_rhine",
        "name": "Upper Rhine Basin",
        "regime": "Temperate Maritime",
        "file": "catchment_eu_03_rhine_processed_features.csv",
        "basin_key": "rhine"
    },
    {
        "id": "catchment_asia_04_brahmaputra",
        "name": "Brahmaputra River Basin",
        "regime": "Tropical Monsoon",
        "file": "catchment_asia_04_brahmaputra_processed_features.csv",
        "basin_key": "brahmaputra"
    },
    {
        "id": "catchment_latam_05_parana",
        "name": "Upper Paraná River Basin",
        "regime": "Subtropical Wet-Dry",
        "file": "catchment_latam_05_parana_processed_features.csv",
        "basin_key": "parana"
    }
]

def optimize_convex_weights_on_validation(Y_val, y_val):
    """
    Solves for optimal non-negative convex weights on validation set strictly:
      min_w ||y_val - Y_val @ w||_2^2
      subject to: sum(w) = 1, w_i >= 0
    Zero test data is accessed.
    """
    N, M = Y_val.shape
    def objective(w):
        pred = np.dot(Y_val, w)
        return np.mean((y_val - pred) ** 2)

    w0 = np.ones(M) / M
    bounds = [(0.0, 1.0) for _ in range(M)]
    constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}]

    res = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=constraints,
                   options={'ftol': 1e-9, 'maxiter': 500})
    if res.success:
        w_opt = res.x
        w_opt = np.clip(w_opt, 0.0, 1.0)
        w_opt = w_opt / np.sum(w_opt)
        return w_opt
    else:
        return w0

def run_validation_weight_sensitivity_grid(Y_val, y_val, step=0.05):
    """
    Systematically sweeps weights across the 4-simplex:
      {w in R^4 : sum(w) = 1, w_i >= 0, w_i in multiples of step}
    Computes validation RMSE and analyzes tree vs neural sensitivity.
    """
    grid_results = []
    # Generate lattice points on simplex
    K = int(round(1.0 / step))
    for i in range(K + 1):
        for j in range(K + 1 - i):
            for k in range(K + 1 - i - j):
                l = K - i - j - k
                w = np.array([i, j, k, l], dtype=np.float64) * step
                pred = np.dot(Y_val, w)
                rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
                denom = np.sum((y_val - np.mean(y_val)) ** 2)
                nse = float(1.0 - np.sum((y_val - pred) ** 2) / denom)
                mae = float(np.mean(np.abs(y_val - pred)))
                tree_weight = float(w[0] + w[1]) # HGB + ET
                neural_weight = float(w[2] + w[3]) # HydroRAGNet + MLP
                grid_results.append({
                    "w_hgb": float(w[0]),
                    "w_et": float(w[1]),
                    "w_hydrorag": float(w[2]),
                    "w_mlp": float(w[3]),
                    "tree_weight": tree_weight,
                    "neural_weight": neural_weight,
                    "val_rmse": rmse,
                    "val_nse": nse,
                    "val_mae": mae
                })

    df_grid = pd.DataFrame(grid_results)
    best_row = df_grid.loc[df_grid["val_rmse"].idxmin()]
    worst_row = df_grid.loc[df_grid["val_rmse"].idxmax()]
    
    # Historical fixed point: [0.40, 0.30, 0.20, 0.10]
    hist_mask = (
        (np.abs(df_grid["w_hgb"] - 0.40) < 1e-4) &
        (np.abs(df_grid["w_et"] - 0.30) < 1e-4) &
        (np.abs(df_grid["w_hydrorag"] - 0.20) < 1e-4) &
        (np.abs(df_grid["w_mlp"] - 0.10) < 1e-4)
    )
    hist_row = df_grid[hist_mask].iloc[0] if np.any(hist_mask) else None

    # Correlation between tree weight and validation RMSE
    corr_tree_rmse = float(df_grid["tree_weight"].corr(df_grid["val_rmse"]))
    corr_tree_nse = float(df_grid["tree_weight"].corr(df_grid["val_nse"]))

    return {
        "num_grid_points": len(df_grid),
        "best_grid_point": {
            "weights": [float(best_row["w_hgb"]), float(best_row["w_et"]), float(best_row["w_hydrorag"]), float(best_row["w_mlp"])],
            "val_rmse": float(best_row["val_rmse"]),
            "val_nse": float(best_row["val_nse"])
        },
        "worst_grid_point": {
            "weights": [float(worst_row["w_hgb"]), float(worst_row["w_et"]), float(worst_row["w_hydrorag"]), float(worst_row["w_mlp"])],
            "val_rmse": float(worst_row["val_rmse"]),
            "val_nse": float(worst_row["val_nse"])
        },
        "historical_fixed_val": {
            "weights": [0.40, 0.30, 0.20, 0.10],
            "val_rmse": float(hist_row["val_rmse"]) if hist_row is not None else None,
            "val_nse": float(hist_row["val_nse"]) if hist_row is not None else None
        },
        "val_rmse_mean": float(df_grid["val_rmse"].mean()),
        "val_rmse_std": float(df_grid["val_rmse"].std()),
        "correlation_tree_weight_vs_rmse": corr_tree_rmse,
        "correlation_tree_weight_vs_nse": corr_tree_nse
    }

def main():
    print("=" * 80)
    print("HydroRAG Prompt 11: Controlled Multi-Catchment Ensemble Architecture Study")
    print("=" * 80)

    all_records = []
    sensitivity_dict = {}

    for b_idx, b_cfg in enumerate(BASIN_CONFIGS):
        print(f"\n[{b_idx+1}/5] Processing {b_cfg['name']} ({b_cfg['regime']})...")
        csv_path = os.path.join(BASE_DIR, "datasets", "processed", b_cfg["file"])
        if not os.path.exists(csv_path):
            print(f"  ERROR: File not found: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        feat_cols = [c for c in df.columns if not c.startswith("target_") and c != "date"]
        X = df[feat_cols].values
        y = df["target_stage_t24h"].values
        dates = df["date"].values
        precip = df["precipitation_mm"].values
        inflow = df["effective_inflow"].values

        n = len(df)
        n_tr = int(n * 0.70)
        n_val = int(n * 0.15)
        n_te = n - n_tr - n_val

        X_tr, y_tr = X[:n_tr], y[:n_tr]
        X_val, y_val = X[n_tr:n_tr+n_val], y[n_tr:n_tr+n_val]
        X_te, y_te = X[n_tr+n_val:], y[n_tr+n_val:]

        dates_tr = dates[:n_tr]
        dates_val = dates[n_tr:n_tr+n_val]
        dates_te = dates[n_tr+n_val:]

        p_tr = precip[:n_tr]
        p_val = precip[n_tr:n_tr+n_val]
        p_te = precip[n_tr+n_val:]

        inflow_te = inflow[n_tr+n_val:]
        flood_thresh = float(np.quantile(y_tr, 0.85))

        # Standardize features using Train only
        scaler_x = StandardScaler().fit(X_tr)
        X_tr_s = scaler_x.transform(X_tr)
        X_val_s = scaler_x.transform(X_val)
        X_te_s = scaler_x.transform(X_te)

        # Standardize target for neural networks using Train only
        scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_tr_s = scaler_y.transform(y_tr.reshape(-1, 1)).flatten()
        y_val_s = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        print(f"  Dataset: {n} rows (Train={n_tr}, Val={n_val}, Test={n_te}). Features={len(feat_cols)}")
        print(f"  Flood Threshold (q85): {flood_thresh:.3f} m")

        # Persistence on test
        y_antecedent_test = df["stage_meters"].values[n_tr+n_val:]
        pred_persistence = np.roll(y_te, 1)
        pred_persistence[0] = y_val[-1]

        # -------------------------------------------------------------
        # Fit Base Models on Training Set
        # -------------------------------------------------------------
        seed = 42
        t0 = time.time()
        print("  Fitting Base Models...")
        
        # 1. HGB
        hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=seed).fit(X_tr_s, y_tr)
        p_val_hgb = hgb.predict(X_val_s)
        p_te_hgb = hgb.predict(X_te_s)

        # 2. Extra Trees
        et = ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=seed).fit(X_tr_s, y_tr)
        p_val_et = et.predict(X_val_s)
        p_te_et = et.predict(X_te_s)

        # 3. Deep MLP
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, learning_rate_init=0.01, random_state=seed).fit(X_tr_s, y_tr_s)
        p_val_mlp = scaler_y.inverse_transform(mlp.predict(X_val_s).reshape(-1, 1)).flatten()
        p_te_mlp = scaler_y.inverse_transform(mlp.predict(X_te_s).reshape(-1, 1)).flatten()

        # 4. Kratzert LSTM
        lstm = HydrologicalLSTM(input_dim=X_tr_s.shape[1], hidden_dim=64, lr=0.01, epochs=20, random_state=seed)
        lstm.fit(X_tr_s, y_tr_s, seq_len=30)
        p_val_lstm = scaler_y.inverse_transform(lstm.predict(X_val_s, seq_len=30).reshape(-1, 1)).flatten()
        p_te_lstm = scaler_y.inverse_transform(lstm.predict(X_te_s, seq_len=30).reshape(-1, 1)).flatten()

        # 5. Full End-to-End HydroRAGNet (Multimodal)
        hrnet = HydroRAGNet(
            input_dim=X_tr_s.shape[1], hidden_dim=64, key_dim=32, text_dim=384,
            lr=0.01, epochs=20, batch_size=64, random_state=seed,
            use_rag=True, use_cm_taf=True, use_pinn=True
        )
        hrnet.fit(X_tr_s, y_tr_s, dates_tr, basin_name=b_cfg["basin_key"], precip_series=p_tr, seq_len=30)
        p_val_hrnet_s = hrnet.predict(X_val_s, dates=dates_val, basin_name=b_cfg["basin_key"], seq_len=30)
        p_val_hrnet = scaler_y.inverse_transform(p_val_hrnet_s.reshape(-1, 1)).flatten()
        p_te_hrnet_s = hrnet.predict(X_te_s, dates=dates_te, basin_name=b_cfg["basin_key"], seq_len=30)
        p_te_hrnet = scaler_y.inverse_transform(p_te_hrnet_s.reshape(-1, 1)).flatten()

        # 6. Ridge Regression
        ridge = Ridge(alpha=1.0, random_state=seed).fit(X_tr_s, y_tr)
        p_te_ridge = ridge.predict(X_te_s)

        print(f"  Base models trained in {time.time() - t0:.2f} s")

        # -------------------------------------------------------------
        # Validation Optimization & Sensitivity (Zero Test Leakage)
        # -------------------------------------------------------------
        # Matrix of validation predictions for [HGB, ET, HydroRAGNet, MLP]
        Y_val_mat = np.column_stack([p_val_hgb, p_val_et, p_val_hrnet, p_val_mlp])
        Y_te_mat = np.column_stack([p_te_hgb, p_te_et, p_te_hrnet, p_te_mlp])

        # Optimize convex weights strictly on validation set
        w_opt_val = optimize_convex_weights_on_validation(Y_val_mat, y_val)
        print(f"  Validation-Optimized Convex Weights: HGB={w_opt_val[0]:.4f}, ET={w_opt_val[1]:.4f}, HydroRAG={w_opt_val[2]:.4f}, MLP={w_opt_val[3]:.4f}")

        # Sensitivity Grid Analysis on Validation Set
        sensitivity = run_validation_weight_sensitivity_grid(Y_val_mat, y_val, step=0.05)
        sensitivity_dict[b_cfg["id"]] = sensitivity
        print(f"  Val Grid Best: w={sensitivity['best_grid_point']['weights']} (RMSE={sensitivity['best_grid_point']['val_rmse']:.4f})")
        print(f"  Corr(Tree Weight, Val RMSE): {sensitivity['correlation_tree_weight_vs_rmse']:.4f} (Negative = more tree weight lowers error)")

        # Level-1 Meta-Learners for Stacking (Wolpert 1992)
        # Ridge Stacking fitted on validation predictions
        ridge_stacker = Ridge(alpha=1.0, fit_intercept=True).fit(Y_val_mat, y_val)
        p_te_stack_ridge = ridge_stacker.predict(Y_te_mat)

        # OLS Linear Stacking fitted on validation predictions
        ols_stacker = LinearRegression(fit_intercept=False).fit(Y_val_mat, y_val)
        p_te_stack_ols = ols_stacker.predict(Y_te_mat)

        # -------------------------------------------------------------
        # Generate Test Predictions for All 14 Configurations
        # -------------------------------------------------------------
        configs = {}

        # 1. Historical Fixed
        w_hist = np.array([0.40, 0.30, 0.20, 0.10])
        configs["1. Historical Fixed (40% HGB + 30% ET + 20% HydroRAG + 10% MLP)"] = {
            "pred": np.dot(Y_te_mat, w_hist),
            "weights": "[0.40, 0.30, 0.20, 0.10]",
            "category": "Ensemble (Fixed)"
        }

        # 2. Uniform / Equal Weights
        w_unif = np.array([0.25, 0.25, 0.25, 0.25])
        configs["2. Uniform Blending (25% HGB + 25% ET + 25% HydroRAG + 25% MLP)"] = {
            "pred": np.dot(Y_te_mat, w_unif),
            "weights": "[0.25, 0.25, 0.25, 0.25]",
            "category": "Ensemble (Uniform)"
        }

        # 3. Validation-Optimized Non-negative Convex
        w_opt_str = f"[{w_opt_val[0]:.3f}, {w_opt_val[1]:.3f}, {w_opt_val[2]:.3f}, {w_opt_val[3]:.3f}]"
        configs["3. Validation-Optimized Convex (Frozen w*)"] = {
            "pred": np.dot(Y_te_mat, w_opt_val),
            "weights": w_opt_str,
            "category": "Ensemble (Tuned Convex)"
        }

        # 4. Matched Numerical-Only Ensemble (LSTM baseline instead of HydroRAGNet)
        Y_te_mat_lstm = np.column_stack([p_te_hgb, p_te_et, p_te_lstm, p_te_mlp])
        configs["4. Matched Numerical Ensemble (40% HGB + 30% ET + 20% LSTM + 10% MLP)"] = {
            "pred": np.dot(Y_te_mat_lstm, w_hist),
            "weights": "[0.40, 0.30, 0.20, 0.10]",
            "category": "Ensemble (Numerical Control)"
        }

        # 5. Tree-Only Ensemble (40/70 and 30/70, zero neural)
        w_tree = np.array([4.0/7.0, 3.0/7.0])
        p_te_tree_only = w_tree[0] * p_te_hgb + w_tree[1] * p_te_et
        configs["5. Tree-Only Ensemble (57.1% HGB + 42.9% ET)"] = {
            "pred": p_te_tree_only,
            "weights": "[0.571, 0.429, 0.000, 0.000]",
            "category": "Ensemble (Ablation Tree-Only)"
        }

        # 6. Wolpert Stacking Meta-Learner (Ridge on Val)
        w_stack_ridge_str = f"Ridge_val(alpha=1, b0={ridge_stacker.intercept_:.3f}, w={ridge_stacker.coef_.round(3).tolist()})"
        configs["6. Wolpert Stacking Meta-Learner (Ridge fitted on Val)"] = {
            "pred": p_te_stack_ridge,
            "weights": w_stack_ridge_str,
            "category": "Stacking Meta-Learner"
        }

        # 7. OLS Linear Stacking (Unconstrained)
        w_stack_ols_str = f"OLS_val(w={ols_stacker.coef_.round(3).tolist()})"
        configs["7. Linear Stacking (Unconstrained OLS on Val)"] = {
            "pred": p_te_stack_ols,
            "weights": w_stack_ols_str,
            "category": "Stacking Meta-Learner"
        }

        # 8-12. Base Models Alone
        configs["8. Base: Histogram Gradient Boosting (HGB)"] = {
            "pred": p_te_hgb, "weights": "[1.0, 0.0, 0.0, 0.0]", "category": "Base Model"
        }
        configs["9. Base: Extra Trees (ET)"] = {
            "pred": p_te_et, "weights": "[0.0, 1.0, 0.0, 0.0]", "category": "Base Model"
        }
        configs["10. Base: Deep MLP"] = {
            "pred": p_te_mlp, "weights": "[0.0, 0.0, 0.0, 1.0]", "category": "Base Model"
        }
        configs["11. Base: Kratzert LSTM"] = {
            "pred": p_te_lstm, "weights": "[0.0, 0.0, 1.0(LSTM), 0.0]", "category": "Base Model"
        }
        configs["12. Base: HydroRAGNet (Multimodal)"] = {
            "pred": p_te_hrnet, "weights": "[0.0, 0.0, 1.0(HydroRAG), 0.0]", "category": "Base Model"
        }

        # 13-14. External Benchmarks
        configs["13. Baseline: Ridge Regression (L2)"] = {
            "pred": p_te_ridge, "weights": "N/A (L2 linear model)", "category": "Baseline"
        }
        configs["14. Baseline: Lag-1 Persistence (y_t)"] = {
            "pred": pred_persistence, "weights": "N/A (Autoregressive lag-1)", "category": "Baseline"
        }

        # Target reference for historical fixed
        p_hist = configs["1. Historical Fixed (40% HGB + 30% ET + 20% HydroRAG + 10% MLP)"]["pred"]

        # Evaluate all configurations
        for c_name, c_info in configs.items():
            pred = c_info["pred"]
            m = compute_hydrology_metrics(y_te, pred, threshold=flood_thresh, obs_persist=pred_persistence)

            # Statistical tests vs Historical Fixed
            w_res = compute_wilcoxon_significance(y_te, p_hist, pred)
            dm_stat, dm_p = compute_diebold_mariano_test(y_te, p_hist, pred)

            all_records.append({
                "Basin": b_cfg["name"],
                "Basin_ID": b_cfg["id"],
                "Hydro_Regime": b_cfg["regime"],
                "Configuration": c_name,
                "Category": c_info["category"],
                "Blending_Weights": c_info["weights"],
                "NSE": m["NSE"],
                "KGE": m["KGE"],
                "RMSE_m": m["RMSE"],
                "MAE_m": m["MAE"],
                "NRMSE": m["NRMSE"],
                "SS_pers": m["SS_pers"],
                "Peak_Err_pct": m["Peak_Err_%"],
                "F1_pct": m["F1_%"],
                "POD": m["POD"],
                "FAR": m["FAR"],
                "CSI": m["CSI"],
                "Wilcoxon_W": w_res["statistic"],
                "Wilcoxon_p": w_res["p_value"],
                "Wilcoxon_Mean_Error_Reduction_m": w_res["mean_error_diff"],
                "Diebold_Mariano_stat": dm_stat,
                "Diebold_Mariano_p": dm_p
            })

    df_results = pd.DataFrame(all_records)

    # Save outputs
    out_csv_path1 = os.path.join(BASE_DIR, "results", "ENSEMBLE_WEIGHT_RESULTS.csv")
    out_csv_path2 = os.path.join(BASE_DIR, "ENSEMBLE_WEIGHT_RESULTS.csv")
    out_json_path = os.path.join(BASE_DIR, "results", "ensemble_weight_sensitivity_summary.json")

    df_results.to_csv(out_csv_path1, index=False)
    df_results.to_csv(out_csv_path2, index=False)
    with open(out_json_path, "w") as f:
        json.dump(sensitivity_dict, f, indent=2)

    print("\n" + "=" * 80)
    print("ENSEMBLE EXPERIMENTAL STUDY SUMMARY ACROSS 5 CATCHMENTS:")
    print("=" * 80)
    summary_cols = ["NSE", "KGE", "RMSE_m", "MAE_m", "SS_pers", "Peak_Err_pct", "F1_pct"]
    agg = df_results.groupby("Configuration")[summary_cols].mean().sort_values(by="NSE", ascending=False)
    print(agg.to_string())

    print(f"\nSaved master results to:")
    print(f"  - {out_csv_path1}")
    print(f"  - {out_csv_path2}")
    print(f"  - {out_json_path}")

if __name__ == "__main__":
    main()
