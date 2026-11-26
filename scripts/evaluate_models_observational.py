#!/usr/bin/env python3
"""
scripts/evaluate_models_observational.py

Rigorous, Controlled Benchmark of Baselines on Authentic USGS Observational
Hydrological Records:
  - USGS Station 03049500: Allegheny River at Natrona, PA (Humid Continental)
  - USGS Station 09114500: Gunnison River near Gunnison, CO (Semi-Arid Snowmelt)

Target: Authentic lead-24h river discharge (m^3/s).
Evaluates strictly on genuine observed target records (is_observed_target_t24h == 1).
Zero synthetic rating curves or invented discharge.

Outputs:
  - results/OBSERVATIONAL_BENCHMARK_RESULTS.csv
  - OBSERVATIONAL_BENCHMARK_RESULTS.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.lstm_model import HydrologicalLSTM
from src.train_models import compute_hydrology_metrics

REAL_DATA_CONFIGS = [
    {
        "id": "usgs_03049500_ohio",
        "station_id": "03049500",
        "station_name": "Allegheny River at Natrona, PA",
        "basin_name": "Ohio River Basin (Allegheny)",
        "regime": "Humid Continental",
        "file": "catchment_us_01_ohio_real_processed.csv"
    },
    {
        "id": "usgs_09114500_colorado",
        "station_id": "09114500",
        "station_name": "Gunnison River near Gunnison, CO",
        "basin_name": "Upper Colorado River Basin (Gunnison)",
        "regime": "Semi-Arid Snowmelt",
        "file": "catchment_us_02_colorado_real_processed.csv"
    }
]

def main():
    print("=" * 80)
    print("HydroRAG Prompt 13: Controlled Evaluation on Authentic USGS Observational Data")
    print("=" * 80)

    results = []

    for cfg in REAL_DATA_CONFIGS:
        csv_path = os.path.join(BASE_DIR, "datasets", "processed_real", cfg["file"])
        if not os.path.exists(csv_path):
            print(f"File missing: {csv_path}")
            continue

        print(f"\nEvaluating Station {cfg['station_id']}: {cfg['station_name']} ({cfg['regime']})...")
        df = pd.read_csv(csv_path)

        # Non-predictor metadata columns to drop
        drop_cols = [
            "date", "discharge_cfs_raw", "stage_ft_raw", "stage_meters", "soil_moisture_index",
            "discharge_qual_code", "stage_qual_code", "is_observed_discharge", "is_observed_stage",
            "is_observed_target_t24h", "target_flood_binary",
            "target_discharge_t24h", "target_discharge_t48h", "target_discharge_t72h"
        ]
        clean_cols = [c for c in df.columns if df[c].isna().sum() == 0]
        feat_cols = [c for c in clean_cols if c not in drop_cols and not c.startswith("target_")]

        # Autoregressive discharge-only feature subset
        ar_feat_cols = [c for c in feat_cols if "discharge" in c.lower()]

        X_all = df[feat_cols].values
        X_ar_all = df[ar_feat_cols].values
        y_all = df["target_discharge_t24h"].values
        is_obs = df["is_observed_target_t24h"].values.astype(bool)

        n = len(df)
        n_tr = int(n * 0.70)
        n_val = int(n * 0.15)
        n_te = n - n_tr - n_val

        # Train / Val / Test splits
        X_tr, y_tr = X_all[:n_tr], y_all[:n_tr]
        X_val, y_val = X_all[n_tr:n_tr+n_val], y_all[n_tr:n_tr+n_val]
        X_te, y_te = X_all[n_tr+n_val:], y_all[n_tr+n_val:]
        is_obs_te = is_obs[n_tr+n_val:]

        X_ar_tr = X_ar_all[:n_tr]
        X_ar_val = X_ar_all[n_tr:n_tr+n_val]
        X_ar_te = X_ar_all[n_tr+n_val:]

        flood_thresh = float(np.quantile(y_tr, 0.85))

        # Scalers fitted strictly on training data
        scaler_x = StandardScaler().fit(X_tr)
        X_tr_s = scaler_x.transform(X_tr)
        X_val_s = scaler_x.transform(X_val)
        X_te_s = scaler_x.transform(X_te)

        scaler_ar = StandardScaler().fit(X_ar_tr)
        X_ar_tr_s = scaler_ar.transform(X_ar_tr)
        X_ar_te_s = scaler_ar.transform(X_ar_te)

        scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_tr_s = scaler_y.transform(y_tr.reshape(-1, 1)).flatten()
        y_val_s = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

        # 0. Persistence Baselines
        pred_persistence = np.roll(y_te, 1)
        pred_persistence[0] = y_val[-1]

        combined_y = np.concatenate([y_tr, y_val, y_te])
        offset = len(y_tr) + len(y_val)
        pred_seasonal_naive = np.zeros(n_te)
        for i in range(n_te):
            idx = offset + i
            pred_seasonal_naive[i] = combined_y[idx - 365] if idx >= 365 else combined_y[idx - 1]

        # Fit models
        seed = 42
        models = {}

        # 1. Baseline Persistence
        models["00. Persistence (Lag-1)"] = pred_persistence
        models["00. Seasonal-Naive (365d)"] = pred_seasonal_naive

        # 2. Autoregressive Discharge-Only (AR-Q)
        ar_model = Ridge(alpha=1.0, random_state=seed).fit(X_ar_tr_s, y_tr)
        models["00. Autoregressive Discharge-Only (AR-Q)"] = ar_model.predict(X_ar_te_s)

        # 3. Standard Numerical Models
        lr = LinearRegression().fit(X_tr_s, y_tr)
        models["1. Linear Regression (OLS)"] = lr.predict(X_te_s)

        ridge = Ridge(alpha=1.0, random_state=seed).fit(X_tr_s, y_tr)
        models["2. Ridge Regression (L2)"] = ridge.predict(X_te_s)

        en = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=seed).fit(X_tr_s, y_tr)
        models["3. ElasticNet Regularized (EN)"] = en.predict(X_te_s)

        et = ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=seed).fit(X_tr_s, y_tr)
        models["4. Extra Trees Ensemble (ET)"] = et.predict(X_te_s)

        rf = RandomForestRegressor(n_estimators=120, max_depth=7, random_state=seed).fit(X_tr_s, y_tr)
        models["5. Random Forest Regressor (RF)"] = rf.predict(X_te_s)

        hgb = HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=seed).fit(X_tr_s, y_tr)
        models["6. Hist Gradient Boosting (HGB)"] = hgb.predict(X_te_s)

        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, learning_rate_init=0.01, random_state=seed).fit(X_tr_s, y_tr_s)
        p_mlp_s = mlp.predict(X_te_s)
        models["7. Deep MLP"] = scaler_y.inverse_transform(p_mlp_s.reshape(-1, 1)).flatten()

        # 8. Kratzert-style Hydrological LSTM Adaptation
        lstm = HydrologicalLSTM(input_dim=X_tr_s.shape[1], hidden_dim=64, lr=0.01, epochs=20, random_state=seed)
        lstm.fit(X_tr_s, y_tr_s, seq_len=30)
        p_lstm_s = lstm.predict(X_te_s, seq_len=30, X_history=X_val_s)
        models["8. Kratzert-style Hydrological LSTM (Adaptation)"] = scaler_y.inverse_transform(p_lstm_s.reshape(-1, 1)).flatten()

        # 9. Convex Ensemble Blending (40% HGB + 30% ET + 20% LSTM + 10% MLP)
        p_blend = (
            0.40 * models["6. Hist Gradient Boosting (HGB)"] +
            0.30 * models["4. Extra Trees Ensemble (ET)"] +
            0.20 * models["8. Kratzert-style Hydrological LSTM (Adaptation)"] +
            0.10 * models["7. Deep MLP"]
        )
        models["9. Convex Model Ensemble (HGB+ET+LSTM+MLP)"] = p_blend

        # Evaluate strictly on genuinely observed targets
        valid_eval_mask = is_obs_te
        y_eval = y_te[valid_eval_mask]
        p_persist_eval = pred_persistence[valid_eval_mask]

        for m_name, p_arr in models.items():
            p_eval = p_arr[valid_eval_mask]
            m = compute_hydrology_metrics(y_eval, p_eval, threshold=flood_thresh, obs_persist=p_persist_eval)
            results.append({
                "Station_ID": cfg["station_id"],
                "Station_Name": cfg["station_name"],
                "Basin": cfg["basin_name"],
                "Hydro_Regime": cfg["regime"],
                "Model": m_name,
                "NSE": m["NSE"],
                "KGE": m["KGE"],
                "RMSE_m3s": m["RMSE"],
                "MAE_m3s": m["MAE"],
                "SS_pers": m["SS_pers"],
                "Peak_Err_pct": m["Peak_Err_%"],
                "F1_pct": m["F1_%"],
                "Evaluated_Samples": int(np.sum(valid_eval_mask))
            })

    df_res = pd.DataFrame(results)
    out_csv1 = os.path.join(BASE_DIR, "results", "OBSERVATIONAL_BENCHMARK_RESULTS.csv")
    out_csv2 = os.path.join(BASE_DIR, "OBSERVATIONAL_BENCHMARK_RESULTS.csv")

    df_res.to_csv(out_csv1, index=False)
    df_res.to_csv(out_csv2, index=False)

    print("\n" + "=" * 80)
    print("AUTHENTIC USGS OBSERVATIONAL STREAMFLOW BENCHMARK (Mean across stations):")
    print("=" * 80)
    agg = df_res.groupby("Model")[["NSE", "KGE", "RMSE_m3s", "MAE_m3s", "SS_pers", "Peak_Err_pct"]].mean().sort_values(by="NSE", ascending=False)
    print(agg.to_string())

    print(f"\nSaved observational results to:")
    print(f"  - {out_csv1}")
    print(f"  - {out_csv2}")

if __name__ == "__main__":
    main()
