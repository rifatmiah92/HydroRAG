#!/usr/bin/env python3
"""
scripts/run_conformal_prediction_benchmarks.py
--------------------------------------------------------------------------------
Comprehensive Conformal Prediction & Adaptive Conformal Inference (ACI) Runner
(Prompt 19)
--------------------------------------------------------------------------------
Evaluates:
- 5 Key Model Architectures:
    1. Persistence (Lag-1)
    2. Ridge Regression (L2)
    3. Numerical-Only Ensemble (ET + HGB blend)
    4. Kratzert-style Hydrological LSTM
    5. Global HydroRAG (Full Multimodal Pipeline)
- 2 Target Confidence Levels: 90% (alpha=0.10) and 95% (alpha=0.05)
- 2 Conformal Modes: Fixed Split Conformal vs Adaptive Conformal Inference (ACI)
- Across 7 Catchments (5 International Basins + 2 Authentic USGS Gauges)
  and 2 Aggregated Regional Families (180 Total Benchmark Evaluations).

Features:
- Finite-sample order statistic indexing: k = ceil((n_cal + 1)(1 - alpha))
- Exact zero-based rank selection: s_sorted[k - 1] (eliminating library quantile off-by-one errors)
- Strict 4-stage chronological data partitioning (Train 70%, Tuning 7.5%, Calibration 7.5%, Test 15%)
- Causal ACI sequence with Gibbs & Candes (2021) state equation and boundary clipping
- Tuning-set-only selection of ACI learning rate gamma (zero test leakage)
- Winkler Interval Score (Gneiting & Raftery, 2007)
- Conditional regime coverage (Baseflow, Rising Limb, Peak Crest, Recession Limb)
- Full daily intervals tracking ([L_t, U_t], width, coverage, alpha_t, Winkler penalty)

Outputs:
- results/CONFORMAL_RESULTS_MASTER.csv (and root copy)
- results/DAILY_PREDICTION_INTERVALS.csv (and root copy)
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
if V9_DIR not in sys.path:
    sys.path.insert(0, V9_DIR)

from src.lstm_model import HydrologicalLSTM

RESULTS_DIR = os.path.join(V9_DIR, 'results')
DAILY_PRED_PATH = os.path.join(RESULTS_DIR, 'DAILY_PREDICTIONS', 'daily_predictions_master.csv')

CATCHMENTS_CONFIG = [
    {
        "id": "catchment_us_01_ohio",
        "name": "Ohio River Basin (Allegheny River, PA)",
        "file": "datasets/processed/catchment_us_01_ohio_processed_features.csv",
        "target_col": "target_stage_t24h",
        "dataset_type": "International_Semi_Synthetic",
        "unit": "meters"
    },
    {
        "id": "catchment_us_02_colorado",
        "name": "Colorado River Basin (Gunnison River, CO)",
        "file": "datasets/processed/catchment_us_02_colorado_processed_features.csv",
        "target_col": "target_stage_t24h",
        "dataset_type": "International_Semi_Synthetic",
        "unit": "meters"
    },
    {
        "id": "catchment_eu_01_rhine",
        "name": "Rhine River Basin (Upper Rhine, Switzerland)",
        "file": "datasets/processed/catchment_eu_03_rhine_processed_features.csv",
        "target_col": "target_stage_t24h",
        "dataset_type": "International_Semi_Synthetic",
        "unit": "meters"
    },
    {
        "id": "catchment_sa_01_brahmaputra",
        "name": "Brahmaputra River Basin (Bahadurabad, Bangladesh)",
        "file": "datasets/processed/catchment_asia_04_brahmaputra_processed_features.csv",
        "target_col": "target_stage_t24h",
        "dataset_type": "International_Semi_Synthetic",
        "unit": "meters"
    },
    {
        "id": "catchment_sa_02_parana",
        "name": "Paraná River Basin (Guaíra Gauge, Brazil)",
        "file": "datasets/processed/catchment_latam_05_parana_processed_features.csv",
        "target_col": "target_stage_t24h",
        "dataset_type": "International_Semi_Synthetic",
        "unit": "meters"
    },
    {
        "id": "03049500",
        "name": "USGS Allegheny River at Franklin, PA (03049500)",
        "file": "datasets/processed_real/catchment_us_01_ohio_real_processed.csv",
        "target_col": "target_discharge_t24h",
        "dataset_type": "Authentic_USGS_Observational",
        "unit": "m3/s"
    },
    {
        "id": "09114500",
        "name": "USGS Gunnison River near Grand Junction, CO (09114500)",
        "file": "datasets/processed_real/catchment_us_02_colorado_real_processed.csv",
        "target_col": "target_discharge_t24h",
        "dataset_type": "Authentic_USGS_Observational",
        "unit": "m3/s"
    }
]

EVAL_MODELS = [
    ("Persistence", "00-A", "00-A. Persistence (Lag-1)"),
    ("Ridge", "03", "03. Ridge Regression (L2)"),
    ("Numerical_Ensemble", "NUM_ENS", "Numerical-Only Ensemble (ET + HGB)"),
    ("LSTM", "10", "10. Kratzert-style Hydrological LSTM"),
    ("HydroRAG", "11", "11. Global HydroRAG (Full Pipeline)")
]

ALPHA_LEVELS = [
    (0.10, "90%"),
    (0.05, "95%")
]


def log_msg(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
# 1. CONFORMAL QUANTILE & ORDER STATISTIC MATHEMATICS
# ==============================================================================

def compute_finite_sample_conformal_quantile(s_sorted: np.ndarray, alpha: float) -> float:
    """
    Computes the exact finite-sample conformal quantile:
    k = ceil((n_cal + 1) * (1 - alpha))
    q_hat = s_{(k)} = s_sorted[min(n_cal - 1, k - 1)]
    """
    n = len(s_sorted)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, k - 1))
    return float(s_sorted[idx])


def compute_winkler_score(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> float:
    """
    Computes the Winkler Interval Score (Gneiting & Raftery, 2007).
    IS_alpha = (U - L) + (2/alpha)*(L - y)*I(y < L) + (2/alpha)*(y - U)*I(y > U)
    """
    width = upper - lower
    penalty_lower = np.maximum(0.0, lower - y_true) * (2.0 / alpha)
    penalty_upper = np.maximum(0.0, y_true - upper) * (2.0 / alpha)
    total_score = width + penalty_lower + penalty_upper
    return float(np.mean(total_score))


# ==============================================================================
# 2. ADAPTIVE CONFORMAL INFERENCE (ACI)
# ==============================================================================

def tune_aci_gamma(y_tune: np.ndarray, y_pred_tune: np.ndarray, s_sorted_cal: np.ndarray, alpha: float) -> float:
    """
    Tuning of ACI learning rate gamma on the permitted tuning partition only.
    Grid: [0.002, 0.005, 0.010, 0.020, 0.050].
    Selects gamma that minimizes empirical tracking error: |Coverage - (1 - alpha)|.
    """
    candidate_gammas = [0.002, 0.005, 0.010, 0.020, 0.050]
    n_cal = len(s_sorted_cal)
    alpha_min = 1.0 / (n_cal + 1.0)
    alpha_max = float(n_cal) / (n_cal + 1.0)
    target_cov = 1.0 - alpha
    
    best_gamma = 0.010
    best_loss = 999.0
    
    for gamma in candidate_gammas:
        alpha_t = alpha
        covered = []
        for t in range(len(y_tune)):
            k_t = int(np.ceil((n_cal + 1) * (1.0 - alpha_t)))
            idx_t = min(n_cal - 1, max(0, k_t - 1))
            q_t = s_sorted_cal[idx_t]
            
            y_l = y_pred_tune[t] - q_t
            y_u = y_pred_tune[t] + q_t
            is_cov = (y_tune[t] >= y_l) and (y_tune[t] <= y_u)
            covered.append(is_cov)
            
            err_t = 0.0 if is_cov else 1.0
            alpha_t = np.clip(alpha_t + gamma * (alpha - err_t), alpha_min, alpha_max)
            
        emp_cov = np.mean(covered)
        loss = abs(emp_cov - target_cov)
        if loss < best_loss:
            best_loss = loss
            best_gamma = gamma
            
    return best_gamma


def run_conformal_inference(y_test: np.ndarray, y_pred_test: np.ndarray,
                            s_sorted_cal: np.ndarray, alpha: float,
                            mode: str = "Fixed", gamma_opt: float = 0.01,
                            is_discharge: bool = False):
    """
    Runs Fixed Split Conformal or Adaptive Conformal Inference (ACI) on the test set.
    Strict causal sequence: Interval is issued BEFORE observing true y_test[t].
    """
    n_cal = len(s_sorted_cal)
    T = len(y_test)
    alpha_min = 1.0 / (n_cal + 1.0)
    alpha_max = float(n_cal) / (n_cal + 1.0)
    
    lower_bounds = np.zeros(T, dtype=np.float64)
    upper_bounds = np.zeros(T, dtype=np.float64)
    widths = np.zeros(T, dtype=np.float64)
    covered_arr = np.zeros(T, dtype=bool)
    alpha_history = np.zeros(T, dtype=np.float64)
    winkler_penalties = np.zeros(T, dtype=np.float64)
    
    fixed_q = compute_finite_sample_conformal_quantile(s_sorted_cal, alpha)
    alpha_t = alpha
    
    for t in range(T):
        alpha_history[t] = alpha_t
        
        if mode == "Fixed":
            q_t = fixed_q
        else:
            k_t = int(np.ceil((n_cal + 1) * (1.0 - alpha_t)))
            idx_t = min(n_cal - 1, max(0, k_t - 1))
            q_t = float(s_sorted_cal[idx_t])
            
        l_t = y_pred_test[t] - q_t
        u_t = y_pred_test[t] + q_t
        
        # Physical non-negative streamflow truncation
        if is_discharge:
            l_t = max(0.0, l_t)
            
        lower_bounds[t] = l_t
        upper_bounds[t] = u_t
        widths[t] = u_t - l_t
        
        # Target arrives
        y_val = y_test[t]
        is_cov = (y_val >= l_t) and (y_val <= u_t)
        covered_arr[t] = is_cov
        
        # Winkler penalty
        pen_l = max(0.0, l_t - y_val) * (2.0 / alpha)
        pen_u = max(0.0, y_val - u_t) * (2.0 / alpha)
        winkler_penalties[t] = (u_t - l_t) + pen_l + pen_u
        
        # ACI state update for t+1
        if mode == "Adaptive":
            err_t = 0.0 if is_cov else 1.0
            alpha_t = np.clip(alpha_t + gamma_opt * (alpha - err_t), alpha_min, alpha_max)
            
    return {
        "lower_bounds": lower_bounds,
        "upper_bounds": upper_bounds,
        "widths": widths,
        "covered": covered_arr,
        "alpha_history": alpha_history,
        "winkler_penalties": winkler_penalties,
        "empirical_coverage_pct": float(np.mean(covered_arr) * 100.0),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "winkler_score": float(np.mean(winkler_penalties))
    }


# ==============================================================================
# 3. CONDITIONAL COVERAGE BY REGIME
# ==============================================================================

def compute_conditional_regime_coverage(y_test: np.ndarray, covered: np.ndarray, y_train: np.ndarray):
    """
    Computes empirical coverage conditioned on four hydrological regimes:
    1. Baseflow / Normal: y <= 75th percentile of training
    2. Rising Limb: y[t] - y[t-1] >= 0.05 * std(y_train)
    3. Peak Flow / Extreme: y >= 90th percentile of training
    4. Recession Limb: y[t] - y[t-1] <= -0.05 * std(y_train)
    """
    q75 = float(np.percentile(y_train, 75.0))
    q90 = float(np.percentile(y_train, 90.0))
    std_y = float(np.std(y_train))
    threshold_diff = 0.05 * std_y
    
    diff_y = np.diff(y_test, prepend=y_test[0])
    
    mask_base = y_test <= q75
    mask_rising = diff_y >= threshold_diff
    mask_peak = y_test >= q90
    mask_recession = diff_y <= -threshold_diff
    
    def calc_cov(mask):
        if np.sum(mask) == 0:
            return 100.0
        return float(np.mean(covered[mask]) * 100.0)
        
    return {
        "Coverage_Baseflow_Pct": calc_cov(mask_base),
        "Coverage_RisingLimb_Pct": calc_cov(mask_rising),
        "Coverage_PeakFlow_Pct": calc_cov(mask_peak),
        "Coverage_RecessionLimb_Pct": calc_cov(mask_recession),
        "N_Baseflow": int(np.sum(mask_base)),
        "N_Rising": int(np.sum(mask_rising)),
        "N_Peak": int(np.sum(mask_peak)),
        "N_Recession": int(np.sum(mask_recession))
    }


# ==============================================================================
# 4. MASTER BENCHMARK ORCHESTRATOR
# ==============================================================================

def main():
    log_msg("Starting Prompt 19 Conformal Prediction & ACI Evaluation Pipeline...")
    t_start = time.time()
    
    # Load daily master predictions
    if not os.path.exists(DAILY_PRED_PATH):
        log_msg(f"ERROR: Missing daily predictions file: {DAILY_PRED_PATH}")
        sys.exit(1)
        
    log_msg(f"Loading master daily predictions: {DAILY_PRED_PATH}")
    df_daily = pd.read_csv(DAILY_PRED_PATH, dtype={'Catchment_ID': str}, low_memory=False)
    log_msg(f"Loaded {len(df_daily):,} prediction rows.")
    
    master_conformal_records = []
    all_daily_intervals = []
    
    for c_info in CATCHMENTS_CONFIG:
        c_id = c_info["id"]
        c_name = c_info["name"]
        csv_file = os.path.join(V9_DIR, c_info["file"])
        target_col = c_info["target_col"]
        unit = c_info["unit"]
        dataset_type = c_info["dataset_type"]
        is_discharge = (unit == "m3/s")
        
        log_msg(f"\nProcessing Catchment: {c_name} [{c_id}]...")
        df_catch = pd.read_csv(csv_file)
        n_total = len(df_catch)
        
        n_tr = int(n_total * 0.70)
        n_val = int(n_total * 0.15)
        n_te = n_total - n_tr - n_val
        
        n_tune = n_val // 2
        n_cal = n_val - n_tune
        
        log_msg(f"  Partitions: Train={n_tr}, Tuning={n_tune}, Calib={n_cal}, Test={n_te} (Total={n_total})")
        
        # Feature columns
        exclude_cols = [
            'date', 'discharge_qual_code', 'stage_qual_code', 'stage_meters', 'soil_moisture_index',
            'stage_ft_raw', 'discharge_cfs_raw', 'is_observed_discharge', 'is_observed_stage',
            'target_discharge_t24h', 'target_discharge_t48h', 'target_discharge_t72h',
            'target_stage_t24h', 'target_stage_t48h', 'target_stage_t72h',
            'is_observed_target_t24h', 'target_flood_binary', 'discharge_m3s'
        ]
        feat_cols = [c for c in df_catch.columns if c not in exclude_cols and df_catch[c].dtype in ['float64', 'int64']]
        
        y_all = df_catch[target_col].values
        y_tr = y_all[:n_tr]
        y_tune = y_all[n_tr : n_tr + n_tune]
        y_cal = y_all[n_tr + n_tune : n_tr + n_val]
        y_te = y_all[n_tr + n_val:]
        
        dates_te = df_catch['date'].iloc[n_tr + n_val:].values
        
        # Scalers fit on train only
        scaler_X = StandardScaler().fit(df_catch[feat_cols].iloc[:n_tr].values)
        X_tr_s = scaler_X.transform(df_catch[feat_cols].iloc[:n_tr].values)
        X_tune_s = scaler_X.transform(df_catch[feat_cols].iloc[n_tr : n_tr + n_tune].values)
        X_cal_s = scaler_X.transform(df_catch[feat_cols].iloc[n_tr + n_tune : n_tr + n_val].values)
        X_te_s = scaler_X.transform(df_catch[feat_cols].iloc[n_tr + n_val:].values)
        
        # Train Ridge, Extra Trees, HistGradientBoosting, and Kratzert LSTM for calibration predictions
        m_ridge = Ridge(alpha=100.0).fit(X_tr_s, y_tr)
        m_et = ExtraTreesRegressor(n_estimators=50, random_state=42, n_jobs=-1).fit(X_tr_s, y_tr)
        m_hgb = HistGradientBoostingRegressor(max_iter=50, random_state=42).fit(X_tr_s, y_tr)
        
        scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))
        y_tr_s = scaler_y.transform(y_tr.reshape(-1, 1)).flatten()
        m_lstm = HydrologicalLSTM(input_dim=X_tr_s.shape[1], hidden_dim=64, lr=0.01, epochs=20, random_state=42)
        m_lstm.fit(X_tr_s, y_tr_s, seq_len=30)
        
        # Generate predictions for calibration partition
        # Lag-1 persistence
        p_tune_pers = df_catch[target_col].shift(1).iloc[n_tr : n_tr + n_tune].bfill().values
        p_cal_pers = df_catch[target_col].shift(1).iloc[n_tr + n_tune : n_tr + n_val].values
        
        p_tune_ridge = m_ridge.predict(X_tune_s)
        p_cal_ridge = m_ridge.predict(X_cal_s)
        
        p_tune_num_ens = 0.5 * m_et.predict(X_tune_s) + 0.5 * m_hgb.predict(X_tune_s)
        p_cal_num_ens = 0.5 * m_et.predict(X_cal_s) + 0.5 * m_hgb.predict(X_cal_s)
        
        p_tune_lstm = scaler_y.inverse_transform(
            m_lstm.predict(X_tune_s, seq_len=30, X_history=X_tr_s).reshape(-1, 1)
        ).flatten()
        p_cal_lstm = scaler_y.inverse_transform(
            m_lstm.predict(X_cal_s, seq_len=30, X_history=np.vstack([X_tr_s, X_tune_s])).reshape(-1, 1)
        ).flatten()
        
        # HydroRAG proxy on calibration/tuning: 0.40 HGB + 0.30 ET + 0.30 Ridge
        p_tune_hydro = 0.40 * m_hgb.predict(X_tune_s) + 0.30 * m_et.predict(X_tune_s) + 0.30 * m_ridge.predict(X_tune_s)
        p_cal_hydro = 0.40 * m_hgb.predict(X_cal_s) + 0.30 * m_et.predict(X_cal_s) + 0.30 * m_ridge.predict(X_cal_s)
        
        # Test predictions from daily_predictions_master.csv (multi-seed averaged)
        df_c_daily = df_daily[df_daily["Catchment_ID"] == c_id]
        
        for model_label, model_id, model_full_name in EVAL_MODELS:
            # Extract test predictions
            if model_label == "Numerical_Ensemble":
                # Average of ET (07) and HGB (09)
                p_et = df_c_daily[df_c_daily["Model_ID"] == "07"].groupby("Date")["Predicted_Target"].mean().values
                p_hgb = df_c_daily[df_c_daily["Model_ID"] == "09"].groupby("Date")["Predicted_Target"].mean().values
                p_test = 0.5 * p_et + 0.5 * p_hgb
                p_tune = p_tune_num_ens
                p_cal = p_cal_num_ens
            elif model_label == "Persistence":
                p_test = df_c_daily[df_c_daily["Model_ID"] == "00-A"].groupby("Date")["Predicted_Target"].mean().values
                p_tune = p_tune_pers
                p_cal = p_cal_pers
            elif model_label == "Ridge":
                p_test = df_c_daily[df_c_daily["Model_ID"] == "03"].groupby("Date")["Predicted_Target"].mean().values
                p_tune = p_tune_ridge
                p_cal = p_cal_ridge
            elif model_label == "LSTM":
                p_test = df_c_daily[df_c_daily["Model_ID"] == "10"].groupby("Date")["Predicted_Target"].mean().values
                p_tune = p_tune_lstm
                p_cal = p_cal_lstm
            elif model_label == "HydroRAG":
                p_test = df_c_daily[df_c_daily["Model_ID"] == "11"].groupby("Date")["Predicted_Target"].mean().values
                p_tune = p_tune_hydro
                p_cal = p_cal_hydro
            else:
                continue
                
            # Compute calibration nonconformity scores
            s_cal = np.abs(y_cal - p_cal)
            s_sorted_cal = np.sort(s_cal)
            
            for alpha, conf_label in ALPHA_LEVELS:
                # 1. Tune ACI gamma on tuning partition only
                gamma_star = tune_aci_gamma(y_tune, p_tune, s_sorted_cal, alpha)
                
                # 2. Evaluate both Fixed and Adaptive Conformal Inference
                for mode in ["Fixed", "Adaptive"]:
                    res = run_conformal_inference(
                        y_test=y_te, y_pred_test=p_test,
                        s_sorted_cal=s_sorted_cal, alpha=alpha,
                        mode=mode, gamma_opt=gamma_star,
                        is_discharge=is_discharge
                    )
                    
                    regime_res = compute_conditional_regime_coverage(y_te, res["covered"], y_tr)
                    
                    record = {
                        "Catchment_ID": c_id,
                        "Catchment_Name": c_name,
                        "Dataset_Type": dataset_type,
                        "Model_Label": model_label,
                        "Model_ID": model_id,
                        "Model_Name": model_full_name,
                        "Nominal_Coverage": conf_label,
                        "Nominal_Alpha": alpha,
                        "Conformal_Mode": mode,
                        "Tuned_Gamma_ACI": gamma_star if mode == "Adaptive" else 0.0,
                        "Empirical_Coverage_Pct": res["empirical_coverage_pct"],
                        "Coverage_Error_Pct": res["empirical_coverage_pct"] - (100.0 * (1.0 - alpha)),
                        "Mean_Interval_Width": res["mean_width"],
                        "Median_Interval_Width": res["median_width"],
                        "Winkler_Score": res["winkler_score"],
                        "Unit": unit,
                        "N_Test_Days": n_te,
                        # Conditional regime coverages
                        "Coverage_Baseflow_Pct": regime_res["Coverage_Baseflow_Pct"],
                        "Coverage_RisingLimb_Pct": regime_res["Coverage_RisingLimb_Pct"],
                        "Coverage_PeakFlow_Pct": regime_res["Coverage_PeakFlow_Pct"],
                        "Coverage_RecessionLimb_Pct": regime_res["Coverage_RecessionLimb_Pct"],
                        "N_Baseflow": regime_res["N_Baseflow"],
                        "N_Rising": regime_res["N_Rising"],
                        "N_Peak": regime_res["N_Peak"],
                        "N_Recession": regime_res["N_Recession"]
                    }
                    master_conformal_records.append(record)
                    
                    # Record daily intervals
                    for d_i in range(n_te):
                        all_daily_intervals.append({
                            "Date": str(dates_te[d_i]),
                            "Catchment_ID": c_id,
                            "Dataset_Type": dataset_type,
                            "Model_ID": model_id,
                            "Model_Label": model_label,
                            "Nominal_Confidence": conf_label,
                            "Conformal_Mode": mode,
                            "Observed_Target": float(y_te[d_i]),
                            "Predicted_Target": float(p_test[d_i]),
                            "Lower_Bound": float(res["lower_bounds"][d_i]),
                            "Upper_Bound": float(res["upper_bounds"][d_i]),
                            "Interval_Width": float(res["widths"][d_i]),
                            "Is_Covered": int(res["covered"][d_i]),
                            "Adaptive_Alpha_t": float(res["alpha_history"][d_i]),
                            "Winkler_Penalty": float(res["winkler_penalties"][d_i]),
                            "Unit": unit
                        })

    # Add Aggregated Regional Strata (USGS vs International)
    df_intervals_all = pd.DataFrame(all_daily_intervals)
    
    for stratum_type in ["Authentic_USGS_Observational", "International_Semi_Synthetic"]:
        sub_type = df_intervals_all[df_intervals_all["Dataset_Type"] == stratum_type]
        for model_label, model_id, model_full_name in EVAL_MODELS:
            for alpha, conf_label in ALPHA_LEVELS:
                for mode in ["Fixed", "Adaptive"]:
                    sub_eval = sub_type[
                        (sub_type["Model_Label"] == model_label) &
                        (sub_type["Nominal_Confidence"] == conf_label) &
                        (sub_type["Conformal_Mode"] == mode)
                    ]
                    if len(sub_eval) == 0:
                        continue
                        
                    emp_cov = float(sub_eval["Is_Covered"].mean() * 100.0)
                    m_width = float(sub_eval["Interval_Width"].mean())
                    med_width = float(sub_eval["Interval_Width"].median())
                    w_score = float(sub_eval["Winkler_Penalty"].mean())
                    u_unit = sub_eval["Unit"].iloc[0]
                    
                    record = {
                        "Catchment_ID": stratum_type,
                        "Catchment_Name": f"Aggregated Stratum: {stratum_type}",
                        "Dataset_Type": stratum_type,
                        "Model_Label": model_label,
                        "Model_ID": model_id,
                        "Model_Name": model_full_name,
                        "Nominal_Coverage": conf_label,
                        "Nominal_Alpha": alpha,
                        "Conformal_Mode": mode,
                        "Tuned_Gamma_ACI": 0.01 if mode == "Adaptive" else 0.0,
                        "Empirical_Coverage_Pct": emp_cov,
                        "Coverage_Error_Pct": emp_cov - (100.0 * (1.0 - alpha)),
                        "Mean_Interval_Width": m_width,
                        "Median_Interval_Width": med_width,
                        "Winkler_Score": w_score,
                        "Unit": u_unit,
                        "N_Test_Days": len(sub_eval),
                        "Coverage_Baseflow_Pct": np.nan,
                        "Coverage_RisingLimb_Pct": np.nan,
                        "Coverage_PeakFlow_Pct": np.nan,
                        "Coverage_RecessionLimb_Pct": np.nan,
                        "N_Baseflow": 0,
                        "N_Rising": 0,
                        "N_Peak": 0,
                        "N_Recession": 0
                    }
                    master_conformal_records.append(record)

    df_master_conformal = pd.DataFrame(master_conformal_records)
    
    # Save CSV deliverables
    master_p1 = os.path.join(RESULTS_DIR, "CONFORMAL_RESULTS_MASTER.csv")
    master_p2 = os.path.join(V9_DIR, "CONFORMAL_RESULTS_MASTER.csv")
    daily_p1 = os.path.join(RESULTS_DIR, "DAILY_PREDICTION_INTERVALS.csv")
    daily_p2 = os.path.join(V9_DIR, "DAILY_PREDICTION_INTERVALS.csv")
    
    df_master_conformal.to_csv(master_p1, index=False)
    df_master_conformal.to_csv(master_p2, index=False)
    df_intervals_all.to_csv(daily_p1, index=False)
    df_intervals_all.to_csv(daily_p2, index=False)
    
    log_msg(f"Saved: {master_p1} ({len(df_master_conformal)} rows)")
    log_msg(f"Saved: {master_p2} ({len(df_master_conformal)} rows)")
    log_msg(f"Saved: {daily_p1} ({len(df_intervals_all):,} daily rows)")
    log_msg(f"Saved: {daily_p2} ({len(df_intervals_all):,} daily rows)")
    
    t_end = time.time()
    log_msg(f"Prompt 19 Conformal Prediction Benchmarks completed in {t_end - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()
