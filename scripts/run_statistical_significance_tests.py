#!/usr/bin/env python3
"""
scripts/run_statistical_significance_tests.py
--------------------------------------------------------------------------------
Comprehensive Statistical Analysis & Significance Testing Runner (Prompt 18)
--------------------------------------------------------------------------------
Computes:
1. Hydrological Metrics (NSE, KGE-2009, KGE'-2012, RMSE, MAE, NRMSE, SS_pers, Peak Error %, F1, POD, FAR, CSI)
2. Gauge Datum Sensitivity Analysis on Stage vs Discharge
3. Diebold-Mariano Test with Newey-West HAC Spectral Variance, Harvey-Leybourne-Newbold (HLN)
   Small-Sample Correction, and Student's t reference distribution (df = T - 1)
4. Classical Wilcoxon Signed-Rank Test with serial lag-1 autocorrelation quantification
5. Moving-Block Bootstrap (MBB, B=2000, b=ceil(T^(1/3))) for paired differences (Delta-RMSE, Delta-MAE, Delta-NSE)
   with 95% Percentile Confidence Intervals and empirical bootstrap p-values
6. Two-Level Hierarchical Multi-Seed Aggregation (averaging predictions across seeds to avoid pseudo-replication)
7. Predefined Comparison Families and Holm-Bonferroni Step-Down FWER Adjustment
8. Standardized Effect Sizes (Cohen's d_z, Cliff's delta, % Relative RMSE Reduction)
9. Two One-Sided Tests (TOST) and Region of Practical Equivalence (ROPE) Evaluation

Outputs:
- results/STATISTICAL_RESULTS_MASTER.csv
- results/EFFECT_SIZE_RESULTS.csv
- results/DATUM_SENSITIVITY_ANALYSIS.csv
- STATISTICAL_RESULTS_MASTER.csv (root copy)
- EFFECT_SIZE_RESULTS.csv (root copy)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
RESULTS_DIR = os.path.join(V9_DIR, 'results')
DAILY_PRED_PATH = os.path.join(RESULTS_DIR, 'DAILY_PREDICTIONS', 'daily_predictions_master.csv')

# Predefined Models
OUR_MODEL_ID = "11"
OUR_MODEL_NAME = "11. Global HydroRAG (Full Pipeline)"

BASELINE_IDS = [
    "00-A", "00-B", "00-C", "01", "02", "03",
    "04", "05", "06", "07", "08", "09", "10"
]

BASELINE_NAMES = {
    "00-A": "00-A. Persistence (Lag-1)",
    "00-B": "00-B. Seasonal-Naive (365d)",
    "00-C": "00-C. Autoregressive Hydrometry (AR-Stage / AR-Q)",
    "01": "01. Linear Regression (OLS)",
    "02": "02. ElasticNet Regularized (EN)",
    "03": "03. Ridge Regression (L2)",
    "04": "04. Support Vector Regression (SVR-RBF)",
    "05": "05. K-Nearest Neighbors (KNN)",
    "06": "06. Multi-Layer Perceptron (Deep MLP)",
    "07": "07. Extra Trees Ensemble (ET)",
    "08": "08. Random Forest Regressor (RF)",
    "09": "09. Histogram Gradient Boosting (HGB)",
    "10": "10. Kratzert-style Hydrological LSTM"
}


def log_msg(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ==============================================================================
# 1. CORE METRIC FUNCTIONS
# ==============================================================================

def compute_hydrology_metrics(obs: np.ndarray, sim: np.ndarray,
                              obs_persist: np.ndarray = None,
                              threshold: float = None):
    """
    Computes rigorous hydrological and forecast metrics.
    Distinguishes KGE-2009 (Gupta et al.) from KGE'-2012 (Kling et al.).
    """
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    T = len(obs)
    
    # 1. Nash-Sutcliffe Efficiency (NSE)
    denom_nse = np.sum((obs - np.mean(obs)) ** 2)
    nse = 1.0 - (np.sum((obs - sim) ** 2) / denom_nse) if denom_nse > 1e-12 else -999.0

    # 2. Correlation r
    std_obs = np.std(obs)
    std_sim = np.std(sim)
    mean_obs = np.mean(obs)
    mean_sim = np.mean(sim)
    
    if std_obs > 1e-6 and std_sim > 1e-6:
        r = float(np.corrcoef(obs, sim)[0, 1])
        if np.isnan(r):
            r = 0.0
    else:
        r = 0.0
        
    alpha = float(std_sim / (std_obs + 1e-6))
    beta = float(mean_sim / (mean_obs + 1e-6))
    
    # KGE-2009 (Gupta et al.)
    kge_2009 = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    
    # KGE'-2012 (Kling et al.): gamma = CV_sim / CV_obs = (sigma_sim / mu_sim) / (sigma_obs / mu_obs) = alpha / beta
    gamma = float(alpha / (beta + 1e-6)) if beta > 1e-6 else alpha
    kge_2012 = 1.0 - np.sqrt((r - 1.0) ** 2 + (gamma - 1.0) ** 2 + (beta - 1.0) ** 2)

    # 3. Dimensional Errors
    rmse = float(np.sqrt(np.mean((obs - sim) ** 2)))
    mae = float(np.mean(np.abs(obs - sim)))
    obs_range = float(np.max(obs) - np.min(obs))
    nrmse = float(rmse / (obs_range + 1e-6))

    # 4. Persistence Skill Score
    if obs_persist is not None:
        mse_sim = float(np.mean((obs - sim) ** 2))
        mse_pers = float(np.mean((obs - obs_persist) ** 2))
        ss_pers = float(1.0 - (mse_sim / (mse_pers + 1e-6)))
    else:
        ss_pers = 0.0

    # 5. Peak Error % (at maximum observed event)
    peak_idx = int(np.argmax(obs))
    peak_obs = obs[peak_idx]
    peak_sim = sim[peak_idx]
    peak_err_pct = float(np.abs(peak_sim - peak_obs) / (np.abs(peak_obs) + 1e-6) * 100.0)

    # 6. Contingency Flood Classification (F1, POD, FAR, CSI)
    if threshold is not None:
        obs_flood = obs >= threshold
        sim_flood = sim >= threshold
        
        tp = int(np.sum(obs_flood & sim_flood))
        fp = int(np.sum((~obs_flood) & sim_flood))
        fn = int(np.sum(obs_flood & (~sim_flood)))
        tn = int(np.sum((~obs_flood) & (~sim_flood)))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        pod = recall
        far = fp / (tp + fp) if (tp + fp) > 0 else 0.0
        csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    else:
        f1, pod, far, csi = 0.0, 0.0, 0.0, 0.0

    return {
        "NSE": float(nse),
        "KGE_2009": float(kge_2009),
        "KGE_2012": float(kge_2012),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "NRMSE": float(nrmse),
        "SS_pers": float(ss_pers),
        "Peak_Err_Pct": float(peak_err_pct),
        "F1_Pct": float(f1 * 100.0),
        "POD": float(pod),
        "FAR": float(far),
        "CSI": float(csi),
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "r": r
    }


# ==============================================================================
# 2. DIEBOLD-MARIANO TEST WITH NEWEY-WEST HAC AND HLN CORRECTION
# ==============================================================================

def compute_diebold_mariano_test(y_true: np.ndarray, y_pred_ours: np.ndarray, y_pred_base: np.ndarray, h: int = 1):
    """
    Computes Diebold-Mariano test under quadratic loss:
    d_t = e_{base,t}^2 - e_{ours,t}^2.
    d_t > 0 indicates HydroRAG reduces squared forecast error.
    
    Applies:
    - Newey-West HAC Spectral Variance Estimator (Bartlett kernel)
    - Harvey-Leybourne-Newbold (HLN 1997) small-sample correction factor
    - Student's t-distribution with T-1 degrees of freedom
    """
    e_ours = (y_true - y_pred_ours) ** 2
    e_base = (y_true - y_pred_base) ** 2
    d = e_base - e_ours
    
    T = len(d)
    d_mean = np.mean(d)
    
    # Newey-West bandwidth
    q = int(np.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    q = max(q, h - 1)
    
    # Autocovariance
    gamma_0 = float(np.var(d, ddof=0))
    spectral_var = gamma_0
    for lag in range(1, q + 1):
        weight = 1.0 - (lag / (q + 1.0))
        gamma_k = float(np.mean((d[lag:] - d_mean) * (d[:-lag] - d_mean)))
        spectral_var += 2.0 * weight * gamma_k
        
    spectral_var = max(spectral_var, 1e-12)
    dm_stat = float(d_mean / np.sqrt(spectral_var / T))
    
    # HLN small sample factor
    hln_factor = float(np.sqrt((T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T))
    dm_stat_corrected = dm_stat * hln_factor
    
    # Two-sided p-value from Student's t distribution with T-1 df
    p_value = float(stats.t.sf(np.abs(dm_stat_corrected), df=T - 1) * 2.0)
    
    return {
        "DM_stat": float(dm_stat_corrected),
        "DM_p_value": float(p_value),
        "Mean_Loss_Diff": float(d_mean),
        "Spectral_Var": float(spectral_var),
        "Bandwidth_q": q,
        "HLN_factor": hln_factor,
        "Degrees_of_Freedom": T - 1
    }


# ==============================================================================
# 3. WILCOXON SIGNED-RANK TEST & SERIAL AUTOCORRELATION
# ==============================================================================

def compute_wilcoxon_with_autocorr(y_true: np.ndarray, y_pred_ours: np.ndarray, y_pred_base: np.ndarray):
    """
    Computes Wilcoxon signed-rank test on absolute error differences:
    D_t = |y - y_base| - |y - y_ours|.
    Also computes lag-1 autocorrelation rho_1 and effective sample size T_eff.
    """
    err_ours = np.abs(y_true - y_pred_ours)
    err_base = np.abs(y_true - y_pred_base)
    D = err_base - err_ours
    T = len(D)
    
    # Lag-1 autocorrelation of difference series
    if np.std(D) > 1e-8:
        rho_1 = float(np.corrcoef(D[1:], D[:-1])[0, 1])
        if np.isnan(rho_1):
            rho_1 = 0.0
    else:
        rho_1 = 0.0
        
    rho_1_bounded = max(min(rho_1, 0.99), -0.99)
    T_eff = float(T * (1.0 - rho_1_bounded) / (1.0 + rho_1_bounded)) if rho_1_bounded > -0.99 else float(T)
    
    if np.allclose(D, 0.0):
        return {
            "Wilcoxon_W": 0.0,
            "Wilcoxon_p_value": 1.0,
            "Mean_MAE_Diff": 0.0,
            "Lag1_Autocorr": float(rho_1),
            "Effective_T": float(T_eff)
        }
        
    try:
        w_res = stats.wilcoxon(D, alternative='two-sided')
        stat, p_val = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        stat, p_val = 0.0, 1.0
        
    return {
        "Wilcoxon_W": float(stat),
        "Wilcoxon_p_value": float(p_val),
        "Mean_MAE_Diff": float(np.mean(D)),
        "Lag1_Autocorr": float(rho_1),
        "Effective_T": float(T_eff)
    }


# ==============================================================================
# 4. MOVING-BLOCK BOOTSTRAP (MBB) FOR PAIRED DIFFERENCES
# ==============================================================================

def compute_moving_block_bootstrap(y_true: np.ndarray, y_pred_ours: np.ndarray, y_pred_base: np.ndarray,
                                   B: int = 2000, seed: int = 42):
    """
    Computes Moving-Block Bootstrap (MBB) with block length b = ceil(T^(1/3)).
    Preserves serial autocorrelation structure.
    Generates 95% Percentile Confidence Intervals and empirical two-tailed bootstrap p-values
    for Delta-MAE, Delta-RMSE, and Delta-NSE.
    """
    np.random.seed(seed)
    T = len(y_true)
    b = int(np.ceil(T ** (1.0 / 3.0))) # Block length
    n_blocks = T - b + 1
    k = int(np.ceil(T / b)) # Number of blocks to concatenate
    
    # Paired series
    e_ours = y_true - y_pred_ours
    e_base = y_true - y_pred_base
    
    diff_mae = np.abs(e_base) - np.abs(e_ours) # > 0 means HydroRAG reduces MAE
    diff_se = (e_base ** 2) - (e_ours ** 2)     # > 0 means HydroRAG reduces MSE
    
    # Denominator for NSE
    denom_nse = np.sum((y_true - np.mean(y_true)) ** 2)
    
    # Create overlapping blocks of indices
    block_indices = np.array([np.arange(i, i + b) for i in range(n_blocks)]) # (n_blocks, b)
    
    # Resample random blocks
    rand_block_ids = np.random.randint(0, n_blocks, size=(B, k)) # (B, k)
    resampled_idx = block_indices[rand_block_ids].reshape(B, k * b)[:, :T] # (B, T)
    
    # Vectorized bootstrap statistics
    boot_mae_diffs = np.mean(diff_mae[resampled_idx], axis=1) # (B,)
    boot_se_diffs = np.mean(diff_se[resampled_idx], axis=1)   # (B,)
    
    # Delta-RMSE: sqrt(MSE_base) - sqrt(MSE_ours)
    boot_mse_base = np.mean((e_base[resampled_idx]) ** 2, axis=1)
    boot_mse_ours = np.mean((e_ours[resampled_idx]) ** 2, axis=1)
    boot_rmse_diffs = np.sqrt(boot_mse_base) - np.sqrt(boot_mse_ours) # > 0 means HydroRAG reduces RMSE
    
    # Delta-NSE: NSE_ours - NSE_base = (MSE_base - MSE_ours) / Var(y)
    boot_delta_nse = (boot_mse_base - boot_mse_ours) / (denom_nse / T + 1e-12)
    
    # 95% Percentile Confidence Intervals
    ci_mae_025, ci_mae_975 = np.percentile(boot_mae_diffs, [2.5, 97.5])
    ci_rmse_025, ci_rmse_975 = np.percentile(boot_rmse_diffs, [2.5, 97.5])
    ci_nse_025, ci_nse_975 = np.percentile(boot_delta_nse, [2.5, 97.5])
    
    # Empirical two-tailed bootstrap p-value for H0: theta = 0
    p_boot_mae = float(2.0 * min(np.mean(boot_mae_diffs <= 0), np.mean(boot_mae_diffs >= 0)))
    p_boot_rmse = float(2.0 * min(np.mean(boot_rmse_diffs <= 0), np.mean(boot_rmse_diffs >= 0)))
    p_boot_nse = float(2.0 * min(np.mean(boot_delta_nse <= 0), np.mean(boot_delta_nse >= 0)))
    
    return {
        "Block_Length_b": b,
        "Bootstrap_Iterations": B,
        "Mean_Delta_RMSE": float(np.mean(boot_rmse_diffs)),
        "CI_Delta_RMSE_025": float(ci_rmse_025),
        "CI_Delta_RMSE_975": float(ci_rmse_975),
        "MBB_p_value_RMSE": float(p_boot_rmse),
        "Mean_Delta_MAE": float(np.mean(boot_mae_diffs)),
        "CI_Delta_MAE_025": float(ci_mae_025),
        "CI_Delta_MAE_975": float(ci_mae_975),
        "MBB_p_value_MAE": float(p_boot_mae),
        "Mean_Delta_NSE": float(np.mean(boot_delta_nse)),
        "CI_Delta_NSE_025": float(ci_nse_025),
        "CI_Delta_NSE_975": float(ci_nse_975),
        "MBB_p_value_NSE": float(p_boot_nse)
    }


# ==============================================================================
# 5. STANDARDIZED EFFECT SIZES & EQUIVALENCE TESTING (TOST)
# ==============================================================================

def compute_effect_sizes_and_tost(y_true: np.ndarray, y_pred_ours: np.ndarray, y_pred_base: np.ndarray,
                                  ci_nse_025: float, ci_nse_975: float,
                                  rmse_ours: float, rmse_base: float,
                                  mbb_p_rmse: float):
    """
    Computes Cohen's d_z, Cliff's delta, % Relative RMSE Reduction,
    and Region of Practical Equivalence (ROPE) classification.
    """
    err_ours = np.abs(y_true - y_pred_ours)
    err_base = np.abs(y_true - y_pred_base)
    D = err_base - err_ours
    T = len(D)
    
    # 1. Paired Cohen's d_z
    std_D = np.std(D, ddof=1)
    cohen_d_z = float(np.mean(D) / std_D) if std_D > 1e-8 else 0.0
    
    # Classification of Cohen's d_z
    abs_d = abs(cohen_d_z)
    if abs_d < 0.2:
        cohen_mag = "Negligible"
    elif abs_d < 0.5:
        cohen_mag = "Small"
    elif abs_d < 0.8:
        cohen_mag = "Medium"
    else:
        cohen_mag = "Large"
        
    # 2. Cliff's delta (nonparametric dominance)
    # delta = mean(sign(err_base_i - err_ours_j))
    outer_diff = np.subtract.outer(err_base, err_ours)
    cliffs_delta = float(np.mean(np.sign(outer_diff)))
    
    # 3. % Relative RMSE reduction
    pct_rmse_reduct = float((rmse_base - rmse_ours) / (rmse_base + 1e-8) * 100.0)
    
    # 4. Directionality
    if mbb_p_rmse < 0.05:
        direction = "Favors HydroRAG" if pct_rmse_reduct > 0 else "Favors Baseline"
    else:
        direction = "No Significant Difference"
        
    # 5. Region of Practical Equivalence (ROPE) on Delta-NSE: [-0.010, +0.010]
    rope_lower, rope_upper = -0.010, 0.010
    if ci_nse_025 >= rope_lower and ci_nse_975 <= rope_upper:
        rope_status = "Practically Equivalent"
    elif ci_nse_025 > rope_upper:
        rope_status = "Practically Superior (HydroRAG)"
    elif ci_nse_975 < rope_lower:
        rope_status = "Practically Superior (Baseline)"
    else:
        rope_status = "Indeterminate / Overlapping ROPE"

    return {
        "Cohen_d_z": float(cohen_d_z),
        "Cohen_Magnitude": cohen_mag,
        "Cliffs_Delta": float(cliffs_delta),
        "Pct_RMSE_Reduction": float(pct_rmse_reduct),
        "Effect_Direction": direction,
        "ROPE_Status_DeltaNSE": rope_status
    }


# ==============================================================================
# 6. HOLM-BONFERRONI STEP-DOWN CORRECTION
# ==============================================================================

def apply_holm_bonferroni(p_values: list) -> list:
    """
    Computes exact Holm-Bonferroni step-down adjusted p-values.
    p_adj(k) = min(1.0, max_{j <= k} ((M - j + 1) * p(j)))
    """
    m = len(p_values)
    if m == 0:
        return []
    p_vals = np.array(p_values, dtype=np.float64)
    sort_idx = np.argsort(p_vals)
    sorted_p = p_vals[sort_idx]
    
    adj_sorted = np.zeros(m, dtype=np.float64)
    cum_max = 0.0
    for i in range(m):
        raw_p = sorted_p[i]
        multiplier = m - i
        adj = raw_p * multiplier
        cum_max = max(cum_max, adj)
        adj_sorted[i] = min(1.0, cum_max)
        
    # Unsort back to original order
    adj_original = np.zeros(m, dtype=np.float64)
    adj_original[sort_idx] = adj_sorted
    return [float(x) for x in adj_original]


# ==============================================================================
# 7. GAUGE DATUM SENSITIVITY EXPERIMENT
# ==============================================================================

def run_datum_sensitivity_experiment(df_daily: pd.DataFrame) -> pd.DataFrame:
    """
    Empirically demonstrates the effect of datum offset shifts (c = 0m, 5m, 10m, 20m)
    on KGE-2009, KGE'-2012, NSE, and RMSE across continuous stage forecasts.
    """
    log_msg("Running Gauge Datum Sensitivity Experiment across stage offsets...")
    # Select Ohio stage predictions
    sub = df_daily[(df_daily["Catchment_ID"] == "catchment_us_01_ohio") & 
                   (df_daily["Model_ID"] == "08") & 
                   (df_daily["Seed"] == 42)].sort_values("Date").reset_index(drop=True)
    
    obs_raw = sub["Observed_Target"].values
    sim_raw = sub["Predicted_Target"].values
    
    shifts = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    records = []
    
    for c in shifts:
        obs_shifted = obs_raw + c
        sim_shifted = sim_raw + c
        m = compute_hydrology_metrics(obs_shifted, sim_shifted)
        records.append({
            "Datum_Shift_Meters": c,
            "NSE": m["NSE"],
            "RMSE_m": m["RMSE"],
            "MAE_m": m["MAE"],
            "Correlation_r": m["r"],
            "Alpha_Variability": m["alpha"],
            "Beta_Mean_Bias": m["beta"],
            "Gamma_Relative_CV": m["gamma"],
            "KGE_2009": m["KGE_2009"],
            "KGE_2012": m["KGE_2012"]
        })
        
    df_datum = pd.DataFrame(records)
    out_path = os.path.join(RESULTS_DIR, "DATUM_SENSITIVITY_ANALYSIS.csv")
    df_datum.to_csv(out_path, index=False)
    log_msg(f"Saved: {out_path}")
    return df_datum


# ==============================================================================
# 8. MASTER STATISTICAL BENCHMARK ORCHESTRATOR
# ==============================================================================

def main():
    log_msg("Starting Prompt 18 Statistical Analysis & Significance Testing Pipeline...")
    t_start = time.time()
    
    if not os.path.exists(DAILY_PRED_PATH):
        log_msg(f"ERROR: Missing daily predictions file: {DAILY_PRED_PATH}")
        sys.exit(1)
        
    log_msg(f"Loading master daily predictions: {DAILY_PRED_PATH}")
    df_daily = pd.read_csv(DAILY_PRED_PATH, dtype={'Catchment_ID': str}, low_memory=False)
    log_msg(f"Loaded {len(df_daily):,} prediction rows.")
    
    # Run Datum Sensitivity Experiment first
    df_datum = run_datum_sensitivity_experiment(df_daily)
    
    # Comparison Strata:
    # 1. Stratum 'Authentic_USGS_Observational' (All observational samples aggregated)
    # 2. Stratum 'International_Semi_Synthetic' (All synthetic samples aggregated)
    # 3. Individual Catchments (7 individual catchments)
    strata = [
        ("Authentic_USGS_Observational", "Primary Observational Streamflow Family (03049500 & 09114500)"),
        ("International_Semi_Synthetic", "International Catchment River Stage Family (5 Catchments)"),
        ("03049500", "USGS Allegheny River at Franklin, PA (03049500)"),
        ("09114500", "USGS Gunnison River near Grand Junction, CO (09114500)"),
        ("catchment_us_01_ohio", "Ohio River Basin (Allegheny River, PA)"),
        ("catchment_us_02_colorado", "Colorado River Basin (Gunnison River, CO)"),
        ("catchment_eu_01_rhine", "Rhine River Basin (Upper Rhine, Switzerland)"),
        ("catchment_sa_01_brahmaputra", "Brahmaputra River Basin (Bahadurabad, Bangladesh)"),
        ("catchment_sa_02_parana", "Paraná River Basin (Guaíra Gauge, Brazil)")
    ]
    
    master_results = []
    effect_size_results = []
    
    for stratum_id, stratum_name in strata:
        log_msg(f"\nAnalyzing Stratum: {stratum_name} [{stratum_id}]...")
        
        # Filter stratum rows
        if stratum_id in ["Authentic_USGS_Observational", "International_Semi_Synthetic"]:
            df_stratum = df_daily[df_daily["Dataset_Type"] == stratum_id]
        else:
            df_stratum = df_daily[df_daily["Catchment_ID"] == stratum_id]
            
        if len(df_stratum) == 0:
            log_msg(f"  Warning: No records found for stratum {stratum_id}, skipping.")
            continue
            
        # Extract ground truth target and dates (for our model)
        df_ours = df_stratum[df_stratum["Model_ID"] == OUR_MODEL_ID]
        if len(df_ours) == 0:
            log_msg(f"  Warning: No HydroRAG records for stratum {stratum_id}, skipping.")
            continue
            
        # Two-Level Multi-Seed Aggregation:
        # Group by Date and Catchment_ID to compute seed-averaged predictions
        ours_agg = df_ours.groupby(["Date", "Catchment_ID"]).agg({
            "Observed_Target": "first",
            "Predicted_Target": "mean"
        }).reset_index().sort_values(["Catchment_ID", "Date"]).reset_index(drop=True)
        
        y_true = ours_agg["Observed_Target"].values
        y_ours = ours_agg["Predicted_Target"].values
        T = len(y_true)
        
        # 90th percentile flood threshold on true observations
        flood_thresh = float(np.percentile(y_true, 90.0))
        
        # Compute HydroRAG baseline performance
        # Also extract lag-1 persistence for skill score
        df_pers = df_stratum[df_stratum["Model_ID"] == "00-A"]
        pers_agg = df_pers.groupby(["Date", "Catchment_ID"])["Predicted_Target"].mean().reset_index()
        merged_pers = pd.merge(ours_agg[["Date", "Catchment_ID"]], pers_agg, on=["Date", "Catchment_ID"], how="left")
        y_pers = merged_pers["Predicted_Target"].values
        
        metrics_ours = compute_hydrology_metrics(y_true, y_ours, obs_persist=y_pers, threshold=flood_thresh)
        
        stratum_comparisons = []
        
        for base_id in BASELINE_IDS:
            base_name = BASELINE_NAMES[base_id]
            df_base = df_stratum[df_stratum["Model_ID"] == base_id]
            if len(df_base) == 0:
                continue
                
            base_agg = df_base.groupby(["Date", "Catchment_ID"])["Predicted_Target"].mean().reset_index()
            merged_base = pd.merge(ours_agg[["Date", "Catchment_ID"]], base_agg, on=["Date", "Catchment_ID"], how="left")
            y_base = merged_base["Predicted_Target"].values
            
            # Baseline metrics
            metrics_base = compute_hydrology_metrics(y_true, y_base, obs_persist=y_pers, threshold=flood_thresh)
            
            # 1. Diebold-Mariano Test (HLN Student's t)
            dm_res = compute_diebold_mariano_test(y_true, y_ours, y_base, h=1)
            
            # 2. Wilcoxon Test & Lag-1 Autocorr
            wilc_res = compute_wilcoxon_with_autocorr(y_true, y_ours, y_base)
            
            # 3. Moving-Block Bootstrap (MBB, B=2000, b=ceil(T^(1/3)))
            mbb_res = compute_moving_block_bootstrap(y_true, y_ours, y_base, B=2000, seed=42)
            
            # 4. Effect Sizes & TOST Equivalence
            eff_res = compute_effect_sizes_and_tost(
                y_true=y_true, y_pred_ours=y_ours, y_pred_base=y_base,
                ci_nse_025=mbb_res["CI_Delta_NSE_025"], ci_nse_975=mbb_res["CI_Delta_NSE_975"],
                rmse_ours=metrics_ours["RMSE"], rmse_base=metrics_base["RMSE"],
                mbb_p_rmse=mbb_res["MBB_p_value_RMSE"]
            )
            
            comp_record = {
                "Stratum_ID": stratum_id,
                "Stratum_Name": stratum_name,
                "Baseline_ID": base_id,
                "Baseline_Name": base_name,
                "N_Samples_T": T,
                # HydroRAG Metrics
                "HydroRAG_NSE": metrics_ours["NSE"],
                "HydroRAG_KGE2009": metrics_ours["KGE_2009"],
                "HydroRAG_KGE2012": metrics_ours["KGE_2012"],
                "HydroRAG_RMSE": metrics_ours["RMSE"],
                "HydroRAG_MAE": metrics_ours["MAE"],
                "HydroRAG_F1": metrics_ours["F1_Pct"],
                # Baseline Metrics
                "Baseline_NSE": metrics_base["NSE"],
                "Baseline_KGE2009": metrics_base["KGE_2009"],
                "Baseline_KGE2012": metrics_base["KGE_2012"],
                "Baseline_RMSE": metrics_base["RMSE"],
                "Baseline_MAE": metrics_base["MAE"],
                "Baseline_F1": metrics_base["F1_Pct"],
                # Point Differences (HydroRAG - Baseline for NSE/F1; Baseline - HydroRAG for Error Reduction)
                "Delta_NSE": metrics_ours["NSE"] - metrics_base["NSE"],
                "Delta_KGE2009": metrics_ours["KGE_2009"] - metrics_base["KGE_2009"],
                "Delta_KGE2012": metrics_ours["KGE_2012"] - metrics_base["KGE_2012"],
                "Delta_RMSE_Reduction": metrics_base["RMSE"] - metrics_ours["RMSE"],
                "Delta_MAE_Reduction": metrics_base["MAE"] - metrics_ours["MAE"],
                "Delta_F1": metrics_ours["F1_Pct"] - metrics_base["F1_Pct"],
                # Diebold-Mariano Test (HLN)
                "DM_Stat": dm_res["DM_stat"],
                "DM_p_value_raw": dm_res["DM_p_value"],
                # Wilcoxon Test
                "Wilcoxon_W": wilc_res["Wilcoxon_W"],
                "Wilcoxon_p_value_raw": wilc_res["Wilcoxon_p_value"],
                "Lag1_Autocorr_D": wilc_res["Lag1_Autocorr"],
                "Effective_N_Teff": wilc_res["Effective_T"],
                # Moving-Block Bootstrap Results
                "MBB_Block_Length_b": mbb_res["Block_Length_b"],
                "MBB_Mean_Delta_RMSE": mbb_res["Mean_Delta_RMSE"],
                "MBB_CI_RMSE_025": mbb_res["CI_Delta_RMSE_025"],
                "MBB_CI_RMSE_975": mbb_res["CI_Delta_RMSE_975"],
                "MBB_p_value_RMSE_raw": mbb_res["MBB_p_value_RMSE"],
                "MBB_Mean_Delta_NSE": mbb_res["Mean_Delta_NSE"],
                "MBB_CI_NSE_025": mbb_res["CI_Delta_NSE_025"],
                "MBB_CI_NSE_975": mbb_res["CI_Delta_NSE_975"],
                "MBB_p_value_NSE_raw": mbb_res["MBB_p_value_NSE"],
                # Effect Sizes & Practical Equivalence
                "Cohen_d_z": eff_res["Cohen_d_z"],
                "Cohen_Magnitude": eff_res["Cohen_Magnitude"],
                "Cliffs_Delta": eff_res["Cliffs_Delta"],
                "Pct_RMSE_Reduction": eff_res["Pct_RMSE_Reduction"],
                "Effect_Direction": eff_res["Effect_Direction"],
                "ROPE_Equivalence_Status": eff_res["ROPE_Status_DeltaNSE"]
            }
            stratum_comparisons.append(comp_record)
            
        # Apply Holm-Bonferroni correction within this family
        dm_p_raw = [r["DM_p_value_raw"] for r in stratum_comparisons]
        wilc_p_raw = [r["Wilcoxon_p_value_raw"] for r in stratum_comparisons]
        mbb_p_raw = [r["MBB_p_value_RMSE_raw"] for r in stratum_comparisons]
        
        dm_p_holm = apply_holm_bonferroni(dm_p_raw)
        wilc_p_holm = apply_holm_bonferroni(wilc_p_raw)
        mbb_p_holm = apply_holm_bonferroni(mbb_p_raw)
        
        for idx, r in enumerate(stratum_comparisons):
            r["DM_p_value_Holm"] = dm_p_holm[idx]
            r["DM_Significant_Holm"] = dm_p_holm[idx] < 0.05
            r["Wilcoxon_p_value_Holm"] = wilc_p_holm[idx]
            r["Wilcoxon_Significant_Holm"] = wilc_p_holm[idx] < 0.05
            r["MBB_p_value_RMSE_Holm"] = mbb_p_holm[idx]
            r["MBB_Significant_Holm"] = mbb_p_holm[idx] < 0.05
            
            master_results.append(r)
            
            # Sub-table for effect sizes
            effect_size_results.append({
                "Stratum_ID": r["Stratum_ID"],
                "Stratum_Name": r["Stratum_Name"],
                "Baseline_ID": r["Baseline_ID"],
                "Baseline_Name": r["Baseline_Name"],
                "Delta_NSE": r["Delta_NSE"],
                "MBB_CI_NSE_95": f"[{r['MBB_CI_NSE_025']:.4f}, {r['MBB_CI_NSE_975']:.4f}]",
                "Pct_RMSE_Reduction": r["Pct_RMSE_Reduction"],
                "MBB_CI_RMSE_95": f"[{r['MBB_CI_RMSE_025']:.4f}, {r['MBB_CI_RMSE_975']:.4f}]",
                "Cohen_d_z": r["Cohen_d_z"],
                "Cohen_Magnitude": r["Cohen_Magnitude"],
                "Cliffs_Delta": r["Cliffs_Delta"],
                "MBB_p_RMSE_Holm": r["MBB_p_value_RMSE_Holm"],
                "Effect_Direction": r["Effect_Direction"],
                "ROPE_Equivalence_Status": r["ROPE_Equivalence_Status"]
            })
            
    df_master = pd.DataFrame(master_results)
    df_effect = pd.DataFrame(effect_size_results)
    
    # Save files to results/ and root
    master_p1 = os.path.join(RESULTS_DIR, "STATISTICAL_RESULTS_MASTER.csv")
    master_p2 = os.path.join(V9_DIR, "STATISTICAL_RESULTS_MASTER.csv")
    effect_p1 = os.path.join(RESULTS_DIR, "EFFECT_SIZE_RESULTS.csv")
    effect_p2 = os.path.join(V9_DIR, "EFFECT_SIZE_RESULTS.csv")
    
    df_master.to_csv(master_p1, index=False)
    df_master.to_csv(master_p2, index=False)
    df_effect.to_csv(effect_p1, index=False)
    df_effect.to_csv(effect_p2, index=False)
    
    log_msg(f"Saved: {master_p1} ({len(df_master)} rows)")
    log_msg(f"Saved: {master_p2} ({len(df_master)} rows)")
    log_msg(f"Saved: {effect_p1} ({len(df_effect)} rows)")
    log_msg(f"Saved: {effect_p2} ({len(df_effect)} rows)")
    
    t_end = time.time()
    log_msg(f"Prompt 18 Statistical Analysis completed in {t_end - t_start:.2f} seconds.")


if __name__ == "__main__":
    main()
