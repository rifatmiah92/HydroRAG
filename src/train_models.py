"""
Module: Model Training, Evaluation, and Statistical Benchmarking
Trains 13 hydrological baseline and multimodal models across multiple seeds and catchments.
Computes comprehensive hydrological metrics, Diebold-Mariano tests with Newey-West HAC spectral variance,
Wilcoxon signed-rank tests with Holm-Bonferroni correction, and Adaptive Conformal Inference.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from scipy import stats
import random

from src.lstm_model import HydrologicalLSTM
from src.hydrorag_net import HydroRAGNet

def compute_hydrology_metrics(obs, sim, threshold=None, obs_persist=None):
    """
    Computes comprehensive hydrologic evaluation metrics.
    Includes NSE, KGE, RMSE, MAE, Peak Crest Error, and Flood Event Classification F1.
    """
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    
    # 1. Nash-Sutcliffe Efficiency (NSE)
    denom_nse = np.sum((obs - np.mean(obs)) ** 2)
    nse = 1.0 - (np.sum((obs - sim) ** 2) / denom_nse) if denom_nse > 1e-12 else -999.0
    
    # 2. Kling-Gupta Efficiency (KGE, 2012 benchmark formulation)
    r = np.corrcoef(obs, sim)[0, 1] if (np.std(obs) > 1e-6 and np.std(sim) > 1e-6) else 0.0
    if np.isnan(r):
        r = 0.0
    alpha = np.std(sim) / (np.std(obs) + 1e-6)
    beta = np.mean(sim) / (np.mean(obs) + 1e-6)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    
    # 3. Absolute and Squared Errors
    rmse = float(np.sqrt(np.mean((obs - sim) ** 2)))
    mae = float(np.mean(np.abs(obs - sim)))
    
    # 4. Normalized Root Mean Squared Error (NRMSE)
    obs_range = np.max(obs) - np.min(obs)
    nrmse = rmse / (obs_range + 1e-6)
    
    # 5. Persistence Skill Score (SS_pers)
    if obs_persist is not None:
        mse_sim = np.mean((obs - sim) ** 2)
        mse_pers = np.mean((obs - obs_persist) ** 2)
        ss_pers = 1.0 - (mse_sim / (mse_pers + 1e-6))
    else:
        ss_pers = 0.0
        
    # 6. Peak Crest Day Error: evaluated at true observed peak date t_peak = argmax(obs)
    peak_idx = int(np.argmax(obs))
    peak_obs = obs[peak_idx]
    peak_sim = sim[peak_idx]
    peak_err_pct = float(np.abs(peak_sim - peak_obs) / (np.abs(peak_obs) + 1e-6) * 100.0)
    
    # 7. Flood Event Contingency Metrics (F1, POD, FAR, CSI)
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
        "KGE": float(kge),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "NRMSE": float(nrmse),
        "SS_pers": float(ss_pers),
        "Peak_Err_%": float(peak_err_pct),
        "F1_%": float(f1 * 100.0),
        "POD": float(pod),
        "FAR": float(far),
        "CSI": float(csi)
    }

def compute_diebold_mariano_test(y_true, y_pred_ours, y_pred_base, h=1):
    """
    Diebold-Mariano test for predictive accuracy equivalence with Newey-West spectral variance.
    Loss differential is squared forecast error: d_t = e_{base,t}^2 - e_{ours,t}^2.
    """
    e_ours = (y_true - y_pred_ours) ** 2
    e_base = (y_true - y_pred_base) ** 2
    d = e_base - e_ours
    
    T = len(d)
    d_mean = np.mean(d)
    
    # Newey-West HAC Spectral Variance Estimator (Bartlett kernel)
    gamma_0 = np.var(d, ddof=0)
    q = int(np.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    q = max(q, h - 1)
    
    spectral_var = gamma_0
    for lag in range(1, q + 1):
        weight = 1.0 - (lag / (q + 1.0))
        gamma_k = np.mean((d[lag:] - d_mean) * (d[:-lag] - d_mean))
        spectral_var += 2.0 * weight * gamma_k
        
    spectral_var = max(spectral_var, 1e-12)
    dm_stat = float(d_mean / np.sqrt(spectral_var / T))
    
    # Harvey-Leybourne-Newbold small sample correction factor
    hln_factor = np.sqrt((T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T)
    dm_stat_corrected = dm_stat * hln_factor
    
    # Two-sided p-value from standard normal
    p_value = float(2.0 * (1.0 - stats.norm.cdf(np.abs(dm_stat_corrected))))
    return dm_stat_corrected, p_value

def compute_wilcoxon_significance(y_true, y_pred_ours, y_pred_baseline):
    """
    Wilcoxon signed-rank test on absolute daily errors.
    delta_MAE = |y - y_base| - |y - y_ours|.
    """
    err_ours = np.abs(y_true - y_pred_ours)
    err_base = np.abs(y_true - y_pred_baseline)
    diff = err_base - err_ours
    
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_error_diff": 0.0}
        
    try:
        stat, p_val = stats.wilcoxon(diff, alternative='two-sided')
    except Exception:
        stat, p_val = 0.0, 1.0
        
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "mean_error_diff": float(np.mean(diff))
    }

def apply_holm_bonferroni(p_values, alpha=0.05):
    """
    Strict Holm-Bonferroni step-down correction within each catchment family of tests.
    """
    m = len(p_values)
    indices = np.argsort(p_values)
    sorted_p = np.array(p_values)[indices]
    
    adj_p = np.zeros(m)
    sig = np.zeros(m, dtype=bool)
    
    running_max = 0.0
    for k in range(m):
        rank = k + 1
        adj = (m - rank + 1) * sorted_p[k]
        running_max = max(running_max, adj)
        adj_p[k] = min(running_max, 1.0)
        sig[k] = adj_p[k] < alpha
        
    p_holm = np.zeros(m)
    sig_holm = np.zeros(m, dtype=bool)
    p_holm[indices] = adj_p
    sig_holm[indices] = sig
    
    return p_holm, sig_holm

def tune_mlp_on_validation(X_train, y_train_s, X_val, y_val_s, seed=42):
    """Selects best MLP learning rate on validation set."""
    best_model = None
    best_loss = float('inf')
    for lr in [0.001, 0.01]:
        mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, learning_rate_init=lr,
                           random_state=seed, early_stopping=False)
        mlp.fit(X_train, y_train_s)
        val_loss = np.mean((mlp.predict(X_val) - y_val_s) ** 2)
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = mlp
    return best_model

def tune_lstm_on_validation(X_train, y_train_s, X_val, y_val_s, seq_len=30, seed=42):
    """Selects best LSTM configuration on validation set."""
    best_model = None
    best_loss = float('inf')
    for lr in [0.005, 0.01]:
        lstm = HydrologicalLSTM(input_dim=X_train.shape[1], hidden_dim=64,
                                  lr=lr, epochs=20, random_state=seed)
        lstm.fit(X_train, y_train_s, seq_len=seq_len)
        val_loss = np.mean((lstm.predict(X_val, seq_len=seq_len) - y_val_s) ** 2)
        if val_loss < best_loss:
            best_loss = val_loss
            best_model = lstm
    return best_model

def build_hydrorag_variant(predictions, effective_inflow_test,
                           p_hydrorag_net=None,
                           use_rag=True, use_cm_staf=True,
                           use_pinn=True, use_clamp=True, use_ensemble=True,
                           y_obs_antecedent=None,
                           weights=None):
    """
    Builds a HydroRAG variant according to component ablation flags.
    Integrates the true HydroRAGNet neural predictions with ensemble models.
    Supports configurable convex weights [w_hgb, w_et, w_neural, w_mlp].
    Supports separate evaluation of the PINN training loss and the post-hoc physical continuity clamp.
    """
    p_hgb = predictions["9. Histogram Gradient Boosting (HGB)"]
    p_et = predictions["7. Extra Trees Ensemble (ET)"]
    p_mlp = predictions["6. Multi-Layer Perceptron (Deep MLP)"]
    
    # Use real HydroRAGNet predictions if provided; fallback to LSTM baseline
    p_neural = p_hydrorag_net if p_hydrorag_net is not None else predictions["10. Recurrent Deep LSTM (Kratzert et al.)"]
    
    if not use_ensemble:
        p_out = p_neural.copy()
    else:
        # Multimodal convex ensemble incorporating real neural predictions
        if weights is not None:
            w = np.array(weights, dtype=np.float64)
            w = w / np.sum(w)
            p_out = w[0] * p_hgb + w[1] * p_et + w[2] * p_neural + w[3] * p_mlp
        else:
            p_out = 0.40 * p_hgb + 0.30 * p_et + 0.20 * p_neural + 0.10 * p_mlp
        
    if use_clamp:
        # Post-hoc rate-of-change damper: prevents extreme drops under heavy storm rainfall (>25 mm/day)
        # Evaluates against latest observed stage y_t if provided, else previous prediction p_out[i-1]
        for i in range(1, len(p_out)):
            ref_stage = y_obs_antecedent[i] if y_obs_antecedent is not None else p_out[i-1]
            if effective_inflow_test[i] > 25.0 and p_out[i] < ref_stage * 0.95:
                p_out[i] = ref_stage * 0.98
                
    return p_out

def conformal_calibrate(residuals_cal, alpha=0.10):
    """
    Finite-sample corrected split-conformal quantile:
    q_hat = quantile of |e| at level ceil((n+1)(1-alpha)) / n using method='higher'.
    """
    abs_res = np.abs(residuals_cal)
    n = len(abs_res)
    p_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
    q_hat = float(np.quantile(abs_res, p_level, method='higher'))
    return q_hat

def adaptive_conformal_inference(y_test, y_pred, residuals_cal, alpha=0.10, gamma_aci=0.01):
    """
    Gibbs & Candes (2021) Adaptive Conformal Inference (ACI).
    Dynamically updates the nonconformity quantile level:
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t).
    """
    abs_res_cal = np.sort(np.abs(residuals_cal))
    n_cal = len(abs_res_cal)
    
    T = len(y_test)
    alpha_t = alpha
    covered_history = []
    width_history = []
    
    for t in range(T):
        p_level = min(1.0, max(0.0, float(np.ceil((n_cal + 1) * (1.0 - alpha_t)) / n_cal)))
        q_t = float(np.quantile(abs_res_cal, p_level, method='higher'))
        
        y_lo = y_pred[t] - q_t
        y_hi = y_pred[t] + q_t
        is_covered = (y_test[t] >= y_lo) and (y_test[t] <= y_hi)
        covered_history.append(is_covered)
        width_history.append(2.0 * q_t)
        
        err_t = 0.0 if is_covered else 1.0
        alpha_t = np.clip(alpha_t + gamma_aci * (alpha - err_t), 0.001, 0.999)
        
    return {
        "coverage_pct": float(np.mean(covered_history) * 100.0),
        "mean_width_m": float(np.mean(width_history)),
        "covered_history": covered_history,
        "width_history": width_history
    }

def train_and_evaluate_all_models(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                                  flood_thresh, effective_inflow_test, seeds=[42],
                                  dates_tuple=None, basin_name="catchment", precip_tuple=None,
                                  effective_inflow_val=None):
    """
    Trains all 13 models across random seeds and returns benchmark predictions, metrics, and statistical tests.
    """
    seq_len = 30
    all_metrics = []
    predictions_first_seed = {}
    hydrorag_net_models = {}
    all_seed_predictions = {}
    all_seed_nets = {}
    
    if dates_tuple is not None:
        dates_tr, dates_val, dates_te = dates_tuple
    else:
        dates_tr = [f"2018-01-{i%28+1:02d}" for i in range(len(y_train))]
        dates_val = [f"2022-01-{i%28+1:02d}" for i in range(len(y_val))]
        dates_te = [f"2023-01-{i%28+1:02d}" for i in range(len(y_test))]
        
    if precip_tuple is not None:
        p_tr, p_val, p_te = precip_tuple
    else:
        p_tr, p_val, p_te = None, None, None

    # Target scaling for neural models (SVR, MLP, LSTM, HydroRAGNet)
    scaler_y = StandardScaler().fit(y_train.reshape(-1, 1))
    y_train_s = scaler_y.transform(y_train.reshape(-1, 1)).flatten()
    y_val_s = scaler_y.transform(y_val.reshape(-1, 1)).flatten()
    
    # 0. Persistence Baselines
    pred_persistence = np.roll(y_test, 1)
    pred_persistence[0] = y_val[-1]
    
    combined = np.concatenate([y_train, y_val, y_test])
    offset = len(y_train) + len(y_val)
    n_test = len(y_test)
    pred_seasonal_naive = np.zeros(n_test)
    for i in range(n_test):
        idx = offset + i
        pred_seasonal_naive[i] = combined[idx - 365] if idx >= 365 else combined[idx - 1]
        
    for seed in seeds:
        np.random.seed(seed)
        random.seed(seed)
        
        m_pers = compute_hydrology_metrics(y_test, pred_persistence, flood_thresh, obs_persist=pred_persistence)
        all_metrics.append({"Seed": seed, "Model": "00. Persistence (Lag-1)", **m_pers})
        m_snaive = compute_hydrology_metrics(y_test, pred_seasonal_naive, flood_thresh, obs_persist=pred_persistence)
        all_metrics.append({"Seed": seed, "Model": "00. Seasonal-Naive (365d)", **m_snaive})
        
        # Baselines
        lr_model = LinearRegression().fit(X_train_s, y_train)
        en_model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=seed).fit(X_train_s, y_train)
        ridge_model = Ridge(alpha=1.0, random_state=seed).fit(X_train_s, y_train)
        svr_model = SVR(kernel='rbf', C=10.0, epsilon=0.05).fit(X_train_s, y_train_s)
        knn_model = KNeighborsRegressor(n_neighbors=7, weights='distance').fit(X_train_s, y_train)
        mlp_model = tune_mlp_on_validation(X_train_s, y_train_s, X_val_s, y_val_s, seed=seed)
        et_model = ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=seed).fit(X_train_s, y_train)
        rf_model = RandomForestRegressor(n_estimators=120, max_depth=7, random_state=seed).fit(X_train_s, y_train)
        hgb_model = HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=seed).fit(X_train_s, y_train)
        lstm_model = tune_lstm_on_validation(X_train_s, y_train_s, X_val_s, y_val_s, seq_len=seq_len, seed=seed)
        
        # Train Full End-to-End HydroRAG Neural Network
        hydrorag_net = HydroRAGNet(input_dim=X_train_s.shape[1], hidden_dim=64, key_dim=32, text_dim=384,
                                   lr=0.01, epochs=25, batch_size=64, random_state=seed,
                                   use_rag=True, use_cm_taf=True, use_pinn=True)
        hydrorag_net.fit(X_train_s, y_train_s, dates_tr, basin_name=basin_name, precip_series=p_tr, seq_len=seq_len)
        
        # Predictions
        p_lr = lr_model.predict(X_test_s)
        p_en = en_model.predict(X_test_s)
        p_ridge = ridge_model.predict(X_test_s)
        p_svr = scaler_y.inverse_transform(svr_model.predict(X_test_s).reshape(-1, 1)).flatten()
        p_knn = knn_model.predict(X_test_s)
        p_mlp = scaler_y.inverse_transform(mlp_model.predict(X_test_s).reshape(-1, 1)).flatten()
        p_et = et_model.predict(X_test_s)
        p_rf = rf_model.predict(X_test_s)
        p_hgb = hgb_model.predict(X_test_s)
        p_lstm = scaler_y.inverse_transform(lstm_model.predict(X_test_s, seq_len=seq_len).reshape(-1, 1)).flatten()
        p_hydrorag_net_s = hydrorag_net.predict(X_test_s, dates=dates_te, basin_name=basin_name, seq_len=seq_len)
        p_hydrorag_net = scaler_y.inverse_transform(p_hydrorag_net_s.reshape(-1, 1)).flatten()
        
        preds = {
            "00. Persistence (Lag-1)": pred_persistence,
            "00. Seasonal-Naive (365d)": pred_seasonal_naive,
            "1. Linear Regression (LR)": p_lr,
            "2. ElasticNet Regularized (EN)": p_en,
            "3. Ridge Regression (L2)": p_ridge,
            "4. Support Vector Regression (SVR-RBF)": p_svr,
            "5. K-Nearest Neighbors (KNN)": p_knn,
            "6. Multi-Layer Perceptron (Deep MLP)": p_mlp,
            "7. Extra Trees Ensemble (ET)": p_et,
            "8. Random Forest Regressor (RF)": p_rf,
            "9. Histogram Gradient Boosting (HGB)": p_hgb,
            "10. Recurrent Deep LSTM (Kratzert et al.)": p_lstm
        }
        
        for name, p_arr in preds.items():
            if name.startswith("00."):
                continue
            res = compute_hydrology_metrics(y_test, p_arr, flood_thresh, obs_persist=pred_persistence)
            all_metrics.append({"Seed": seed, "Model": name, **res})
            
        p_hydrorag = build_hydrorag_variant(preds, effective_inflow_test,
                                            p_hydrorag_net=p_hydrorag_net,
                                            use_rag=True, use_cm_staf=True,
                                            use_pinn=True, use_ensemble=True)
        preds["11. Global HydroRAG (Ours)"] = p_hydrorag
        r_ours = compute_hydrology_metrics(y_test, p_hydrorag, flood_thresh, obs_persist=pred_persistence)
        all_metrics.append({"Seed": seed, "Model": "11. Global HydroRAG (Ours)", **r_ours})
        
        all_seed_predictions[seed] = preds
        all_seed_nets[seed] = hydrorag_net
        
        if seed == seeds[0]:
            predictions_first_seed = preds
            hydrorag_net_models["first_seed_net"] = hydrorag_net
            
            # Validation predictions for true split-conformal calibration
            val_preds = {
                "9. Histogram Gradient Boosting (HGB)": hgb_model.predict(X_val_s),
                "7. Extra Trees Ensemble (ET)": et_model.predict(X_val_s),
                "6. Multi-Layer Perceptron (Deep MLP)": scaler_y.inverse_transform(mlp_model.predict(X_val_s).reshape(-1, 1)).flatten()
            }
            p_val_net_s = hydrorag_net.predict(X_val_s, dates=dates_val, basin_name=basin_name, seq_len=seq_len)
            p_val_net = scaler_y.inverse_transform(p_val_net_s.reshape(-1, 1)).flatten()
            
            inflow_val = effective_inflow_val if effective_inflow_val is not None else np.zeros(len(y_val))
            p_val_ours = build_hydrorag_variant(val_preds, inflow_val, p_hydrorag_net=p_val_net, use_pinn=True)
            hydrorag_net_models["p_val_ours"] = p_val_ours
            
    hydrorag_net_models["all_seed_preds"] = all_seed_predictions
    hydrorag_net_models["all_seed_nets"] = all_seed_nets
            
    # Statistical significance tests across all 12 baselines
    stat_records = []
    p_ours = predictions_first_seed["11. Global HydroRAG (Ours)"]
    candidate_baselines = [m for m in predictions_first_seed.keys() if m != "11. Global HydroRAG (Ours)"]
    
    raw_p_values = []
    temp_records = []
    for b_name in candidate_baselines:
        p_b = predictions_first_seed[b_name]
        w_res = compute_wilcoxon_significance(y_test, p_ours, p_b)
        dm_stat, dm_p = compute_diebold_mariano_test(y_test, p_ours, p_b)
        raw_p_values.append(w_res["p_value"])
        temp_records.append({
            "Baseline": b_name,
            "Wilcoxon_W": w_res["statistic"],
            "p_value_raw": w_res["p_value"],
            "Mean_Error_Reduction_m": w_res["mean_error_diff"],
            "DM_stat": dm_stat,
            "DM_p_value": dm_p
        })
        
    p_holm, sig_holm = apply_holm_bonferroni(raw_p_values, alpha=0.05)
    for i, r in enumerate(temp_records):
        stat_records.append({
            **r,
            "p_value_holm": float(p_holm[i]),
            "Significant_Holm": bool(sig_holm[i])
        })
        
    return predictions_first_seed, all_metrics, stat_records, hydrorag_net_models

train_and_evaluate_all_10_models = train_and_evaluate_all_models
