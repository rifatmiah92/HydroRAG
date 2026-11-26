"""
Module: Feature Engineering & Data Preparation
Calculates 36 hydrological and meteorological features with zero data leakage.
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

def engineer_basin_features(df_meteo, df_hydro, basin_id):
    """
    Calculates 36 domain-specific hydrological and meteorological features.
    
    Inputs:
      df_meteo: Daily meteorological telemetry (precipitation, temperature, solar radiation).
      df_hydro: Daily hydrological telemetry (target stage_meters and auxiliary discharge_m3s).
      basin_id: Unique catchment identifier.
      
    Zero-data-leakage guarantee:
      - All autoregressive lags and rolling statistics use only past observations (shift >= 0).
      - No future backward filling: raw observations contain 0 nulls across the study period.
      - Target is strictly 24-h ahead stage: target_stage_t24h = stage_meters(t+1).
      - Flood danger threshold is computed strictly from the first 70% historical baseline.
    """
    df = df_meteo.join(df_hydro, how='inner').sort_index()
    # Verified: 0 missing values in raw records across all 5 basins; no lookahead bfill needed.
    
    # 1. Multi-scale Cumulative Precipitation
    p = df['precipitation_mm']
    df['precip_cum_3d'] = p.rolling(3, min_periods=1).sum()
    df['precip_cum_7d'] = p.rolling(7, min_periods=1).sum()
    df['precip_cum_14d'] = p.rolling(14, min_periods=1).sum()
    df['precip_cum_30d'] = p.rolling(30, min_periods=1).sum()
    
    # 2. Antecedent Precipitation Index (API)
    p_arr = p.to_numpy()
    api = np.zeros(len(p_arr))
    for i in range(1, len(p_arr)):
        api[i] = 0.90 * api[i-1] + p_arr[i]
    df['api_soil_wetness'] = api
    
    # 3. Potential Evapotranspiration (PET)
    t_mean = df['temp_mean_c']
    rad = df['solar_radiation_mj'] if 'solar_radiation_mj' in df.columns else df['temp_mean_c'] * 1.5
    df['pet_proxy'] = np.maximum(0.0, 0.0023 * (t_mean + 17.8) * np.sqrt(np.maximum(0.1, rad)))
    df['effective_inflow'] = df['precipitation_mm'] - df['pet_proxy']
    
    # 4. Autoregressive Historical Lags
    for lag in [1, 2, 3, 7, 14]:
        df[f'stage_lag_{lag}d'] = df['stage_meters'].shift(lag)
        df[f'precip_lag_{lag}d'] = df['precipitation_mm'].shift(lag)
        df[f'discharge_lag_{lag}d'] = df['discharge_m3s'].shift(lag)
        
    # 5. Differential Dynamics (Velocity & Acceleration)
    df['stage_delta_1d'] = df['stage_meters'] - df['stage_lag_1d']
    df['stage_delta_3d'] = df['stage_meters'] - df['stage_lag_3d']
    df['stage_accel_1d'] = df['stage_delta_1d'] - df['stage_delta_1d'].shift(1)
    
    # 6. Cyclical Seasonality Encoding
    doy = df.index.dayofyear
    df['sin_doy'] = np.sin(2 * np.pi * doy / 365.25)
    df['cos_doy'] = np.cos(2 * np.pi * doy / 365.25)
    
    # 7. Additional Hydrological Indices (to complete 36-feature set)
    # 7a. Temperature Trend (3-day rolling mean — proxy for snowmelt onset)
    df['temp_trend_3d'] = df['temp_mean_c'].rolling(3, min_periods=1).mean()
    # 7b. Baseflow Index Proxy (slow recession component via 7-day minimum)
    df['baseflow_proxy'] = df['stage_meters'].rolling(7, min_periods=1).min()
    # 7c. Wetness Deficit Ratio (how far current stage is from 30-day max)
    stage_30d_max = df['stage_meters'].rolling(30, min_periods=1).max()
    df['wetness_deficit'] = np.maximum(0.0, stage_30d_max - df['stage_meters'])
    # 7d. Streamflow Variability Index (7-day rolling coefficient of variation)
    rolling_std  = df['discharge_m3s'].rolling(7, min_periods=2).std().fillna(0)
    rolling_mean = df['discharge_m3s'].rolling(7, min_periods=1).mean().abs()
    df['flow_variability_cv'] = rolling_std / (rolling_mean + 1e-6)
    
    # 8. Targets
    df['target_stage_t24h'] = df['stage_meters'].shift(-1)
    df.dropna(inplace=True)
    # Strict zero-leakage: compute flood danger threshold exclusively on historical training baseline (first 70%)
    n_train_baseline = int(len(df) * 0.70)
    flood_thresh = float(df['stage_meters'].iloc[:n_train_baseline].quantile(0.85))
    
    return df, flood_thresh

def split_and_scale_data(df, lookback=30, return_dates=False):
    """
    Strict chronological 70/15/15 train/val/test split with zero leakage.
    Scaler is fitted exclusively on the training partition (first 70%).
    """
    feat_cols = [c for c in df.columns if not c.startswith('target_')]
    X = df[feat_cols].values
    y = df['target_stage_t24h'].values
    dates = df.index.strftime('%Y-%m-%d').values
    
    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    
    dates_train = dates[:n_train]
    dates_val = dates[n_train:n_train+n_val]
    dates_test = dates[n_train+n_val:]
    
    # Scaler fit strictly on training set only
    scaler_X = RobustScaler().fit(X_train)
    X_train_s = scaler_X.transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_test_s = scaler_X.transform(X_test)
    
    if return_dates:
        return X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, feat_cols, (dates_train, dates_val, dates_test)
    return X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, feat_cols
