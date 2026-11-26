"""
===============================================================================
HydroRAG v9: Feature Engineering & Preprocessing Pipeline
===============================================================================
Calculates domain-engineered hydrological and meteorological features with:
  1. Strict causal antecedent rolling windows (no centered filters).
  2. Strictly positive lags (k in [1, 2, 3, 7, 14] days) with zero lookahead.
  3. Correct 24-h, 48-h, 72-h forward target alignment (t+1, t+2, t+3).
  4. Flood threshold calculation strictly on historical baseline (first 70%) to
     eliminate threshold calibration leakage.
  5. Accurate hydrological formulation: simplified empirical radiation-temperature
     PET proxy (not full Hargreaves-Samani), antecedent precipitation index (API),
     effective inflow, baseflow proxy, wetness deficit, and flow variability.
  6. Support for both:
     - schema='benchmark' (Schema A: 36 predictors, matching Table 6 master models)
     - schema='hydrological' (Schema B: 36 predictors, matching Table 4 catchment memory)
===============================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

BENCHMARK_PREDICTOR_COLS = [
    'precipitation_mm', 'temp_mean_c', 'dewpoint_c', 'relative_humidity_pct',
    'solar_radiation_mj', 'wind_speed_ms', 'stage_meters', 'discharge_m3s',
    'soil_moisture_index', 'precip_cum_3d', 'precip_cum_7d', 'precip_cum_14d',
    'precip_cum_30d', 'api_soil_wetness', 'pet_proxy', 'effective_inflow',
    'stage_lag_1d', 'precip_lag_1d', 'discharge_lag_1d',
    'stage_lag_2d', 'precip_lag_2d', 'discharge_lag_2d',
    'stage_lag_3d', 'precip_lag_3d', 'discharge_lag_3d',
    'stage_lag_7d', 'precip_lag_7d', 'discharge_lag_7d',
    'stage_lag_14d', 'precip_lag_14d', 'discharge_lag_14d',
    'stage_delta_1d', 'stage_delta_3d', 'stage_accel_1d',
    'sin_doy', 'cos_doy'
]

HYDROLOGICAL_PREDICTOR_COLS = [
    'precipitation_mm', 'temp_mean_c', 'solar_radiation_mj',
    'stage_meters', 'discharge_m3s',
    'precip_cum_3d', 'precip_cum_7d', 'precip_cum_14d', 'precip_cum_30d',
    'api_soil_wetness', 'pet_proxy', 'effective_inflow',
    'stage_lag_1d', 'precip_lag_1d', 'discharge_lag_1d',
    'stage_lag_2d', 'precip_lag_2d', 'discharge_lag_2d',
    'stage_lag_3d', 'precip_lag_3d', 'discharge_lag_3d',
    'stage_lag_7d', 'precip_lag_7d', 'discharge_lag_7d',
    'stage_lag_14d', 'precip_lag_14d', 'discharge_lag_14d',
    'stage_delta_1d', 'stage_delta_3d', 'stage_accel_1d',
    'sin_doy', 'cos_doy',
    'temp_trend_3d', 'baseflow_proxy', 'wetness_deficit', 'flow_variability_cv'
]

TARGET_COLS = [
    'target_stage_t24h', 'target_stage_t48h', 'target_stage_t72h', 'target_flood_binary'
]

def calculate_base_features(df_raw):
    """
    Computes all intermediate continuous hydro-meteorological features
    with strictly causal rolling statistics and no centered windows.
    """
    df = df_raw.copy().sort_index()

    # 1. Multi-scale Cumulative Precipitation (Causal: t-k to t)
    p = df['precipitation_mm']
    df['precip_cum_3d'] = p.rolling(3, min_periods=1).sum()
    df['precip_cum_7d'] = p.rolling(7, min_periods=1).sum()
    df['precip_cum_14d'] = p.rolling(14, min_periods=1).sum()
    df['precip_cum_30d'] = p.rolling(30, min_periods=1).sum()

    # 2. Antecedent Precipitation Index (API) - Recursive decay
    p_arr = p.to_numpy()
    api = np.zeros(len(p_arr), dtype=np.float64)
    for i in range(1, len(p_arr)):
        api[i] = 0.90 * api[i-1] + p_arr[i]
    df['api_soil_wetness'] = api

    # 3. Simplified Empirical Radiation-Temperature PET Proxy
    # Note: Not full Hargreaves-Samani (which requires extraterrestrial radiation Ra
    # and diurnal temperature range sqrt(Tmax - Tmin)).
    t_mean = df['temp_mean_c']
    rad = df['solar_radiation_mj'] if 'solar_radiation_mj' in df.columns else t_mean * 1.5
    df['pet_proxy'] = np.maximum(0.0, 0.0023 * (t_mean + 17.8) * np.sqrt(np.maximum(0.1, rad)))
    df['effective_inflow'] = df['precipitation_mm'] - df['pet_proxy']

    # 4. Autoregressive Lags (Strictly k >= 1 past days)
    for lag in [1, 2, 3, 7, 14]:
        df[f'stage_lag_{lag}d'] = df['stage_meters'].shift(lag)
        df[f'precip_lag_{lag}d'] = df['precipitation_mm'].shift(lag)
        df[f'discharge_lag_{lag}d'] = df['discharge_m3s'].shift(lag)

    # 5. Differential Kinematics (Velocity and Acceleration)
    df['stage_delta_1d'] = df['stage_meters'] - df['stage_lag_1d']
    df['stage_delta_3d'] = df['stage_meters'] - df['stage_lag_3d']
    df['stage_accel_1d'] = df['stage_delta_1d'] - df['stage_delta_1d'].shift(1)

    # 6. Cyclical Day-of-Year Seasonality
    doy = pd.to_datetime(df.index).day_of_year
    df['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25)
    df['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25)

    # 7. Catchment Memory & Baseflow Proxies (Schema B features)
    df['temp_trend_3d'] = df['temp_mean_c'].rolling(3, min_periods=1).mean()
    df['baseflow_proxy'] = df['stage_meters'].rolling(7, min_periods=1).min()
    stage_30d_max = df['stage_meters'].rolling(30, min_periods=1).max()
    df['wetness_deficit'] = np.maximum(0.0, stage_30d_max - df['stage_meters'])
    
    rolling_std = df['discharge_m3s'].rolling(7, min_periods=2).std().fillna(0.0)
    rolling_mean = df['discharge_m3s'].rolling(7, min_periods=1).mean().abs()
    df['flow_variability_cv'] = rolling_std / (rolling_mean + 1e-6)

    # 8. Forecast Targets (Strictly t+h future lead times)
    df['target_stage_t24h'] = df['stage_meters'].shift(-1)
    df['target_stage_t48h'] = df['stage_meters'].shift(-2)
    df['target_stage_t72h'] = df['stage_meters'].shift(-3)

    return df

def engineer_basin_features(df_meteo, df_hydro, basin_id="general", schema="benchmark"):
    """
    Engineers a standardized 36-feature matrix from raw meteorology and hydrology.

    Args:
        df_meteo: DataFrame with precipitation, temperature, radiation, etc.
        df_hydro: DataFrame with stage_meters, discharge_m3s, soil_moisture_index.
        basin_id: Catchment identifier.
        schema: 'benchmark' (Schema A: 36 feats matching master results) or
                'hydrological' (Schema B: 36 feats with catchment memory).

    Returns:
        df: Clean DataFrame with exactly 36 predictors + 4 targets, zero NaNs.
        flood_thresh: Historical training baseline 85th percentile threshold.
    """
    # Align on date index
    if 'date' in df_meteo.columns:
        df_meteo = df_meteo.set_index('date')
    if 'date' in df_hydro.columns:
        df_hydro = df_hydro.set_index('date')

    df_raw = df_meteo.join(df_hydro, how='inner').sort_index()

    # Calculate all base features
    df = calculate_base_features(df_raw)

    # Drop burn-in (first 14 days) and trailing target lead times (last 3 days)
    df = df.dropna()

    # Strict Zero-Leakage: Compute 85th-percentile flood threshold strictly on
    # historical training partition (first 70%) to prevent calibration leakage.
    n_train_baseline = int(len(df) * 0.70)
    flood_thresh = float(df['target_stage_t24h'].iloc[:n_train_baseline].quantile(0.85))
    df['target_flood_binary'] = (df['target_stage_t24h'] > flood_thresh).astype(int)

    # Select columns according to requested schema
    if schema in ['benchmark', 'schema_a']:
        selected_cols = BENCHMARK_PREDICTOR_COLS + TARGET_COLS
    elif schema in ['hydrological', 'schema_b']:
        selected_cols = HYDROLOGICAL_PREDICTOR_COLS + TARGET_COLS
    elif schema in ['all', 'superset']:
        all_predictors = list(dict.fromkeys(BENCHMARK_PREDICTOR_COLS + HYDROLOGICAL_PREDICTOR_COLS))
        selected_cols = all_predictors + TARGET_COLS
    else:
        raise ValueError(f"Unknown schema: {schema}. Choose 'benchmark', 'hydrological', or 'all'.")

    df_out = df[selected_cols].copy()
    return df_out, flood_thresh

def split_and_scale_data(df, lookback=30, return_dates=False):
    """
    Strict chronological 70/15/15 train/val/test split with zero leakage.
    Scaler is fitted exclusively on the training partition (first 70%).
    """
    feat_cols = [c for c in df.columns if not c.startswith('target_') and c != 'date']
    X = df[feat_cols].values
    y = df['target_stage_t24h'].values
    
    dates = df.index.values if not isinstance(df.index, pd.RangeIndex) else np.arange(len(df))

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
