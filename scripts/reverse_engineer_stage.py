"""
Empirical Reverse-Engineering of the HydroRAG Semi-Synthetic River Stage Series.
Analyzes:
1. Autoregressive structure (AR(1), AR(2), ACF, PACF)
2. Meteorological forcing weights (precip, temp, radiation, soil moisture)
3. Lookahead leakage test: correlation with FUTURE precipitation (t+1, t+2, ..., t+14)
4. Seasonality decomposition (Fourier annual harmonics)
5. Physical recession rate and hydrograph peaks
6. Rating relation Qt = 125 yt - 250 and negative discharge origins
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYDRO_DIR = os.path.join(BASE_DIR, "datasets", "hydrological")
METEO_DIR = os.path.join(BASE_DIR, "datasets", "meteorological")

CATCHMENTS = {
    "Ohio": {
        "hydro": "catchment_us_01_ohio_streamflow.csv",
        "meteo": "catchment_us_01_ohio_nasa_meteo.csv",
        "regime": "Humid Continental"
    },
    "Colorado": {
        "hydro": "catchment_us_02_colorado_streamflow.csv",
        "meteo": "catchment_us_02_colorado_nasa_meteo.csv",
        "regime": "Semi-Arid Alpine"
    },
    "Rhine": {
        "hydro": "catchment_eu_03_rhine_streamflow.csv",
        "meteo": "catchment_eu_03_rhine_nasa_meteo.csv",
        "regime": "Oceanic / Alpine"
    },
    "Brahmaputra": {
        "hydro": "catchment_asia_04_brahmaputra_streamflow.csv",
        "meteo": "catchment_asia_04_brahmaputra_nasa_meteo.csv",
        "regime": "Tropical Monsoonal"
    },
    "Parana": {
        "hydro": "catchment_latam_05_parana_streamflow.csv",
        "meteo": "catchment_latam_05_parana_nasa_meteo.csv",
        "regime": "Subtropical Humid"
    }
}

def analyze_catchment(name, info):
    print(f"\n{'='*75}\nANALYZING CATCHMENT: {name} ({info['regime']})\n{'='*75}")
    
    df_h = pd.read_csv(os.path.join(HYDRO_DIR, info["hydro"]))
    df_m = pd.read_csv(os.path.join(METEO_DIR, info["meteo"]))
    
    df_h["date"] = pd.to_datetime(df_h["date"])
    df_m["date"] = pd.to_datetime(df_m["date"])
    
    df = pd.merge(df_h, df_m, on="date").sort_values("date").reset_index(drop=True)
    stage = df["stage_meters"].values
    precip = df["precipitation_mm"].values
    temp = df["temp_mean_c"].values
    doy = df["date"].dt.dayofyear.values
    
    # 1. Basic Stats
    print(f"Records: {len(df)}")
    print(f"Stage min={stage.min():.4f}, mean={stage.mean():.4f}, median={np.median(stage):.4f}, max={stage.max():.4f}, std={stage.std():.4f}")
    
    # 2. Check relationship with discharge
    q = df["discharge_m3s"].values
    # Check linear formula: q_pred = 125 * stage - 250
    q_formula = 125.0 * stage - 250.0
    diff = np.abs(q - q_formula)
    max_diff = diff.max()
    neg_q_count = (q < 0).sum()
    print(f"Discharge relation Qt = 125*yt - 250: Max Diff = {max_diff:.8e}")
    print(f"Negative discharge values: {neg_q_count} records (Min Q = {q.min():.4f} m^3/s)")
    if neg_q_count > 0:
        neg_stages = stage[q < 0]
        print(f"  Stage values producing negative Q: min={neg_stages.min():.4f}, max={neg_stages.max():.4f} (< 2.0m)")

    # 3. Autoregressive structure (ACF lags 1 to 14)
    acf = [np.corrcoef(stage[:-k], stage[k:])[0, 1] for k in range(1, 15)]
    print(f"Autocorrelation (lags 1-5): {[round(x, 4) for x in acf[:5]]}")
    print(f"Autocorrelation (lags 7, 14): lag 7={acf[6]:.4f}, lag 14={acf[13]:.4f}")
    
    # AR(1) and AR(2) fit
    y = stage[2:]
    X_ar1 = np.column_stack([np.ones(len(stage)-2), stage[1:-1]])
    coeff_ar1, _, _, _ = np.linalg.lstsq(X_ar1, y, rcond=None)
    X_ar2 = np.column_stack([np.ones(len(stage)-2), stage[1:-1], stage[:-2]])
    coeff_ar2, _, _, _ = np.linalg.lstsq(X_ar2, y, rcond=None)
    print(f"AR(1) fit: y_t = {coeff_ar1[0]:.4f} + {coeff_ar1[1]:.4f} * y_{{t-1}} (Persistence = {coeff_ar1[1]:.4f})")
    print(f"AR(2) fit: y_t = {coeff_ar2[0]:.4f} + {coeff_ar2[1]:.4f} * y_{{t-1}} + {coeff_ar2[2]:.4f} * y_{{t-2}}")

    # 4. Lookahead Leakage Test: Cross-correlation with Precipitation (-14 to +14 days)
    print("\n--- Lookahead Leakage Diagnostic (Cross-Correlation with Precipitation) ---")
    lead_lag_corrs = {}
    for lag in range(-7, 8):
        # lag > 0: precipitation leads stage (past precip predicts future stage - physical)
        # lag < 0: precipitation lags stage (stage correlates with future precip - LEAKAGE!)
        if lag > 0:
            c = np.corrcoef(precip[:-lag], stage[lag:])[0, 1]
        elif lag < 0:
            abs_lag = abs(lag)
            c = np.corrcoef(precip[abs_lag:], stage[:-abs_lag])[0, 1]
        else:
            c = np.corrcoef(precip, stage)[0, 1]
        lead_lag_corrs[lag] = c
    
    print("Precipitation Lead/Lag Correlation with Stage:")
    for lag in range(-7, 8):
        prefix = "FUTURE (LEAKAGE?)" if lag < 0 else ("SAME DAY" if lag == 0 else "PAST (PHYSICAL)")
        print(f"  P(t{'+' if lag<0 else '-'}{abs(lag)}d) vs Stage(t) [{prefix:18s}]: r = {lead_lag_corrs[lag]:+.4f}")

    # Check centered smoothing: corr with 3d and 7d centered rolling precip
    precip_series = pd.Series(precip)
    precip_centered_3d = precip_series.rolling(3, center=True).mean()
    precip_centered_7d = precip_series.rolling(7, center=True).mean()
    precip_causal_3d = precip_series.rolling(3).mean()
    precip_causal_7d = precip_series.rolling(7).mean()
    
    valid_c3 = ~precip_centered_3d.isna()
    corr_c3 = np.corrcoef(precip_centered_3d[valid_c3], stage[valid_c3])[0, 1]
    corr_p3 = np.corrcoef(precip_causal_3d.fillna(0), stage)[0, 1]
    print(f"Corr with 3-day Causal Precip: r = {corr_p3:+.4f} | Corr with 3-day Centered Precip: r = {corr_c3:+.4f}")

    # 5. Seasonality Decomposition (Fourier harmonics)
    sin1 = np.sin(2 * np.pi * doy / 365.25)
    cos1 = np.cos(2 * np.pi * doy / 365.25)
    sin2 = np.sin(4 * np.pi * doy / 365.25)
    cos2 = np.cos(4 * np.pi * doy / 365.25)
    
    X_season = np.column_stack([np.ones(len(stage)), sin1, cos1, sin2, cos2])
    coeff_season, _, _, _ = np.linalg.lstsq(X_season, stage, rcond=None)
    pred_season = X_season @ coeff_season
    r2_season = 1.0 - np.var(stage - pred_season) / np.var(stage)
    amp_annual = np.sqrt(coeff_season[1]**2 + coeff_season[2]**2)
    phase_doy = (np.arctan2(coeff_season[2], coeff_season[1]) * 365.25 / (2 * np.pi)) % 365.25
    print(f"\nSeasonality Model: Mean={coeff_season[0]:.4f}m, Annual Amplitude={amp_annual:.4f}m, Peak DOY={phase_doy:.1f}, R^2={r2_season:.4f}")

    # 6. Full Physical State-Space Linear Regression
    # y_t = c0 + c1 * y_{t-1} + c2 * P_t + c3 * P_{cum3d} + c4 * T_t + c5 * sin(doy) + c6 * cos(doy)
    p_cum3d = precip_series.rolling(3).sum().fillna(0).values
    p_cum7d = precip_series.rolling(7).sum().fillna(0).values
    X_phys = np.column_stack([
        np.ones(len(stage)-1),
        stage[:-1],                 # AR(1)
        precip[1:],                 # P(t)
        p_cum3d[1:],                # P_cum3d
        p_cum7d[1:],                # P_cum7d
        temp[1:],                   # Temp(t)
        sin1[1:],                   # Seasonality sin
        cos1[1:]                    # Seasonality cos
    ])
    y_phys = stage[1:]
    coeff_phys, _, _, _ = np.linalg.lstsq(X_phys, y_phys, rcond=None)
    pred_phys = X_phys @ coeff_phys
    resid = y_phys - pred_phys
    r2_phys = 1.0 - np.var(resid) / np.var(y_phys)
    print(f"\nFull Physical-AR Regression R^2 = {r2_phys:.6f}")
    print(f"  Coefficients: Intercept={coeff_phys[0]:.6f}, y(t-1)={coeff_phys[1]:.6f}, P(t)={coeff_phys[2]:.6f}, P_cum3d={coeff_phys[3]:.6f}, P_cum7d={coeff_phys[4]:.6f}, T(t)={coeff_phys[5]:.6f}, sin={coeff_phys[6]:.6f}, cos={coeff_phys[7]:.6f}")
    print(f"  Residual stats: mean={resid.mean():.6e}, std={resid.std():.6f}, skew={stats.skew(resid):.4f}, kurt={stats.kurtosis(resid):.4f}")

    # 7. Physical Recession Rate k
    # During dry periods (P=0 for >= 5 consecutive days): y_t = y_{t-1} * exp(-k)
    dry_mask = (precip_series.rolling(5).sum() == 0).values
    if dry_mask.sum() > 20:
        ratio = stage[1:][dry_mask[1:]] / (stage[:-1][dry_mask[1:]] + 1e-6)
        valid_ratio = ratio[(ratio > 0.8) & (ratio < 1.05)]
        k_recession = -np.log(valid_ratio.mean())
        print(f"Dry-period Recession factor (y_t / y_{{t-1}}): {valid_ratio.mean():.4f} (Recession k = {k_recession:.4f} day^-1)")
    else:
        k_recession = np.nan
        print("Insufficient extended dry periods to calculate recession rate.")

    return {
        "catchment": name,
        "regime": info["regime"],
        "mean_stage": float(stage.mean()),
        "std_stage": float(stage.std()),
        "min_stage": float(stage.min()),
        "max_stage": float(stage.max()),
        "neg_q_count": int(neg_q_count),
        "ar1_persistence": float(coeff_ar1[1]),
        "ar2_y1": float(coeff_ar2[1]),
        "ar2_y2": float(coeff_ar2[2]),
        "seasonal_amplitude": float(amp_annual),
        "seasonal_peak_doy": float(phase_doy),
        "seasonal_r2": float(r2_season),
        "phys_r2": float(r2_phys),
        "resid_std": float(resid.std()),
        "resid_skew": float(stats.skew(resid)),
        "resid_kurt": float(stats.kurtosis(resid)),
        "lookahead_corrs": {int(k): float(v) for k, v in lead_lag_corrs.items()},
        "dry_recession_k": float(k_recession) if not np.isnan(k_recession) else None
    }

def main():
    results = {}
    for name, info in CATCHMENTS.items():
        results[name] = analyze_catchment(name, info)
        
    out_json = os.path.join(BASE_DIR, "docs", "STAGE_GENERATOR_REVERSE_ENGINEERING.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Reverse Engineering Specification: {out_json}")

if __name__ == "__main__":
    main()
