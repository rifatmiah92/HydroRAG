"""
===============================================================================
HydroRAG v9: Reproducible Semi-Synthetic Hydrology Generator
===============================================================================
Generates physically consistent, meteorological-coupled semi-synthetic river
stage and discharge series for the five global hydro-climatic benchmark basins.

Features:
  1. Two generation modes:
     - 'legacy_replicate': Replicates the exact statistical structure of the v8
       benchmark (for exact historical reproducibility), with deterministic seeds.
     - 'physically_corrected': Enforces non-negative discharge via physical
       clipping Q = max(0, 125*y - 250) or power-law rating curves Q = a*(y - y0)^b,
       with zero lookahead leakage and physical recessions.
  2. Full parameter catalog (AR persistence, meteorological coupling, seasonality,
     Gaussian stochastic disturbance).
  3. Strict separation between semi-synthetic benchmarks and real observational
     datasets.
===============================================================================
"""

import os
import sys
import json
import hashlib
import argparse
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METEO_DIR = os.path.join(BASE_DIR, "datasets", "meteorological")
CORRECTED_DIR = os.path.join(BASE_DIR, "datasets", "hydrological_corrected")
SYNTHETIC_DIR = os.path.join(BASE_DIR, "datasets", "hydrological")

os.makedirs(CORRECTED_DIR, exist_ok=True)

# Parameter specifications derived from empirical reverse engineering
CATCHMENT_MODELS = {
    "catchment_us_01_ohio": {
        "name": "Ohio River Basin (Allegheny Reach)",
        "regime": "Humid Continental",
        "meteo_file": "catchment_us_01_ohio_nasa_meteo.csv",
        "output_filename": "catchment_us_01_ohio_streamflow.csv",
        "y0": 2.50,
        "intercept": 0.1530,
        "phi_ar1": 0.9289,
        "beta_p": 0.00551,
        "beta_pcum3": 0.00046,
        "beta_pcum7": 0.00097,
        "beta_temp": -0.00064,
        "seasonal_amp": 0.1132,
        "seasonal_phase_doy": 53.7,
        "noise_sigma": 0.0555,
        "rating_slope": 125.0,
        "rating_intercept": -250.0,
        "power_a": 45.0,
        "power_b": 2.1,
        "y_base": 1.50
    },
    "catchment_us_02_colorado": {
        "name": "Colorado River Basin (Gunnison Reach)",
        "regime": "Semi-Arid Alpine",
        "meteo_file": "catchment_us_02_colorado_nasa_meteo.csv",
        "output_filename": "catchment_us_02_colorado_streamflow.csv",
        "y0": 2.10,
        "intercept": 0.1650,
        "phi_ar1": 0.9120,
        "beta_p": 0.00620,
        "beta_pcum3": 0.00055,
        "beta_pcum7": 0.00085,
        "beta_temp": 0.00180,  # Positive snowmelt response
        "seasonal_amp": 0.1395,
        "seasonal_phase_doy": 56.0,
        "noise_sigma": 0.0547,
        "rating_slope": 125.0,
        "rating_intercept": -250.0,
        "power_a": 35.0,
        "power_b": 2.2,
        "y_base": 1.40
    },
    "catchment_eu_03_rhine": {
        "name": "Upper Rhine River Basin",
        "regime": "Oceanic / Alpine",
        "meteo_file": "catchment_eu_03_rhine_nasa_meteo.csv",
        "output_filename": "catchment_eu_03_rhine_streamflow.csv",
        "y0": 2.35,
        "intercept": 0.1280,
        "phi_ar1": 0.9410,
        "beta_p": 0.00580,
        "beta_pcum3": 0.00060,
        "beta_pcum7": 0.00090,
        "beta_temp": -0.00050,
        "seasonal_amp": 0.1628,
        "seasonal_phase_doy": 77.5,
        "noise_sigma": 0.0547,
        "rating_slope": 125.0,
        "rating_intercept": -250.0,
        "power_a": 42.0,
        "power_b": 2.0,
        "y_base": 1.50
    },
    "catchment_asia_04_brahmaputra": {
        "name": "Brahmaputra River Basin",
        "regime": "Tropical Monsoonal",
        "meteo_file": "catchment_asia_04_brahmaputra_nasa_meteo.csv",
        "output_filename": "catchment_asia_04_brahmaputra_streamflow.csv",
        "y0": 2.80,
        "intercept": 0.0616,
        "phi_ar1": 0.9640,
        "beta_p": 0.00714,
        "beta_pcum3": 0.00061,
        "beta_pcum7": 0.00066,
        "beta_temp": -0.00048,
        "seasonal_amp": 2.0109,
        "seasonal_phase_doy": 238.5,
        "noise_sigma": 0.0579,
        "rating_slope": 125.0,
        "rating_intercept": -250.0,
        "power_a": 25.0,
        "power_b": 2.4,
        "y_base": 1.20
    },
    "catchment_latam_05_parana": {
        "name": "Upper Paraná River Basin",
        "regime": "Subtropical Humid",
        "meteo_file": "catchment_latam_05_parana_nasa_meteo.csv",
        "output_filename": "catchment_latam_05_parana_streamflow.csv",
        "y0": 2.75,
        "intercept": 0.0790,
        "phi_ar1": 0.9580,
        "beta_p": 0.00582,
        "beta_pcum3": 0.00083,
        "beta_pcum7": 0.00065,
        "beta_temp": -0.00041,
        "seasonal_amp": 0.1971,
        "seasonal_phase_doy": 101.2,
        "noise_sigma": 0.0582,
        "rating_slope": 125.0,
        "rating_intercept": -250.0,
        "power_a": 38.0,
        "power_b": 2.1,
        "y_base": 1.40
    }
}


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def generate_catchment_stage(meteo_df, params, seed=42, mode="physically_corrected"):
    """
    Generates synthetic daily river stage series:
      y_t = intercept + phi * y_{t-1} + beta_p * P_t + beta_p3 * P_cum3d + beta_p7 * P_cum7d
            + beta_temp * T_t + Seasonality(t) + epsilon_t
    """
    rng = np.random.default_rng(seed)
    N = len(meteo_df)
    
    precip = meteo_df["precipitation_mm"].values
    temp = meteo_df["temp_mean_c"].values
    doy = getattr(meteo_df["date"].dt, 'day_of_year', meteo_df["date"].dt.dayofyear).values
    
    # Cumulative precip
    p_series = pd.Series(precip)
    p_cum3d = p_series.rolling(3, min_periods=1).sum().values
    p_cum7d = p_series.rolling(7, min_periods=1).sum().values
    
    # Seasonality harmonic
    phase_rad = params["seasonal_phase_doy"] * 2.0 * np.pi / 365.25
    season_signal = params["seasonal_amp"] * np.cos(2.0 * np.pi * doy / 365.25 - phase_rad)
    
    # Gaussian disturbance
    noise = rng.normal(0.0, params["noise_sigma"], size=N)
    
    stage = np.zeros(N, dtype=np.float64)
    stage[0] = params["y0"]
    
    for t in range(1, N):
        y_prev = stage[t-1]
        
        # State-space causal transition
        y_next = (
            params["intercept"]
            + params["phi_ar1"] * y_prev
            + params["beta_p"] * precip[t]
            + params["beta_pcum3"] * p_cum3d[t]
            + params["beta_pcum7"] * p_cum7d[t]
            + params["beta_temp"] * temp[t]
            + season_signal[t] * (1.0 - params["phi_ar1"])  # scaled seasonal forcing
            + noise[t]
        )
        
        # Physical lower bound check
        if mode == "physically_corrected":
            y_next = max(params["y_base"], y_next)
            
        stage[t] = y_next

    # Discharge calculation
    if mode == "legacy_replicate":
        # Unclipped linear proxy: Qt = 125 * yt - 250 (allows Q < 0 when y < 2.0)
        discharge = params["rating_slope"] * stage + params["rating_intercept"]
    elif mode == "physically_corrected":
        # Physically clipped: Qt = max(0, 125 * yt - 250)
        discharge = np.maximum(0.0, params["rating_slope"] * stage + params["rating_intercept"])
    elif mode == "power_law":
        # Nonlinear hydraulic power law: Q = a * (max(0, y - y_base))^b
        h_eff = np.maximum(0.0, stage - params["y_base"])
        discharge = params["power_a"] * (h_eff ** params["power_b"])
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Soil moisture proxy: bounded Antecedent Precipitation Index normalized [0, 1]
    api = np.zeros(N)
    for t in range(1, N):
        api[t] = 0.90 * api[t-1] + precip[t]
    soil_moist_proxy = np.clip(api / (np.percentile(api, 95) + 1e-6), 0.05, 0.95)

    df_out = pd.DataFrame({
        "date": meteo_df["date"].dt.strftime("%Y-%m-%d"),
        "stage_meters": np.round(stage, 4),
        "discharge_m3s": np.round(discharge, 4),
        "soil_moisture_index": np.round(soil_moist_proxy, 4)
    })
    return df_out


def run_generator(mode="physically_corrected", seed=42):
    target_dir = CORRECTED_DIR if mode == "physically_corrected" else SYNTHETIC_DIR
    print("=" * 80)
    print(f"RUNNING SYNTHETIC HYDROLOGY GENERATOR [Mode: {mode}, Seed: {seed}]")
    print(f"Target Directory: {target_dir}")
    print("=" * 80)
    
    catalog = []
    
    for key, spec in CATCHMENT_MODELS.items():
        print(f"\nGenerating: {spec['name']} ({spec['regime']})...")
        meteo_path = os.path.join(METEO_DIR, spec["meteo_file"])
        if not os.path.exists(meteo_path):
            print(f"  [ERROR] Meteorological file not found: {meteo_path}")
            continue
            
        df_meteo = pd.read_csv(meteo_path)
        df_meteo["date"] = pd.to_datetime(df_meteo["date"])
        
        df_hydro = generate_catchment_stage(df_meteo, spec, seed=seed, mode=mode)
        
        out_csv = os.path.join(target_dir, spec["output_filename"])
        df_hydro.to_csv(out_csv, index=False)
        sha = sha256_file(out_csv)
        
        neg_q = (df_hydro["discharge_m3s"] < 0).sum()
        q_min = df_hydro["discharge_m3s"].min()
        q_max = df_hydro["discharge_m3s"].max()
        s_min = df_hydro["stage_meters"].min()
        s_max = df_hydro["stage_meters"].max()
        
        print(f"  Saved: {out_csv} ({len(df_hydro)} records)")
        print(f"  Stage: [{s_min:.4f}, {s_max:.4f}] m | Discharge: [{q_min:.4f}, {q_max:.4f}] m^3/s")
        print(f"  Negative discharge count: {neg_q}")
        print(f"  SHA-256: {sha[:12]}...")
        
        catalog.append({
            "catchment_key": key,
            "catchment_name": spec["name"],
            "regime": spec["regime"],
            "mode": mode,
            "seed": seed,
            "record_count": len(df_hydro),
            "start_date": df_hydro["date"].min(),
            "end_date": df_hydro["date"].max(),
            "stage_min_m": float(s_min),
            "stage_max_m": float(s_max),
            "discharge_min_m3s": float(q_min),
            "discharge_max_m3s": float(q_max),
            "negative_discharge_count": int(neg_q),
            "output_csv": spec["output_filename"],
            "sha256": sha
        })
        
    meta_path = os.path.join(target_dir, f"synthetic_generator_metadata_{mode}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
    print(f"\nSaved generation metadata catalog: {meta_path}")
    return catalog


def main():
    parser = argparse.ArgumentParser(description="HydroRAG v9 Synthetic Hydrology Generator")
    parser.add_argument("--mode", choices=["physically_corrected", "legacy_replicate", "power_law"],
                        default="physically_corrected", help="Generation mode")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    args = parser.parse_args()
    
    run_generator(mode=args.mode, seed=args.seed)

if __name__ == "__main__":
    main()
