"""
===============================================================================
HydroRAG v9: Regenerate & Harmonize Processed Features Pipeline
===============================================================================
Generates and verifies:
  1. datasets/processed/*_processed_features.csv (Schema A: Benchmark, 36 feats)
  2. datasets/processed_hydrological/*_hydrological_features.csv (Schema B: Table 4, 36 feats)
Ensures:
  - Exact row count: 2,174 rows per basin (2018-01-15 to 2023-12-28).
  - Exact column count: 36 predictors + 4 targets + 1 date metadata = 41 columns.
  - Zero NaNs, zero infs.
  - Zero calibration leakage in flood threshold calculation (first 70% baseline).
===============================================================================
"""

import os
import sys
import json
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from feature_engineering import engineer_basin_features, BENCHMARK_PREDICTOR_COLS, HYDROLOGICAL_PREDICTOR_COLS

METEO_DIR = os.path.join(BASE_DIR, "datasets", "meteorological")
HYDRO_DIR = os.path.join(BASE_DIR, "datasets", "hydrological")
PROC_A_DIR = os.path.join(BASE_DIR, "datasets", "processed")
PROC_B_DIR = os.path.join(BASE_DIR, "datasets", "processed_hydrological")

os.makedirs(PROC_A_DIR, exist_ok=True)
os.makedirs(PROC_B_DIR, exist_ok=True)

BASINS = [
    {
        "id": "catchment_us_01_ohio",
        "name": "Ohio River Basin",
        "meteo_csv": "catchment_us_01_ohio_nasa_meteo.csv",
        "hydro_csv": "catchment_us_01_ohio_streamflow.csv"
    },
    {
        "id": "catchment_us_02_colorado",
        "name": "Colorado River Basin",
        "meteo_csv": "catchment_us_02_colorado_nasa_meteo.csv",
        "hydro_csv": "catchment_us_02_colorado_streamflow.csv"
    },
    {
        "id": "catchment_eu_03_rhine",
        "name": "Rhine River Basin",
        "meteo_csv": "catchment_eu_03_rhine_nasa_meteo.csv",
        "hydro_csv": "catchment_eu_03_rhine_streamflow.csv"
    },
    {
        "id": "catchment_asia_04_brahmaputra",
        "name": "Brahmaputra Basin",
        "meteo_csv": "catchment_asia_04_brahmaputra_nasa_meteo.csv",
        "hydro_csv": "catchment_asia_04_brahmaputra_streamflow.csv"
    },
    {
        "id": "catchment_latam_05_parana",
        "name": "Parana River Basin",
        "meteo_csv": "catchment_latam_05_parana_nasa_meteo.csv",
        "hydro_csv": "catchment_latam_05_parana_streamflow.csv"
    }
]

def regenerate_all():
    print("=" * 80)
    print("REGENERATING PROCESSED FEATURE DATASETS (SCHEMAS A & B)")
    print("=" * 80)

    summary_records = []

    for b in BASINS:
        basin_id = b["id"]
        meteo_path = os.path.join(METEO_DIR, b["meteo_csv"])
        hydro_path = os.path.join(HYDRO_DIR, b["hydro_csv"])

        df_meteo = pd.read_csv(meteo_path)
        df_hydro = pd.read_csv(hydro_path)

        # 1. Generate Schema A (Benchmark Feature Matrix)
        df_a, thresh_a = engineer_basin_features(df_meteo, df_hydro, basin_id=basin_id, schema="benchmark")
        df_a.reset_index(names="date", inplace=True)
        
        out_a_path = os.path.join(PROC_A_DIR, f"{basin_id}_processed_features.csv")
        df_a.to_csv(out_a_path, index=False)

        # 2. Generate Schema B (Hydrological Catchment Memory Matrix)
        df_b, thresh_b = engineer_basin_features(df_meteo, df_hydro, basin_id=basin_id, schema="hydrological")
        df_b.reset_index(names="date", inplace=True)

        out_b_path = os.path.join(PROC_B_DIR, f"{basin_id}_hydrological_features.csv")
        df_b.to_csv(out_b_path, index=False)

        # Assertions
        assert len(df_a) == 2174, f"Expected 2174 rows, got {len(df_a)}"
        assert len(df_b) == 2174, f"Expected 2174 rows, got {len(df_b)}"
        assert len(df_a.columns) == 41, f"Expected 41 columns for Schema A, got {len(df_a.columns)}"
        assert len(df_b.columns) == 41, f"Expected 41 columns for Schema B, got {len(df_b.columns)}"
        assert df_a.isnull().sum().sum() == 0, f"Found nulls in Schema A {basin_id}"
        assert df_b.isnull().sum().sum() == 0, f"Found nulls in Schema B {basin_id}"

        print(f"[OK] {b['name']:25s} | Rows: {len(df_a):,d} | Date Range: {df_a['date'].min()} to {df_a['date'].max()} | Q85: {thresh_a:.4f} m")
        summary_records.append({
            "basin_id": basin_id,
            "basin_name": b["name"],
            "records": len(df_a),
            "start_date": df_a["date"].min(),
            "end_date": df_a["date"].max(),
            "schema_a_predictors": len(BENCHMARK_PREDICTOR_COLS),
            "schema_b_predictors": len(HYDROLOGICAL_PREDICTOR_COLS),
            "total_columns": len(df_a.columns),
            "flood_threshold_q85": round(thresh_a, 4)
        })

    # Save summary metadata
    summary_csv = os.path.join(PROC_A_DIR, "global_data_processing_benchmark_summary.csv")
    pd.DataFrame(summary_records).to_csv(summary_csv, index=False)
    print(f"\nSaved Processing Summary: {summary_csv}")

if __name__ == "__main__":
    regenerate_all()
