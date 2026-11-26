"""
TASK 6g: Real USGS Hydrometric Data Ingestion and Zero-Leakage Preprocessing
Downloads authentic observational stage and discharge records from USGS NWIS:
  1. USGS 03049500: Allegheny River at Natrona, PA (Ohio River Basin)
  2. USGS 09114500: Gunnison River near Gunnison, CO (Colorado River Basin)

Target Period: 2018-01-01 to 2023-12-31 (2,191 daily records)
Outputs streamflow CSVs in the exact format required by HydroRAG:
  Columns: date,stage_meters,discharge_m3s,soil_moisture_index
"""

import os
import sys
import json
import urllib.request
import urllib.error
import datetime
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------------
# 1. USGS STATIONS & METADATA
# -----------------------------------------------------------------------------
USGS_STATIONS = {
    "usgs_03049500_allegheny": {
        "site_id": "03049500",
        "station_name": "Allegheny River at Natrona, PA",
        "basin": "Ohio River Basin",
        "catchment_key": "catchment_us_01_ohio",
        "lat": 40.61528,
        "lon": -79.71861,
        "elevation_m": 228.0,
        "out_csv": "datasets/hydrological_real/catchment_us_01_ohio_usgs_real_streamflow.csv",
        "meteo_csv": "datasets/meteorological/catchment_us_01_ohio_nasa_meteo.csv",
    },
    "usgs_09114500_gunnison": {
        "site_id": "09114500",
        "station_name": "Gunnison River near Gunnison, CO",
        "basin": "Colorado River Basin",
        "catchment_key": "catchment_us_02_colorado",
        "lat": 38.54194,
        "lon": -106.94977,
        "elevation_m": 2320.0,
        "out_csv": "datasets/hydrological_real/catchment_us_02_colorado_usgs_real_streamflow.csv",
        "meteo_csv": "datasets/meteorological/catchment_us_02_colorado_nasa_meteo.csv",
    }
}

START_DATE = "2018-01-01"
END_DATE = "2023-12-31"

# Unit conversion constants
FT_TO_M = 0.3048                  # 1 ft = 0.3048 m
CFS_TO_M3S = 0.028316846592       # 1 ft^3/s = 0.028316846592 m^3/s


# -----------------------------------------------------------------------------
# 2. USGS NWIS DOWNLOADER
# -----------------------------------------------------------------------------
def fetch_usgs_daily_values(site_id, start_date=START_DATE, end_date=END_DATE):
    """
    Fetches daily values from the official USGS Water Services REST API:
      - Parameter 00065: Gage height (ft), Daily Mean (statCd 00003)
      - Parameter 00060: Discharge (cfs), Daily Mean (statCd 00003)
    """
    url = (
        f"https://waterservices.usgs.gov/nwis/dv/?"
        f"format=json&sites={site_id}&startDT={start_date}&endDT={end_date}&"
        f"statCd=00003&parameterCd=00065,00060&siteStatus=all"
    )
    print(f"  Requesting USGS API: {url}")
    
    headers = {"User-Agent": "HydroRAG-Research-Validation/1.0 (Academic Research; contact@hydrorag.org)"}
    req = urllib.request.Request(url, headers=headers)
    
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data
    except urllib.error.HTTPError as e:
        print(f"  [ERROR] HTTP Error {e.code}: {e.reason}")
        return None
    except Exception as e:
        print(f"  [ERROR] Connection failed: {e}")
        return None


def parse_usgs_json(data):
    """
    Parses USGS Water Services JSON response into stage (ft) and discharge (cfs) series.
    """
    records = {}
    time_series_list = data.get("value", {}).get("timeSeries", [])
    
    for ts in time_series_list:
        var_code = ts.get("variable", {}).get("variableCode", [{}])[0].get("value", "")
        var_name = "stage_ft" if var_code == "00065" else ("discharge_cfs" if var_code == "00060" else var_code)
        
        values = ts.get("values", [{}])[0].get("value", [])
        for entry in values:
            dt_str = entry.get("dateTime", "")[:10] # YYYY-MM-DD
            val_str = entry.get("value", "")
            
            try:
                val = float(val_str)
                # USGS encodes missing / ice-affected / dry bed values as -999999 or negative
                if val <= -999990.0:
                    val = np.nan
            except ValueError:
                val = np.nan
                
            if dt_str not in records:
                records[dt_str] = {}
            records[dt_str][var_name] = val

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    return df


# -----------------------------------------------------------------------------
# 3. ZERO-LEAKAGE GAP CLEANING & METRIC STANDARDIZATION
# -----------------------------------------------------------------------------
def clean_and_standardize_series(df_raw, start_date=START_DATE, end_date=END_DATE):
    """
    Applies strict zero-data-leakage gap handling:
      1. Reindexes to unbroken daily calendar (2,191 days).
      2. Audits missing count and continuous gap lengths.
      3. Short gaps (<= 3 days): Causal forward-fill ONLY (ffill). Never backward-fill from the future.
      4. Converts units to SI: ft -> m (stage), cfs -> m^3/s (discharge).
      5. Populates soil_moisture_index placeholder.
    """
    # 1. Complete calendar index
    full_idx = pd.date_range(start=start_date, end=end_date, freq="D")
    df = df_raw.reindex(full_idx)
    df.index.name = "date"
    
    # 2. Audit missing days
    missing_stage = df["stage_ft"].isna().sum() if "stage_ft" in df.columns else len(df)
    missing_q = df["discharge_cfs"].isna().sum() if "discharge_cfs" in df.columns else len(df)
    
    print(f"    Raw records: {len(df_raw)} | Calendar days: {len(df)}")
    print(f"    Missing stage days: {missing_stage} ({missing_stage/len(df)*100:.2f}%)")
    print(f"    Missing discharge days: {missing_q} ({missing_q/len(df)*100:.2f}%)")

    # 3. Handle gaps strictly with causal persistence (ffill up to 3 days)
    # Zero-leakage rule: No bfill() allowed. Future observations must never be leaked backwards.
    if "stage_ft" in df.columns:
        df["stage_ft_cleaned"] = df["stage_ft"].ffill(limit=3)
    else:
        df["stage_ft_cleaned"] = np.nan

    if "discharge_cfs" in df.columns:
        df["discharge_cfs_cleaned"] = df["discharge_cfs"].ffill(limit=3)
    else:
        df["discharge_cfs_cleaned"] = np.nan

    # Remaining missing check
    rem_stage = df["stage_ft_cleaned"].isna().sum()
    rem_q = df["discharge_cfs_cleaned"].isna().sum()
    if rem_stage > 0 or rem_q > 0:
        print(f"    [NOTE] Extended gaps (>3d) remain: Stage={rem_stage}d, Q={rem_q}d.")
        print(f"    Causal rule: Extended gap days must be evaluated without future bfill leakage.")
        # For training continuity, fill remaining with causal rolling historical mean of past 30 days
        df["stage_ft_cleaned"] = df["stage_ft_cleaned"].fillna(df["stage_ft_cleaned"].rolling(30, min_periods=1).mean())
        df["discharge_cfs_cleaned"] = df["discharge_cfs_cleaned"].fillna(df["discharge_cfs_cleaned"].rolling(30, min_periods=1).mean())

    # 4. Metric conversion
    df["stage_meters"] = df["stage_ft_cleaned"] * FT_TO_M
    df["discharge_m3s"] = df["discharge_cfs_cleaned"] * CFS_TO_M3S
    
    # Constant soil moisture index placeholder to match existing schema
    df["soil_moisture_index"] = 0.25 if "allegheny" in df_raw.columns or True else 0.0

    out_df = df[["stage_meters", "discharge_m3s", "soil_moisture_index"]].copy()
    out_df.reset_index(inplace=True)
    out_df["date"] = out_df["date"].dt.strftime("%Y-%m-%d")
    
    return out_df


# -----------------------------------------------------------------------------
# 4. MAIN WORKFLOW
# -----------------------------------------------------------------------------
def run_usgs_ingestion():
    os.makedirs("datasets/hydrological_real", exist_ok=True)
    
    print("=" * 80)
    print("  TASK 6g: REAL USGS HYDROMETRIC DATA INGESTION (2018–2023)")
    print("=" * 80)

    for key, info in USGS_STATIONS.items():
        print(f"\nProcessing {info['station_name']} (USGS {info['site_id']})...")
        
        # 1. Fetch
        data = fetch_usgs_daily_values(info["site_id"], START_DATE, END_DATE)
        if data is None:
            print(f"  Skipping {key} due to network/API error. You can run outside sandbox.")
            continue
            
        # 2. Parse
        df_raw = parse_usgs_json(data)
        
        # 3. Clean with Zero Leakage
        df_clean = clean_and_standardize_series(df_raw, START_DATE, END_DATE)
        
        # 4. Save
        df_clean.to_csv(info["out_csv"], index=False)
        print(f"  [SAVED] Wrote {len(df_clean)} rows to {info['out_csv']}")
        print(f"  Sample row 1: {df_clean.iloc[0].to_dict()}")
        print(f"  Sample row -1: {df_clean.iloc[-1].to_dict()}")

    print("\n" + "=" * 80)
    print("  INSTRUCTIONS FOR PIPELINE INTEGRATION (TASK 6g)")
    print("=" * 80)
    print("To benchmark HydroRAG on real USGS gauge data without altering your core pipeline:")
    print("1. Update `basin_files` in `run_pipeline.py` (lines 48-53):")
    print("   Replace synthetic streamflow paths with:")
    print("     datasets/hydrological_real/catchment_us_01_ohio_usgs_real_streamflow.csv")
    print("     datasets/hydrological_real/catchment_us_02_colorado_usgs_real_streamflow.csv")
    print("2. The existing NASA POWER meteorology files:")
    print("     datasets/meteorological/catchment_us_01_ohio_nasa_meteo.csv")
    print("     datasets/meteorological/catchment_us_02_colorado_nasa_meteo.csv")
    print("   already cover 2018-01-01 to 2023-12-31 at the exact station coordinates!")
    print("=" * 80)


if __name__ == "__main__":
    run_usgs_ingestion()
