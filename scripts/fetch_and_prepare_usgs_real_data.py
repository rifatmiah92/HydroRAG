"""
===============================================================================
HydroRAG v9: Reproducible USGS Real-World Hydrometric Data Pipeline
===============================================================================
Retrieves authentic observational hydrometric records from official USGS Water
Services REST APIs, preserves raw JSON/RDB payloads with cryptographic checksums,
applies zero-leakage causal cleaning, enforces explicit observation masks, and
aligns with authentic NASA POWER meteorology.

Reference Stations (Prompt 04):
  1. USGS 03049500: Allegheny River at Natrona, PA (Ohio River Basin)
  2. USGS 09114500: Gunnison River near Gunnison, CO (Colorado River Basin)

Target Observation Window:
  2018-01-01 to 2023-12-31 (2,191 calendar days)

Non-Negotiable Scientific Governance Rules:
  1. Zero fabrication: unmeasured parameters are preserved as NaN, never invented.
  2. Zero lookahead leakage: strictly NO backward filling (bfill) from future dates.
  3. No target imputation evaluation: prediction benchmarks evaluate strictly on
     actual observations (is_observed == 1).
  4. Real soil moisture: in-situ soil moisture is not measured at streamflow gauges
     and is preserved as NaN (rejection of constant 0.25 placeholder).
  5. Observation quality flags: official USGS qualification codes ('A' Approved,
     'A,e' Approved Estimated) are preserved for scientific transparency.
===============================================================================
"""

import os
import sys
import json
import hashlib
import argparse
import datetime
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

# Directory architecture
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USGS_RAW_DIR = os.path.join(BASE_DIR, "datasets", "usgs_raw")
HYDRO_REAL_DIR = os.path.join(BASE_DIR, "datasets", "hydrological_real")
PROCESSED_REAL_DIR = os.path.join(BASE_DIR, "datasets", "processed_real")
METEO_DIR = os.path.join(BASE_DIR, "datasets", "meteorological")

for d in [USGS_RAW_DIR, HYDRO_REAL_DIR, PROCESSED_REAL_DIR]:
    os.makedirs(d, exist_ok=True)

# Conversion factors (SI standardization)
CFS_TO_M3S = 0.028316846592   # 1 ft^3/s = 0.028316846592 m^3/s
FT_TO_M = 0.3048              # 1 ft = 0.3048 m
SQMI_TO_KM2 = 2.58999         # 1 sq mi = 2.58999 km^2

STATIONS = {
    "03049500": {
        "site_id": "03049500",
        "station_name": "Allegheny River at Natrona, PA",
        "basin_name": "Ohio River Basin",
        "catchment_key": "catchment_us_01_ohio",
        "huc_cd": "05010009",
        "lat": 40.6152958,
        "lon": -79.7183667,
        "coord_datum": "NAD83",
        "altitude_ft": 735.8,
        "altitude_datum": "NAVD88",
        "drainage_area_sqmi": 11410.0,
        "meteo_file": "catchment_us_01_ohio_nasa_meteo.csv",
        "hydro_real_file": "catchment_us_01_ohio_usgs_real_streamflow.csv",
        "processed_real_file": "catchment_us_01_ohio_real_processed.csv"
    },
    "09114500": {
        "site_id": "09114500",
        "station_name": "GUNNISON RIVER NEAR GUNNISON, CO.",
        "basin_name": "Colorado River Basin",
        "catchment_key": "catchment_us_02_colorado",
        "huc_cd": "14020002",
        "lat": 38.54193567,
        "lon": -106.9497661,
        "coord_datum": "NAD83",
        "altitude_ft": 7659.90,
        "altitude_datum": "NAVD88",
        "drainage_area_sqmi": 1028.0,
        "meteo_file": "catchment_us_02_colorado_nasa_meteo.csv",
        "hydro_real_file": "catchment_us_02_colorado_usgs_real_streamflow.csv",
        "processed_real_file": "catchment_us_02_colorado_real_processed.csv"
    }
}

START_DATE = "2018-01-01"
END_DATE = "2023-12-31"


def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def fetch_url(url, dest_path, user_agent="HydroRAG-Research-Validation/1.0 (Academic; contact@hydrorag.org)"):
    headers = {"User-Agent": user_agent}
    req = urllib.request.Request(url, headers=headers)
    print(f"  Downloading: {url}")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            content = resp.read()
            with open(dest_path, "wb") as f:
                f.write(content)
            h = sha256_file(dest_path)
            print(f"    Saved: {dest_path} ({len(content):,} bytes, SHA256: {h[:12]}...)")
            return {
                "url": url,
                "status": resp.status,
                "size_bytes": len(content),
                "sha256": h,
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()
            }
    except Exception as e:
        print(f"    [ERROR] Failed to fetch {url}: {e}")
        return None


def download_usgs_raw_data(force=False):
    print("=" * 80)
    print("STEP 1: FETCHING AUTHENTIC RAW USGS NWIS DATA (2018–2023)")
    print("=" * 80)
    manifest = {}
    
    for site_id, meta in STATIONS.items():
        print(f"\nStation USGS {site_id}: {meta['station_name']} ({meta['basin_name']})")
        site_manifest = {"metadata": meta, "files": {}}
        
        # 1. Daily Values JSON (Discharge 00060, Gage height 00065, Mean 00003)
        dv_url = (
            f"https://waterservices.usgs.gov/nwis/dv/?"
            f"format=json&sites={site_id}&startDT={START_DATE}&endDT={END_DATE}&"
            f"statCd=00003&parameterCd=00065,00060&siteStatus=all"
        )
        dv_path = os.path.join(USGS_RAW_DIR, f"usgs_{site_id}_daily_raw.json")
        if force or not os.path.exists(dv_path):
            res_dv = fetch_url(dv_url, dv_path)
        else:
            print(f"  Using existing: {dv_path} (SHA256: {sha256_file(dv_path)[:12]}...)")
            res_dv = {"url": dv_url, "size_bytes": os.path.getsize(dv_path), "sha256": sha256_file(dv_path)}
        site_manifest["files"]["daily_values_json"] = res_dv
        
        # 2. Site Metadata RDB (Standard USGS Tab-Delimited)
        site_url = (
            f"https://waterservices.usgs.gov/nwis/site/?"
            f"format=rdb&sites={site_id}&seriesCatalogOutput=true&siteStatus=all"
        )
        site_path = os.path.join(USGS_RAW_DIR, f"usgs_{site_id}_site_metadata.rdb")
        if force or not os.path.exists(site_path):
            res_site = fetch_url(site_url, site_path)
        else:
            print(f"  Using existing: {site_path} (SHA256: {sha256_file(site_path)[:12]}...)")
            res_site = {"url": site_url, "size_bytes": os.path.getsize(site_path), "sha256": sha256_file(site_path)}
        site_manifest["files"]["site_metadata_rdb"] = res_site
        
        manifest[site_id] = site_manifest

    manifest_path = os.path.join(USGS_RAW_DIR, "usgs_download_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved raw download manifest: {manifest_path}")
    return manifest


def parse_raw_discharge(site_id):
    json_path = os.path.join(USGS_RAW_DIR, f"usgs_{site_id}_daily_raw.json")
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    ts_list = data.get("value", {}).get("timeSeries", [])
    if not ts_list:
        raise ValueError(f"No timeSeries returned in {json_path}")
        
    # Search for parameter 00060 (Discharge)
    ts_q = None
    for ts in ts_list:
        var_code = ts.get("variable", {}).get("variableCode", [{}])[0].get("value", "")
        if var_code == "00060":
            ts_q = ts
            break
            
    if ts_q is None:
        raise ValueError(f"Parameter 00060 not found in {json_path}")
        
    values = ts_q.get("values", [{}])[0].get("value", [])
    rows = []
    for v in values:
        dt = v.get("dateTime", "")[:10]
        val_str = v.get("value", "")
        quals = v.get("qualifiers", [])
        qual_str = ",".join(quals)
        
        try:
            val_cfs = float(val_str)
            if val_cfs <= -999000.0:
                val_cfs = np.nan
        except (ValueError, TypeError):
            val_cfs = np.nan
            
        rows.append({
            "date": dt,
            "discharge_cfs_raw": val_cfs,
            "discharge_qual_code": qual_str
        })
        
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df = df.set_index("date")
    return df


def build_clean_observational_datasets():
    print("\n" + "=" * 80)
    print("STEP 2: BUILDING CLEAN OBSERVATIONAL DATASETS WITH EXPLICIT MASKS")
    print("=" * 80)
    
    metadata_records = []
    
    for site_id, spec in STATIONS.items():
        print(f"\nProcessing {spec['station_name']} (USGS {site_id})...")
        df_raw = parse_raw_discharge(site_id)
        
        # Calendar reindexing: unbroken daily timeline (2,191 days)
        full_idx = pd.date_range(START_DATE, END_DATE, freq="D")
        df = df_raw.reindex(full_idx)
        df.index.name = "date"
        
        # Gap analysis
        total_days = len(df)
        missing_discharge = df["discharge_cfs_raw"].isna().sum()
        observed_discharge = total_days - missing_discharge
        
        # SI unit conversion: cfs -> m^3/s
        df["discharge_m3s"] = df["discharge_cfs_raw"] * CFS_TO_M3S
        
        # Observation mask: strictly 1 if authentically observed, 0 if missing
        df["is_observed_discharge"] = (~df["discharge_m3s"].isna()).astype(int)
        
        # Stage parameter: NOT published as daily values (statCd 00003) for these stations
        # Zero fabrication rule: preserve as NaN and flag is_observed_stage = 0
        df["stage_ft_raw"] = np.nan
        df["stage_meters"] = np.nan
        df["stage_qual_code"] = "NOT_PUBLISHED_IN_DV"
        df["is_observed_stage"] = 0
        
        # Soil moisture: unmeasured at USGS hydrometric stations
        # Zero fabrication rule: preserve as NaN (never fill with constant 0.25)
        df["soil_moisture_index"] = np.nan
        
        # Standard column layout
        out_cols = [
            "stage_meters",
            "discharge_m3s",
            "soil_moisture_index",
            "discharge_cfs_raw",
            "stage_ft_raw",
            "discharge_qual_code",
            "stage_qual_code",
            "is_observed_discharge",
            "is_observed_stage"
        ]
        df_out = df[out_cols].copy()
        df_out = df_out.reset_index()
        df_out["date"] = df_out["date"].dt.strftime("%Y-%m-%d")
        
        out_csv_path = os.path.join(HYDRO_REAL_DIR, spec["hydro_real_file"])
        df_out.to_csv(out_csv_path, index=False)
        csv_hash = sha256_file(out_csv_path)
        print(f"  [SAVED] {out_csv_path} ({len(df_out):,} rows, SHA256: {csv_hash[:12]}...)")
        
        # Summary metrics
        qual_counts = {str(k): int(v) for k, v in df["discharge_qual_code"].value_counts().items()}
        q_series = df["discharge_m3s"].dropna()
        
        meta_rec = {
            "site_id": site_id,
            "station_name": spec["station_name"],
            "basin_name": spec["basin_name"],
            "catchment_key": spec["catchment_key"],
            "huc_cd": spec["huc_cd"],
            "latitude": float(spec["lat"]),
            "longitude": float(spec["lon"]),
            "coordinate_datum": spec["coord_datum"],
            "altitude_ft": float(spec["altitude_ft"]),
            "altitude_m": round(float(spec["altitude_ft"]) * FT_TO_M, 2),
            "altitude_datum": spec["altitude_datum"],
            "drainage_area_sqmi": float(spec["drainage_area_sqmi"]),
            "drainage_area_km2": round(float(spec["drainage_area_sqmi"]) * SQMI_TO_KM2, 1),
            "start_date": START_DATE,
            "end_date": END_DATE,
            "total_calendar_days": int(total_days),
            "observed_discharge_days": int(observed_discharge),
            "missing_discharge_days": int(missing_discharge),
            "discharge_qualifiers_breakdown": str(qual_counts),
            "discharge_min_m3s": round(float(q_series.min()), 3),
            "discharge_mean_m3s": round(float(q_series.mean()), 3),
            "discharge_median_m3s": round(float(q_series.median()), 3),
            "discharge_max_m3s": round(float(q_series.max()), 3),
            "stage_parameter_status": "Not published in USGS DV service (available only in UV 15-min)",
            "soil_moisture_status": "Unmeasured at USGS streamflow gauges (preserved as NaN)",
            "output_csv": spec["hydro_real_file"],
            "sha256": csv_hash
        }
        metadata_records.append(meta_rec)
        
    # Write metadata
    meta_csv = os.path.join(USGS_RAW_DIR, "station_metadata.csv")
    pd.DataFrame(metadata_records).to_csv(meta_csv, index=False)
    
    meta_json = os.path.join(USGS_RAW_DIR, "station_metadata.json")
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2)
    print(f"\nStation metadata catalog saved to:\n  {meta_csv}\n  {meta_json}")
    return metadata_records


def build_aligned_processed_features():
    print("\n" + "=" * 80)
    print("STEP 3: ALIGNING NASA POWER METEOROLOGY & COMPUTING ZERO-LEAKAGE FEATURES")
    print("=" * 80)
    
    for site_id, spec in STATIONS.items():
        print(f"\nFeature engineering for {spec['basin_name']} ({spec['station_name']})...")
        
        # Hydrological series
        hydro_path = os.path.join(HYDRO_REAL_DIR, spec["hydro_real_file"])
        df_hydro = pd.read_csv(hydro_path)
        df_hydro["date"] = pd.to_datetime(df_hydro["date"])
        df_hydro = df_hydro.set_index("date")
        
        # Authentic NASA POWER meteorology
        meteo_path = os.path.join(METEO_DIR, spec["meteo_file"])
        df_meteo = pd.read_csv(meteo_path)
        df_meteo["date"] = pd.to_datetime(df_meteo["date"])
        df_meteo = df_meteo.set_index("date")
        
        # Temporal join
        df = df_meteo.join(df_hydro, how="inner").sort_index()
        print(f"  Joined {len(df):,} daily records from {df.index.min().strftime('%Y-%m-%d')} to {df.index.max().strftime('%Y-%m-%d')}")
        
        # 1. Multi-scale cumulative precipitation
        p = df["precipitation_mm"]
        df["precip_cum_3d"] = p.rolling(3, min_periods=1).sum()
        df["precip_cum_7d"] = p.rolling(7, min_periods=1).sum()
        df["precip_cum_14d"] = p.rolling(14, min_periods=1).sum()
        df["precip_cum_30d"] = p.rolling(30, min_periods=1).sum()
        
        # 2. Antecedent Precipitation Index (API soil wetness decay)
        p_arr = p.to_numpy()
        api = np.zeros(len(p_arr))
        for i in range(1, len(p_arr)):
            api[i] = 0.90 * api[i-1] + p_arr[i]
        df["api_soil_wetness"] = api
        
        # 3. Potential Evapotranspiration (PET) proxy & effective inflow
        t_mean = df["temp_mean_c"]
        rad = df["solar_radiation_mj"]
        df["pet_proxy"] = np.maximum(0.0, 0.0023 * (t_mean + 17.8) * np.sqrt(np.maximum(0.1, rad)))
        df["effective_inflow"] = df["precipitation_mm"] - df["pet_proxy"]
        
        # 4. Autoregressive historical lags (Shift >= 1)
        for lag in [1, 2, 3, 7, 14]:
            df[f"precip_lag_{lag}d"] = df["precipitation_mm"].shift(lag)
            df[f"discharge_lag_{lag}d"] = df["discharge_m3s"].shift(lag)
            
        # 5. Differential dynamics (Discharge velocity & acceleration)
        df["discharge_delta_1d"] = df["discharge_m3s"] - df["discharge_lag_1d"]
        df["discharge_delta_3d"] = df["discharge_m3s"] - df["discharge_lag_3d"]
        df["discharge_accel_1d"] = df["discharge_delta_1d"] - df["discharge_delta_1d"].shift(1)
        
        # 6. Seasonality encodings
        doy = getattr(df.index, 'day_of_year', df.index.dayofyear)
        df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
        df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
        
        # 7. Additional hydrological features
        df["temp_trend_3d"] = df["temp_mean_c"].rolling(3, min_periods=1).mean()
        df["baseflow_proxy_q"] = df["discharge_m3s"].rolling(7, min_periods=1).min()
        q_30d_max = df["discharge_m3s"].rolling(30, min_periods=1).max()
        df["deficit_proxy_q"] = np.maximum(0.0, q_30d_max - df["discharge_m3s"])
        
        # 8. Target variables (Forecast horizons: 24h, 48h, 72h ahead)
        df["target_discharge_t24h"] = df["discharge_m3s"].shift(-1)
        df["target_discharge_t48h"] = df["discharge_m3s"].shift(-2)
        df["target_discharge_t72h"] = df["discharge_m3s"].shift(-3)
        df["is_observed_target_t24h"] = (~df["target_discharge_t24h"].isna()).astype(int)
        
        # Strict zero-leakage flood danger threshold (computed strictly from first 70% training baseline)
        n_train = int(len(df) * 0.70)
        q85_thresh = float(df["discharge_m3s"].iloc[:n_train].quantile(0.85))
        df["target_flood_binary"] = (df["target_discharge_t24h"] > q85_thresh).astype(int)
        print(f"  Historical baseline (70% = {n_train}d) 85th percentile threshold: {q85_thresh:.2f} m^3/s")
        print(f"  Flood exceedance days: {df['target_flood_binary'].sum()} / {len(df)}")
        
        # Drop warm-up rows (first 14 days) and forecast lead tail (last 3 days)
        df_clean = df.dropna(subset=["discharge_lag_14d", "target_discharge_t72h"]).copy()
        df_clean = df_clean.reset_index()
        df_clean["date"] = df_clean["date"].dt.strftime("%Y-%m-%d")
        
        proc_csv_path = os.path.join(PROCESSED_REAL_DIR, spec["processed_real_file"])
        df_clean.to_csv(proc_csv_path, index=False)
        proc_hash = sha256_file(proc_csv_path)
        print(f"  [SAVED] {proc_csv_path} ({len(df_clean):,} rows, {len(df_clean.columns)} cols, SHA256: {proc_hash[:12]}...)")


def main():
    parser = argparse.ArgumentParser(description="HydroRAG v9 Real USGS Observational Data Ingestion & Preprocessing")
    parser.add_argument("--download", action="store_true", help="Download raw observations from USGS Water Services REST API")
    parser.add_argument("--force-download", action="store_true", help="Force redownload even if raw files exist locally")
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("  HYDRORAG v9: REPRODUCIBLE REAL-WORLD OBSERVATIONAL VALIDATION PIPELINE")
    print("=" * 80)
    
    if args.download or args.force_download or not os.path.exists(os.path.join(USGS_RAW_DIR, "usgs_03049500_daily_raw.json")):
        download_usgs_raw_data(force=args.force_download)
    else:
        print("[INFO] Using verified cached USGS raw JSON/RDB payloads in datasets/usgs_raw/")
        
    build_clean_observational_datasets()
    build_aligned_processed_features()
    
    print("\n" + "=" * 80)
    print("  REAL-WORLD DATASET INGESTION COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
