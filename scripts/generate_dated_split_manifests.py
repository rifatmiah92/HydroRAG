#!/usr/bin/env python3
"""
scripts/generate_dated_split_manifests.py

Generates authoritative, auditable dated split manifests across all five
HydroRAG catchments:
  1. Primary Four-Way Strict Temporal Protocol:
     - Partition 1: 'train' (Model parameter fitting, scalers, q85 threshold)
     - Partition 2: 'tuning' (Hyperparameter tuning, ensemble weight optimization)
     - Partition 3: 'calibration' (Pure split-conformal calibration residuals)
     - Partition 4: 'test' (Final untouched holdout evaluation)
  2. Legacy Three-Way Protocol (for archival replication of v8 master CSVs).

Outputs:
  - datasets/splits/dated_split_manifest.csv
  - datasets/splits/dated_split_manifest.json
  - datasets/splits/dated_split_manifest_3way_legacy.csv
"""

import os
import json
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "datasets", "processed")
SPLITS_DIR = os.path.join(BASE_DIR, "datasets", "splits")
os.makedirs(SPLITS_DIR, exist_ok=True)

BASINS = [
    {
        "id": "catchment_us_01_ohio",
        "name": "Ohio River Basin",
        "regime": "Humid Continental",
        "file": "catchment_us_01_ohio_processed_features.csv"
    },
    {
        "id": "catchment_us_02_colorado",
        "name": "Upper Colorado River Basin",
        "regime": "Semi-Arid Snowmelt",
        "file": "catchment_us_02_colorado_processed_features.csv"
    },
    {
        "id": "catchment_eu_03_rhine",
        "name": "Upper Rhine Basin",
        "regime": "Temperate Maritime",
        "file": "catchment_eu_03_rhine_processed_features.csv"
    },
    {
        "id": "catchment_asia_04_brahmaputra",
        "name": "Brahmaputra River Basin",
        "regime": "Tropical Monsoon",
        "file": "catchment_asia_04_brahmaputra_processed_features.csv"
    },
    {
        "id": "catchment_latam_05_parana",
        "name": "Upper Paraná River Basin",
        "regime": "Subtropical Wet-Dry",
        "file": "catchment_latam_05_parana_processed_features.csv"
    }
]

FOUR_WAY_BOUNDARIES = [
    {
        "partition": "train",
        "purpose": "Model Parameter Fitting, Feature Scaler (StandardScaler), Target Scaler, Flood Threshold (q85)",
        "start_date": "2018-01-15",
        "end_date": "2021-08-31",
        "target_start_date": "2018-01-16",
        "target_end_date": "2021-09-01",
        "permitted_operations": ["fit_scaler", "fit_model", "compute_q85_threshold"],
        "prohibited_operations": ["tune_hyperparameters", "conformal_calibration", "final_test_reporting"]
    },
    {
        "partition": "tuning",
        "purpose": "Hyperparameter Validation (Learning Rates, Epochs), Ensemble Convex Blending Weights (w*)",
        "start_date": "2021-09-01",
        "end_date": "2022-06-30",
        "target_start_date": "2021-09-02",
        "target_end_date": "2022-07-01",
        "permitted_operations": ["transform_scaler", "predict_validation", "tune_hyperparameters", "optimize_ensemble_weights"],
        "prohibited_operations": ["fit_scaler", "conformal_calibration", "final_test_reporting"]
    },
    {
        "partition": "calibration",
        "purpose": "Split-Conformal Prediction Calibration (|y - y_hat| residuals), Distribution-Free Quantile q_hat, ACI Initialization",
        "start_date": "2022-07-01",
        "end_date": "2023-03-31",
        "target_start_date": "2022-07-02",
        "target_end_date": "2023-04-01",
        "permitted_operations": ["transform_scaler", "predict_calibration", "compute_conformal_quantile_qhat"],
        "prohibited_operations": ["fit_scaler", "tune_hyperparameters", "optimize_ensemble_weights", "final_test_reporting"]
    },
    {
        "partition": "test",
        "purpose": "Final Untouched Out-of-Sample Holdout Evaluation (NSE, KGE, RMSE, MAE, SS_pers, Peak Error, F1, ACI Coverage)",
        "start_date": "2023-04-01",
        "end_date": "2023-12-28",
        "target_start_date": "2023-04-02",
        "target_end_date": "2023-12-29",
        "permitted_operations": ["transform_scaler", "predict_test", "evaluate_final_metrics", "update_aci_online"],
        "prohibited_operations": ["fit_scaler", "tune_hyperparameters", "optimize_ensemble_weights", "conformal_calibration"]
    }
]

def generate_manifests():
    manifest_4way_records = []
    manifest_3way_records = []
    json_4way_dict = {}

    for b in BASINS:
        csv_file = os.path.join(PROCESSED_DIR, b["file"])
        if not os.path.exists(csv_file):
            print(f"File missing: {csv_file}")
            continue

        df = pd.read_csv(csv_file)
        df["date"] = pd.to_datetime(df["date"])
        n_total = len(df)

        json_4way_dict[b["id"]] = {
            "basin_name": b["name"],
            "hydro_regime": b["regime"],
            "total_records": n_total,
            "partitions": []
        }

        # 1. Four-Way Split
        for p in FOUR_WAY_BOUNDARIES:
            mask = (df["date"] >= p["start_date"]) & (df["date"] <= p["end_date"])
            p_df = df[mask]
            start_idx = int(p_df.index[0])
            end_idx = int(p_df.index[-1])
            row_count = len(p_df)
            pct = round(row_count / n_total * 100.0, 2)

            rec = {
                "basin_id": b["id"],
                "basin_name": b["name"],
                "hydro_regime": b["regime"],
                "partition": p["partition"],
                "purpose": p["purpose"],
                "start_date": p["start_date"],
                "end_date": p["end_date"],
                "start_index": start_idx,
                "end_index": end_idx,
                "sample_count": row_count,
                "percentage_total": pct,
                "target_lead24h_start_date": p["target_start_date"],
                "target_lead24h_end_date": p["target_end_date"],
                "permitted_operations": "; ".join(p["permitted_operations"]),
                "prohibited_operations": "; ".join(p["prohibited_operations"])
            }
            manifest_4way_records.append(rec)
            json_4way_dict[b["id"]]["partitions"].append(rec)

        # 2. Legacy Three-Way Split (70 / 15 / 15)
        n_tr = int(n_total * 0.70)
        n_val = int(n_total * 0.15)
        n_te = n_total - n_tr - n_val

        splits_3way = [
            ("train", 0, n_tr - 1, df.iloc[:n_tr], "Model Training & Scaler Fitting"),
            ("validation", n_tr, n_tr + n_val - 1, df.iloc[n_tr : n_tr + n_val], "Hyperparameter Tuning & Conformal Calibration (Conflated in v8)"),
            ("test", n_tr + n_val, n_total - 1, df.iloc[n_tr + n_val:], "Evaluation Test Set")
        ]

        for p_name, s_idx, e_idx, s_df, purpose in splits_3way:
            manifest_3way_records.append({
                "basin_id": b["id"],
                "basin_name": b["name"],
                "hydro_regime": b["regime"],
                "partition": p_name,
                "purpose": purpose,
                "start_date": s_df["date"].iloc[0].strftime("%Y-%m-%d"),
                "end_date": s_df["date"].iloc[-1].strftime("%Y-%m-%d"),
                "start_index": s_idx,
                "end_index": e_idx,
                "sample_count": len(s_df),
                "percentage_total": round(len(s_df) / n_total * 100.0, 2)
            })

    # Save outputs
    df_4way = pd.DataFrame(manifest_4way_records)
    path_4way_csv = os.path.join(SPLITS_DIR, "dated_split_manifest.csv")
    df_4way.to_csv(path_4way_csv, index=False)

    path_4way_json = os.path.join(SPLITS_DIR, "dated_split_manifest.json")
    with open(path_4way_json, "w") as f:
        json.dump(json_4way_dict, f, indent=2)

    df_3way = pd.DataFrame(manifest_3way_records)
    path_3way_csv = os.path.join(SPLITS_DIR, "dated_split_manifest_3way_legacy.csv")
    df_3way.to_csv(path_3way_csv, index=False)

    print("=" * 80)
    print("DATED SPLIT MANIFESTS GENERATED SUCCESSFULLY:")
    print("=" * 80)
    print(f"  - Four-Way Manifest CSV:  {path_4way_csv} ({len(df_4way)} partition entries)")
    print(f"  - Four-Way Manifest JSON: {path_4way_json}")
    print(f"  - Legacy Three-Way CSV:   {path_3way_csv} ({len(df_3way)} partition entries)")
    print("\nFour-Way Partition Structure (Ohio sample):")
    print(df_4way[df_4way["basin_id"] == "catchment_us_01_ohio"][["partition", "start_date", "end_date", "sample_count", "percentage_total"]].to_string())

if __name__ == "__main__":
    generate_manifests()
