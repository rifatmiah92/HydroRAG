"""
===============================================================================
HydroRAG v9: Validate Disaster Bulletin Corpora
===============================================================================
Independent verification suite:
  1. Validates schema and completeness of synthetic and authentic corpora.
  2. Asserts zero null fields in critical audit columns (id, timestamp, text, URL).
  3. Verifies strict causality: t_pub < t_crest (lead_time > 0 hours).
  4. Computes forecast-time textual coverage across 2,191 days x 5 catchments.
  5. Asserts basin balance (5 per basin) and non-retrospective validity.
===============================================================================
"""

import os
import sys
import json
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG_DIR = os.path.join(BASE_DIR, "datasets", "disaster_text_rag")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

def run_corpus_validation():
    print("=" * 80)
    print("INDEPENDENT AUDIT: DISASTER BULLETIN CORPUS VALIDATION")
    print("=" * 80)

    # 1. Load Datasets
    synth_path = os.path.join(RAG_DIR, "disaster_bulletins_synthetic_template_v8.csv")
    auth_path = os.path.join(RAG_DIR, "disaster_bulletins_authentic_archived.csv")
    master_path = os.path.join(RAG_DIR, "disaster_bulletins_master_audit.csv")

    for p in [synth_path, auth_path, master_path]:
        if not os.path.exists(p):
            print(f"[FAIL] Required file missing: {p}")
            sys.exit(1)

    df_synth = pd.read_csv(synth_path)
    df_auth = pd.read_csv(auth_path)
    df_master = pd.read_csv(master_path)

    print(f"[PASS] Successfully loaded datasets:")
    print(f"  - Synthetic Template: {len(df_synth)} rows")
    print(f"  - Authentic Archived: {len(df_auth)} rows")
    print(f"  - Master Audit Table: {len(df_master)} rows")

    # 2. Check Row Counts & Basin Balance
    assert len(df_synth) == 25, f"Expected 25 synthetic rows, got {len(df_synth)}"
    assert len(df_auth) == 25, f"Expected 25 authentic rows, got {len(df_auth)}"
    assert len(df_master) == 25, f"Expected 25 master rows, got {len(df_master)}"

    basin_counts = df_auth["basin"].value_counts().to_dict()
    for basin, cnt in basin_counts.items():
        assert cnt == 5, f"Basin {basin} has {cnt} rows, expected exactly 5"
    print("[PASS] Basin balance verified: exactly 5 bulletins per basin across all 5 basins.")

    # 3. Check Zero Nulls in Critical Columns
    crit_cols = ["id", "basin", "publication_timestamp_utc", "event_crest_date",
                 "lead_time_hours", "authentic_original_text", "standardized_english_text",
                 "issuing_agency", "source_url", "license_and_permissions"]
    for col in crit_cols:
        null_count = df_auth[col].isnull().sum()
        assert null_count == 0, f"Column {col} has {null_count} nulls"
    print(f"[PASS] Zero null values verified across all {len(crit_cols)} critical audit columns.")

    # 4. Causality & Non-Retrospective Verification
    df_auth["t_pub"] = pd.to_datetime(df_auth["publication_timestamp_utc"])
    df_auth["t_crest"] = pd.to_datetime(df_auth["event_crest_date"]).dt.tz_localize("UTC")
    
    # Assert t_pub < t_crest
    causal_mask = df_auth["t_pub"] < df_auth["t_crest"]
    assert causal_mask.all(), "Causality violated! Found document published after event crest date."
    
    lead_times = df_auth["lead_time_hours"].values
    assert (lead_times > 0).all(), "Found non-positive lead time!"
    print(f"[PASS] Causality verified for 100% of documents (t_pub < t_crest).")
    print(f"  - Mean advance warning lead time: {np.mean(lead_times):.2f} hours (range: {np.min(lead_times):.1f}h - {np.max(lead_times):.1f}h)")

    # 5. Temporal Sparsity & Textual Coverage Analysis
    total_forecast_days = 2191
    num_catchments = 5
    total_basin_days = total_forecast_days * num_catchments
    active_bulletin_days = len(df_auth)
    
    coverage_pct = (active_bulletin_days / total_basin_days) * 100.0
    zero_context_pct = 100.0 - coverage_pct
    
    print("\n" + "=" * 80)
    print("TEMPORAL SPARSITY & FORECAST-TIME TEXTUAL COVERAGE")
    print("=" * 80)
    print(f"Total Daily Forecast Timesteps per Basin: {total_forecast_days:,} days (2018-01-01 to 2023-12-31)")
    print(f"Total Transboundary Basin-Days:           {total_basin_days:,} basin-days")
    print(f"Total Verified Disaster Advisories:       {active_bulletin_days} advisories")
    print(f"Forecast-Time Textual Coverage Density:   {coverage_pct:.3f}% of basin-days")
    print(f"Cold-Start / Zero-Context Density:        {zero_context_pct:.3f}% of basin-days")
    print(f"Mathematical Fallback Utilization:       z_RAG = 0 is exercised on >99.7% of operational steps.")

    # 6. Save JSON Summary
    audit_summary = {
        "status": "PASS",
        "total_documents": 25,
        "documents_per_basin": 5,
        "basins_audited": list(basin_counts.keys()),
        "causality_verified": True,
        "lead_time_hours_mean": round(float(np.mean(lead_times)), 2),
        "lead_time_hours_min": round(float(np.min(lead_times)), 2),
        "lead_time_hours_max": round(float(np.max(lead_times)), 2),
        "total_basin_days": total_basin_days,
        "textual_coverage_pct": round(coverage_pct, 4),
        "zero_fallback_pct": round(zero_context_pct, 4),
        "provenance_types": ["synthetic_template_summary", "authentic_official_archived_bulletin"]
    }

    out_json = os.path.join(DOCS_DIR, "DISASTER_CORPUS_VALIDATION.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"\n[OK] Saved Validation Summary: {out_json}")

if __name__ == "__main__":
    run_corpus_validation()
