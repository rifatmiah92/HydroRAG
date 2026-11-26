"""
===============================================================================
HydroRAG v9: Systematic Benchmark of Situational Retrieval Modes
===============================================================================
Compares:
  1. BM25-only (sparse keyword precision)
  2. Dense-only (384-d all-MiniLM-L6-v2 cosine similarity)
  3. Hybrid (0.40 BM25 + 0.60 Dense)
  4. Recency-only (chronological baseline: latest documents before t)
  5. No-text (ablation: Z_RAG = 0)

Evaluates:
  - Retrieval ranking relevance and score distributions across all 5 basins
  - Forecast-time relevance on major historical flood crest dates:
    * Ohio: Remnants of Hurricane Ida (Sept 2021)
    * Colorado: Rocky Mountain snowpack freshet (June 2019)
    * Rhine: Storm Bernd catastrophe (July 2021)
    * Brahmaputra: Pre-monsoon Bay of Bengal depression (June 2018)
    * Paraná: Subtropical convective convergence (Nov 2018)
  - HydroRAGNet forecasting performance (MAE, RMSE, NSE) across retrieval modes
===============================================================================
"""

import os
import sys
import json
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from situational_retriever import SituationalTextRetriever

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "docs")

HISTORICAL_FLOOD_EVENTS = [
    {
        "basin": "Ohio River Basin",
        "date": "2021-09-03",
        "expected_event": "Remnants of Hurricane Ida",
        "expected_doc": "bulletin_ohio_004"
    },
    {
        "basin": "Colorado River Basin",
        "date": "2019-06-15",
        "expected_event": "Late-spring snowmelt surge",
        "expected_doc": "bulletin_colorado_002"
    },
    {
        "basin": "Rhine River Basin",
        "date": "2021-07-20",
        "expected_event": "Convective storm Bernd",
        "expected_doc": "bulletin_rhine_004"
    },
    {
        "basin": "Brahmaputra Basin",
        "date": "2018-06-20",
        "expected_event": "Bay of Bengal pre-monsoon depression",
        "expected_doc": "bulletin_brahmaputra_001"
    },
    {
        "basin": "Parana River Basin",
        "date": "2018-12-01",
        "expected_event": "Subtropical convective convergence zone",
        "expected_doc": "bulletin_parana_001"
    }
]

MODES = ["hybrid", "bm25", "dense", "recency", "none"]

def evaluate_retrieval_relevance():
    print("=" * 85)
    print("TASK 1: RETRIEVAL RELEVANCE & TOP-DOCUMENT AUDIT ACROSS MODES")
    print("=" * 85)
    
    event_results = []
    
    for ev in HISTORICAL_FLOOD_EVENTS:
        basin = ev["basin"]
        date = ev["date"]
        expected_doc = ev["expected_doc"]
        
        row = {
            "basin": basin,
            "forecast_date": date,
            "expected_event": ev["expected_event"],
            "expected_doc": expected_doc
        }
        
        for mode in ["hybrid", "bm25", "dense", "recency"]:
            retriever = SituationalTextRetriever(mode=mode, top_k=3, lambda_r=0.40)
            _ = retriever.retrieve_context(date, basin, log_retrieval=True)
            log_entry = retriever.audit_log[-1]
            docs = log_entry["documents"]
            
            top1_id = docs[0]["id"] if len(docs) > 0 else "NONE"
            top1_score = docs[0][f"{mode}_score"] if (len(docs) > 0 and f"{mode}_score" in docs[0]) else (docs[0]["hybrid_score"] if len(docs) > 0 else 0.0)
            is_match = (top1_id == expected_doc)
            
            row[f"{mode}_top1"] = top1_id
            row[f"{mode}_score"] = round(float(top1_score), 4)
            row[f"{mode}_hit"] = is_match
            
        event_results.append(row)
        
    df_events = pd.DataFrame(event_results)
    print(df_events[["basin", "expected_doc", "hybrid_top1", "bm25_top1", "dense_top1", "recency_top1"]].to_string(index=False))
    return event_results

def evaluate_forecasting_across_modes():
    print("\n" + "=" * 85)
    print("TASK 2: FORECASTING ACCURACY IMPACT (HYDRORAGNET WITH DIFFERENT RAG MODES)")
    print("=" * 85)
    
    # Run test on Catchment US 01 (Ohio) features
    proc_path = os.path.join(BASE_DIR, "datasets", "processed", "catchment_us_01_ohio_processed_features.csv")
    if not os.path.exists(proc_path):
        print(f"File not found: {proc_path}")
        return []
        
    df = pd.read_csv(proc_path)
    feat_cols = [c for c in df.columns if not c.startswith("target_") and c != "date"]
    X = df[feat_cols].values
    y = df["target_stage_t24h"].values
    dates = df["date"].values
    
    n = len(df)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    train_idx = slice(0, n_train)
    test_idx = slice(n_train + n_val, n)
    
    # Import HydroRAGNet from hydrorag_net
    from hydrorag_net import HydroRAGNet
    
    mode_perf = []
    
    for mode in MODES:
        use_rag = (mode != "none")
        # Initialize model
        model = HydroRAGNet(
            input_dim=len(feat_cols),
            hidden_dim=64,
            key_dim=32,
            text_dim=384,
            lr=0.01,
            epochs=15,  # fast benchmark convergence
            batch_size=64,
            random_state=42,
            use_rag=use_rag,
            use_cm_taf=True,
            use_pinn=True,
            rag_mode=mode
        )
        
        # Fit on training partition
        model.fit(X[train_idx], y[train_idx], dates[train_idx], basin_name="Ohio River Basin", seq_len=30)
        
        # Predict on test partition
        preds = model.predict(X[test_idx], dates=dates[test_idx], basin_name="Ohio River Basin", seq_len=30)
        y_test = y[test_idx]
        
        mae = float(np.mean(np.abs(y_test - preds)))
        rmse = float(np.sqrt(np.mean((y_test - preds)**2)))
        nse = float(1.0 - np.sum((y_test - preds)**2) / np.sum((y_test - np.mean(y_test))**2))
        
        print(f"Mode: {mode:10s} | Test MAE = {mae:.4f} m | RMSE = {rmse:.4f} m | NSE = {nse:.4f}")
        mode_perf.append({
            "mode": mode,
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "nse": round(nse, 4)
        })
        
    df_perf = pd.DataFrame(mode_perf)
    print("\nSummary of Forecasting Skill Across Retrieval Modes:")
    print(df_perf.to_string(index=False))
    return mode_perf

def main():
    events = evaluate_retrieval_relevance()
    perf = evaluate_forecasting_across_modes()
    
    out_json = os.path.join(OUT_DIR, "RETRIEVAL_MODES_BENCHMARK.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"historical_events": events, "model_performance": perf}, f, indent=2)
    print(f"\nSaved Benchmark Report: {out_json}")

if __name__ == "__main__":
    main()
