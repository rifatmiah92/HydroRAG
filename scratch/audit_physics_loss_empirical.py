import sys
import os
import numpy as np
import pandas as pd

# Pure pandas and numpy audit


def audit_catchment_precipitation_and_triggers():
    catchments = [
        ("Ohio", "datasets/hydrological/catchment_us_01_ohio_streamflow.csv", "datasets/meteorological/catchment_us_01_ohio_nasa_meteo.csv"),
        ("Colorado", "datasets/hydrological/catchment_us_02_colorado_streamflow.csv", "datasets/meteorological/catchment_us_02_colorado_nasa_meteo.csv"),
        ("Rhine", "datasets/hydrological/catchment_eu_03_rhine_streamflow.csv", "datasets/meteorological/catchment_eu_03_rhine_nasa_meteo.csv"),
        ("Brahmaputra", "datasets/hydrological/catchment_asia_04_brahmaputra_streamflow.csv", "datasets/meteorological/catchment_asia_04_brahmaputra_nasa_meteo.csv"),
        ("Parana", "datasets/hydrological/catchment_latam_05_parana_streamflow.csv", "datasets/meteorological/catchment_latam_05_parana_nasa_meteo.csv"),
    ]
    
    print("=" * 80)
    print("AUDIT OF PRECIPITATION FREQUENCY & LOSS TRIGGER CONDITIONS (2018-2023)")
    print("=" * 80)
    
    summary = []
    for name, h_file, m_file in catchments:
        df_h = pd.read_csv(h_file)
        df_m = pd.read_csv(m_file)
        df = pd.merge(df_h, df_m, on="date")
        
        P = df["precipitation_mm"].values
        stage = df["stage_meters"].values
        N = len(P)
        
        # Heavy rain days P > 25 mm/d
        p25_count = np.sum(P > 25.0)
        p25_pct = p25_count / N * 100.0
        
        # Days where P > 25 mm/d AND stage dropped from previous day: stage[t] < stage[t-1]
        stage_drop = np.zeros(N, dtype=bool)
        stage_drop[1:] = (stage[1:] < stage[:-1])
        drop_and_p25 = np.sum((P > 25.0) & stage_drop)
        
        # Days where stage dropped by > 5%: stage[t] < 0.95 * stage[t-1]
        drop5_and_p25 = np.zeros(N, dtype=bool)
        drop5_and_p25[1:] = (P[1:] > 25.0) & (stage[1:] < 0.95 * stage[:-1])
        drop5_count = np.sum(drop5_and_p25)
        
        # Train (1523), Val (326), Test (327) split
        test_P = P[1523+326 : 1523+326+327]
        test_stage = stage[1523+326 : 1523+326+327]
        test_p25 = np.sum(test_P > 25.0)
        test_drop5_and_p25 = np.zeros(len(test_P), dtype=bool)
        test_drop5_and_p25[1:] = (test_P[1:] > 25.0) & (test_stage[1:] < 0.95 * test_stage[:-1])
        test_clamp_triggers = np.sum(test_drop5_and_p25)
        
        # Stage statistics
        stage_mean = np.mean(stage)
        stage_std = np.std(stage)
        stage_min = np.min(stage)
        stage_max = np.max(stage)
        
        summary.append({
            "Catchment": name,
            "Total_Days": N,
            "Days_P>25mm": p25_count,
            "Pct_P>25mm": f"{p25_pct:.2f}%",
            "P>25_and_StageDrop": drop_and_p25,
            "P>25_and_Drop>5%": drop5_count,
            "Test_Days_P>25": test_p25,
            "Test_Clamp_Triggers": test_clamp_triggers,
            "Stage_Mean": f"{stage_mean:.2f} m",
            "Stage_Std": f"{stage_std:.2f} m",
            "Stage_Range": f"[{stage_min:.2f}, {stage_max:.2f}] m",
            "Delta_Huber_Meters": f"{0.25 * stage_std:.3f} m"
        })
        
    df_summary = pd.DataFrame(summary)
    print(df_summary.to_string(index=False))
    return df_summary

if __name__ == "__main__":
    audit_catchment_precipitation_and_triggers()
