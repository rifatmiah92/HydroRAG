import pandas as pd
import numpy as np

# Audit real USGS observations from processed real datasets
df_ohio = pd.read_csv("datasets/processed_real/catchment_us_01_ohio_real_processed.csv")
df_colo = pd.read_csv("datasets/processed_real/catchment_us_02_colorado_real_processed.csv")

for name, df in [("USGS 03049500 (Allegheny/Ohio)", df_ohio), ("USGS 09114500 (Gunnison/Colorado)", df_colo)]:
    P = df["precipitation_mm"].values
    Q = df["discharge_m3s"].values
    N = len(df)
    
    # Discharge drop on heavy rain days
    q_drop = np.zeros(N, dtype=bool)
    q_drop[1:] = (Q[1:] < Q[:-1])
    p25 = P > 25.0
    p25_and_drop = np.sum(p25 & q_drop)
    
    # 5% drop
    q_drop5 = np.zeros(N, dtype=bool)
    q_drop5[1:] = (Q[1:] < 0.95 * Q[:-1])
    p25_and_drop5 = np.sum(p25 & q_drop5)
    
    print(f"\n=== {name} ===")
    print(f"Total days: {N}")
    print(f"Days P > 25 mm/d: {np.sum(p25)}")
    print(f"Days P > 25 mm/d AND Q dropped (Q_t < Q_t-1): {p25_and_drop}")
    print(f"Days P > 25 mm/d AND Q dropped > 5% (Q_t < 0.95 Q_t-1): {p25_and_drop5}")
    if p25_and_drop > 0:
        drop_dates = df.loc[p25 & q_drop, ["date", "precipitation_mm", "discharge_m3s"]].head(5)
        print("Sample days where heavy rain occurred but discharge DROPPED:")
        print(drop_dates.to_string(index=False))
