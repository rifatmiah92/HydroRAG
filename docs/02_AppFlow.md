# Architectural State Machine & Flow: HydroRAG v9

```
                   DATA INGESTION & PIPELINE ARCHITECTURE
                   
  [NASA POWER Reanalysis]            [Standardized River Stage Series]
  Daily P, T, RH, Rs, u2              Target yt (m), Rating Qt (m3/s)
            │                                       │
            └───────────────────┬───────────────────┘
                                │
                                ▼
                   [Feature Engineering Engine]
                   Calculates 36 domain features:
                   • Cum Precip (3d, 7d, 14d, 30d)
                   • Soil Wetness (API), PET, Eff Inflow
                   • AR Lags (1d, 2d, 3d, 7d, 14d)
                   • Differential Velocities & Accel
                   • Cyclical DOY, Snowmelt Trend, Baseflow
                                │
            ┌───────────────────┴───────────────────┐
            │                                       │
            ▼                                       ▼
  [Stream 1: Telemetry LSTM]             [Disaster Text Corpus]
  Window T=30, Dim Dx=36                 Global Bulletins (N=25)
  Outputs Z_TS (30 x 64) and h_T (64)               │
            │                                       ▼
            │                            [Causal Filter (t_pub < t)]
            │                            IDF Domain Scoring + Projection
            │                            Outputs Z_RAG (1 x 64)
            │                                       │
            └───────────────────┬───────────────────┘
                                │
                                ▼
                   [CM-TAF Cross-Attention Fusion]
                   Q = Z_RAG W_Q,  K = Z_TS W_K  (dk=32)
                   A = softmax(Q K^T / sqrt(32)) in R^(1 x 30)
                   V = Z_TS W_V,  C = sum_t (A_t V_t)
                   Z_fused = LayerNorm(h_T + gamma * C)
                                │
                                ▼
                   [Multi-Model Ensemble Fusion]
                   y_ens = 0.40 HGB + 0.30 ET + 0.20 Neural + 0.10 MLP
                                │
            ┌───────────────────┴───────────────────┐
            │                                       │
            ▼                                       ▼
  [Split Conformal Calibration]           [Early Warning Threshold Check]
  Validation Residual Quantile q_hat      y_ens >= y_85% (Training Threshold)
  Band: [y_ens - q_hat, y_ens + q_hat]    Generates Multilingual Alert
```

## State Machine Transitions & Edge Conditions
1. **Sensor Missingness**: In benchmark, missingness is 0.00%. For operational deployment: forward-fill previous valid telemetry up to 48 hours; flag state as `DEGRADED_TELEMETRY`.
2. **Empty Retrieval Corpus**: If no documents exist with $t_{\text{pub}} < t_{\text{forecast}}$, fallback to self-attention over sequence output ($Q$ derived from $h_T$); state: `FALLBACK_UNIMODAL`.
3. **Severe Rainfall Drop Condition**: If $P_{\text{eff}} > 25\text{ mm/d}$ and $\hat{y}_{t+1} < 0.95 y_t$, apply continuity clamp $\hat{y}_{t+1} = 0.98 y_t$; state: `CLAMP_ACTIVE` (Triggered 0 times in benchmark).
