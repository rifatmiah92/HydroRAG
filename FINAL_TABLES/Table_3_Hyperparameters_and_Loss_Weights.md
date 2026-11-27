# Table 3: Hyperparameters and Loss Weights

| Parameter_Symbol | Parameter_Name | Value | Domain_Units | Description |
| --- | --- | --- | --- | --- |
| X_feat | Input Telemetry Features | 36 features | Standardized (z-score) | Engineered meteorology, hydrological memory lags, trends, PET |
| T | Lookback Sequence Length | 30 timesteps | Days (t-29 to t) | Antecedent sliding window tracking catchment memory |
| d_h | LSTM Hidden State Dimension | 64 | Latent units | Sequential temporal state representation size |
| d_e | Text Embedding Dimension | 384 | MiniLM dense dims | Extracted via all-MiniLM-L6-v2 semantic sentence encoder |
| W_txt | Text Projection Matrix | 384 x 64 | Real matrix | Projects dense text vector to match LSTM hidden dimension |
| d_k | Attention Key/Query Dimension | 32 | Attention dims | Linear projection dimension for CM-TAF scaled dot product |
| d_v | Attention Value Dimension | 64 | Attention dims | Linear projection dimension for LSTM temporal features |
| gamma | Attention Gating Scalar | 0.15 (init) | Dimensionless scalar | Learnable residual context gating weight in u = h_T + gamma * C |
| delta | Huber Loss Transition Threshold | 0.25 | Standardized std (sigma_y) | Linear-quadratic loss boundary (approx 0.04 to 0.42 m) |
| lambda_precip | Rainfall Penalty Weight | 0.20 | Loss coefficient | Penalizes underpredictions during storm events (P > 25 mm/d) |
| lambda_peak | Peak Crest Loss Weight | 0.15 | Loss coefficient | Intensifies quadratic penalty on upper 15th percentile flood stages |
| w_HGB | HistGradientBoosting Weight | 0.40 | Probability simplex | Tree boosting weight in static convex model ensemble |
| w_ET | ExtraTrees Weight | 0.30 | Probability simplex | Extremely randomized trees weight in convex ensemble |
| w_HydroRAG | HydroRAG Neural Core Weight | 0.20 | Probability simplex | Multimodal neural core weight in convex ensemble |
| w_MLP | Deep MLP Weight | 0.10 | Probability simplex | Multilayer perceptron weight in convex ensemble |