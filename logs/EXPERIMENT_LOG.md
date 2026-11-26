# HydroRAG v9 Comprehensive Experiment Log

**Project**: HydroRAG: A Retrieval-Augmented Multimodal and Physics-Informed Deep Learning Framework for Operational River Stage Forecasting  
**Manuscript**: PLOS ONE v9 (Professor-Review Ready)  
**Execution Environment**: Python 3.12 (CPython), Windows 11 Enterprise x64  
**Hardware Platform**: AMD Ryzen 7 PRO 5850U with Radeon Graphics (8 Cores, 16 Threads @ 1.90 GHz, Boost up to 4.40 GHz), 16.0 GB DDR4 RAM  
**Core Dependencies**: NumPy 2.2+, SciPy 1.15+, Pandas 2.2+, Scikit-Learn 1.6+, Statsmodels 0.14+, PyTorch 2.6+, Python-Docx 1.1+  

---

## 1. Experimental Design & Multi-Continental Benchmark Matrix

The HydroRAG experimental campaign evaluates 13 distinct hydrological forecasting models across 5 international analogue catchments and 5 independent random seeds:

- **Benchmark Catchments ($N=5$)**:
  1. `catchment_us_01_ohio`: Ohio River Basin (Allegheny Reach, USA; Humid Continental)
  2. `catchment_us_02_colorado`: Colorado River Basin (Gunnison Reach, USA; Semi-Arid Alpine)
  3. `catchment_eu_03_rhine`: Upper Rhine River Basin (Basel Reach, Switzerland/Germany; Oceanic/Alpine)
  4. `catchment_asia_04_brahmaputra`: Brahmaputra River Basin (Bahadurabad Reach, Bangladesh; Tropical Monsoon)
  5. `catchment_latam_05_parana`: Upper Paraná River Basin (Guaira Reach, Brazil/Paraguay; Subtropical Humid)
- **Random Seeds ($N=5$)**: `[42, 101, 202, 303, 404]`
- **Evaluated Architectures ($N=13$)**:
  1. `00. Persistence (Lag-1)`: $y_{t+1} = y_t$ (Bennett et al., 2013)
  2. `00. Seasonal-Naive (365d)`: $y_{t+1} = y_{t+1-365}$ (Hyndman & Athanasopoulos, 2018)
  3. `1. Linear Regression (LR)`: Ordinary Least Squares with 36 features (Montgomery et al., 2021)
  4. `2. ElasticNet Regularized (EN)`: $\alpha=0.10, \text{l1\_ratio}=0.50$ (Zou & Hastie, 2005)
  5. `3. Ridge Regression (L2)`: L2 Tikhonov regularization $\alpha=1.00$ (Hoerl & Kennard, 1970)
  6. `4. Support Vector Regression (SVR-RBF)`: Radial basis function $C=10.0, \epsilon=0.05$ (Smola & Schölkopf, 2004)
  7. `5. K-Nearest Neighbors (KNN)`: $k=7$, distance-weighted inverse Euclidean (Cover & Hart, 1967)
  8. `6. Multi-Layer Perceptron (Deep MLP)`: 2 hidden layers (64, 32), ReLU, Adam (Dawson & Wilby, 2001)
  9. `7. Extra Trees Ensemble (ET)`: 100 trees, max depth 8, randomized splits (Geurts et al., 2006)
  10. `8. Random Forest Regressor (RF)`: 120 trees, max depth 7, bootstrap aggregation (Breiman, 2001)
  11. `9. Histogram Gradient Boosting (HGB)`: 150 iterations, max depth 6 (Ke et al., 2017)
  12. `10. Recurrent Deep LSTM`: Sequence lookback $T=30$, hidden dim $d_h=64$, Adam (Kratzert et al., 2018)
  13. `11. Global HydroRAG (Ours)`: Multimodal Dual-Stream (LSTM + RAG + CM-TAF + PINN Loss + Ensemble)
- **Total Primary Model Evaluations**: $5 \text{ catchments} \times 5 \text{ seeds} \times 13 \text{ models} = \mathbf{325 \text{ runs}}$.

---

## 2. Leave-One-Component-Out Systematic Ablation Campaign

To dissect the exact mechanism of predictive skill and verify physical regularizer efficacy, 7 distinct architectural variants were evaluated across all 5 catchments and 5 random seeds:

1. **Full HydroRAG Pipeline**: Complete system with text retrieval, CM-TAF attention, precipitation regularizer, continuity filter, and multi-model ensemble.
2. **w/o Situational RAG**: Omits qualitative disaster report text retrieval; sequence model operates on numerical telemetry alone.
3. **w/o CM-TAF Gating**: Replaces cross-modal attention with naive linear concatenation of text embedding and LSTM output.
4. **w/o Precipitation Regularizer**: Omits $\mathcal{L}_{\text{precip}}$ soft penalty from the multi-objective loss function.
5. **w/o Physical Continuity Filter**: Omits post-hoc kinematic stage drop clamp ($P_{\text{eff}} > 25\text{ mm/d} \land \Delta\hat{y} < -5\%$).
6. **w/o Multi-Model Ensemble**: Evaluates standalone neural HydroRAGNet without tree-ensemble blending ($w_{\text{neural}} = 1.0$).
7. **Pure LSTM Sequence Baseline**: Standard unregularized, single-stream recurrent sequence network.
- **Total Ablation Evaluations**: $5 \text{ catchments} \times 5 \text{ seeds} \times 7 \text{ variants} = \mathbf{175 \text{ runs}}$.

---

## 3. Conformal Uncertainty Quantification Protocol

- **Methods**:
  1. **Fixed Split Conformal Prediction** (Vovk et al., 2005; Barber et al., 2021): Finite-sample quantile $\hat{q}$ computed on 326 validation residuals.
  2. **Adaptive Conformal Inference (ACI)** (Gibbs & Candès, 2021, 2024): Nonconformity quantile level dynamically tracked via step-size $\gamma_{\text{ACI}} = 0.01$.
- **Target Significance Levels**:
  - $\alpha = 0.10 \implies$ Nominal 90.0% Coverage.
  - $\alpha = 0.05 \implies$ Nominal 95.0% Coverage.
- **Evaluation Partition**: Held-out test set ($n_{\text{test}} = 327$ daily steps per catchment).

---

## 4. Hardware Latency Benchmarking Protocol

- **Protocol Execution**: `scripts/measure_inference_latency.py`
- **Runs**: 100 untimed burn-in iterations followed by 1,000 recorded single-sample forward iterations.
- **Hardware Mode**: CPU single-thread / multi-thread execution (No GPU acceleration).
- **Latency Breakdown**:
  - Module 1 (Feature Slicing & Robust Normalization): $0.04 \pm 0.02\text{ ms}$ (P95: $0.06\text{ ms}$)
  - Module 2 (Causal Situational Text Retrieval & IDF Scoring): $1.04 \pm 0.29\text{ ms}$ (P95: $1.48\text{ ms}$)
  - Module 3 (LSTM Encoder + CM-TAF Cross-Modal Attention): $2.88 \pm 0.81\text{ ms}$ (P95: $4.29\text{ ms}$)
  - Module 4 (Conformal Calibration Interval Formation): $0.001 \pm 0.000\text{ ms}$ (P95: $0.002\text{ ms}$)
  - **Complete End-to-End Pipeline**: $\mathbf{3.97 \pm 0.94\text{ ms}}$ (Median: $3.65\text{ ms}$, P95: $5.83\text{ ms}$).

---

## 5. Summary of Verified Experimental Findings

1. **Stationary Baseflow Autoregressive Advantage**:
   - Lag-1 Persistence achieves cross-basin mean NSE of $0.935 \pm 0.064$ and RMSE of $0.086 \pm 0.035\text{ m}$.
   - Linear Regression and Ridge Regression achieve cross-basin mean NSE of $0.959 \pm 0.040$ and RMSE of $0.067 \pm 0.024\text{ m}$.
   - In low-gradient regulated systems (Upper Paraná), Persistence achieves an extraordinary NSE of $0.980$ vs. HydroRAG's $0.909$.
2. **HydroRAG Competitive Niche**:
   - HydroRAG achieves cross-basin mean NSE of $0.943 \pm 0.039$, KGE of $0.917 \pm 0.077$, RMSE of $0.096 \pm 0.073\text{ m}$, and MAE of $0.061 \pm 0.031\text{ m}$.
   - Outperforms Recurrent LSTM ($0.923 \pm 0.052$) and non-linear machine learning baselines (SVR $0.874$, KNN $0.848$, ElasticNet $0.890$).
   - Competitive Flood Event Classification: $F_1 = 87.22\% \pm 18.72\%$, matching linear models while exceeding LSTM by $+5.20\%$.
3. **Severe Attention Collapse onto Boundary Lag**:
   - The CM-TAF cross-attention distribution collapses overwhelmingly onto the earliest sequence boundary ($t-30\text{ d}$), with mean weight $0.8920 \pm 0.2290$, selected as argmax in $95.41\%$ of test days.
   - Removing CM-TAF changes cross-catchment mean NSE by only $0.0006$ ($0.9426 \to 0.9420$).
4. **Inactive Physical Continuity Filter & Negligible Regularizer Effect**:
   - The continuity filter was triggered on exactly 0 out of 1,635 test samples.
   - Removing the precipitation regularizer changes cross-catchment mean NSE by only $0.001$ ($0.943 \to 0.942$).
   - The primary driver of performance gains over single recurrent models is multi-model ensemble integration (omitting ensemble drops NSE to $0.918$).
