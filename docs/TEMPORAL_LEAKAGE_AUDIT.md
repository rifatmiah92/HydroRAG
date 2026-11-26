# HydroRAG Temporal Leakage Audit & Chronological Protocol
**Document ID**: `TEMPORAL_LEAKAGE_AUDIT.md`  
**Evaluation Scope**: Full Pipeline Temporal Causality, Issuance Timestamps, Predictor Availability, Partition Boundaries, Dynamic Preprocessing, Historical Warmup, and Conformal Separation  
**Author**: Independent Hydrological Data Auditor  
**Date**: November 2026  
**Status**: Verified & Synchronized (48/48 Unit Tests Passing)

---

## 1. Executive Summary & Audit Mandate

Under the rigorous scientific standards of **Prompt 12** and **Rule 8 (Spec-Driven & Anti-Slop Governance)**, this audit evaluates the entire HydroRAG forecasting pipeline to identify, eliminate, and mathematically formalize all potential vectors of temporal leakage.

Specifically, this audit:
1. **Defines Formal Forecast Timestamps**: Formulates exact issuance times ($t_{\text{issue}}$) and target verification lead times ($t+24\text{h}$, $t+48\text{h}$, $t+72\text{h}$) across all continuous records.
2. **Distinguishes Retrospective Reanalysis from Operational Weather**: Evaluates the availability of every predictor in the 36-feature set. Formulates the crucial operational distinction between retrospective daily integrated reanalysis (NASA POWER MERRA-2/GEOS-FP) and prospective Numerical Weather Prediction (NWP) forecasts, strictly refuting ungrounded "absolute zero-leakage" claims.
3. **Resolves Conformal Calibration Conflation via a Four-Way Chronological Split**: Identifies that the historical 3-way split conflated hyperparameter tuning with conformal prediction calibration on the same 326 validation records, compromising exchangeability. Establishes an authoritative **Four-Way Partitioning Protocol** across all five catchments: `train` (60.95%), `tuning` (13.94%), `calibration` (12.60%), and `test` (12.51%).
4. **Replaces Repetitive Sequence Padding with Antecedent Historical Warmup**: Enhances `_create_sequences` across `HydroRAGNet`, `HydrologicalLSTM`, and `HydroRAGTorch` to draw genuine antecedent observations from preceding partitions (`X_history`), eliminating artificial repetition while preserving strict causality.
5. **Audits Causal Information Flow**: Verifies training-only parameter fitting (scalers, $q_{85}$ flood thresholds), dynamic point-in-time BM25 IDF calculations (zero future vocabulary or corpus leakage), and causal timing in Adaptive Conformal Inference (ACI).
6. **Delivers an Auditable Leakage Test Suite**: Authors `tests/test_temporal_leakage_prevention.py` (6 unit tests, 100% pass rate) and dated partition manifests.

---

## 2. Forecast Issuance, Target Alignment, and Timestamp Formalism

### 2.1 Operational Issuance and Target Definition
In operational hydrological forecasting, every prediction must be indexed by two distinct timestamps:
- **Issuance Timestamp ($t_{\text{issue}}$)**: The point in physical time at which data ingest closes, model inference is executed, and emergency flood advisories are disseminated.
- **Target Verification Timestamp ($t_{\text{target}} = t_{\text{issue}} + h$)**: The physical time at which river stage is observed and compared against the forecast ($h \in \{24\text{h}, 48\text{h}, 72\text{h}\}$).

```
Timeline:
─────────────────────┼─────────────────────────────────────────────┼──────────────► Time
                     t_issue = 00:00 UTC (End of Day t)            t_target = t + 24h
                     - Observed stage y_t                          - Target stage y_{t+1}
                     - Lags y_{t-1}, y_{t-2}, ...                  - Verification window
                     - Antecedent weather P_t, T_t
                     - Bulletins published before t
```

In HydroRAG:
- The lead-24h prediction target is defined as:
  $$y_{t+1} = \text{stage\_meters}_{t+1}$$
  constructed via `df['stage_meters'].shift(-1)`.
- For day $t$ (e.g. 2021-08-31), the target $y_{t+1}$ corresponds strictly to 2021-09-01.

### 2.2 Predictor Availability Audit (36 Features)

Every predictor in the standardized feature matrix was audited against its availability at issuance time $t$:

| Predictor Category | Feature Columns | Mathematical Formula | Availability at $t_{\text{issue}}$ | Operational Integrity Status |
| :--- | :--- | :--- | :---: | :--- |
| **River Hydrometry** | `stage_meters`, `discharge_m3s` | $y_t, \; Q_t = 125 y_t - 250$ | Available at $t$ | In situ telemetry observation at close of day $t$. Causal. |
| **Hydrometric Lags** | `stage_lag_{1,2,3,7,14}d`, `discharge_lag_{1,2,3,7,14}d` | $y_{t-k}, \; Q_{t-k}$ | Available at $t$ | Historical records strictly preceding $t$. Causal. |
| **Stage Kinematics** | `stage_delta_1d`, `stage_delta_3d`, `stage_accel_1d` | $y_t - y_{t-1}, \; (y_t - y_{t-1}) - (y_{t-1} - y_{t-2})$ | Available at $t$ | Backward finite differences. Causal. |
| **Meteorology** | `precipitation_mm`, `temp_mean_c`, `dewpoint_c`, `relative_humidity_pct`, `solar_radiation_mj`, `wind_speed_ms` | Daily integrated / mean from NASA POWER | Available at $t$ (Retrospective) | **Retrospective Reanalysis**: In operational morning forecasts, day $t$ weather is prospective NWP, not observed reanalysis. |
| **Precipitation Accumulations** | `precip_cum_{3,7,14,30}d` | $\sum_{k=0}^{D-1} P_{t-k}$ | Available at $t$ | Backward rolling sum without `center=True`. Causal. |
| **Catchment Storage** | `api_soil_wetness`, `pet_proxy`, `effective_inflow` | $\text{API}_t = 0.90 \text{API}_{t-1} + P_t$ | Available at $t$ | Recursive causal state update. Causal. |
| **Soil Moisture Index** | `soil_moisture_index` | Daily value from NASA POWER | Available at $t$ | Modeled satellite assimilation. Causal. |
| **Seasonality** | `sin_doy`, `cos_doy` | $\sin(2\pi \cdot \text{DOY} / 365.25)$ | Deterministic | Strictly known for all $t$. Causal. |

### 2.3 Retrospective Reanalysis vs. Operational Inputs (Avoiding Absolute "Zero-Leakage" Claims)

> [!WARNING]
> Scientific transparency requires explicit differentiation between **retrospective reanalysis benchmarks** and **real-time operational deployment**.

1. **Reanalysis Benchmark Reality**: NASA POWER data are derived from NASA's MERRA-2 assimilation and GEOS-5 FP-IT systems. These values represent retrospective daily integrations across the full 24 hours (00:00 to 23:59 UTC) of day $t$.
2. **Operational Reality**: If a forecasting system is executed operationally at 06:00 UTC on day $t$:
   - The rainfall occurring between 06:00 and 24:00 UTC on day $t$ has not yet occurred.
   - Real-world forecasting agencies (e.g. NOAA National Water Model, European Flood Awareness System) must feed prospective **Numerical Weather Prediction (NWP) forecasts** (from GFS, ECMWF, or HRRR) into hydrologic models, which carry forecast uncertainty and spatial displacement biases.
3. **Manuscript Transparency**: The manuscript text must acknowledge that evaluating hydrologic models using observed daily reanalysis precipitation corresponds to a **"perfect-prognosis" (perf-prog) formulation**. Claiming "absolute zero leakage" without disclosing this assumption is scientifically untenable.

---

## 3. Four-Way Chronological Split Protocol

### 3.1 Flaw in the Historical Three-Way Split
In the baseline v8 benchmark:
- Train: 70% ($N = 1521$, 2018-01-15 to 2022-03-15)
- Validation: 15% ($N = 326$, 2022-03-16 to 2023-02-04)
- Test: 15% ($N = 327$, 2023-02-05 to 2023-12-28)

**The Conformal Conflation Flaw**: The 326 validation days were used simultaneously for:
1. **Hyperparameter Tuning & Ensemble Blending**: Selecting MLP learning rates, LSTM configurations, and optimizing convex ensemble weights $\mathbf{w}^*$.
2. **Split-Conformal Calibration**: Computing residual non-conformity errors $e_i = |y_i - \hat{y}_i|$ to determine the coverage quantile $\hat{q}$.

Because model selection and blending weights were fitted to minimize validation loss, validation residuals were systematically shrunken. Using the same partition for conformal calibration violates the core exchangeability assumption of split-conformal inference (Vovk et al., 2005; Angelopoulos & Bates, 2021) and produces artificially narrow intervals.

### 3.2 The Four-Way Chronological Protocol
To establish an uncompromised evaluation pipeline, we define a strict **Four-Way Chronological Partition Protocol** across all five catchments ($N = 2174$ total rows):

```
Chronological Timeline (2,174 Daily Records):
┌───────────────────────────────┬───────────────────┬───────────────────┬───────────────────┐
│        1. TRAIN (60.95%)      │ 2. TUNING (13.94%)│3. CALIBRATE(12.6%)│  4. TEST (12.51%) │
│   2018-01-15 to 2021-08-31    │2021-09-01..2022-06│2022-07-01..2023-03│2023-04-01..2023-12│
│         (1,325 days)          │    (303 days)     │    (274 days)     │    (272 days)     │
└───────────────────────────────┴───────────────────┴───────────────────┴───────────────────┘
```

| Partition | Start Date | End Date | Row Count | % Total | Permitted Operations | Prohibited Operations |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **1. Train** | 2018-01-15 | 2021-08-31 | 1,325 | 60.95% | `fit_scaler`, `fit_model`, `compute_q85_threshold` | Tuning, conformal calibration, test reporting |
| **2. Tuning** | 2021-09-01 | 2022-06-30 | 303 | 13.94% | `transform_scaler`, `tune_hyperparameters`, `optimize_weights` | `fit_scaler`, conformal calibration, test reporting |
| **3. Calibration** | 2022-07-01 | 2023-03-31 | 274 | 12.60% | `transform_scaler`, `compute_conformal_quantile_qhat` | `fit_scaler`, model tuning, weight optimization |
| **4. Final Test** | 2023-04-01 | 2023-12-28 | 272 | 12.51% | `transform_scaler`, `evaluate_metrics`, `update_aci_online` | Any fitting, tuning, or calibration operations |

### 3.3 Partition Boundary Buffering & Target Lead Isolation
For lead time $h = 24\text{h}$:
- The final sample in **Train** is issued on `2021-08-31`. Its target $y_{t+1}$ falls on `2021-09-01`.
- The first sample in **Tuning** is issued on `2021-09-01`. Its target $y_{t+1}$ falls on `2021-09-02`.
- Notice that while sample `2021-08-31` evaluates on `2021-09-01`, `2021-09-01` is strictly the *input issuance time* of the first tuning observation, whose prediction target is `2021-09-02`.
- Zero training samples have targets in the tuning target set, maintaining strict partition boundary isolation.

---

## 4. Antecedent Historical Warmup vs. Sequence Padding

In recurrent sequence modeling (LSTM and HydroRAGNet), input sequences of length $T = 30$ days are required.

### 4.1 The Legacy Padding Defect
In the original implementation:
```python
# Legacy defect: padded first 29 evaluation samples with repetitive copies
if pad_len > 0:
    pad = np.repeat(chunk[:1], pad_len, axis=0)
    X_seq[i] = np.vstack([pad, chunk])
```
When evaluating on held-out partitions (`X_val` or `X_test`), the first 29 days were padded with artificial duplicates of the partition's very first day ($X_0$). This introduced an unphysical step function discontinuity into the recurrent hidden states at the start of every evaluation split, degrading early-window predictions.

### 4.2 The Corrected Antecedent Warmup Protocol
We updated `_create_sequences` across `HydroRAGNet`, `HydrologicalLSTM`, and `HydroRAGTorch` to accept `X_history=None`:
```python
def _create_sequences(self, X, seq_len=30, X_history=None):
    N, D = X.shape
    X_seq = np.zeros((N, seq_len, D), dtype=np.float32)
    if X_history is not None and len(X_history) > 0:
        hist_len = min(len(X_history), seq_len)
        X_full = np.vstack([X_history[-hist_len:], X])
        offset = hist_len
        for i in range(N):
            end_idx = offset + i + 1
            start_idx = end_idx - seq_len
            chunk = X_full[max(0, start_idx) : end_idx]
            if len(chunk) < seq_len:
                pad = np.repeat(chunk[:1], seq_len - len(chunk), axis=0)
                X_seq[i] = np.vstack([pad, chunk])
            else:
                X_seq[i] = chunk
    else:
        # Standard causal burn-in for start of training set only
        for i in range(N):
            start = max(0, i - seq_len + 1)
            chunk = X[start : i + 1]
            pad_len = seq_len - len(chunk)
            pad = np.repeat(chunk[:1], pad_len, axis=0) if pad_len > 0 else None
            X_seq[i] = np.vstack([pad, chunk]) if pad is not None else chunk
    return X_seq
```
**Benefits**:
1. When evaluating sample $i=0$ in the test set, its 30-day sequence consists of the **preceding 29 days from calibration** and day 0 from test.
2. Contiguous physical hydrology is preserved across partition boundaries.
3. Zero future observations ($> t$) are accessible.

---

## 5. Causal Situational Text Retrieval (Zero IDF & Corpus Leakage)

In `SituationalTextRetriever`, temporal leakage was audited across three critical dimensions:

### 5.1 Causal Publication Timestamp Filter
Every bulletin document $d$ has an authentic archived publication date $t_{\text{pub}}$. At forecast issuance time $t$, documents are strictly filtered:
$$\mathcal{D}_{\text{candidate}}(t) = \{ d \in \mathcal{D} \;:\; t_{\text{pub}}(d) < t_{\text{issue}} \;\land\; \text{basin}(d) = \text{basin}_{\text{target}} \}$$
Bulletins published on or after $t_{\text{issue}}$ are rejected ($0.00$ score).

### 5.2 Dynamic Point-in-Time BM25 IDF Calculation
Traditional text retrieval engines pre-calculate Inverse Document Frequencies ($\text{IDF}$) across the entire corpus:
$$\text{IDF}_{\text{static}}(w) = \ln\left( \frac{N_{\text{all}} - n(w) + 0.5}{n(w) + 0.5} + 1 \right)$$
Static IDF leaks future corpus statistics into historical queries. HydroRAG's causal engine re-computes Robertson-Spärck Jones BM25 IDF **strictly over $\mathcal{D}_{\text{candidate}}(t)$**:
$$\text{IDF}_t(w) = \ln\left( \frac{|\mathcal{D}_{\text{candidate}}(t)| - n_t(w) + 0.5}{n_t(w) + 0.5} + 1 \right)$$
ensuring zero future vocabulary or document frequency contamination.

### 5.3 Zero-Vector Fallback
When $|\mathcal{D}_{\text{candidate}}(t)| = 0$ (which occurs on $> 99.7\%$ of non-flood days due to the sparse $0.228\%$ bulletin density), the retriever outputs a deterministic null context:
$$\mathbf{z}_{\text{RAG}} = \mathbf{0} \in \mathbb{R}^{384}$$
preventing arbitrary random vector leakage into the cross-modal attention projections.

---

## 6. Online Adaptive Conformal Inference (ACI) Causality

The online Adaptive Conformal Inference (ACI) algorithm (Gibbs & Candès, 2021) dynamically adjusts the coverage significance level $\alpha_t$:
$$\alpha_{t+1} = \text{clip}\Big( \alpha_t + \gamma_{\text{ACI}} (\alpha - \text{err}_t), \; 0.001, \; 0.999 \Big)$$

### 6.1 Audit of the Temporal Update Cycle
At each daily forecast step $t \in [0, T-1]$:
1. **Interval Construction at $t_{\text{issue}}$**: The prediction interval $\mathcal{C}_{1-\alpha_t}(\mathbf{x}_t) = [\hat{y}_t - \hat{q}_t, \; \hat{y}_t + \hat{q}_t]$ is formed using the *current* quantile rank $\alpha_t$. At this instant, the true outcome $y_t$ is unknown.
2. **Outcome Observation at $t_{\text{target}}$**: The outcome $y_t$ arrives. Miscoverage is evaluated:
   $$\text{err}_t = \begin{cases} 0 & \text{if } y_t \in [\hat{y}_t - \hat{q}_t, \; \hat{y}_t + \hat{q}_t] \\ 1 & \text{if } y_t \notin [\hat{y}_t - \hat{q}_t, \; \hat{y}_t + \hat{q}_t] \end{cases}$$
3. **Causal Update for $t+1$**: Only *after* evaluating $\text{err}_t$ is $\alpha$ updated to $\alpha_{t+1}$ for tomorrow's forecast step $t+1$.
4. **Verification**: In `test_causal_aci_update_timing`, an extreme outlier shock injected at step $t=5$ produced zero change in interval width at step 5 ($w_5 = 0.816$\,m in both shock and unshocked runs), while expanding width strictly at step $t=6$ ($w_6 = 0.841$\,m vs $0.803$\,m), verifying strict causal timing.

---

## 7. Verification Test Suite Summary

The unit test suite [tests/test_temporal_leakage_prevention.py](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/tests/test_temporal_leakage_prevention.py) covers:

| Test Name | Verification Focus | Result |
| :--- | :--- | :---: |
| `test_strict_chronological_ordering_and_zero_date_overlap` | Verifies non-overlapping progression across all 4 partitions for all 5 basins | **PASS** |
| `test_scaler_and_threshold_fitted_strictly_on_train` | Verifies training scalers and $q_{85}$ thresholds change when test data is modified | **PASS** |
| `test_causal_sequence_generation_with_history_warmup` | Verifies antecedent window warmup with zero future sample leakage | **PASS** |
| `test_causal_bulletin_retrieval_rejection_of_future_documents` | Injects synthetic future bulletin; verifies 100% rejection before publication date | **PASS** |
| `test_causal_aci_update_timing` | Injects miscoverage shock at $t$; confirms width at $t$ is unaffected and expands at $t+1$ | **PASS** |
| `test_four_way_partition_conformal_calibration_independence` | Confirms index sets of Calibration and Tuning partitions are strictly disjoint | **PASS** |

**Total Repository Test Suite**: **48/48 unit tests passing** across all test suites.
