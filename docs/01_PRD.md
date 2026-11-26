# Product Requirements Document (PRD): HydroRAG v9

## 1. Executive Summary & Problem Statement
Operational river stage and streamflow forecasting across transboundary international river basins faces a critical trilemma:
1. **Computational Latency & Data Scarcity**: Process-based hydrodynamic models (HEC-RAS, MIKE) require detailed bathymetric surveys and high compute, making them impractical for rapid emergency alerts across uncooperative borders.
2. **Qualitative Intelligence Omission**: Standard deep sequence models (LSTM, Transformers) ingest purely numerical telemetry, completely ignoring unstructured qualitative disaster bulletins, dam operations, and emergency situation reports.
3. **Physical Inconsistency & Uncalibrated Uncertainty**: Unconstrained sequence networks can extrapolate unphysically during extreme events and provide heuristic or uncalibrated confidence bounds that jeopardize civil evacuation decisions.

HydroRAG solves this trilemma by coupling:
- Structured 36-feature hydro-meteorological telemetry sequences.
- Causal dense-sparse vector retrieval over disaster situation reports ($t_{\text{pub}} < t$).
- Cross-Modal Temporal Attention Fusion (CM-TAF).
- An auxiliary precipitation regularizer.
- Multi-model ensemble integration (HGB 40%, ET 30%, HydroRAGNet 20%, MLP 10%).
- Distribution-free conformal prediction bounds (Split Conformal and Adaptive Conformal Inference).

---

## 2. Target Personas & Operational Journeys
- **Primary Persona**: National & Regional Flood Early Warning Forecaster / Civil Protection Agency Officer.
- **Operational Journey**:
  1. *Daily Ingestion*: Automated sensor ingestion at 06:00 UTC (precipitation, temperature, stage).
  2. *Causal Bulletin Assimilation*: Querying indexed regional disaster bulletins published prior to issuance.
  3. *Inference & Uncertainty Mapping*: Forward pass executed in $< 5\text{ ms}$ on standard workstation CPU, generating 24-h stage forecast with certified 90% and 95% conformal bounds.
  4. *Multi-Tier Warning Generation*: Rule-based threshold exceedance evaluation generating multilingual public advisories.

---

## 3. Key Performance Indicators (KPIs) & Target Metrics
- **Predictive Skill**: Cross-basin mean $\text{NSE} \ge 0.930$, $\text{KGE} \ge 0.900$, $\text{RMSE} < 0.12\text{ m}$.
- **Extreme Event Classification**: Flood warning $F_1 \ge 85.0\%$, outperforming standard recurrent LSTM ($82.02\%$).
- **Statistical Significance**: Statistically significant error reductions ($p_{\text{Holm}} < 0.05$) over standard non-linear baselines in $\ge 3/5$ basins.
- **Conformal Coverage Reliability**: Empirical test coverage within $\pm 2.0\%$ of nominal confidence levels ($88.0\% - 92.0\%$ for 90% CI; $93.0\% - 97.0\%$ for 95% CI).
- **Inference Latency**: Single-sample end-to-end CPU execution time $< 10.0\text{ ms}$ ($< 5.0\text{ ms}$ average).

---

## 4. Strict "Out of Scope" (Non-Goals)
- **Non-Goal 1**: Replacing distributed 2D hydraulic flood inundation mapping; HydroRAG targets 24-h point-scale gauge stage forecasting.
- **Non-Goal 2**: Deploying billion-parameter LLMs for real-time inference; the framework uses lightweight, low-latency TF-IDF semantic projections ($d_e=64, d_h=64$).
- **Non-Goal 3**: Claiming physical perfection; the study explicitly documents that the precipitation regularizer and continuity clamp had negligible impact on this benchmark.
- **Non-Goal 4**: Claiming real-world observational gauge validation; the evaluation is transparently designated as a standardized semi-synthetic benchmark.
