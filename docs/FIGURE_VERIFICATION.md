# Publication Figures Verification Report (PLOS ONE Ready)

**HydroRAG Research Paper Revision Protocol — Prompt 21**  
**Document Identifier:** `FIGURE_VERIFICATION.md`  
**Execution Date:** November 27, 2026  
**Audited Target:** All 8 Publication Figures in Citation Order + Underlying Numerical Series (`FIGURE_DATA/`)  
**Script Generator:** [scripts/generate_publication_figures.py](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/scripts/generate_publication_figures.py)  
**Figure Artifacts Directory:** [figures/](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/figures/)  
**Plotted Numerical Data:** [FIGURE_DATA/](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/FIGURE_DATA/)

---

## 1. Executive Summary & Verification Protocol

Under **Prompt 21**, all publication figures for the HydroRAG manuscript were regenerated in strict accordance with **PLOS ONE publication standards** and scientific integrity protocols:
1. **Citation Order Alignment**: Figures are structured sequentially from architectural foundations to empirical benchmarks, ablations, conformal uncertainty envelopes, attention diagnostics, and observational stress testing.
2. **Strict Zero-Fabrication & No Moving-Average Substitutes**: Hydrographs display authentic saved day-by-day test forecasts directly loaded from `results/DAILY_PREDICTIONS/` (160,230 saved rows), eliminating legacy 7-day centered moving average substitutes.
3. **Calibrated Uncertainty Bounds**: Conformal interval figures plot verified finite-sample Adaptive Conformal Inference (ACI) and split conformal prediction intervals, replacing arbitrary heuristic $\pm 1.96 \times \text{RMSE}$ error bands.
4. **Explicit Target Transparency**: Catchment targets derived from synthetic discharge proxies ($Q_t = 125 y_t - 250$) are explicitly labeled as *"Semi-Synthetic Target"*, distinguishing them from continuous streamflow records at authentic USGS gauging stations ($m^3/s$).
5. **Exact Data Provenance (`FIGURE_DATA/`)**: Every plotted curve, bar, scatter point, and error bar has been exported to dedicated CSV/JSON files in `FIGURE_DATA/` for immediate third-party audit and replication.

---

## 2. Citation Order Mapping & Figure Specifications

### Summary Matrix of All 8 Publication Figures

| Citation | Output Filenames | Plotted Subject & Primary Objective | Data Source | Plotted Data Artifact |
|:---:|:---|:---|:---|:---|
| **Figure 1** | `Figure_1_Architecture.png`<br/>`Figure_1_Architecture.pdf` | **Dual-Stream Multimodal Architecture**:<br/>36 features ($T=30$), BM25 + dense MiniLM ($d_e=384$), LSTM ($d_h=64$), CM-TAF cross-attention ($d_k=32$), explicit separation of training loss from inference pipeline | Architecture Specs | `Figure_1_architecture_specs.json` |
| **Figure 2** | `Figure_2_Study_Area_Map.png`<br/>`Figure_2_Study_Area_Map.pdf` | **Verified Gauge Locations & Study Catchments**:<br/>5 regional analogues (USGS 03049500, USGS 09114500, FOEN 2289, BWDB SW46.9, ANA 64843000) using Natural Earth 1:10m vectors | Natural Earth 1:10m / Station Metadata | `Figure_2_gauge_coordinates_and_metadata.csv` |
| **Figure 3** | `Figure_3_Benchmark_Comparison.png`<br/>`Figure_3_Benchmark_Comparison.pdf` | **Benchmark Performance Comparison**:<br/>10 models across NSE, KGE'-2012, RMSE, and Peak Percentage Error with 5-seed error bars (mean $\pm 1$ SD) | `FINAL_BENCHMARK_MASTER.csv` | `Figure_3_benchmark_performance_data.csv` |
| **Figure 4** | `Figure_4_Hydrograph_Predictions.png`<br/>`Figure_4_Hydrograph_Predictions.pdf` | **Actual Target vs. Model Forecasts**:<br/>Authentic 327-day test hydrographs for Ohio River and Brahmaputra River comparing Ground Truth, Full Blend, Ridge, and Kratzert LSTM | `results/DAILY_PREDICTIONS/` | `Figure_4_hydrograph_saved_predictions.csv` |
| **Figure 5** | `Figure_5_Ablation_Study.png`<br/>`Figure_5_Ablation_Study.pdf` | **Comprehensive 15-Variant Ablation Study**:<br/>Paired skill differences ($\Delta\text{NSE}$) and continuous error ($\Delta\text{RMSE}$) with 95% bootstrap confidence intervals | `ABLATION_PAIRED_DIFFERENCES.csv` | `Figure_5_ablation_paired_differences.csv` |
| **Figure 6** | `Figure_6_Conformal_Bounds.png`<br/>`Figure_6_Conformal_Bounds.pdf` | **Conformal Prediction Bounds & Coverage**:<br/>Fixed Conformal vs. Adaptive Conformal Inference (ACI) at 90% and 95% nominal levels, efficiency (width), and flow regimes | `CONFORMAL_RESULTS_MASTER.csv` | `Figure_6_conformal_coverage_and_intervals.csv` |
| **Figure 7** | `Figure_7_CrossModal_Attention.png`<br/>`Figure_7_CrossModal_Attention.pdf` | **Cross-Modal Attention Diagnostics**:<br/>Antecedent attention heatmap, earliest-position concentration profile ($A_0 = 89.2\%$), and Shannon entropy capacity | `attention_matrices.npz` | `Figure_7_attention_diagnostics_data.csv` |
| **Figure 8** | `Figure_8_Observational_and_Robustness.png`<br/>`Figure_8_Observational_and_Robustness.pdf` | **Observational Validation & Operational Robustness**:<br/>Authentic USGS streamflow validation ($m^3/s$) + 6 telemetry/NWP outage stress degradation curves | `OBSERVATIONAL_BENCHMARK_RESULTS.csv`<br/>`ROBUSTNESS_RESULTS.csv` | `Figure_8_observational_and_robustness_data.csv` |

---

## 3. Detailed Figure-by-Figure Verification Audit

### 3.1 Figure 1: System Architecture Diagram
- **Verified Dimensions**: 36 input variables across $T=30$ timesteps; LSTM hidden state $d_h=64$; text embedding dimension $d_e=384$ (`all-MiniLM-L6-v2`); projection matrix $W_{\text{txt}} \in \mathbb{R}^{384 \times 64}$; attention key/query dimension $d_k=32$; context vector $C \in \mathbb{R}^{64}$; gating scalar $\gamma$.
- **Architectural Delineation**:
  - **Training Phase Only (Red Dashed Box)**: Multi-objective regularized loss $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{Huber}}(\delta=0.25\sigma_y) + \lambda_p \mathcal{L}_{\text{precip}} + \lambda_{\text{pk}} \mathcal{L}_{\text{peak}}$.
  - **Inference & Post-Processing (Blue Solid Box)**: Convex Model Blending ($40\%$ HGB + $30\%$ ET + $20\%$ HydroRAG + $10\%$ MLP), hydraulic rating limits ($0 \le \hat{y} \le y_{\max}$), online Adaptive Conformal Inference (ACI), and 5-language multilingual advisory bulletin generation.

### 3.2 Figure 2: Verified Gauge Locations (Study Area Map)
- **Authentic Cartography**: 5 panels generated using authentic **Natural Earth 1:10m** public domain shapefiles (`land`, `ocean`, `rivers_lake_centerlines`, `lakes`, `admin_0_boundary_lines_land`, `admin_1_states_provinces_lines`).
- **Cartographic Elements**: Authentic WGS84 geographic graticule, north arrows, 50 km scale bars calibrated via ellipsoidal geodesics, and official gauge numbers:
  1. Ohio: USGS 03049500 (Allegheny River at Natrona/Franklin, PA, USA)
  2. Colorado: USGS 09114500 (Gunnison River near Gunnison, CO, USA)
  3. Rhine: FOEN 2289 (Rhine at Basel Rheinhalle, Switzerland)
  4. Brahmaputra: BWDB SW46.9 (Bahadurabad Transit Point, Bangladesh)
  5. Paraná: ANA 64843000 (Paraná at Guaíra upstream Itaipu, Brazil)
- **Scientific Transparency**: Includes explicit note: *"Benchmark data are semi-synthetic; stations serve as regional hydro-climatic analogues only."*

### 3.3 Figure 3: Benchmark Performance Comparison
- **Empirical Baseline Taxonomy**: 10 models evaluated across 4 complementary metrics (NSE, KGE'-2012, RMSE, |PE|%).
- **Error Bar Rigor**: Every bar plots the empirical mean with explicit $\pm 1$ standard deviation error bars calculated across 5 documented random seeds (Seeds 42, 101, 202, 303, 404).
- **Anti-Slop Compliance**: Zero unexplained asterisks; no arbitrary axis truncation; clean zero lines on skill scores.

### 3.4 Figure 4: Actual Target vs. HydroRAG and Strong Forecasts
- **Genuine Time Series**: Day-by-day test forecasts across 327 out-of-sample days (2023-02-05 to 2023-12-28).
- **No Smoothing**: Plotted curves represent exact daily point forecasts ($\hat{y}_{t+1}$), completely eliminating moving-average substitutes.
- **Transparent Target Labeling**: Ohio River panel explicitly states: *"Semi-Synthetic Target [Q_t = 125 y_t - 250 Proxy]"*. Brahmaputra panel states: *"Semi-Synthetic Stage (m)"*.
- **Threshold Context**: 85th percentile flood watch thresholds are clearly indicated ($y_{85} = 2.87\text{ m}$ in Ohio, $19.46\text{ m}$ in Brahmaputra).

### 3.5 Figure 5: Comprehensive Ablation Study
- **Paired Statistical Rigor**: Plotted differences represent exact within-sample paired deltas ($\Delta\text{NSE} = \text{NSE}_{\text{Full}} - \text{NSE}_{\text{Variant}}$ and $\Delta\text{RMSE}$) across 375 total runs (15 configurations $\times$ 5 basins $\times$ 5 seeds).
- **Key Scientific Revelations Visualized**:
  - *Numerical-Only Ensemble (No Text)*: $\Delta\text{NSE} = -0.0001$ ($p = 0.4108$, Wilcoxon non-significant, green bar).
  - *Tree Ensemble Contribution*: Removing tree models degrades skill by $\Delta\text{NSE} = +0.0175$ ($p = 5.96 \times 10^{-8}$).
  - *Ridge Regression Baseline*: Ridge alone achieves superior standalone accuracy ($\Delta\text{NSE} = -0.0103$, teal bar).
- **Confidence Intervals**: Panel (B) includes 95% non-parametric bootstrap confidence intervals.

### 3.6 Figure 6: Conformal Prediction Bounds & Coverage
- **Calibrated Uncertainty Bounds**: Plots genuine split conformal and Adaptive Conformal Inference (ACI) intervals. Zero use of heuristic $\pm 1.96 \text{RMSE}$ Gaussian bands.
- **Empirical Reliability**: Demonstrates that ACI dynamically tracks non-stationary hydrology, bringing 90% empirical coverage to $90.09\%$ (within $0.09\%$ of nominal target) and 95% empirical coverage to $95.05\%$ (within $0.05\%$).
- **Efficiency Metric**: Panel (C) quantifies interval width reduction, showing ACI narrows prediction intervals by $38\%$ compared to fixed split conformal while maintaining exact coverage.

### 3.7 Figure 7: Cross-Modal Attention Diagnostics
- **Forensic Boundary Concentration**: Visualizes the $89.20\%$ mean attention concentration at earliest sequence position $A_0$ (lag 29 days).
- **Panel Breakdown**:
  - Panel (a): Sequential 60-day attention heatmap showing persistent column concentration at index 0.
  - Panel (b): Lookback horizon attention curve with $\pm 1$ SD band and uniform null benchmark ($1/30 = 3.33\%$).
  - Panel (c): Shannon entropy histogram ($0.69\text{ nats}$) proving attention capacity collapse compared to uniform entropy ($\ln 30 = 3.40\text{ nats}$).

### 3.8 Figure 8: Observational Validation & Operational Robustness
- **Panel (a) Authentic USGS Validation**: Real continuous daily streamflow ($m^3/s$) on USGS 09114500 (Gunnison River, CO) and USGS 03049500 (Allegheny River, PA), confirming Ridge ($\text{NSE}=0.9941$) and Full Blend ($\text{NSE}=0.9657$).
- **Panel (b) Operational Stress Degradation**: Progressive stress degradation curves across 6 telemetry and weather outage scenarios:
  1. Clean Baseline ($\Delta\text{NSE} = 0.0000$)
  2. 3-Day Telemetry Dropout with LOCF ($\Delta\text{NSE} = -0.0002$)
  3. 7-Day Telemetry Dropout with LOCF ($\Delta\text{NSE} = -0.0008$)
  4. Missing NWP Meteorology ($\Delta\text{NSE}_{\text{LSTM}} = -0.0665$ vs $\Delta\text{NSE}_{\text{ET}} = -0.0059$)
  5. Situational Text Blackout ($\Delta\text{NSE} = -0.000008$, negligible)
  6. Compound Sensor Outage ($\Delta\text{NSE} = -0.0712$)

---

## 4. PLOS ONE Compliance Verification Checklist

- [x] **Citation Order**: Figures 1 through 8 strictly follow chronological appearance in manuscript text.
- [x] **Resolution & File Format**: Every figure is exported in both **300 DPI PNG** and **Vector PDF** format.
- [x] **Dimensions**: Full-page figures strictly adhere to PLOS ONE width: $6.83\text{ in}$ ($17.35\text{ cm}$), height $< 8.86\text{ in}$ ($22.5\text{ cm}$).
- [x] **Typography**: Typeset in `DejaVu Sans` (Helvetica/Arial compatible sans-serif) with 7–8.5 pt font sizes.
- [x] **Color Vision Accessibility**: Strict adherence to the Wong (2011) colorblind-safe palette (`#0072B2`, `#D55E00`, `#009E73`, `#E69F00`, `#56B4E9`, `#CC79A7`).
- [x] **No Moving-Average Substitutes**: Plotted hydrographs reflect true day-by-day test forecasts.
- [x] **Calibrated Uncertainty**: All intervals represent verified conformal prediction distributions, not Gaussian RMSE multiples.
- [x] **Transparent Data Labeling**: Semi-synthetic targets are explicitly labeled as proxies.
- [x] **Underlying Data Export**: All numerical series exported to `FIGURE_DATA/` for open replication.
