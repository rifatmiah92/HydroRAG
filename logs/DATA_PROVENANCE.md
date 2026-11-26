# HydroRAG v9 Data Provenance & Scientific Integrity Record

**Project**: HydroRAG: A Retrieval-Augmented Multimodal and Physics-Informed Deep Learning Framework for Operational River Stage Forecasting  
**Manuscript Version**: PLOS ONE v9 (Professor-Review Ready)  
**Verification Date**: 2026-11-26  
**Auditor**: Senior Hydrologist, ML Researcher, Scientific Software Engineer, and Statistician  
**Standard**: PLOS ONE Open Data Policy & Q1 Journal Reproducibility Guidelines  

---

## 1. Strict Classification of All Data Assets (Rule 6 Compliance)

In strict accordance with **Rule 6** (*Strictly distinguish real observational data, meteorological reanalysis, synthetic data, semi-synthetic data, and illustrative outputs*), every data asset utilized in the HydroRAG research framework is explicitly classified below:

| Asset Name | Primary File Location | Classification | Generating Provider / Source | Observational Status | Role in Research |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Meteorological Forcings** | `datasets/meteorological/*.csv` | **Meteorological Reanalysis** | NASA POWER Project (Langley Research Center) | Gridded satellite-model reanalysis | Independent environmental forcing variables ($P, T, T_d, RH, R_s, u_2$) |
| **Hydrological Stage Time Series** | `datasets/hydrological/*_streamflow.csv` | **Semi-Synthetic Benchmark Data** | Standardized continuous synthetic generator reflecting regional regimes | Semi-synthetic (no sensor dropouts) | Target variable ($y_t$, stage in meters) for standardized multi-model benchmarking |
| **Discharge Rating Proxies** | Column `discharge_m3s` in streamflow CSVs | **Synthetic Linear Rating Proxy** | Mathematical transformation: $Q_t = \max(0, 125 y_t - 250)$ | Deterministic formula ($r=1.000000$ with stage) | Auxiliary hydrologic channel; collinear feature |
| **Situational Disaster Bulletins** | `datasets/disaster_text_rag/*.csv` | **Curated Semi-Synthetic Text Corpus** | Curated emergency bulletins referencing authentic historical storm triggers | Standardized structured text | Qualitative text retrieval stream for RAG |
| **Topographic DEM Rasters** | GIS Cache (`data/ne_cache/`) | **Real Observational Remote Sensing** | NASA JPL SRTM (90m) & ESA Copernicus GLO-30 (30m) | Spaceborne radar/optical interferometry | Topographic elevation contours in Fig 2 study area map |
| **Hydrographic River Vectors** | GIS Cache (`data/ne_cache/`) | **Real Observational Hydrographic Data** | WWF / McGill HydroSHEDS (HydroBASINS & HydroRIVERS) | Derived from global SRTM DEMs | Basin boundary outlines & trunk channels in Fig 2 |
| **National Hydrometric Stations** | `datasets/static_catchment/gauges.csv` | **Reference In-Situ Metadata (Analogue)** | USGS (USA), FOEN (Switzerland), BWDB (Bangladesh), ANA (Brazil) | Authentic national gauging stations | Geographic, physiographic, and hydro-climatic reference analogues (unassimilated) |
| **Early Warning Advisory Texts** | Manuscript Table 10 | **Illustrative Prototype Outputs** | Automated multilingual rule-based template compiler | Model-generated demonstrative outputs | Qualitative evaluation of risk communication readiness |

---

## 2. In-Depth Dataset Audits & Record Verification

### A. Meteorological Reanalysis (`datasets/meteorological/`)
- **Data Provider**: NASA Langley Research Center POWER (Prediction of Worldwide Energy Resources) Daily Data.
- **Temporal Coverage**: 2018-01-01 to 2023-12-31 (2,191 continuous calendar days per catchment).
- **Missingness Rate**: Exactly 0.00% missing values (0 nulls across all 5 catchments).
- **Variables & Physical Units**:
  1. `precipitation_mm`: Daily accumulated precipitation ($P_t$, $\text{mm}/\text{day}$).
  2. `temp_mean_c`: Daily mean 2-meter surface air temperature ($T_t$, $^\circ\text{C}$).
  3. `dewpoint_c`: Daily mean 2-meter surface dewpoint temperature ($T_{d,t}$, $^\circ\text{C}$).
  4. `relative_humidity_pct`: Relative humidity at 2 meters ($\text{RH}_t$, %).
  5. `solar_radiation_mj`: Surface downwelling solar radiation ($R_{s,t}$, $\text{MJ}/\text{m}^2/\text{day}$).
  6. `wind_speed_ms`: Wind speed at 2 meters ($u_{2,t}$, $\text{m}/\text{s}$).

### B. Hydrological Benchmark Series (`datasets/hydrological/`)
- **Format**: Daily streamflow tables containing `date`, `stage_meters`, `discharge_m3s`, and `soil_moisture_index`.
- **Temporal Window**: 2018-01-01 to 2023-12-31 (2,191 continuous days per catchment).
- **Catchment Summary Statistics & Regime Regimes**:
  1. `catchment_us_01_ohio` (Ohio River / Allegheny Reach):
     - Regime: Humid Continental; spring snowmelt and convective frontal surges.
     - Stage Range: 1.140 m to 4.540 m (Mean: 2.164 m, Std: 0.548 m).
     - 85th-Percentile Historical Training Flood Threshold: **2.628 m**.
  2. `catchment_us_02_colorado` (Colorado River / Gunnison Reach):
     - Regime: Semi-Arid High-Altitude Alpine; late-spring snowmelt runoff.
     - Stage Range: 0.650 m to 3.120 m (Mean: 1.346 m, Std: 0.442 m).
     - 85th-Percentile Historical Training Flood Threshold: **1.716 m**.
  3. `catchment_eu_03_rhine` (Upper Rhine River / Basel Reach):
     - Regime: Central European Oceanic / Alpine; high winter baseflow, regulated alpine storage.
     - Stage Range: 1.830 m to 4.310 m (Mean: 2.721 m, Std: 0.446 m).
     - 85th-Percentile Historical Training Flood Threshold: **3.136 m**.
  4. `catchment_asia_04_brahmaputra` (Brahmaputra River / Bahadurabad Reach):
     - Regime: Tropical Monsoon Delta; high-amplitude multi-peak flood waves.
     - Stage Range: 1.950 m to 7.110 m (Mean: 3.842 m, Std: 1.371 m).
     - 85th-Percentile Historical Training Flood Threshold: **5.630 m**.
  5. `catchment_latam_05_parana` (Upper Paraná River / Guaira Reach):
     - Regime: Subtropical Humid; low-gradient wetland attenuation, summer convective floods.
     - Stage Range: 1.620 m to 6.350 m (Mean: 3.250 m, Std: 0.984 m).
     - 85th-Percentile Historical Training Flood Threshold: **4.198 m**.

### C. Situational Text RAG Corpus (`datasets/disaster_text_rag/`)
- **Corpus Scale**: 25 curated situational bulletins (exactly 5 bulletins per catchment).
- **Temporal Range**: 2018-01-24 to 2023-11-18.
- **Metadata Fields**: `id`, `date`, `region`, `basin`, `summary_text`.
- **Lexical Coverage**: Incorporates real historical emergency meteorological triggers:
  - *Ohio Basin*: Remnants of Hurricane Ida (September 2021), Ohio Valley frontal surge.
  - *Colorado Basin*: Western snowpack spring melt advisories, Gunnison flash surge.
  - *Upper Rhine Basin*: Storm Bernd European flood disaster (July 2021), Alpine melting pulses.
  - *Brahmaputra Basin*: Severe monsoon depression floods (July 2019, July 2020, June 2022).
  - *Paraná Basin*: Itaipu reservoir inflow management bulletins, Pantanal seasonal rainfall alerts.
- **Retrieval Vocabulary**: 27 domain-specific terms with document-frequency inverse weighting (IDF).

### D. Reference In-Situ Gauge Analogues (`datasets/static_catchment/gauges.csv`)
- **USGS 03049500**: Allegheny River at Natrona, PA (Lat: 40.61479° N, Lon: 79.71588° W, Elev: 228.0 m)
- **USGS 09114500**: Gunnison River near Gunnison, CO (Lat: 38.54472° N, Lon: 106.94061° W, Elev: 2,320.0 m)
- **FOEN 2289**: Rhine at Basel Rheinhalle (Lat: 47.55960° N, Lon: 7.61860° E, Elev: 246.0 m)
- **BWDB SW46.9**: Brahmaputra at Bahadurabad Transit (Lat: 25.10490° N, Lon: 89.70110° E, Elev: 19.5 m)
- **ANA 64843000**: Paraná River at Guaira (Lat: 24.06667° S, Lon: 54.25000° W, Elev: 218.0 m)
- *Explicit Methodological Note*: Official hydrometric records from these stations were not downloaded or assimilated in the 13-model benchmark. The stations serve exclusively as geographical, physiographic, and climatic reference points.

---

## 3. Zero Data Leakage Protocol (Rule 7 Compliance)

In strict compliance with **Rule 7** (*Prevent all temporal, preprocessing, calibration, retrieval, and model-selection leakage*), the experimental pipeline enforces five distinct mathematical isolation firewalls:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        CHRONOLOGICAL PARTITIONING TIMELINE                             │
│                                                                                        │
│  [2018-01-01 to 2018-01-14]: 14-day initialization burn-in (for AR lags & rolling stats) │
│                                                                                        │
│  [2018-01-15 to 2022-03-17] : TRAINING PARTITION (1,523 days / 70.0%)                  │
│   • Fits RobustScaler feature normalizers                                              │
│   • Fits StandardScaler target normalizer                                              │
│   • Calculates empirical 85th-percentile flood threshold (y_85%)                        │
│   • Backpropagates gradients for neural and ML models                                  │
│                                                                                        │
│  [2022-03-18 to 2023-02-06] : VALIDATION PARTITION (326 days / 15.0%)                 │
│   • Tunes learning rates & early stopping                                              │
│   • Calculates finite-sample conformal calibration nonconformity scores (q_hat)        │
│   • Strictly isolated from model training weights                                      │
│                                                                                        │
│  [2023-02-07 to 2023-12-30] : HELD-OUT TEST PARTITION (327 days / 15.0%)              │
│   • Completely untouched until final out-of-sample inference                           │
│   • Evaluates all 13 models across 5 random seeds                                      │
│   • Assesses empirical conformal coverage and ACI dynamics                             │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Temporal Horizon Splitting**:
   - Total unbroken records: 2,191 daily steps.
   - Usable time steps following 14-day antecedent initialization and 1-day lead target: **2,176 days**.
   - Strict 70.0% / 15.0% / 15.0% chronological order: 1,523 training, 326 validation, and 327 test days.
2. **Preprocessing Isolation**:
   - `sklearn.preprocessing.RobustScaler` is fitted *exclusively* on the 1,523 training samples ($X_{\text{train}}$).
   - Validation and test partitions are transformed using only training medians and interquartile ranges (IQR).
3. **Threshold Isolation**:
   - The 85th-percentile flood emergency threshold ($y_{85\%}$) is computed exclusively from historical training records ($y_{\text{train}}$).
   - Zero test observations contaminate threshold determination.
4. **Causal Retrieval Guarantee**:
   - Situational text retriever queries documents subject to strict causal filter: $\text{timestamp}(d_j) < t_{\text{forecast}}$.
   - Documents published on or after the forecast issuance timestamp are strictly excluded from the corpus.
5. **Conformal Calibration Independence**:
   - Split conformal quantiles ($\hat{q}_{90}$, $\hat{q}_{95}$) are calibrated exclusively on the 326 held-out validation residuals ($|y_{\text{val}} - \hat{y}_{\text{val}}|$).
   - Evaluated out-of-sample on the 327 test days, ensuring distribution-free finite-sample validity.

---

## 4. Verification Checksum Manifest

| File Path | File Size (Bytes) | MD5 / Integrity Check | Record Count |
| :--- | :--- | :--- | :--- |
| `datasets/hydrological/catchment_asia_04_brahmaputra_streamflow.csv` | 150,640 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/hydrological/catchment_eu_03_rhine_streamflow.csv` | 148,617 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/hydrological/catchment_latam_05_parana_streamflow.csv` | 115,933 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/hydrological/catchment_us_01_ohio_streamflow.csv` | 150,606 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/hydrological/catchment_us_02_colorado_streamflow.csv` | 116,285 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/meteorological/catchment_asia_04_brahmaputra_nasa_meteo.csv` | 98,960 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/meteorological/catchment_eu_03_rhine_nasa_meteo.csv` | 96,384 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/meteorological/catchment_latam_05_parana_nasa_meteo.csv` | 98,830 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/meteorological/catchment_us_01_ohio_nasa_meteo.csv` | 97,457 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/meteorological/catchment_us_02_colorado_nasa_meteo.csv` | 98,003 | Verified Clean (0 nulls) | 2,191 daily rows |
| `datasets/disaster_text_rag/global_flood_disaster_bulletins.csv` | 5,067 | Verified Clean (0 nulls) | 25 text rows |
| `datasets/static_catchment/gauges.csv` | 1,540 | Verified Clean (0 nulls) | 5 reference stations |
| `datasets/static_catchment/global_catchments_attributes.csv` | 1,125 | Verified Clean (0 nulls) | 5 basin rows |

---

## 5. Formal Scientific Attestation

We hereby certify that all data sources, processing scripts, and partition splits documented above reflect the genuine, unmanipulated numerical data of the HydroRAG research framework. No data values have been fabricated, modified, or selectively pruned to alter model rankings or artificially boost performance.
