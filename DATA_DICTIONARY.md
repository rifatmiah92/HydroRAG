# HydroRAG Research Framework: Official Data Dictionary

**Document Version**: 1.0 (Audit Baseline)  
**Standard**: Open Hydrologic Science & Machine Learning Metadata Architecture  
**Scope**: All raw observational, reanalysis, processed features, static physiographic attributes, and target matrices.

---

## 1. Raw Hydrological & Meteorological Telemetry (`datasets/`)

### 1.1 Streamflow Series (`datasets/hydrological/*_streamflow.csv`)

| Variable Name | Storage Type | Physical Units | Valid Range | Physical Definition & Hydrological Role | Provenance & Authenticity Status |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `date` | String (`YYYY-MM-DD`) | Calendar Date | 2018-01-01 to 2023-12-31 | Daily timestamp corresponding to 00:00 UTC hydrometric reporting. | Authentic chronological timeline (2,191 days, 0 gaps, 0 duplicates). |
| `stage_meters` | Float64 | Meters ($m$) | $[1.8841, 9.6438]$ | Water surface elevation above local gauging station datum ($y_t$). Primary target variable. | Semi-synthetic continuous benchmark series. High lag-1 memory ($r \approx 0.94-0.99$). |
| `discharge_m3s` | Float64 | $\text{m}^3/\text{s}$ | $[-14.4885, 955.4725]$ | River discharge rate ($Q_t$). Auxiliary hydrological state. | **Deterministic Linear Proxy**: $Q_t = 125 y_t - 250$ ($r=1.000000$). Contains **290 invalid negative records** where $y_t < 2.0\text{ m}$. |
| `soil_moisture_index` | Float64 | Dimensionless | $[0.0000, 0.2521]$ | Catchment soil moisture index. | **Static Constant**: Constant value per catchment (std = 0.000000). Provides zero dynamic temporal variance. |

### 1.2 Meteorological Forcings (`datasets/meteorological/*_nasa_meteo.csv`)

| Variable Name | Storage Type | Physical Units | Valid Range | Physical Definition & Hydrological Role | Provenance & Authenticity Status |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `date` | String (`YYYY-MM-DD`) | Calendar Date | 2018-01-01 to 2023-12-31 | Daily timestamp corresponding to NASA POWER 24-h UTC integration. | Authentic chronological timeline (2,191 days, 0 gaps, 0 duplicates). |
| `precipitation_mm` | Float64 | Millimeters ($mm/day$) | $[0.00, 127.12]$ | Total liquid-equivalent daily precipitation ($P_t$). Primary driving forcing for runoff generation. | NASA POWER MERRA-2 assimilation (`PRECTOTCORR`). Authentic reanalysis data. |
| `temp_mean_c` | Float64 | Degrees Celsius ($^\circ\text{C}$) | $[-18.40, 33.87]$ | Daily mean 2-meter air temperature ($T_t$). Drives evapotranspiration and snowmelt onset. | NASA POWER MERRA-2 assimilation (`T2M`). Authentic reanalysis data. |
| `solar_radiation_mj`| Float64 | $\text{MJ}/\text{m}^2/\text{day}$ | $[0.72, 34.58]$ | All-sky surface downwelling shortwave solar radiation ($R_{s,t}$). Radiation driver for PET. | NASA POWER MERRA-2 assimilation (`ALLSKY_SFC_SW_DWN`). Authentic reanalysis data. |
| `dewpoint_c` | Float64 | Degrees Celsius ($^\circ\text{C}$) | $[-20.69, 28.31]$ | Daily mean 2-meter dew point temperature ($T_{\text{dew},t}$). Proxy for absolute humidity. | NASA POWER MERRA-2 assimilation (`T2MDEW`). Authentic reanalysis data. |
| `relative_humidity_pct` | Float64 | Percentage ($\%$) | $[8.75, 99.45]$ | Daily mean 2-meter relative humidity ($RH_t$). Governs atmospheric vapor pressure deficit. | NASA POWER MERRA-2 assimilation (`RH2M`). Authentic reanalysis data. |
| `wind_speed_ms` | Float64 | Meters/second ($m/s$) | $[0.00, 8.37]$ | Daily mean 2-meter horizontal wind speed ($u_2$). Governs aerodynamic boundary layer conductance. | NASA POWER MERRA-2 assimilation (`WS2M`). Authentic reanalysis data. |

---

## 2. Processed Features Schema (`datasets/processed/`)

> [!IMPORTANT]
> **Architectural Schema Divergence**: There are two distinct 36-feature schemas in the repository:
> - **Schema A (Pre-computed CSVs & Tensors)**: Contains NASA meteo variables (`dewpoint_c`, `relative_humidity_pct`, `wind_speed_ms`, `soil_moisture_index`). Used to train models and generate Table 6 results.
> - **Schema B (`src/feature_engineering.py` & Table 4)**: Replaces those 4 with catchment memory variables (`temp_trend_3d`, `baseflow_proxy`, `wetness_deficit`, `flow_variability_cv`).

### 2.1 Complete 36 Features Comparison

| Feature # | Feature Name | Schema A (`processed/*.csv`) | Schema B (`src/feature_engineering.py`) | Mathematical Definition | Hydrological Function |
| :---: | :--- | :---: | :---: | :--- | :--- |
| **1** | `precipitation_mm` | Yes | Yes | $P_t$ | Immediate storm precipitation forcing |
| **2** | `temp_mean_c` | Yes | Yes | $T_t$ | Thermal energy state |
| **3** | `solar_radiation_mj` | Yes | Yes | $R_{s,t}$ | Radiative energy forcing |
| **4** | `stage_meters` | Yes | Yes | $y_t$ | Current water surface elevation |
| **5** | `discharge_m3s` | Yes | Yes | $Q_t = 125 y_t - 250$ | Linear rating discharge proxy (collinear) |
| **6** | `dewpoint_c` | **Yes** | No | $T_{\text{dew},t}$ | Atmospheric moisture content |
| **7** | `relative_humidity_pct` | **Yes** | No | $RH_t$ | Vapor pressure deficit regulator |
| **8** | `wind_speed_ms` | **Yes** | No | $u_{2,t}$ | Aerodynamic boundary transport |
| **9** | `soil_moisture_index` | **Yes** | No | Constant | Static assigned constant (0 dynamic variance) |
| **10** | `precip_cum_3d` | Yes | Yes | $\sum_{k=0}^2 P_{t-k}$ | Short-term storm accumulation |
| **11** | `precip_cum_7d` | Yes | Yes | $\sum_{k=0}^6 P_{t-k}$ | Weekly synoptic event accumulation |
| **12** | `precip_cum_14d` | Yes | Yes | $\sum_{k=0}^{13} P_{t-k}$ | Bi-weekly sub-surface moisture loading |
| **13** | `precip_cum_30d` | Yes | Yes | $\sum_{k=0}^{29} P_{t-k}$ | Monthly macro-catchment storage recharge |
| **14** | `api_soil_wetness` | Yes | Yes | $\text{API}_t = 0.90 \text{API}_{t-1} + P_t$ | Antecedent precipitation soil wetness memory |
| **15** | `pet_proxy` | Yes | Yes | $0.0023(T_t + 17.8)\sqrt{R_{s,t}}$ | Hargreaves potential evapotranspiration |
| **16** | `effective_inflow` | Yes | Yes | $P_t - \text{PET}_t$ | Net surface water input rate |
| **17-21** | `stage_lag_1d,2d,3d,7d,14d` | Yes | Yes | $y_{t-1}, y_{t-2}, y_{t-3}, y_{t-7}, y_{t-14}$ | Autoregressive stage persistence (5 lags) |
| **22-26** | `precip_lag_1d,2d,3d,7d,14d` | Yes | Yes | $P_{t-1}, P_{t-2}, P_{t-3}, P_{t-7}, P_{t-14}$ | Storm rainfall sequence history (5 lags) |
| **27-31** | `discharge_lag_1d,2d,3d,7d,14d`| Yes | Yes | $Q_{t-1}, Q_{t-2}, Q_{t-3}, Q_{t-7}, Q_{t-14}$ | Discharge history (collinear with stage lags) |
| **32** | `stage_delta_1d` | Yes | Yes | $y_t - y_{t-1}$ | 24-h stage velocity |
| **33** | `stage_delta_3d` | Yes | Yes | $y_t - y_{t-3}$ | Multi-day stage trend velocity |
| **34** | `stage_accel_1d` | Yes | Yes | $\Delta_1 y_t - \Delta_1 y_{t-1}$ | Wave front kinematic acceleration |
| **35** | `sin_doy` | Yes | Yes | $\sin(2\pi d / 365.25)$ | Orthogonal cyclical seasonal angle (annual) |
| **36** | `cos_doy` | Yes | Yes | $\cos(2\pi d / 365.25)$ | Orthogonal cyclical seasonal angle (annual) |
| **Alt-1**| `temp_trend_3d` | No | **Yes** | $\frac{1}{3}\sum_{k=0}^2 T_{t-k}$ | 3-day temperature trend (snowmelt trigger) |
| **Alt-2**| `baseflow_proxy` | No | **Yes** | $\min_{k \in [0,6]} y_{t-k}$ | 7-day minimum stage (groundwater recession) |
| **Alt-3**| `wetness_deficit` | No | **Yes** | $\max(0, \max_{k \in [0,29]} y_{t-k} - y_t)$ | Deficit below 30-day crest storage |
| **Alt-4**| `flow_variability_cv` | No | **Yes** | $\sigma_{Q,7d} / (\mu_{Q,7d} + \epsilon)$ | 7-day streamflow coefficient of variation |

### 2.2 Target Variables

| Target Variable | Data Type | Units | Definition | Forecast Horizon |
| :--- | :---: | :---: | :--- | :---: |
| `target_stage_t24h` | Float64 | Meters ($m$) | Stage elevation 24 hours ahead ($y_{t+1}$) | +24 hours (+1 day) |
| `target_stage_t48h` | Float64 | Meters ($m$) | Stage elevation 48 hours ahead ($y_{t+2}$) | +48 hours (+2 days) |
| `target_stage_t72h` | Float64 | Meters ($m$) | Stage elevation 72 hours ahead ($y_{t+3}$) | +72 hours (+3 days) |
| `target_flood_binary`| Int64 | Binary $\{0, 1\}$ | Indicator $\mathbb{I}(y_{t+1} \ge y_{\text{thresh}})$ | +24 hours (+1 day) |
