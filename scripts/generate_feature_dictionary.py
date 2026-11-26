"""
===============================================================================
HydroRAG v9: Generate Comprehensive Feature Dictionary
===============================================================================
Generates:
  - FEATURE_DICTIONARY.csv (at root and docs/FEATURE_DICTIONARY.csv)
Documents all 41 columns across Schema A (Benchmark) and Schema B (Hydrological),
specifying roles, groups, units, mathematical definitions, temporal availability,
collinear redundancy notes, and hydrological rationales.
===============================================================================
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)

FEATURE_RECORDS = [
    # 0. Metadata
    {
        "index": 0,
        "column_name": "date",
        "role": "metadata",
        "feature_group": "Temporal Metadata",
        "schema_presence": "Both Schemas",
        "physical_units": "Calendar Date (YYYY-MM-DD)",
        "mathematical_definition": "t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "None (Primary chronological alignment key)",
        "hydrological_rationale": "Defines daily forecasting step and chronological timeline."
    },
    # 1-6. Meteorological Forcings
    {
        "index": 1,
        "column_name": "precipitation_mm",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "None (Primary liquid-equivalent atmospheric water input)",
        "hydrological_rationale": "Direct storm water input driving surface runoff and infiltration."
    },
    {
        "index": 2,
        "column_name": "temp_mean_c",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Both Schemas",
        "physical_units": "deg C",
        "mathematical_definition": "T_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "None (Primary thermal energy state variable)",
        "hydrological_rationale": "Governs atmospheric evaporative demand and snow/ice ablation rates."
    },
    {
        "index": 3,
        "column_name": "dewpoint_c",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Schema A Only",
        "physical_units": "deg C",
        "mathematical_definition": "T_{dew,t}",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "Moderate correlation with T_t and relative humidity",
        "hydrological_rationale": "Absolute atmospheric moisture content proxy."
    },
    {
        "index": 4,
        "column_name": "relative_humidity_pct",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Schema A Only",
        "physical_units": "%",
        "mathematical_definition": "RH_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "Inversely related to atmospheric vapor pressure deficit",
        "hydrological_rationale": "Regulates terrestrial evapotranspiration boundary conductance."
    },
    {
        "index": 5,
        "column_name": "solar_radiation_mj",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Both Schemas",
        "physical_units": "MJ/m^2/day",
        "mathematical_definition": "R_{s,t}",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "None (Surface radiative energy budget driver)",
        "hydrological_rationale": "Radiative energy driver for potential evapotranspiration and snowmelt."
    },
    {
        "index": 6,
        "column_name": "wind_speed_ms",
        "role": "predictor",
        "feature_group": "Meteorological Forcing",
        "schema_presence": "Schema A Only",
        "physical_units": "m/s",
        "mathematical_definition": "u_{2,t}",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "None (Aerodynamic forcing)",
        "hydrological_rationale": "Governs boundary layer convective and turbulent vapor transport."
    },
    # 7-9. Hydrological State & Land
    {
        "index": 7,
        "column_name": "stage_meters",
        "role": "predictor",
        "feature_group": "Hydrological State",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "Primary continuous state variable; 1.000000 correlation with Q_t",
        "hydrological_rationale": "Water surface elevation above gauge datum; primary forecasting state."
    },
    {
        "index": 8,
        "column_name": "discharge_m3s",
        "role": "predictor",
        "feature_group": "Hydrological State",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_t = 125 * y_t - 250",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "REDUNDANT: Deterministic unclipped linear proxy (r=1.000000 with stage)",
        "hydrological_rationale": "Streamflow volume rate. In semi-synthetic benchmark, perfectly collinear with stage."
    },
    {
        "index": 9,
        "column_name": "soil_moisture_index",
        "role": "predictor",
        "feature_group": "Soil Moisture & Inflow",
        "schema_presence": "Schema A Only",
        "physical_units": "dimensionless index",
        "mathematical_definition": "theta_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "REDUNDANT: Static constant placeholder (0.25) across benchmark catchments",
        "hydrological_rationale": "Sub-surface saturation fraction. In synthetic v8, static placeholder."
    },
    # 10-13. Multi-Scale Cumulative Precipitation
    {
        "index": 10,
        "column_name": "precip_cum_3d",
        "role": "predictor",
        "feature_group": "Multi-Scale Cumulative",
        "schema_presence": "Both Schemas",
        "physical_units": "mm",
        "mathematical_definition": "sum_{k=0}^2 P_{t-k}",
        "temporal_availability": "Antecedent (t-2 to t)",
        "collinear_redundancy_note": "None (Captures short-term storm rainfall)",
        "hydrological_rationale": "Integrates episodic storm event volume over fast runoff concentration times."
    },
    {
        "index": 11,
        "column_name": "precip_cum_7d",
        "role": "predictor",
        "feature_group": "Multi-Scale Cumulative",
        "schema_presence": "Both Schemas",
        "physical_units": "mm",
        "mathematical_definition": "sum_{k=0}^6 P_{t-k}",
        "temporal_availability": "Antecedent (t-6 to t)",
        "collinear_redundancy_note": "None (Captures weekly synoptic precipitation)",
        "hydrological_rationale": "Represents weekly synoptic frontal loading and intermediate soil filling."
    },
    {
        "index": 12,
        "column_name": "precip_cum_14d",
        "role": "predictor",
        "feature_group": "Multi-Scale Cumulative",
        "schema_presence": "Both Schemas",
        "physical_units": "mm",
        "mathematical_definition": "sum_{k=0}^{13} P_{t-k}",
        "temporal_availability": "Antecedent (t-13 to t)",
        "collinear_redundancy_note": "None (Captures sub-surface vadose zone loading)",
        "hydrological_rationale": "Represents bi-weekly sub-surface catchment storage state."
    },
    {
        "index": 13,
        "column_name": "precip_cum_30d",
        "role": "predictor",
        "feature_group": "Multi-Scale Cumulative",
        "schema_presence": "Both Schemas",
        "physical_units": "mm",
        "mathematical_definition": "sum_{k=0}^{29} P_{t-k}",
        "temporal_availability": "Antecedent (t-29 to t)",
        "collinear_redundancy_note": "None (Captures macro-catchment monthly storage)",
        "hydrological_rationale": "Reflects seasonal regional ground water table recharge."
    },
    # 14-16. Soil Moisture & Inflow Balance
    {
        "index": 14,
        "column_name": "api_soil_wetness",
        "role": "predictor",
        "feature_group": "Soil Moisture & Inflow",
        "schema_presence": "Both Schemas",
        "physical_units": "mm",
        "mathematical_definition": "API_t = 0.90 * API_{t-1} + P_t",
        "temporal_availability": "Antecedent recursive memory (up to t)",
        "collinear_redundancy_note": "None (Exponential memory filter)",
        "hydrological_rationale": "Antecedent Precipitation Index modeling unsaturated root-zone retention."
    },
    {
        "index": 15,
        "column_name": "pet_proxy",
        "role": "predictor",
        "feature_group": "Soil Moisture & Inflow",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "0.0023 * (T_t + 17.8) * sqrt(max(0.1, R_{s,t}))",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "SIMPLIFIED PROXY: Empirical radiation-temperature model, not full Hargreaves-Samani",
        "hydrological_rationale": "Atmospheric evaporative demand proxy extracting water from catchment."
    },
    {
        "index": 16,
        "column_name": "effective_inflow",
        "role": "predictor",
        "feature_group": "Soil Moisture & Inflow",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_t - pet_proxy_t",
        "temporal_availability": "Concurrent (t)",
        "collinear_redundancy_note": "Composite differential forcing (P - PET)",
        "hydrological_rationale": "Net surface water input available for infiltration and runoff generation."
    },
    # 17-31. Autoregressive Lags (15 features)
    {
        "index": 17,
        "column_name": "stage_lag_1d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t-1}",
        "temporal_availability": "Antecedent (t-1)",
        "collinear_redundancy_note": "Dominant persistence predictor; high correlation with y_t",
        "hydrological_rationale": "Lag-1 stage persistence reflecting river channel hydraulic inertia."
    },
    {
        "index": 18,
        "column_name": "precip_lag_1d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_{t-1}",
        "temporal_availability": "Antecedent (t-1)",
        "collinear_redundancy_note": "None (Lagged atmospheric input)",
        "hydrological_rationale": "Immediate antecedent rainfall driving channel travel times."
    },
    {
        "index": 19,
        "column_name": "discharge_lag_1d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_{t-1} = 125 * y_{t-1} - 250",
        "temporal_availability": "Antecedent (t-1)",
        "collinear_redundancy_note": "REDUNDANT: Linear transform of stage_lag_1d (r=1.000000)",
        "hydrological_rationale": "Streamflow lag-1 state."
    },
    {
        "index": 20,
        "column_name": "stage_lag_2d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t-2}",
        "temporal_availability": "Antecedent (t-2)",
        "collinear_redundancy_note": "Hydraulic memory predictor",
        "hydrological_rationale": "Lag-2 stage level."
    },
    {
        "index": 21,
        "column_name": "precip_lag_2d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_{t-2}",
        "temporal_availability": "Antecedent (t-2)",
        "collinear_redundancy_note": "None (Lagged atmospheric input)",
        "hydrological_rationale": "Storm rain at 48h lag."
    },
    {
        "index": 22,
        "column_name": "discharge_lag_2d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_{t-2} = 125 * y_{t-2} - 250",
        "temporal_availability": "Antecedent (t-2)",
        "collinear_redundancy_note": "REDUNDANT: Collinear with stage_lag_2d",
        "hydrological_rationale": "Streamflow lag-2 state."
    },
    {
        "index": 23,
        "column_name": "stage_lag_3d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t-3}",
        "temporal_availability": "Antecedent (t-3)",
        "collinear_redundancy_note": "Hydraulic memory predictor",
        "hydrological_rationale": "Lag-3 stage level."
    },
    {
        "index": 24,
        "column_name": "precip_lag_3d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_{t-3}",
        "temporal_availability": "Antecedent (t-3)",
        "collinear_redundancy_note": "None (Lagged atmospheric input)",
        "hydrological_rationale": "Storm rain at 72h lag."
    },
    {
        "index": 25,
        "column_name": "discharge_lag_3d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_{t-3} = 125 * y_{t-3} - 250",
        "temporal_availability": "Antecedent (t-3)",
        "collinear_redundancy_note": "REDUNDANT: Collinear with stage_lag_3d",
        "hydrological_rationale": "Streamflow lag-3 state."
    },
    {
        "index": 26,
        "column_name": "stage_lag_7d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t-7}",
        "temporal_availability": "Antecedent (t-7)",
        "collinear_redundancy_note": "Weekly baseline state",
        "hydrological_rationale": "Captures 1-week channel storage state."
    },
    {
        "index": 27,
        "column_name": "precip_lag_7d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_{t-7}",
        "temporal_availability": "Antecedent (t-7)",
        "collinear_redundancy_note": "Weekly precipitation pulse",
        "hydrological_rationale": "Rainfall at 7-day routing lag."
    },
    {
        "index": 28,
        "column_name": "discharge_lag_7d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_{t-7} = 125 * y_{t-7} - 250",
        "temporal_availability": "Antecedent (t-7)",
        "collinear_redundancy_note": "REDUNDANT: Collinear with stage_lag_7d",
        "hydrological_rationale": "Weekly streamflow state."
    },
    {
        "index": 29,
        "column_name": "stage_lag_14d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t-14}",
        "temporal_availability": "Antecedent (t-14)",
        "collinear_redundancy_note": "Bi-weekly baseline state",
        "hydrological_rationale": "Captures bi-weekly slow recession baseline."
    },
    {
        "index": 30,
        "column_name": "precip_lag_14d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "mm/day",
        "mathematical_definition": "P_{t-14}",
        "temporal_availability": "Antecedent (t-14)",
        "collinear_redundancy_note": "Bi-weekly precipitation pulse",
        "hydrological_rationale": "Rainfall at 14-day routing lag."
    },
    {
        "index": 31,
        "column_name": "discharge_lag_14d",
        "role": "predictor",
        "feature_group": "Autoregressive Lags",
        "schema_presence": "Both Schemas",
        "physical_units": "m^3/s",
        "mathematical_definition": "Q_{t-14} = 125 * y_{t-14} - 250",
        "temporal_availability": "Antecedent (t-14)",
        "collinear_redundancy_note": "REDUNDANT: Collinear with stage_lag_14d",
        "hydrological_rationale": "Bi-weekly streamflow state."
    },
    # 32-34. Differential Dynamics
    {
        "index": 32,
        "column_name": "stage_delta_1d",
        "role": "predictor",
        "feature_group": "Differential Dynamics",
        "schema_presence": "Both Schemas",
        "physical_units": "meters/day (m/d)",
        "mathematical_definition": "y_t - y_{t-1}",
        "temporal_availability": "Antecedent (t-1 to t)",
        "collinear_redundancy_note": "First-order kinematic velocity",
        "hydrological_rationale": "24-h rate of stage change (rising limb vs falling limb velocity)."
    },
    {
        "index": 33,
        "column_name": "stage_delta_3d",
        "role": "predictor",
        "feature_group": "Differential Dynamics",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_t - y_{t-3}",
        "temporal_availability": "Antecedent (t-3 to t)",
        "collinear_redundancy_note": "Multi-day trend velocity",
        "hydrological_rationale": "72-h net stage displacement capturing sustained flood hydrograph waves."
    },
    {
        "index": 34,
        "column_name": "stage_accel_1d",
        "role": "predictor",
        "feature_group": "Differential Dynamics",
        "schema_presence": "Both Schemas",
        "physical_units": "meters/day^2 (m/d^2)",
        "mathematical_definition": "(y_t - y_{t-1}) - (y_{t-1} - y_{t-2})",
        "temporal_availability": "Antecedent (t-2 to t)",
        "collinear_redundancy_note": "Second-order kinematic acceleration",
        "hydrological_rationale": "Identifies flood crest inflection points (positive = accelerating rise, negative = cresting)."
    },
    # 35-36. Seasonality Encoding
    {
        "index": 35,
        "column_name": "sin_doy",
        "role": "predictor",
        "feature_group": "Cyclical Seasonality",
        "schema_presence": "Both Schemas",
        "physical_units": "dimensionless (-1 to +1)",
        "mathematical_definition": "sin(2 * pi * doy / 365.25)",
        "temporal_availability": "Concurrent calendar state (t)",
        "collinear_redundancy_note": "Harmonic cyclical basis",
        "hydrological_rationale": "Orthogonal sine component capturing annual seasonal hydro-climatology."
    },
    {
        "index": 36,
        "column_name": "cos_doy",
        "role": "predictor",
        "feature_group": "Cyclical Seasonality",
        "schema_presence": "Both Schemas",
        "physical_units": "dimensionless (-1 to +1)",
        "mathematical_definition": "cos(2 * pi * doy / 365.25)",
        "temporal_availability": "Concurrent calendar state (t)",
        "collinear_redundancy_note": "Harmonic cyclical basis",
        "hydrological_rationale": "Orthogonal cosine component capturing annual seasonal hydro-climatology."
    },
    # Alt 37-40. Catchment Memory (Schema B Features)
    {
        "index": 37,
        "column_name": "temp_trend_3d",
        "role": "predictor",
        "feature_group": "Catchment Memory",
        "schema_presence": "Schema B Only",
        "physical_units": "deg C",
        "mathematical_definition": "1/3 * sum_{k=0}^2 T_{t-k}",
        "temporal_availability": "Antecedent (t-2 to t)",
        "collinear_redundancy_note": "Filtered thermal forcing",
        "hydrological_rationale": "3-day moving thermal trend acting as trigger for snowmelt and freeze-up."
    },
    {
        "index": 38,
        "column_name": "baseflow_proxy",
        "role": "predictor",
        "feature_group": "Catchment Memory",
        "schema_presence": "Schema B Only",
        "physical_units": "meters (m)",
        "mathematical_definition": "min_{k in [0,6]} y_{t-k}",
        "temporal_availability": "Antecedent (t-6 to t)",
        "collinear_redundancy_note": "Digital baseflow filter envelope",
        "hydrological_rationale": "7-day rolling minimum stage isolating slow groundwater baseflow recession."
    },
    {
        "index": 39,
        "column_name": "wetness_deficit",
        "role": "predictor",
        "feature_group": "Catchment Memory",
        "schema_presence": "Schema B Only",
        "physical_units": "meters (m)",
        "mathematical_definition": "max(0, max_{k in [0,29]} y_{t-k} - y_t)",
        "temporal_availability": "Antecedent (t-29 to t)",
        "collinear_redundancy_note": "Storage deficit metric",
        "hydrological_rationale": "Distance below 30-day peak storage indicating available catchment capacity."
    },
    {
        "index": 40,
        "column_name": "flow_variability_cv",
        "role": "predictor",
        "feature_group": "Catchment Memory",
        "schema_presence": "Schema B Only",
        "physical_units": "dimensionless ratio",
        "mathematical_definition": "std_{Q,7d} / (mean_{Q,7d} + 1e-6)",
        "temporal_availability": "Antecedent (t-6 to t)",
        "collinear_redundancy_note": "Relative flashiness indicator",
        "hydrological_rationale": "7-day streamflow coefficient of variation distinguishing flashy vs sluggish catchments."
    },
    # Target Features
    {
        "index": 41,
        "column_name": "target_stage_t24h",
        "role": "target",
        "feature_group": "Forecast Target",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t+1}",
        "temporal_availability": "Forward Target (t+1 day / +24h)",
        "collinear_redundancy_note": "PRIMARY FORECAST TARGET (24-h lead time continuous stage)",
        "hydrological_rationale": "24-hour ahead river stage for flood early warning."
    },
    {
        "index": 42,
        "column_name": "target_stage_t48h",
        "role": "target",
        "feature_group": "Forecast Target",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t+2}",
        "temporal_availability": "Forward Target (t+2 days / +48h)",
        "collinear_redundancy_note": "Secondary forecast target (48-h lead time continuous stage)",
        "hydrological_rationale": "48-hour ahead river stage for tactical emergency planning."
    },
    {
        "index": 43,
        "column_name": "target_stage_t72h",
        "role": "target",
        "feature_group": "Forecast Target",
        "schema_presence": "Both Schemas",
        "physical_units": "meters (m)",
        "mathematical_definition": "y_{t+3}",
        "temporal_availability": "Forward Target (t+3 days / +72h)",
        "collinear_redundancy_note": "Tertiary forecast target (72-h lead time continuous stage)",
        "hydrological_rationale": "72-hour ahead river stage for strategic disaster preparedness."
    },
    {
        "index": 44,
        "column_name": "target_flood_binary",
        "role": "target",
        "feature_group": "Forecast Target",
        "schema_presence": "Both Schemas",
        "physical_units": "binary flag {0, 1}",
        "mathematical_definition": "1 if y_{t+1} > Q_85(y_train) else 0",
        "temporal_availability": "Forward Target (t+1 day)",
        "collinear_redundancy_note": "Classification target derived strictly from historical baseline Q85",
        "hydrological_rationale": "High-water alert classification flag indicating flood threshold exceedance."
    }
]

def main():
    df = pd.DataFrame(FEATURE_RECORDS)
    out_root = os.path.join(BASE_DIR, "FEATURE_DICTIONARY.csv")
    out_docs = os.path.join(DOCS_DIR, "FEATURE_DICTIONARY.csv")

    df.to_csv(out_root, index=False)
    df.to_csv(out_docs, index=False)

    print("=" * 80)
    print("FEATURE DICTIONARY GENERATION COMPLETE")
    print("=" * 80)
    print(f"Total documented features/targets/metadata: {len(df)}")
    print(f"Saved: {out_root}")
    print(f"Saved: {out_docs}")

    print("\nSummary by Role:")
    print(df["role"].value_counts().to_string())

    print("\nSummary by Feature Group:")
    print(df["feature_group"].value_counts().to_string())

    print("\nSummary by Schema Presence:")
    print(df["schema_presence"].value_counts().to_string())

if __name__ == "__main__":
    main()
