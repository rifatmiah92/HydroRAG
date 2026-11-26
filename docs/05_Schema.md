# Data & Security Architecture (Schema): HydroRAG v9

## 1. Relational & Tabular Data Schema

### Table 1: Meteorological Telemetry (`datasets/meteorological/*.csv`)
| Column Name | Data Type | Nullable | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[ns]` | No | 2018-01-01 to 2023-12-31 | Daily timestamp (Primary Key) |
| `precipitation_mm` | `float64` | No | $\ge 0.0\text{ mm}$ | Liquid-equivalent precipitation |
| `temp_mean_c` | `float64` | No | $-25.0\text{ to }+45.0^\circ\text{C}$ | Mean 2-meter air temperature |
| `dewpoint_c` | `float64` | No | $-30.0\text{ to }+35.0^\circ\text{C}$ | 2-meter dewpoint temperature |
| `relative_humidity_pct` | `float64` | No | $0.0\text{ to }100.0\%$ | 2-meter relative humidity |
| `solar_radiation_mj` | `float64` | No | $\ge 0.0\text{ MJ/m}^2\text{/day}$ | Surface downwelling radiation |
| `wind_speed_ms` | `float64` | No | $\ge 0.0\text{ m/s}$ | 2-meter wind velocity |

### Table 2: Hydrological Streamflow Series (`datasets/hydrological/*.csv`)
| Column Name | Data Type | Nullable | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `date` | `datetime64[ns]` | No | 2018-01-01 to 2023-12-31 | Daily timestamp (Primary Key) |
| `stage_meters` | `float64` | No | $0.65\text{ to }7.11\text{ m}$ | Target river stage water level elevation |
| `discharge_m3s` | `float64` | No | $\ge 0.0\text{ m}^3\text{/s}$ | Linear rating proxy: $\max(0, 125 y_t - 250)$ |
| `soil_moisture_index` | `float64` | No | $0.0\text{ to }1.0$ | Normalized Antecedent Soil Memory Index |

### Table 3: Disaster Situation Text Corpus (`datasets/disaster_text_rag/*.csv`)
| Column Name | Data Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `id` | `string` | No | Unique bulletin identifier (e.g., `DOC-BRAHMA-01`) |
| `date` | `datetime64[ns]` | No | Official publication date (used for causal filtering $t_{\text{pub}} < t$) |
| `region` | `string` | No | Geographical jurisdiction |
| `basin` | `string` | No | Target catchment keyword |
| `summary_text` | `string` | No | Curated textual advisory referencing authentic storm triggers |
