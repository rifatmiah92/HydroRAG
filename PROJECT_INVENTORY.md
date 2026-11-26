# HydroRAG Research Project: Master Inventory & Asset Audit

**Audit Date**: 2026-11-26 14:19:17  
**Audit Standard**: Independent Q1 Journal Reviewer & Reproducibility Certification  
**Target Repository**: HydroRAG (PLOS ONE v8 to v9 Transition)  
**Total Inventoried Files**: 178 files (excluding `.venv`, `.git`, and isolated v9 clone)

---

## 1. Executive Summary of Project Inventory

| File Category | File Count | Total Size | Primary Role in Pipeline | Lifecycle Status |
| :--- | :---: | :---: | :--- | :--- |
| **Source Code (`src/`)** | 5 | 76.7 KB | Core mathematical model, neural architecture, feature engineering | Active (Requires Entry Point) |
| **Scripts (`scripts/`)** | 10 | 114.5 KB | Benchmark execution, GIS mapping, latency measurement, verification | 3 Obsolete, 1 Unused, 6 Active |
| **Raw Hydrology (`datasets/hydrological/`)** | 5 | 400.1 KB | Gauged stage elevation and linearized rating streamflow | Active (Collinear Rating Proxy) |
| **Raw Meteorology (`datasets/meteorological/`)** | 5 | 875.2 KB | NASA POWER reanalysis (P, T, rad, wind, RH, dewpoint) | Active |
| **Text Situational Corpus (`datasets/disaster_text_rag/`)** | 2 | 28.5 KB | 25 disaster situation reports across 5 basins | Active (Sparse-dense RAG) |
| **Processed Features (`datasets/processed/`)** | 6 | 4.88 MB | 36 engineered features + 4 targets (2,174 records/basin) | Divergent from `src/feature_engineering.py` |
| **Precomputed Tensors (`datasets/processed/tensors/`)** | 20 | 1.83 MB | (N, 30, 36) sequence tensors and multi-horizon target arrays | Active |
| **Static Catchment (`datasets/static_catchment/`)** | 2 | 2.6 KB | Physiographic metadata, aridity, clay%, forest%, gauge IDs | Active |
| **Benchmark Master Results (`results/`)** | 11 | 148.5 KB | 325-row benchmark, 175-row ablation, 60-row Wilcoxon, 15-row conformal | Active (Precomputed Master) |
| **Figure Assets (`figures/`)** | 7 | 16.9 MB | Publication figures (Fig 0 GIS map, Fig 1-5 models & stats) | Active |
| **Manuscript Drafts & Extracted Text** | 3 | 2.64 MB | PLOS ONE v8 DOCX, PDF, and UTF-8 extracted plain text | Reference Baseline |
| **PLOS ONE Template (`PLOS One Template/`)** | 5 | 398.2 KB | Official PLOS LaTeX style (`plos2025.bst`), bib sample, PDF | Active Reference |
| **GIS Natural Earth Cache (`data/ne_cache/`)** | 15 | 4.12 MB | Downloaded cultural and physical shapefiles for study map | Intermediate Cache |
| **v9 Working Staging (`v9_workspace/`)** | 86 | 43.8 MB | Staging workspace for v9 document engineering & logs | Preserved |

---

## 2. File Status Classifications

### 2.1 Obsolete Files (Flagged for Deprecation / Quarantine)
These files represent legacy revision artifacts containing hardcoded personal paths, deprecated LaTeX restructuring, or manual Word patching scripts from earlier drafts:
1. `scripts/make_v7_clean.py`: Hardcodes `c:\Users\Rifat\OneDrive\Documents\...\HydroRAG_Manuscript_PLOS_ONE_v6_FINAL.docx`. Performs manual XML cropping. Obsolete for v9.
2. `scripts/apply_all_audit_fixes.py`: Hardcodes local OneDrive paths and patches v7 clean docx. Obsolete for v9.
3. `scripts/reorganize_main_tex.py`: Attempts to read a non-existent `main.tex` at root. Obsolete for v9.

### 2.2 Unused / Disconnected Files
1. `scripts/fetch_and_prepare_usgs_real_data.py`: Connects to USGS NWIS REST API to fetch authentic observational stage/discharge for Natrona, PA and Gunnison, CO. However, its output (`datasets/hydrological_real/`) was never integrated into the master training loop.
2. `data/ne_cache/*`: 15 temporary vector shapefile cache files created during Natural Earth GIS downloading. Useful for reproducing Figure 0, but should be documented in GIS pipeline.

### 2.3 Duplicate and Redundant Files
1. `datasets/disaster_text_rag/global_flood_disaster_bulletins.csv` and `datasets/disaster_text_rag/global_flood_disaster_bulletins.json`: Exactly 25 disaster records stored redundantly in CSV and JSON formats.
2. `HydroRAG_PLOS_ONE_manuscript_v9.docx` duplicated in `v9_workspace/` and `v9_workspace/manuscript/`.

### 2.4 Conflicting Architecture & Schema Files (CRITICAL)
1. **Feature Schema Divergence**:
   - `datasets/processed/*_processed_features.csv` includes `dewpoint_c`, `relative_humidity_pct`, `wind_speed_ms`, and `soil_moisture_index`.
   - `src/feature_engineering.py` replaces those 4 variables with `temp_trend_3d`, `baseflow_proxy`, `wetness_deficit`, and `flow_variability_cv`.
   - Executing `feature_engineering.py` from raw data generates a completely different feature matrix than what generated the benchmark results in `results/global_11_models_benchmark_master.csv`.
2. **Collinear Rating Proxy**:
   - `discharge_m3s` in `datasets/hydrological/*.csv` has Pearson correlation $r = 1.000000$ with `stage_meters` ($Q_t = \max(0, 125 y_t - 250)$). Both variables and their 5 lags (1d, 2d, 3d, 7d, 14d) are passed to regression models, creating exact linear collinearity.

---

## 3. Complete File-by-File Inventory Table

| Relative File Path | Category | Size | Lines | SHA-256 Checksum | Purpose / Role | Lifecycle Status |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| `HydroRAG_PLOS_ONE_manuscript_v8.docx` | Manuscript File | 2.05 MB | 16121 | `3175a4bffc90416a...` | PLOS ONE publication manuscript draft, rendered PDF, or text extraction | Active |
| `HydroRAG_PLOS_ONE_manuscript_v8.pdf` | Manuscript File | 478.6 KB | 23852 | `829b1eafed252168...` | PLOS ONE publication manuscript draft, rendered PDF, or text extraction | Active |
| `HydroRAG_PLOS_ONE_manuscript_v8_extracted.txt` | Manuscript File | 66.8 KB | 1420 | `fdd02104ea6e6168...` | PLOS ONE publication manuscript draft, rendered PDF, or text extraction | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.dbf` | GIS Cache | 1.06 MB | 4 | `103d9b00b684b038...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.README.html` | GIS Cache | 39.2 KB | 464 | `173ff3d1e14b1706...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.shp` | GIS Cache | 1.24 MB | 7977 | `b6811b9e2f6ed40b...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.shx` | GIS Cache | 4.1 KB | 20 | `e4128caba567cd9e...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_0_boundary_lines_land/ne_10m_admin_0_boundary_lines_land.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `cc9ba20cb7d5b479...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.dbf` | GIS Cache | 26.79 MB | 4 | `b524fd1baf59386c...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.README.html` | GIS Cache | 43.1 KB | 549 | `27d12def2c79a2ff...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.shp` | GIS Cache | 7.02 MB | 39212 | `c89b8545fdb03a76...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.shx` | GIS Cache | 79.6 KB | 397 | `ba65a7072e06b545...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/admin_1_states_provinces_lines/ne_10m_admin_1_states_provinces_lines.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `cc9ba20cb7d5b479...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.dbf` | GIS Cache | 9.53 MB | 5 | `0edaa87f76c2221c...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.README.html` | GIS Cache | 44.7 KB | 517 | `a5832c49127848fa...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.shp` | GIS Cache | 2.56 MB | 14538 | `11064fa55ed91b56...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.shx` | GIS Cache | 10.7 KB | 340 | `a11ffb02e862b6c4...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/lakes/ne_10m_lakes.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `30d0ad7c0f48ffea...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.dbf` | GIS Cache | 0.3 KB | 2 | `e422520372e65c6f...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.README.html` | GIS Cache | 36.2 KB | 476 | `f22176c0b44403fd...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.shp` | GIS Cache | 6.83 MB | 30569 | `4cad3a49bc75c1a4...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.shx` | GIS Cache | 0.2 KB | 2 | `f3b02a190c3020ee...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/land/ne_10m_land.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `548358969090d629...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.dbf` | GIS Cache | 0.1 KB | 2 | `4b2f302a84bcbb0f...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.README.html` | GIS Cache | 36.4 KB | 475 | `4b328c8c6372023b...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.shp` | GIS Cache | 6.84 MB | 30454 | `bb5ae1e0922b02e6...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.shx` | GIS Cache | 0.1 KB | 2 | `90ada34d9c3ff5f1...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/ocean/ne_10m_ocean.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `548358969090d629...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.cpg` | GIS Cache | 0.0 KB | 1 | `3ad3031f5503a440...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.dbf` | GIS Cache | 1.90 MB | 3 | `68079fde5fde6167...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.prj` | GIS Cache | 0.1 KB | 1 | `a02a27b1d1982c85...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.README.html` | GIS Cache | 47.5 KB | 563 | `611c5c993f7fa749...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.shp` | GIS Cache | 4.01 MB | 11026 | `f9a1cf6d9f58c0a6...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.shx` | GIS Cache | 11.6 KB | 185 | `ab7b792de019d3a4...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `data/ne_cache/rivers_lake_centerlines/ne_10m_rivers_lake_centerlines.VERSION.txt` | GIS Cache | 0.0 KB | 1 | `30d0ad7c0f48ffea...` | Natural Earth shapefiles cached for cartographic study area map rendering | Active |
| `datasets/disaster_text_rag/global_flood_disaster_bulletins.csv` | Dataset (Text RAG) | 4.9 KB | 27 | `295ced83eb1a0dbb...` | Indexed disaster situation reports and bulletins for qualitative contextual retrieval | Active |
| `datasets/disaster_text_rag/global_flood_disaster_bulletins.json` | Dataset (Text RAG) | 7.0 KB | 177 | `7c9d611ba06eba57...` | Indexed disaster situation reports and bulletins for qualitative contextual retrieval | Active |
| `datasets/hydrological/catchment_asia_04_brahmaputra_streamflow.csv` | Dataset (Raw Hydrology) | 147.1 KB | 2192 | `c1794dd4b2e27d3d...` | Historical river stage elevation and linearized rating curve streamflow | Active |
| `datasets/hydrological/catchment_eu_03_rhine_streamflow.csv` | Dataset (Raw Hydrology) | 145.1 KB | 2192 | `3da0ce36ae3fed6b...` | Historical river stage elevation and linearized rating curve streamflow | Active |
| `datasets/hydrological/catchment_latam_05_parana_streamflow.csv` | Dataset (Raw Hydrology) | 113.2 KB | 2192 | `d4104f118694ad9c...` | Historical river stage elevation and linearized rating curve streamflow | Active |
| `datasets/hydrological/catchment_us_01_ohio_streamflow.csv` | Dataset (Raw Hydrology) | 147.1 KB | 2192 | `4eb176782b261383...` | Historical river stage elevation and linearized rating curve streamflow | Active |
| `datasets/hydrological/catchment_us_02_colorado_streamflow.csv` | Dataset (Raw Hydrology) | 113.6 KB | 2192 | `5c540b8f7c1e3b7d...` | Historical river stage elevation and linearized rating curve streamflow | Active |
| `datasets/meteorological/catchment_asia_04_brahmaputra_nasa_meteo.csv` | Dataset (Raw Meteorology) | 96.6 KB | 2192 | `e6b67c99624f5274...` | NASA POWER surface meteorological reanalysis (precip, temp, radiation, wind, dewpoint) | Active |
| `datasets/meteorological/catchment_eu_03_rhine_nasa_meteo.csv` | Dataset (Raw Meteorology) | 94.1 KB | 2192 | `e348bfc569d20ea3...` | NASA POWER surface meteorological reanalysis (precip, temp, radiation, wind, dewpoint) | Active |
| `datasets/meteorological/catchment_latam_05_parana_nasa_meteo.csv` | Dataset (Raw Meteorology) | 96.5 KB | 2192 | `c3cc31c7b35d2111...` | NASA POWER surface meteorological reanalysis (precip, temp, radiation, wind, dewpoint) | Active |
| `datasets/meteorological/catchment_us_01_ohio_nasa_meteo.csv` | Dataset (Raw Meteorology) | 95.2 KB | 2192 | `3a35b1018266cbbc...` | NASA POWER surface meteorological reanalysis (precip, temp, radiation, wind, dewpoint) | Active |
| `datasets/meteorological/catchment_us_02_colorado_nasa_meteo.csv` | Dataset (Raw Meteorology) | 95.7 KB | 2192 | `ecd8d26176771e67...` | NASA POWER surface meteorological reanalysis (precip, temp, radiation, wind, dewpoint) | Active |
| `datasets/processed/catchment_asia_04_brahmaputra_processed_features.csv` | Dataset (Processed Features) | 1.17 MB | 2175 | `eca635d0a0ae2c7e...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/catchment_eu_03_rhine_processed_features.csv` | Dataset (Processed Features) | 1.21 MB | 2175 | `21475632cc7b4f5c...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/catchment_latam_05_parana_processed_features.csv` | Dataset (Processed Features) | 1.18 MB | 2175 | `5a8ca219100be1c1...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/catchment_us_01_ohio_processed_features.csv` | Dataset (Processed Features) | 1.20 MB | 2175 | `98540873a642da81...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/catchment_us_02_colorado_processed_features.csv` | Dataset (Processed Features) | 1.18 MB | 2175 | `1159483eb04da254...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/global_data_processing_benchmark_summary.csv` | Dataset (Processed Features) | 0.5 KB | 6 | `9609b7d8cf5ffd9c...` | 36-feature engineered tabular matrices with 24h, 48h, 72h stage targets | Active |
| `datasets/processed/tensors/catchment_asia_04_brahmaputra_X_test.npy` | Dataset (Precomputed Tensors) | 2.45 MB | 29453 | `ce221a097dcc63d0...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_asia_04_brahmaputra_X_train.npy` | Dataset (Precomputed Tensors) | 12.29 MB | 160291 | `3df9d5e02e693178...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_asia_04_brahmaputra_y_test.npy` | Dataset (Precomputed Tensors) | 7.1 KB | 43 | `5fd0c69566ef865c...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_asia_04_brahmaputra_y_train.npy` | Dataset (Precomputed Tensors) | 35.1 KB | 237 | `b3f164456fea4039...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_eu_03_rhine_X_test.npy` | Dataset (Precomputed Tensors) | 2.45 MB | 14358 | `cc06d6bb649a794d...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_eu_03_rhine_X_train.npy` | Dataset (Precomputed Tensors) | 12.29 MB | 74289 | `77bcc64a99adda6a...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_eu_03_rhine_y_test.npy` | Dataset (Precomputed Tensors) | 7.1 KB | 67 | `d067b80e12e8ee10...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_eu_03_rhine_y_train.npy` | Dataset (Precomputed Tensors) | 35.1 KB | 223 | `bf839f78a34bcf86...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_latam_05_parana_X_test.npy` | Dataset (Precomputed Tensors) | 2.45 MB | 15093 | `11564c1ab67d902c...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_latam_05_parana_X_train.npy` | Dataset (Precomputed Tensors) | 12.29 MB | 65451 | `809a84135be2c1a1...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_latam_05_parana_y_test.npy` | Dataset (Precomputed Tensors) | 7.1 KB | 46 | `e4645f5318ece2d4...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_latam_05_parana_y_train.npy` | Dataset (Precomputed Tensors) | 35.1 KB | 187 | `2bdabf90f5e07940...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_01_ohio_X_test.npy` | Dataset (Precomputed Tensors) | 2.45 MB | 16799 | `2e75091713562a16...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_01_ohio_X_train.npy` | Dataset (Precomputed Tensors) | 12.29 MB | 86428 | `378222b422be6f03...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_01_ohio_y_test.npy` | Dataset (Precomputed Tensors) | 7.1 KB | 37 | `a90d77c056ebec02...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_01_ohio_y_train.npy` | Dataset (Precomputed Tensors) | 35.1 KB | 220 | `cda0415ce4b1c577...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_02_colorado_X_test.npy` | Dataset (Precomputed Tensors) | 2.45 MB | 13293 | `846cb11569b41e8f...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_02_colorado_X_train.npy` | Dataset (Precomputed Tensors) | 12.29 MB | 75515 | `b8f504f4b6ca4c34...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_02_colorado_y_test.npy` | Dataset (Precomputed Tensors) | 7.1 KB | 53 | `95a289ef28bf8861...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/processed/tensors/catchment_us_02_colorado_y_train.npy` | Dataset (Precomputed Tensors) | 35.1 KB | 220 | `427a739abf760ddd...` | 30-day sequence tensors (X) and multi-horizon target vectors (y) for neural training | Active |
| `datasets/static_catchment/gauges.csv` | Dataset (Static Attributes) | 1.5 KB | 6 | `6e923d3cf4f80854...` | Catchment physiographic metadata, climate zones, elevation, soil, and gauge locations | Active |
| `datasets/static_catchment/global_catchments_attributes.csv` | Dataset (Static Attributes) | 1.1 KB | 6 | `c3b00e9bdd0f8f4c...` | Catchment physiographic metadata, climate zones, elevation, soil, and gauge locations | Active |
| `figures/Figure_0_Study_Area_Map.pdf` | Figure Asset | 13.98 MB | 114557 | `1ad37093a1522478...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_0_Study_Area_Map.png` | Figure Asset | 521.0 KB | 3534 | `0ebd73be3691557e...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_1_Architecture.png` | Figure Asset | 209.3 KB | 1143 | `a485474f0c3698e2...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_2_Hydrograph_Predictions.png` | Figure Asset | 1.10 MB | 7893 | `3fa6f3e5583b0153...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_3_Conformal_Bounds.png` | Figure Asset | 124.7 KB | 711 | `4d5c6ba0de8eecc6...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_4_Benchmark_Comparison.png` | Figure Asset | 136.3 KB | 753 | `d36fc4e9ccb11424...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `figures/Figure_5_Ablation_Study.png` | Figure Asset | 133.5 KB | 728 | `d1cb212425302b84...` | High-resolution 300 DPI vector PDF and raster PNG publication figure | Active |
| `PLOS One Template/PLOS_latex_template.zip` | Template (LaTeX) | 194.8 KB | 1488 | `ea3a8a0fdbac77f9...` | Official PLOS ONE LaTeX formatting style, bibliography BST, and sample files | Active |
| `PLOS One Template/PLOS_latex_template/plos2025.bst` | Template (LaTeX) | 39.9 KB | 1996 | `8470ef5e547189a6...` | Official PLOS ONE LaTeX formatting style, bibliography BST, and sample files | Active |
| `PLOS One Template/PLOS_latex_template/plos_bibtex_sample.bib` | Template (LaTeX) | 5.6 KB | 163 | `cfecbdb00bc4955a...` | Official PLOS ONE LaTeX formatting style, bibliography BST, and sample files | Active |
| `PLOS One Template/PLOS_latex_template/plos_latex_template.pdf` | Template (LaTeX) | 181.7 KB | 1874 | `26bb7c685f64525d...` | Official PLOS ONE LaTeX formatting style, bibliography BST, and sample files | Active |
| `PLOS One Template/PLOS_latex_template/plos_latex_template.tex` | Template (LaTeX) | 20.0 KB | 385 | `39e3d8ede54a3b42...` | Official PLOS ONE LaTeX formatting style, bibliography BST, and sample files | Active |
| `results/conformal_coverage_analysis.csv` | Results (Master CSV) | 1.1 KB | 6 | `cb8ca40aabaa43b0...` | Verified benchmark, ablation, Wilcoxon statistical tests, or conformal coverage data | Active |
| `results/global_11_models_benchmark_master.csv` | Results (Master CSV) | 81.2 KB | 326 | `7c8a2afdf98b6ac1...` | Verified benchmark, ablation, Wilcoxon statistical tests, or conformal coverage data | Active |
| `results/hydrorag_ablation_study_master.csv` | Results (Master CSV) | 28.6 KB | 176 | `7efd31d7019d944d...` | Verified benchmark, ablation, Wilcoxon statistical tests, or conformal coverage data | Active |
| `results/table_1_latex_formatted.tex` | Results (LaTeX Table) | 4.0 KB | 36 | `2bf5a281bf65f06c...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_ablation_latex_formatted.tex` | Results (LaTeX Table) | 3.0 KB | 31 | `27c10c46206c8d89...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_equations_summary.tex` | Results (LaTeX Table) | 4.6 KB | 34 | `4ef73200bad2f554...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_features_36.tex` | Results (LaTeX Table) | 3.7 KB | 45 | `3b547806d975a1d1...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_notation_compact.tex` | Results (LaTeX Table) | 2.2 KB | 32 | `0b72c95197eeefe0...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_related_work_comparison.tex` | Results (LaTeX Table) | 3.3 KB | 29 | `55347457a69e0bed...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/table_wilcoxon_significance.tex` | Results (LaTeX Table) | 2.6 KB | 26 | `02287d5c083f03de...` | Publication-ready formatted LaTeX tables for manuscript inclusion | Active |
| `results/wilcoxon_statistical_tests_master.csv` | Results (Master CSV) | 10.3 KB | 61 | `8b50c5d372bdc1a5...` | Verified benchmark, ablation, Wilcoxon statistical tests, or conformal coverage data | Active |
| `scripts/apply_all_audit_fixes.py` | Script (Obsolete) | 12.1 KB | 234 | `dcffc2a83c1a0647...` | Legacy one-off formatting script with hardcoded external paths | Active |
| `scripts/build_complete_audit_deliverables.py` | Script (Utility/Audit) | 63.7 KB | 1065 | `a54bdaee76814a62...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/fetch_and_prepare_usgs_real_data.py` | Script (Unused) | 9.5 KB | 230 | `cdacbc717ce5466a...` | USGS NWIS real data retrieval script (not connected to master training pipeline) | Active |
| `scripts/format_plos_docx.py` | Script (Utility/Audit) | 8.5 KB | 203 | `59e4839fedf7aad3...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/generate_all_figures.py` | Script (Utility/Audit) | 26.1 KB | 543 | `9b3bf9946c59007e...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/generate_real_gis_map.py` | Script (Utility/Audit) | 8.5 KB | 198 | `aac4c710e19662d5...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/GIS_DATA_README.md` | Script (Utility/Audit) | 6.0 KB | 68 | `fce8e5c5ac4feaf2...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/independent_audit_v5.py` | Script (Utility/Audit) | 9.5 KB | 246 | `f93c9b042e6d5a3d...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/make_v7_clean.py` | Script (Obsolete) | 10.5 KB | 235 | `af5faad2c7238dc9...` | Legacy one-off formatting script with hardcoded external paths | Active |
| `scripts/measure_inference_latency.py` | Script (Utility/Audit) | 13.2 KB | 329 | `c72d4d7d71bf02df...` | Execution utility, GIS generation, latency measurement, or verification tool | Active |
| `scripts/reorganize_main_tex.py` | Script (Obsolete) | 14.1 KB | 248 | `3f3e7f2ef51a708b...` | Legacy one-off formatting script with hardcoded external paths | Active |
| `src/feature_engineering.py` | Source Code (Core) | 5.3 KB | 117 | `bf07a7d7f3da7ccd...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `src/hydrorag_net.py` | Source Code (Core) | 25.3 KB | 573 | `6fade55a48f39d9b...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `src/lstm_model.py` | Source Code (Core) | 7.1 KB | 186 | `4c380c2b7dd3c425...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `src/train_models.py` | Source Code (Core) | 19.1 KB | 451 | `44a8fa0e25d20cea...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `src/visualize.py` | Source Code (Core) | 18.7 KB | 369 | `9233c3c105b0c4cc...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `src/__pycache__/feature_engineering.cpython-312.pyc` | Source Code (Core) | 6.9 KB | 90 | `db30c82a83751ca1...` | Core mathematical modeling, neural architecture, feature engineering, and evaluation logic | Active |
| `v9_workspace/HydroRAG_PLOS_ONE_manuscript_v9.docx` | Workspace (Intermediate) | 2.05 MB | 16101 | `10ccd2bb0ef60eb5...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/01_PRD.md` | Workspace (Intermediate) | 3.5 KB | 42 | `feda27d4a0257222...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/02_AppFlow.md` | Workspace (Intermediate) | 3.5 KB | 55 | `786ff9812e13ebb1...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/03_UI_Spec.md` | Workspace (Intermediate) | 1.5 KB | 31 | `1bbaf48cf40ecba3...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/04_TRD.md` | Workspace (Intermediate) | 1.5 KB | 35 | `3840b468358bd669...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/05_Schema.md` | Workspace (Intermediate) | 2.1 KB | 31 | `49f37265569a7ad4...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/docs/06_Plan.md` | Workspace (Intermediate) | 2.7 KB | 39 | `c87692c254ed84e0...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_0_Study_Area_Map.pdf` | Workspace (Intermediate) | 13.98 MB | 114557 | `1ad37093a1522478...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_0_Study_Area_Map.png` | Workspace (Intermediate) | 521.0 KB | 3534 | `0ebd73be3691557e...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_1_Architecture.png` | Workspace (Intermediate) | 209.3 KB | 1143 | `a485474f0c3698e2...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_2_Hydrograph_Predictions.png` | Workspace (Intermediate) | 1.10 MB | 7893 | `3fa6f3e5583b0153...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_3_Conformal_Bounds.png` | Workspace (Intermediate) | 124.7 KB | 711 | `4d5c6ba0de8eecc6...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_4_Benchmark_Comparison.png` | Workspace (Intermediate) | 136.3 KB | 753 | `d36fc4e9ccb11424...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/figures/Figure_5_Ablation_Study.png` | Workspace (Intermediate) | 133.5 KB | 728 | `d1cb212425302b84...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/logs/DATA_PROVENANCE.md` | Workspace (Intermediate) | 13.5 KB | 158 | `d271e893681d0436...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/logs/EXPERIMENT_LOG.md` | Workspace (Intermediate) | 7.3 KB | 97 | `7d560e51400d2610...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/logs/INDEPENDENT_VERIFICATION_REPORT.md` | Workspace (Intermediate) | 10.8 KB | 89 | `06543b4336d115f2...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/logs/REVISION_LOG.md` | Workspace (Intermediate) | 8.6 KB | 93 | `182d166c86c26b09...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.docx` | Workspace (Intermediate) | 2.05 MB | 16101 | `e7d415d50981a943...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex` | Workspace (Intermediate) | 12.9 KB | 161 | `56c688e04d66beb3...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/plos2025.bst` | Workspace (Intermediate) | 39.9 KB | 1996 | `8470ef5e547189a6...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/plos_bibtex_sample.bib` | Workspace (Intermediate) | 5.6 KB | 163 | `cfecbdb00bc4955a...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/plos_latex_template.pdf` | Workspace (Intermediate) | 181.7 KB | 1874 | `26bb7c685f64525d...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/plos_latex_template.tex` | Workspace (Intermediate) | 20.0 KB | 385 | `39e3d8ede54a3b42...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/manuscript/references.bib` | Workspace (Intermediate) | 7.7 KB | 240 | `5f90a8fa846fdc24...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/conformal_coverage_analysis.csv` | Workspace (Intermediate) | 1.1 KB | 6 | `cb8ca40aabaa43b0...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/global_11_models_benchmark_master.csv` | Workspace (Intermediate) | 81.2 KB | 326 | `7c8a2afdf98b6ac1...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/hydrorag_ablation_study_master.csv` | Workspace (Intermediate) | 28.6 KB | 176 | `7efd31d7019d944d...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_1_latex_formatted.tex` | Workspace (Intermediate) | 4.0 KB | 36 | `2bf5a281bf65f06c...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_ablation_latex_formatted.tex` | Workspace (Intermediate) | 3.0 KB | 31 | `27c10c46206c8d89...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_equations_summary.tex` | Workspace (Intermediate) | 4.6 KB | 34 | `4ef73200bad2f554...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_features_36.tex` | Workspace (Intermediate) | 3.7 KB | 45 | `3b547806d975a1d1...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_notation_compact.tex` | Workspace (Intermediate) | 2.4 KB | 33 | `d7c31d60568b2e6d...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_related_work_comparison.tex` | Workspace (Intermediate) | 3.3 KB | 29 | `55347457a69e0bed...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/table_wilcoxon_significance.tex` | Workspace (Intermediate) | 2.6 KB | 26 | `02287d5c083f03de...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/results/wilcoxon_statistical_tests_master.csv` | Workspace (Intermediate) | 10.3 KB | 61 | `8b50c5d372bdc1a5...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/apply_all_audit_fixes.py` | Workspace (Intermediate) | 12.1 KB | 234 | `dcffc2a83c1a0647...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/build_manuscript_v9.py` | Workspace (Intermediate) | 24.7 KB | 521 | `6a5971514ea8be80...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/fetch_and_prepare_usgs_real_data.py` | Workspace (Intermediate) | 9.5 KB | 230 | `cdacbc717ce5466a...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/format_plos_docx.py` | Workspace (Intermediate) | 8.5 KB | 203 | `59e4839fedf7aad3...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/generate_all_figures.py` | Workspace (Intermediate) | 26.1 KB | 543 | `9b3bf9946c59007e...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/generate_real_gis_map.py` | Workspace (Intermediate) | 8.5 KB | 198 | `aac4c710e19662d5...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/GIS_DATA_README.md` | Workspace (Intermediate) | 6.0 KB | 68 | `fce8e5c5ac4feaf2...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/independent_audit_v5.py` | Workspace (Intermediate) | 9.5 KB | 246 | `f93c9b042e6d5a3d...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/make_v7_clean.py` | Workspace (Intermediate) | 10.5 KB | 235 | `af5faad2c7238dc9...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/measure_inference_latency.py` | Workspace (Intermediate) | 13.2 KB | 329 | `c72d4d7d71bf02df...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/reorganize_main_tex.py` | Workspace (Intermediate) | 14.1 KB | 248 | `3f3e7f2ef51a708b...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/scripts/run_independent_verification.py` | Workspace (Intermediate) | 7.8 KB | 126 | `a6f70fb6b08abc85...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/src/feature_engineering.py` | Workspace (Intermediate) | 5.3 KB | 117 | `bf07a7d7f3da7ccd...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/src/hydrorag_net.py` | Workspace (Intermediate) | 25.3 KB | 573 | `008daba8b7fb2472...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/src/lstm_model.py` | Workspace (Intermediate) | 7.1 KB | 186 | `4c380c2b7dd3c425...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/src/train_models.py` | Workspace (Intermediate) | 19.1 KB | 451 | `44a8fa0e25d20cea...` | Intermediate preparation workspace for v9 transition | Active |
| `v9_workspace/src/visualize.py` | Workspace (Intermediate) | 18.7 KB | 369 | `9233c3c105b0c4cc...` | Intermediate preparation workspace for v9 transition | Active |

---

## 4. Upstream / Downstream Dependency Graph

```mermaid
flowchart TD
    subgraph Raw_Telemetry ["1. Raw Telemetry & Corpus"]
        D_Hydro["datasets/hydrological/*.csv<br/>(Stage, Collinear Discharge)"]
        D_Meteo["datasets/meteorological/*.csv<br/>(NASA POWER P, T, Rad)"]
        D_Text["datasets/disaster_text_rag/*.csv<br/>(25 Disaster Bulletins)"]
        D_Attr["datasets/static_catchment/*.csv<br/>(Catchment Physiography)"]
    end

    subgraph Feature_Divergence ["2. Feature Engineering & Tensor Creation"]
        FE_Code["src/feature_engineering.py<br/>(Engineers Schema B: Trend, Baseflow, Deficit, Flow CV)"]
        FE_Data["datasets/processed/*_processed_features.csv<br/>(Schema A: Dewpoint, Humidity, Wind, Soil Moisture)"]
        Tensors["datasets/processed/tensors/*.npy<br/>(X_train: 1491x30x36, X_test: 297x30x36)"]
    end

    subgraph Modeling_Suite ["3. Model Training & Evaluation"]
        Net["src/hydrorag_net.py<br/>(LSTM + CM-TAF + Huber Loss + Regularizer)"]
        LSTM_B["src/lstm_model.py<br/>(Standard LSTM Baseline)"]
        Train["src/train_models.py<br/>(13 Baseline & Multimodal Models Suite)"]
        MissingRunner["[MISSING ENTRY POINT]<br/>(No main.py / run_pipeline.py to execute train_models.py)"]
    end

    subgraph Static_Results ["4. Empirical Results Artifacts"]
        ResBench["results/global_11_models_benchmark_master.csv<br/>(325 rows: 5 basins x 5 seeds x 13 models)"]
        ResAbl["results/hydrorag_ablation_study_master.csv<br/>(175 rows: 5 basins x 5 seeds x 7 variants)"]
        ResWilc["results/wilcoxon_statistical_tests_master.csv<br/>(60 rows: 5 basins x 12 baselines)"]
        ResConf["results/conformal_coverage_analysis.csv<br/>(15 rows: 5 basins x 3 horizons)"]
    end

    subgraph Synthesis ["5. Publication Synthesis & Delivery"]
        GenFig["scripts/generate_all_figures.py"]
        Figures["figures/Figure_0 to Figure_5 (.png/.pdf)"]
        LaTeX["results/*.tex<br/>(Tables 1 to 10 LaTeX formatted)"]
        Docx["HydroRAG_PLOS_ONE_manuscript_v8.docx"]
    end

    D_Hydro --> FE_Data
    D_Meteo --> FE_Data
    FE_Data --> Tensors
    D_Text --> Net
    Tensors --> Train
    Net --> Train
    LSTM_B --> Train
    MissingRunner -.-> Train
    Train -.-> ResBench
    Train -.-> ResAbl
    Train -.-> ResWilc
    Train -.-> ResConf
    ResBench --> GenFig
    ResAbl --> GenFig
    ResConf --> GenFig
    GenFig --> Figures
    ResBench --> LaTeX
    ResAbl --> LaTeX
    ResWilc --> LaTeX
    ResConf --> LaTeX
    Figures --> Docx
    LaTeX --> Docx
```
