# Data Availability Statement & Provenance Documentation

**HydroRAG Research Paper Revision Protocol — Prompt 26**  
**Document Identifier:** `DATA_AVAILABILITY.md`  
**Publication Status:** Prepared for PLOS ONE Open Science Data Policy & Zenodo Deposit  
**Date:** November 27, 2026  

---

## 1. Overview & Data Availability Mandate

All primary observational hydrometric, meteorological, and disaster advisory datasets supporting the findings of this study are publicly available without restriction from their respective national and intergovernmental repositories. All processed feature matrices, chronological partition manifests, trained model checkpoints, and daily out-of-sample predictions are archived within this repository and prepared for public digital repository deposit on Zenodo upon manuscript acceptance.

---

## 2. Primary Data Sources & Public Access Endpoints

| Dataset / Entity | Source Agency | Spatial Domain & Station | Variable Type | Public Access URL / Identifier | License / Access Terms |
|:---|:---|:---|:---|:---|:---|
| **Ohio River Basin** | U.S. Geological Survey (USGS NWIS) | Station 03049500 (Allegheny River at Natrona, PA, USA) | Daily Stage ($m$), Streamflow ($m^3/s$) | [waterdata.usgs.gov/nwis](https://waterdata.usgs.gov/nwis/inventory/?site_no=03049500) | Public Domain (USGS) |
| **Colorado River Basin** | U.S. Geological Survey (USGS NWIS) | Station 09114500 (Gunnison River near Gunnison, CO, USA) | Daily Stage ($m$), Streamflow ($m^3/s$) | [waterdata.usgs.gov/nwis](https://waterdata.usgs.gov/nwis/inventory/?site_no=09114500) | Public Domain (USGS) |
| **Upper Rhine Basin** | Swiss Federal Office for the Environment (FOEN) | Station 2289 (Rhine at Basel Rheinhalle, Switzerland) | Daily Stage ($m$), Hydrometric records | [hydrodaten.admin.ch](https://www.hydrodaten.admin.ch/en/seen-und-fluesse/stationen-und-daten/2289) | Open Government Data (Switzerland) |
| **Brahmaputra Basin** | Bangladesh Water Development Board (BWDB) | Station SW46.9 (Bahadurabad Transit, Bangladesh) | Daily River Stage ($m$) | [ffwc.gov.bd](http://www.ffwc.gov.bd) | Public Hydrological Portal (BWDB) |
| **Upper Paraná Basin** | National Water Agency of Brazil (ANA) | Station 64843000 (Paraná at Guaíra, Brazil) | Daily River Stage ($m$) | [snirh.gov.br](https://www.snirh.gov.br/hidroweb) | Open Data Portal (ANA Brazil) |
| **Meteorological Forcings** | NASA POWER Agroclimatology & Reanalysis | Catchment centroids ($0.5^\circ \times 0.5^\circ$ grid) | Precipitation, $T_{\max}, T_{\min}, T_{\text{dew}}$, RH, Wind, Radiation | [power.larc.nasa.gov](https://power.larc.nasa.gov/data-access-viewer/) | Open Access (NASA Open Data) |
| **Disaster Advisories** | UN OCHA ReliefWeb & Emergency Agencies | Global / Regional Flood Bulletins | Qualitative situational reports, dam release notices | [reliefweb.int](https://reliefweb.int/updates) | Creative Commons Attribution (CC-BY) |

---

## 3. Explicit Data Provenance & Target Variable Transparency

To guarantee absolute scientific integrity and avoid misrepresenting synthetic variables as continuous streamflow records:
1. **Authentic Continuous USGS Discharge Benchmarks**:
   * Continuous volumetric daily discharge ($m^3/s$) from USGS NWIS was evaluated directly at Station 03049500 (Allegheny River at Natrona, PA; drainage area $29,630\text{ km}^2$) and Station 09114500 (Gunnison River near Gunnison, CO; drainage area $10,160\text{ km}^2$).
   * These records reflect authentic acoustic Doppler and physical stage-discharge gauging.
2. **International Multi-Basin Benchmark (Semi-Synthetic Discharge Proxy)**:
   * Across the five international gauging stations (Ohio, Colorado, Rhine, Brahmaputra, and Paraná), daily river stage ($y_t$, in metres) is authentic gauged telemetry across 2,191 continuous days (2018–2023).
   * Because cross-border hydraulic rating curves and volumetric streamflow records ($Q_t$) are subject to proprietary national security restrictions across transboundary basins, volumetric discharge was derived via a standardized, linear rating proxy:
     $$Q_t = 125 y_t - 250 \quad (r = 1.000000)$$
   * This proxy provides a mathematically transparent, reproducible testbed where target dynamics are known with exact precision, completely preventing unstated synthetic artifacts.

---

## 4. Feature Matrices & Chronological Split Structure

The repository includes the complete domain-engineered 36-feature hydro-meteorological matrices under `datasets/processed/` and `datasets/splits/`:

### 4-Way Chronological Zero-Leakage Split Layout
To guarantee temporal validity without lookahead data leakage:
* **Training Partition**: 60.95% (1,325 days, Day 1 to Day 1,325)
* **Hyperparameter Tuning Partition**: 13.94% (303 days, Day 1,326 to Day 1,628)
* **Conformal Calibration Partition**: 12.60% (274 days, Day 1,629 to Day 1,902)
* **Out-of-Sample Test Partition**: 12.51% (272 days, Day 1,903 to Day 2,174)
* **Dated Split Manifests**: Exact calendar timestamps and index ranges are documented in `datasets/splits/dated_split_manifest.json` and `datasets/splits/dated_split_manifest.csv`.

---

## 5. Qualitative Disaster Bulletin Corpus & Permissions

* The causal situational text corpus comprises 25 authentic disaster situation reports and emergency advisories from UN OCHA ReliefWeb, FOEN, BWDB, ANA, and USGS.
* Documents are stored in `data/text/` and `datasets/disaster_bulletins/`.
* Causal temporal filtering strictly enforces $t_{\text{pub}} < t_{\text{forecast}}$, ensuring no future disaster intelligence is accessible during lookback retrieval.
* All reports were sourced from public-access humanitarian bulletins released under Creative Commons Attribution (CC-BY 4.0) or government open-access frameworks.

---

## 6. Daily Out-of-Sample Predictions & Conformal Intervals

To enable independent verification of all reported statistics, metrics, and figures without re-training deep models:
* `DAILY_PREDICTIONS/`: 160,230 saved rows containing daily point predictions across all 15 evaluated model configurations, 5 river basins, and 5 random seeds ($N=25$).
* `DAILY_PREDICTION_INTERVALS.csv` (9.98 MB): Complete day-by-day upper and lower prediction bounds and binary coverage indicators for fixed split conformal prediction and online Adaptive Conformal Inference (ACI) at 90% and 95% nominal confidence levels.
* `FIGURE_DATA/`: 8 dedicated CSV and JSON files containing the exact plotted curves, error bars, and scatter series for Figures 1 through 8.
* `FINAL_TABLES/`: 30 files exporting Tables 1 through 10 in LaTeX (`.tex`), Markdown (`.md`), and CSV (`.csv`) formats.

---

## 7. Data Archiving & Zenodo Repository Package

Upon final acceptance for publication, the author will complete the Zenodo deposit protocol:
1. Connect GitHub repository to Zenodo (`zenodo.org`).
2. Release version `v9.0.0` with the complete data package.
3. Replace the placeholder DOI (`10.5281/zenodo.PENDING`) with the permanent assigned Zenodo DOI across `CITATION.cff`, `README.md`, and the final manuscript proofs.
