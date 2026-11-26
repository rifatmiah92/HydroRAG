# HydroRAG Study Area GIS Map: Data Acquisition & Citation Guide

This guide documents the authentic geospatial data sources, hydrometric telemetry stations, and download procedures used to generate the 5-panel Study Area Map (**Figure 1**) for the HydroRAG manuscript.

---

## 1. Digital Elevation Models (DEM)

### A. NASA Shuttle Radar Topography Mission (SRTM) 90m / 30m
- **Provider**: NASA Jet Propulsion Laboratory (JPL) / USGS EROS Data Center
- **Resolution**: 1 arc-second (~30 m) or 3 arc-seconds (~90 m)
- **Coverage**: Global land coverage between 60° N and 56° S
- **Download Portals**:
  - USGS EarthExplorer: https://earthexplorer.usgs.gov/
  - OpenTopography Global SRTM: https://portal.opentopography.org/raster?opentopoHash=c88e5e8e87834ea5
- **Formal Citation**:
  Farr, T. G., Rosen, P. A., Caro, E., Crippen, R., Duren, R., Hensley, S., et al. (2007). The Shuttle Radar Topography Mission. *Reviews of Geophysics*, 45(2), RG2004. doi:10.1029/2005RG000183.

### B. Copernicus Global DEM (GLO-30 / GLO-90)
- **Provider**: European Space Agency (ESA) / Airbus Defence and Space
- **Resolution**: 30 meters (GLO-30) / 90 meters (GLO-90)
- **Coverage**: Global coverage including high-latitude European and alpine regions (Rhine catchment)
- **Download Portal**:
  - Copernicus Data Space Ecosystem: https://dataspace.copernicus.eu/
  - OpenTopography Copernicus GLO-30: https://portal.opentopography.org/raster?opentopoHash=6bcf01a0cb8b5981
- **Formal Citation**:
  European Space Agency (2021). *Copernicus Global Digital Elevation Model (GLO-30 / GLO-90)*. Distributed by OpenTopography. doi:10.5069/G9028PQB.

---

## 2. Hydrographic River Networks & Catchment Boundaries (HydroSHEDS)

### A. HydroBASINS (Basin Boundaries)
- **Provider**: World Wildlife Fund (WWF) & McGill University
- **Layer Used**: HydroBASINS Level 5 and Level 6 sub-basin boundaries (standard Pfafstetter coding)
- **Coverage**: Global (vector shapefiles / GeoJSON)
- **Download Portal**: https://www.hydrosheds.org/products/hydrobasins
- **Formal Citation**:
  Lehner, B., Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. *Hydrological Processes*, 27(15), 2171-2186. doi:10.1002/hyp.9740.

### B. HydroRIVERS (River Reach Vectors)
- **Provider**: World Wildlife Fund (WWF) & McGill University
- **Layer Used**: HydroRIVERS line network with Strahler river order attributes
- **Download Portal**: https://www.hydrosheds.org/products/hydrorivers
- **Formal Citation**:
  Linke, S., Lehner, B., Ouellet Dallaire, C., Ariwi, J., Grill, G., Anand, M., et al. (2019). Global hydro-environmental sub-basin and river reach characteristics at high spatial resolution. *Earth System Science Data*, 11(3), 1067-1082. doi:10.5194/essd-11-1067-2019.

---

## 3. Hydrometric In-Situ Station Metadata (`gauges.csv`)

| Catchment ID | Basin Name | Gauge Station ID | Official Station Name | Latitude | Longitude | Elevation (m) | Governing Agency | Official Portal |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `catchment_us_01` | Ohio River Basin | `USGS-03049500` | Allegheny River at Natrona, PA | 40.61479° N | 79.71588° W | 228.0 m | USGS Water Data for the Nation | [USGS 03049500](https://waterdata.usgs.gov/monitoring-location/03049500/) |
| `catchment_us_02` | Colorado River Basin | `USGS-09114500` | Gunnison River near Gunnison, CO | 38.54472° N | 106.94061° W | 2,320.0 m | USGS Water Data for the Nation | [USGS 09114500](https://waterdata.usgs.gov/monitoring-location/09114500/) |
| `catchment_eu_03` | Upper Rhine River Basin | `FOEN-2289` | Rhine at Basel Rheinhalle | 47.55960° N | 7.61860° E | 246.0 m | Swiss Federal Office for the Environment (FOEN/BAFU) | [FOEN 2289](https://www.hydrodaten.admin.ch/en/seen-und-fluesse/stationen-und-daten/2289) |
| `catchment_asia_04` | Brahmaputra River Basin | `BWDB-SW46.9` | Brahmaputra River at Bahadurabad Transit | 25.10490° N | 89.70110° E | 19.5 m | Bangladesh Water Development Board (BWDB) / FFWC | [BWDB FFWC](http://www.ffwc.gov.bd/) |
| `catchment_latam_05` | Upper Paraná River Basin | `ANA-64843000` | Paraná River at Guaira (Upstream Itaipu) | 24.06667° S | 54.25000° W | 218.0 m | Agência Nacional de Águas e Saneamento Básico (ANA) | [ANA HidroWeb](https://www.snirh.gov.br/hidroweb/) |

---

## 4. Manuscript Text Wording

### Caption for Figure 1:
> **Figure 1. Geographic study area map of the five international benchmark catchments.** Panels illustrate: (a) Ohio River Catchment (Allegheny reach, USA; Humid Continental); (b) Colorado River Catchment (Gunnison reach, USA; Semi-Arid Alpine); (c) Upper Rhine River Catchment (Central Europe; Oceanic/Alpine); (d) Brahmaputra River Delta Basin (South Asia; Tropical Monsoon Delta); (e) Upper Paraná River Catchment (Brazil/Paraguay; Subtropical Humid); and (f) cartographic legend and regional metadata summary. Topographic elevation contours and hillshades are sourced from SRTM 90m and Copernicus GLO-30 DEMs [Farr et al., 2007; ESA, 2021]; river network trunk channels and basin boundaries are derived from WWF HydroSHEDS (HydroBASINS and HydroRIVERS) [Lehner & Grill, 2013; Linke et al., 2019]; red triangles designate official target hydrometric monitoring stations operated by USGS, FOEN, BWDB, and ANA.

### Data Availability Statement Inclusion:
> **Data Availability Statement**: The daily hydro-meteorological time series, situational text advisories, and model checkpoints are available in the public Zenodo repository (DOI: 10.5281/zenodo.XXXXXXX). Digital Elevation Models are openly accessible from the NASA JPL SRTM repository (https://earthexplorer.usgs.gov/) and ESA Copernicus Data Space (https://dataspace.copernicus.eu/). Global basin outlines and river networks were obtained from the HydroSHEDS portal (https://www.hydrosheds.org/). Gauging hydrometric telemetry is publicly maintained by the USGS (https://waterdata.usgs.gov/), Swiss FOEN (https://www.hydrodaten.admin.ch/), BWDB Flood Forecasting and Warning Centre (http://www.ffwc.gov.bd/), and Brazilian ANA HidroWeb (https://www.snirh.gov.br/hidroweb/).
