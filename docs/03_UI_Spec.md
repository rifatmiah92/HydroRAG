# Design System & Visual Specification: HydroRAG v9

## 1. Visual Design System & Cartographic Standards
All figures adhere to the **Wong (2011)** colorblind-safe palette, Nature/PLOS ONE typography scales, and high-resolution vector rendering specifications.

### Color Tokens (Wong 2011 Colorblind Safe Palette)
- **Primary / HydroRAG**: `#0072B2` (Deep Sky Blue)
- **Observed Telemetry**: `#000000` (Neutral Black)
- **Persistence Baseline**: `#D55E00` (Vermilion Orange)
- **7-Day Smoothed Mean**: `#009E73` (Bluish Green)
- **Flood Threshold Warning**: `#CC3311` (Safety Vermilion Red)
- **90% Conformal Confidence Band**: `#56B4E9` (Light Sky Blue, Alpha = 0.25)
- **95% Conformal Confidence Band**: `#E69F00` (Warm Orange Amber, Alpha = 0.18)
- **Baseline Models (Neutral)**: `#999999` (Cool Grey)

### Typography Scale
- **Font Family**: Arial, Helvetica, DejaVu Sans (Clean vector sans-serif)
- **Figure Title**: 10.5 pt, Bold
- **Axis Titles / Labels**: 9.5 pt, Regular
- **Tick Labels**: 8.0 pt, Regular
- **Legend Text**: 8.0 pt, Regular
- **Line Widths**: Primary = 1.6 pt, Baselines = 1.1 pt, Grids = 0.4 pt

---

## 2. Publication Layout Specifications (PLOS ONE)
- **Full Column Width**: 6.83 inches (17.35 cm)
- **Half Column Width**: 3.27 inches (8.30 cm)
- **Target Resolution**: 300 DPI minimum (Exported as dual 300 DPI PNG + Vector PDF)
- **Margins**: `constrained_layout=True` enforced across all scripts to prevent text clipping.
- **Titles**: Multi-line titles split at $\le 50$ characters per line to avoid bounding box overflow.
