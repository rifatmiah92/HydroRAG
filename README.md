# HydroRAG: Retrieval-Augmented Multimodal Deep Learning for River Stage Forecasting

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Tests: 95 Passing](https://img.shields.io/badge/Unit%20Tests-95%20Passing-brightgreen.svg)](tests/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24657937-blue.svg)](https://doi.org/10.5281/zenodo.24657937)

Official reproducible research codebase for the *PLOS ONE* manuscript:  
**"HydroRAG: Evaluating retrieval-augmented multimodal deep learning, physics-inspired regularization, and conformal uncertainty for river stage forecasting across heterogeneous catchments"**

* **Authors:** Rifat Miah$^{1,*}$, Shaharia Jahan$^{1}$, Dr. ASM Shihavuddin$^{2}$
* **Affiliations:**
  * $^{1}$ Department of Computer Science and Engineering, Presidency University, Dhaka, Bangladesh
  * $^{2}$ Department of Electrical and Electronic Engineering, University of Liberal Arts Bangladesh, Dhaka, Bangladesh
* **Corresponding Author:** `rifatmiah1992003@gmail.com`

---

## 1. Overview & Key Verified Findings

**HydroRAG** couples 36 daily hydro-meteorological telemetry features (30-day lookback) with causal disaster situation reports via hybrid Okapi BM25 and dense semantic retrieval ($\lambda_r = 0.40$, $t_{\text{pub}} < t$), Cross-Modal Temporal Attention Fusion (CM-TAF), convex multi-model blending, and online Adaptive Conformal Inference (ACI).

Key empirically audited findings reported transparently in the manuscript:
* **Stationary Baseflow Autoregressive Dominance:** L2-regularized Ridge regression achieves superior master-benchmark point skill ($\text{NSE} = 0.967 \pm 0.031$, $\text{RMSE} = 0.054 \pm 0.011\text{ m}$) over HydroRAG ($\text{NSE} = 0.957 \pm 0.027$, $\text{RMSE} = 0.080 \pm 0.056\text{ m}$) and lag-1 persistence ($\text{NSE} = 0.918 \pm 0.058$).
* **Tree-Model Blending Dominance:** Decision tree ensembles command 70% of blending weights (HistGradientBoosting 40% + Extra Trees 30% + HydroRAG neural core 20% + Deep MLP 10%), while a matched numerical LSTM ensemble achieves equivalent skill ($\text{NSE} = 0.9436$ vs. $0.9408$).
* **Auxiliary Physics Regularization & Storm-Day Behavior:** Auxiliary precipitation loss and continuity damping yield negligible test accuracy change (unrounded $\Delta\text{NSE} = -0.000115$, $p = 0.411$), with **0** test damper activations in four of five basins (active solely in Paraná; $\Delta\text{NSE} = +0.00317$, $p = 0.0431$) as downstream stages recede on **26.7%** of heavy storm days.
* **Cross-Modal Attention Collapse:** CM-TAF attention concentrates on the earliest sequence slot $t-29$ ($A_0 = 89.20\% \pm 22.90\%$, Shannon entropy $H = 0.69\text{ nats}$ vs. $3.40\text{ nats}$ uniform capacity).
* **Conformal Peak Coverage & ACI Recovery:** Fixed split conformal prediction undercovers flood crests (85.35% overall; 71.43% in Paraná; 67.98% for LSTM; 33.33% and 8.64% on non-stationary USGS stations). Online ACI ($\gamma = 0.005$) yields $90.09\% \pm 0.31\%$ overall coverage ($89.19\%$ peak) at 90% and $95.05\% \pm 0.30\%$ overall ($92.66\%$ peak) at 95% while narrowing mean intervals by 38.0%.
* **Operational Latency:** On an AMD Ryzen 7 PRO 5850U CPU, the neural-core/conformal/bulletin cycle executes in `0.959 ms` (`13.87 ms` including sequential CPU tree/MLP ensemble inference, excluding 250–1,500 ms telemetry network latency) and generates five-language alerts in `0.033 ms`.

---

## 2. Clean Repository Structure

```text
HydroRAG_v9/
├── src/                        # Core Python modules (models, retriever, feature engineering, metrics)
├── scripts/                    # Benchmark execution, conformal analysis, figure & DOCX builders
├── tests/                      # 95 automated scientific & regression unit tests
├── configs/                    # Experiment & hyperparameter configurations
├── data/                       # Geographic metadata & source coordinates (ne_cache ignored)
├── datasets/                   # Processed feature CSVs, disaster corpus & chronological splits
├── results/                    # Summary benchmark CSVs/JSONs & LaTeX table exports
├── FINAL_TABLES/               # Publication Tables 1–10 (CSV, Markdown, LaTeX)
├── FIGURE_DATA/                # Numerical series backing Figures 1–8
├── figures/                    # High-resolution 300 DPI publication PNGs (Figures 1–8)
├── figures_tiff/               # PLOS ONE 300 DPI LZW TIFF figures (Figures 1–8)
├── manuscript/                 # Submission-ready DOCX, S1 Supporting Info, BibTeX & PLOS style
├── .gitignore                  # Excludes .venv, GIS cache, .npy tensors, checkpoints & bulk dumps
├── CITATION.cff                # Machine-readable citation metadata
├── LICENSE                     # MIT (code) + CC-BY 4.0 (data/figures)
├── README.md                   # Repository documentation
└── requirements.txt            # Pinned Python dependencies
```

> **Note for GitHub Clones:** Large binary caches and bulk outputs (`data/ne_cache/`, `datasets/processed/tensors/`, `results/MODEL_CHECKPOINTS/`, `results/DAILY_PREDICTIONS/`, `results/DAILY_PREDICTION_INTERVALS.csv`, and `results/*.npz`) are excluded via `.gitignore` to keep the GitHub repository clean and lightweight. They can be regenerated locally using the scripts in Section 4.

---

## 3. Quickstart & Setup

```bash
git clone https://github.com/rifatmiah92/HydroRAG.git
cd HydroRAG

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Fast Smoke Test (< 5 seconds)
```bash
python scripts/reproduce_smoke_test.py
```

### Run Scientific Verification Suite
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 4. Full Experiment & Asset Reproduction

```bash
python scripts/run_full_benchmark_execution.py
python scripts/run_comprehensive_ablation_study.py
python scripts/run_conformal_prediction_benchmarks.py
python scripts/run_extreme_and_robustness_experiments.py
python scripts/run_statistical_significance_tests.py
python scripts/run_operational_latency_benchmark.py
python scripts/generate_equations_and_tables.py
python scripts/generate_publication_figures.py
python scripts/build_second_revision_docx.py
```

---

## 5. Citation

```bibtex
@article{miah2026hydrorag,
  title={HydroRAG: Evaluating retrieval-augmented multimodal deep learning, physics-inspired regularization, and conformal uncertainty for river stage forecasting across heterogeneous catchments},
  author={Miah, Rifat and Jahan, Shaharia and Shihavuddin, ASM},
  journal={PLOS ONE (Submitted)},
  year={2026},
  doi={10.5281/zenodo.24657937}
}
```
