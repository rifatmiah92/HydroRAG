# HydroRAG: Retrieval-Augmented Multimodal Deep Learning for River Stage Forecasting

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Tests: 121 Passing](https://img.shields.io/badge/Unit%20Tests-121%20Passing-brightgreen.svg)](tests/)
[![PLOS ONE Ready](https://img.shields.io/badge/PLOS%20ONE-Submission%20Ready-success.svg)](PLOS_ONE_COMPLIANCE_REPORT.md)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.PENDING-blue.svg)](https://zenodo.org/)

Official research repository and reproducible codebase for the scientific manuscript:  
**"HydroRAG: Evaluating Retrieval-Augmented Multimodal Deep Learning, Physics-Inspired Regularization, and Conformal Uncertainty for River Stage Forecasting Across Heterogeneous Catchments"**  
*Author:* Md. Rifat Hossain  
*Affiliation:* Department of Computer Science and Engineering, Bangladesh University of Engineering and Technology (BUET), Dhaka, Bangladesh.

---

## 1. Overview & Research Objectives

Operational river stage and streamflow forecasting across data-sparse and transboundary river basins requires balancing predictive accuracy, physical plausibility, and certified uncertainty quantification. **HydroRAG** is a retrieval-augmented multimodal deep learning framework that couples:
1. **Multivariate Telemetry Stream**: 36 domain-engineered hydro-meteorological telemetry features structured over a 30-day antecedent lookback window.
2. **Causal Situational Text Retriever**: Hybrid Okapi BM25 and dense semantic sentence embeddings ($\lambda_r = 0.40$) querying unstructured disaster situation reports and emergency advisories with strict point-in-time timestamp verification ($t_{\text{pub}} < t$).
3. **Cross-Modal Temporal Attention Fusion (CM-TAF)**: Query-key temporal attention dynamically weighting antecedent hydrological states using situational text representations.
4. **Multi-Model Convex Blending Ensemble**: Multi-model integration blending gradient-boosted trees (HistGradientBoosting 40%, Extra Trees 30%), HydroRAG multimodal core (20%), and Deep MLP (10%).
5. **Certified Conformal Uncertainty Quantification**: Finite-sample split conformal prediction and online Adaptive Conformal Inference (ACI) guaranteeing distribution-free coverage during non-stationary flood extremes.

---

## 2. Key Empirical Findings & Operational Trade-offs

This study follows rigorous anti-hype, spec-driven empirical principles, reporting all predefined findings and critical negative results:
* **Linear Baselines in Stationary Baseflow**: L2-regularized Ridge regression achieves superior point skill ($\text{NSE} = 0.959 \pm 0.040$, $\text{RMSE} = 0.067 \pm 0.024$\,m) and lag-1 persistence achieves competitive skill ($\text{NSE} = 0.935 \pm 0.064$) due to dominant hydrological autocorrelation ($\hat{\rho}_1 = 0.51\text{ to }0.88$).
* **Tree-Ensemble Dominance**: Decision tree ensembles command 70% of convex multi-model blending weight because orthogonal decision boundaries cleanly partition hydro-meteorological threshold triggers. A matched purely numerical Kratzert LSTM baseline achieves equivalent skill ($\text{NSE} = 0.9436$ vs $0.9408$).
* **Inefficacy of Soft Physics Loss & Universal Monotonicity**: Auxiliary precipitation penalties yield negligible test improvement ($\Delta\text{NSE} = 0.0000$), with 0 test continuity damper activations because upstream routing delays naturally cause river stages to recede on 26.7% of heavy rainfall days.
* **Cross-Modal Attention Boundary Collapse**: Cross-modal temporal attention exhibits persistent concentration at the earliest lookback index ($A_0 = 89.20\% \pm 22.90\%$), driven by initial zero hidden states and static text representations.
* **Failure of Fixed Conformal Bounds on Peaks & ACI Recovery**: Standard split conformal prediction suffers severe undercoverage on extreme flood crests (74.8% coverage at 90% nominal). In contrast, online Adaptive Conformal Inference (ACI) restores exact nominal coverage ($90.09\% \pm 0.88\%$ at 90%; $94.88\% \pm 0.52\%$ at 95%).
* **Sub-Millisecond Operational Latency**: On an AMD Ryzen 7 PRO 5850U CPU, the neural core executes in $0.842 \pm 0.225$\,ms, and the complete warning cycle executes in $0.959$\,ms, generating multilingual emergency bulletins in 5 languages in $0.084$\,ms.

---

## 3. Repository Architecture

```
HydroRAG/
├── src/                               # Core Python Implementation Modules
│   ├── eval_metrics.py               # NSE, KGE-2009, KGE'-2012, RMSE, MAE, NRMSE, F1, CSI, POD, FAR
│   ├── feature_engineering.py        # 36 domain hydro-meteorological features & PET proxy
│   ├── hydrorag_net.py               # HydroRAG neural network (LSTM + CM-TAF attention + Huber loss)
│   ├── hydrorag_torch.py             # Verified PyTorch reference implementation
│   ├── lstm_model.py                 # Purely numerical Kratzert LSTM baseline
│   ├── situational_retriever.py      # Causal Okapi BM25 + dense MiniLM semantic fusion (λr = 0.40)
│   └── train_models.py               # Multi-model training, blending, and validation loops
├── scripts/                          # Reproduction & Benchmark Execution Pipelines
│   ├── reproduce_smoke_test.py       # Fast end-to-end smoke test (< 5 seconds)
│   ├── run_full_benchmark_execution.py # 14 models × 5 basins × 5 seeds (N=25)
│   ├── run_comprehensive_ablation_study.py # 15 ablation variants (N=375)
│   ├── run_conformal_prediction_benchmarks.py # Split conformal & online ACI at 90%/95%
│   ├── run_extreme_and_robustness_experiments.py # Peak crests & 6 outage stress tests
│   ├── run_statistical_significance_tests.py # DM, Moving-Block Bootstrap Wilcoxon, Holm FWER
│   ├── run_operational_latency_benchmark.py # Granular 20-component latency timing (N=1,000)
│   ├── generate_publication_figures.py # Regenerate all 8 publication figures (300+ DPI)
│   ├── generate_equations_and_tables.py # Regenerate Tables 1–10 (LaTeX, Markdown, CSV)
│   ├── build_manuscript_v9_docx_and_pdf.py # Build Word DOCX & matching vector PDF
│   ├── generate_reference_verification_artifacts.py # Crossref DOI audit & references.bib
│   ├── generate_plos_one_compliance_report.py # Build PLOS ONE compliance report
│   └── generate_reproducibility_report.py # Build reproducibility audit report
├── tests/                            # Automated Verification Test Suite (121+ Unit Tests)
├── datasets/                         # Telemetry Data, Splits & Manifests
│   ├── processed/                    # 36-feature matrices for 5 international basins
│   ├── disaster_bulletins/           # 25 authentic disaster situation reports
│   └── splits/                       # Dated chronological train/tune/cal/test splits
├── configs/                          # Hyperparameter Configs & JSON Manifests
├── FINAL_TABLES/                     # Generated Publication Tables (LaTeX, Markdown, CSV)
├── FIGURE_DATA/                      # Numerical Series Underlying Figures 1–8
├── figures/                          # Publication Figures (PNG 300+ DPI, PDF)
├── manuscript/                       # Manuscript v9 (DOCX, PDF, LaTeX, BibTeX)
└── archive/                          # Archived Legacy & Obsolete Scripts
```

---

## 4. Quickstart & Installation

### 4.1 Clone and Setup Virtual Environment
```bash
# 1. Clone repository
git clone https://github.com/username/HydroRAG.git
cd HydroRAG

# 2. Create isolated Python 3.12 virtual environment
python -m venv .venv

# 3. Activate virtual environment
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 4. Install pinned dependencies
pip install -r requirements.txt
```

### 4.2 Fast Smoke Reproduction Test (< 5 Seconds)
To rapidly verify data shapes, PyTorch neural forward pass, conformal quantiles, metric evaluation, and multilingual bulletin generation:
```bash
python scripts/reproduce_smoke_test.py
```
*Expected Output:* `[SUCCESS] HydroRAG smoke reproduction test completed successfully in 0.041s!`

### 4.3 Run Automated Regression Test Suite (121+ Tests)
```bash
python -m unittest discover -s tests
```
*Expected Output:* `Ran 121 tests in ~6.5s ... OK`

---

## 5. Full Pipeline Reproduction Commands

```bash
# Multi-basin benchmark (14 models × 5 basins × 5 seeds)
python scripts/run_full_benchmark_execution.py

# 15-variant architectural ablation study
python scripts/run_comprehensive_ablation_study.py

# Conformal prediction calibration (Fixed split & ACI at 90%/95%)
python scripts/run_conformal_prediction_benchmarks.py

# Extreme flood peak & sensor outage robustness benchmarks
python scripts/run_extreme_and_robustness_experiments.py

# Diebold-Mariano & Moving-Block Bootstrap hypothesis tests
python scripts/run_statistical_significance_tests.py

# Operational latency benchmark (20 components × 1,000 runs)
python scripts/run_operational_latency_benchmark.py

# Regenerate Tables 1–10 in LaTeX, Markdown, and CSV
python scripts/generate_equations_and_tables.py

# Regenerate Figures 1–8 at 300+ DPI PNG and vector PDF
python scripts/generate_publication_figures.py

# Recompile Word DOCX and vector PDF manuscript
python scripts/build_manuscript_v9_docx_and_pdf.py
```

---

## 6. Data & Software Licensing

* **Software Code:** Licensed under the [MIT License](LICENSE).
* **Research Data & Assets:** All processed feature matrices, results, figures, and documentation are licensed under [Creative Commons Attribution 4.0 International (CC-BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

---

## 7. Citation

If you use HydroRAG or this benchmark in your research, please cite:

```bibtex
@article{hossain2026hydrorag,
  title={HydroRAG: Evaluating Retrieval-Augmented Multimodal Deep Learning, Physics-Inspired Regularization, and Conformal Uncertainty for River Stage Forecasting Across Heterogeneous Catchments},
  author={Hossain, Md. Rifat},
  journal={PLOS ONE (Submitted)},
  year={2026},
  doi={10.5281/zenodo.PENDING},
  url={https://github.com/rifathossain/HydroRAG}
}
```

*Author Contact:* Md. Rifat Hossain — Department of Computer Science and Engineering, Bangladesh University of Engineering and Technology (BUET), Dhaka, Bangladesh.
