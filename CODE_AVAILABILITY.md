# Code Availability & Software Execution Documentation

**HydroRAG Research Paper Revision Protocol — Prompt 26**  
**Document Identifier:** `CODE_AVAILABILITY.md`  
**Publication Status:** Prepared for PLOS ONE Open Science Software Policy & Zenodo Deposit  
**Date:** November 27, 2026  

---

## 1. Overview & Open-Source Software Mandate

All source code, baseline implementations, evaluation scripts, unit tests, and reproduction pipelines developed for **HydroRAG** are publicly available in this repository under an open-source **MIT License**. The codebase is implemented in standard Python 3.12 using PyTorch, scikit-learn, SciPy, pandas, numpy, and matplotlib, with pinned random seeds to ensure exact numerical reproducibility.

---

## 2. Environment & Hardware Specifications

* **Operating System:** Microsoft Windows 11 Pro (64-bit) / Linux x86_64 compatible
* **Python Runtime:** Python 3.12.x
* **CPU:** AMD Ryzen 7 PRO 5850U with Radeon Graphics (8 physical cores, 16 logical threads, base clock 1.9 GHz, boost up to 4.4 GHz)
* **RAM:** 16.0 GB DDR4
* **Acceleration:** CPU execution (PyTorch CPU / OpenMP 8 threads; GPU acceleration optional via CUDA)

---

## 3. Repository Architecture & Module Structure

```
HydroRAG/
├── src/                               # Core Python Implementation Modules
│   ├── eval_metrics.py               # NSE, KGE-2009, KGE'-2012, RMSE, MAE, NRMSE, F1, CSI, POD, FAR
│   ├── feature_engineering.py        # 36 domain hydro-meteorological features & PET proxy
│   ├── hydrorag_net.py               # HydroRAG neural network (LSTM + CM-TAF attention + Huber loss)
│   ├── hydrorag_torch.py             # Verified PyTorch reference implementation
│   ├── lstm_model.py                 # Purely numerical Kratzert LSTM baseline
│   ├── retrieval_system.py           # Causal Okapi BM25 + dense MiniLM semantic fusion (λr = 0.40)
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
│   └── generate_plos_one_compliance_report.py # Build PLOS ONE compliance report
├── tests/                            # Automated Verification Test Suite (121+ Unit Tests)
│   ├── test_plos_one_compliance.py   # PLOS ONE submission compliance test
│   ├── test_reference_and_doi_verification.py # 69 references & DOI verification test
│   ├── test_manuscript_v9_integrity.py # Manuscript v9 integrity & claim matrix test
│   ├── test_mathematical_equations_and_tables.py # 29 equations & 10 tables audit test
│   ├── test_publication_figures.py   # 8 publication figures & FIGURE_DATA test
│   ├── test_operational_latency.py   # Sub-millisecond latency & multilingual bulletin test
│   ├── test_conformal_prediction.py  # Conformal coverage & ACI tracking test
│   ├── test_statistical_analysis.py  # Moving-block bootstrap & Holm correction test
│   ├── test_extreme_and_robustness.py # Peak error & sensor dropout test
│   ├── test_ablation_study.py        # 15 ablation pathways test
│   ├── test_ensemble_architecture.py # Multi-model blending weights test
│   ├── test_physics_loss_formulation.py # Huber loss & continuity damping test
│   ├── test_neural_network_gradients.py # Autograd & central finite difference test
│   ├── test_feature_engineering_alignment.py # 36-feature schema test
│   ├── test_disaster_corpus_provenance.py # 25 disaster bulletins test
│   ├── test_retrieval_and_temporal_leakage.py # Causal timestamp filtering test
│   ├── test_temporal_leakage_prevention.py # 4-way chronological split test
│   ├── test_model_comparison_protocol.py # Baseline benchmark protocol test
│   ├── test_full_benchmark_execution.py # Multi-basin benchmark test
│   ├── test_attention_diagnostics.py # Cross-modal attention collapse test
│   └── test_reproducibility_and_repository.py # Repository & clean path test
├── datasets/                         # Telemetry Data, Splits & Manifests
│   ├── processed/                    # 36-feature matrices for 5 international basins
│   ├── processed_hydrological/       # Daily hydrological feature sets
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

## 4. Deterministic Reproducibility & Seeds

All stochastic operations are strictly deterministic and governed by pinned pseudo-random seeds across 5 documented evaluation runs:
$$\text{Seeds} = [42, 123, 456, 789, 101112]$$
Documented in `EXPERIMENT_MANIFEST.json`. Python, NumPy, and PyTorch seeds are initialized prior to training and sampling:
```python
import torch, numpy as np, random
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
```

---

## 5. Execution & Reproduction Commands

### 5.1 Environment Setup
```bash
# 1. Clone repository
git clone https://github.com/username/HydroRAG.git
cd HydroRAG

# 2. Create isolated virtual environment
python -m venv .venv

# 3. Activate environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

# 4. Install verified pinned dependencies
pip install -r requirements.txt
```

### 5.2 Smoke Reproduction Test (< 5 Seconds)
To rapidly verify that all core neural modules, feature extractors, conformal quantiles, and multilingual alert generators execute properly:
```bash
python scripts/reproduce_smoke_test.py
```

### 5.3 Complete Automated Test Suite (121+ Tests)
To verify all numerical gradients, loss formulations, statistical tests, and manuscript data traces:
```bash
python -m unittest discover -s tests
```

### 5.4 Re-running Benchmarks & Statistical Tests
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
```

### 5.5 Regenerating All Tables, Figures, and Manuscript Artifacts
```bash
# Regenerate Tables 1–10 in LaTeX, Markdown, and CSV
python scripts/generate_equations_and_tables.py

# Regenerate Figures 1–8 at 300+ DPI PNG and vector PDF
python scripts/generate_publication_figures.py

# Recompile Word DOCX and vector PDF manuscript
python scripts/build_manuscript_v9_docx_and_pdf.py

# Verify 69 references against Crossref and regenerate BibTeX
python scripts/generate_reference_verification_artifacts.py

# Regenerate PLOS ONE compliance audit report
python scripts/generate_plos_one_compliance_report.py
```

---

## 6. Software Licensing & Zenodo Archival

* **Code License:** MIT License (Copyright 2026 Md. Rifat Hossain).
* **Archival Protocol:** Upon final peer-review acceptance, the author will trigger the Zenodo GitHub release hook (`v9.0.0`) to assign a permanent digital object identifier (DOI).
