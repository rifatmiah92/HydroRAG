# HydroRAG v9: Atomic Phased Revision Checklist

**Target**: Transition from Audit Phase to Clean, Professor-Review-Ready v9 Manuscript  
**Tracking Standard**: Atomic Dependency-Ordered Execution (`[ ]` Pending, `[x]` Complete)  
**Workspace**: `HydroRAG_v9`  

---

## Phase 1: Environment & Workspace Foundation
- [x] **1.1 Workspace Isolation**: Establish separate version-controlled `HydroRAG_v9` workspace while preserving all original v8 files.
- [x] **1.2 Python Environment**: Configure pinned Python 3.12 environment with `torch`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `python-docx`.
- [x] **1.3 Project Inventory**: Complete SHA-256 asset audit and generate `PROJECT_INVENTORY.md`.
- [x] **1.4 Traceability Matrix**: Build comprehensive `MANUSCRIPT_CODE_TRACEABILITY.csv` mapping all 20 equations, 10 tables, and claims.
- [x] **1.5 Master Audit Report**: Authoritative `MASTER_AUDIT_REPORT.md` classifying all discrepancies.
- [x] **1.6 Catchment Data Quality Audit (Prompt 03)**: Audited all 5 catchments, identified 290 negative discharge records, delivered `DATA_QUALITY_REPORT.md`, `DATA_PROVENANCE.csv`, `INVALID_RECORDS.csv`, `DATA_DICTIONARY.md`, and `scripts/validate_hydrorag_datasets.py`.
- [x] **1.7 Real USGS Observational Ingestion (Prompt 04)**: Retrieved authentic USGS records for 03049500 (Ohio) and 09114500 (Colorado) for 2018–2023. Delivered `REAL_DATA_PROVENANCE.md`, `OBSERVATIONAL_DATA_QUALITY_REPORT.md`, raw JSON/RDB payloads, clean observational streamflow, processed real features, station metadata, and `scripts/fetch_and_prepare_usgs_real_data.py`.
- [x] **1.8 Stage Generator Audit & Reverse-Engineering (Prompt 05)**: Confirmed omission of original generator in v8; reverse-engineered state-space equations, seasonality, and noise; audited lookahead leakage; evaluated collinear discharge impact; delivered `docs/STAGE_GENERATOR_AUDIT_AND_SPECIFICATION.md`, `scripts/generate_synthetic_hydrology.py`, and `datasets/hydrological_corrected/`.
- [x] **1.9 Correct RAG Retrieval Mechanism (Prompt 06)**: Audited `SituationalTextRetriever`, eliminated 64-d random vectors, generated genuine 384-d `all-MiniLM-L6-v2` embeddings, implemented Okapi BM25 with dynamic Robertson-Spärck Jones IDF (zero future IDF leakage), strict causal filtering ($t_{\text{pub}} < t$), zero-vector fallback, 8 unit tests in `tests/test_retrieval_and_temporal_leakage.py`, 5-mode benchmark in `scripts/benchmark_retrieval_modes.py`, and delivered `docs/RETRIEVAL_AUDIT.md`.
- [x] **1.10 Authentic Disaster Bulletin Corpus (Prompt 07)**: Audited all 25 template advisories, retrieved authentic public records from official agencies (NOAA NWS, USGS, DWD, HVZ, BAFU, BWDB FFWC, ReliefWeb, CEMADEN, ANA), verified 100% causal advance notice (mean lead time 19.12h, $t_{\text{pub}} < t_{\text{crest}}$), separated synthetic vs authentic corpora, quantified 0.228% textual coverage density, 6 unit tests in `tests/test_disaster_corpus_provenance.py`, delivered `CORPUS_PROVENANCE.md` and `docs/CORPUS_PROVENANCE.md`.

---

## Phase 2: Pipeline Orchestration & Architecture Reconciliation
- [ ] **2.1 Top-Level Pipeline Runner**: Implement `scripts/run_all_experiments.py` that links raw data -> feature engineering -> training -> result CSVs.
- [x] **2.2 Feature Schema Reconciliation (Prompt 08)**: Harmonized `src/feature_engineering.py` with `datasets/processed/` (Schema A: Benchmark) and `datasets/processed_hydrological/` (Schema B: Hydrological Table 4), corrected PET formulation to simplified radiation-temperature proxy, eliminated flood calibration leakage, delivered `FEATURE_DICTIONARY.csv`, `FEATURE_AUDIT.md`, and 8 unit tests in `tests/test_feature_engineering_alignment.py`.
- [x] **2.3 Rating Curve Transparency**: Add formal documentation in `DATA_PROVENANCE.md`, `STAGE_GENERATOR_AUDIT_AND_SPECIFICATION.md`, and manuscript Section 2.1 detailing the linear rating proxy ($Q_t = 125 y_t - 250$).
- [x] **2.5 Complete Temporal Leakage Prevention (Prompt 12)**: Audited pipeline causality, defined forecast issuance and lead-24h verification timestamps, distinguished retrospective daily reanalysis (perf-prog) from operational NWP inputs, established 4-way chronological split separating tuning from calibration (`train`: 60.95%, `tuning`: 13.94%, `calibration`: 12.60%, `test`: 12.51%), replaced padding with antecedent historical warmup (`X_history`), verified causal point-in-time BM25 and online ACI updates, generated dated split manifests (`datasets/splits/dated_split_manifest.csv` and `.json`), delivered `TEMPORAL_LEAKAGE_AUDIT.md`, and passed 6 leakage tests in `tests/test_temporal_leakage_prevention.py` (48/48 total repository tests passing).
- [ ] **2.4 Deprecate Obsolete Scripts**: Quarantine `make_v7_clean.py`, `apply_all_audit_fixes.py`, and `reorganize_main_tex.py`.

---

## Phase 3: Mathematical & Hyperparameter Synchronization
- [x] **3.1 Equation (1)-(3) Retrieval Alignment**: Formulated genuine Okapi BM25 and dense semantic fusion ($\lambda_r = 0.40$), dynamic point-in-time IDF, and zero-vector fallback.
- [x] **3.5 Neural Network Mathematical Correctness (Prompt 09)**: Audited `src/hydrorag_net.py` and `src/lstm_model.py` line by line. Verified LayerNorm backward against analytical Jacobian ($8.88 \times 10^{-16}$). Verified LSTM BPTT ($2.78 \times 10^{-17}$) and CM-TAF attention ($W_Q, W_K, W_V$, $< 3.0 \times 10^{-8}$) against PyTorch autograd. Verified central finite differences in float64 ($< 2.0 \times 10^{-10}$). Verified all 5 ablation pathways. Built verified PyTorch reference implementation `src/hydrorag_torch.py`. Delivered `GRADIENT_CHECK_REPORT.md`, `NEURAL_NETWORK_AUDIT.md`, and 8 unit tests in `tests/test_neural_network_gradients.py` (30/30 total project tests passing).
- [x] **3.6 Physics-Informed Loss Formulation & Regularization (Prompt 10)**: Reconciled Equations (13)–(18) with source code. Derived exact scalar objectives for Huber ($\delta=0.25$ standardized units $\approx 0.04\text{ to }0.42\text{ m}$), rainfall-conditioned underprediction penalty, and peak crest loss. Proved gauge datum non-invariance of percentage stage drop clamps. Confirmed that real USGS river discharge drops on 26.7% of heavy rainfall days due to tributary travel times and reservoir operations, refuting universal stage monotonicity. Quantified 0 test activations for the continuity damper and negligible regularizer impact ($\Delta\text{NSE}=0.0000$). Delivered `PHYSICAL_REGULARIZATION_REPORT.md`, synchronized LaTeX equations, updated `src/train_models.py`, and authored 6 unit tests in `tests/test_physics_loss_formulation.py` (36/36 project tests passing).
- [ ] **3.2 Dimension Corrections**: Synchronize Table 2, Table 3, and Methods text:
  - Hidden state dimension: $d_h = 64$
  - Text embedding dimension: $d_e = 384$ (`all-MiniLM-L6-v2`)
  - Text projection matrix: $\mathbf{W}_{\text{txt}} \in \mathbb{R}^{384 \times 64}$
  - Attention key dimension: $d_k = 32$
  - Huber loss threshold: $\delta = 0.25$ (standardized units)
- [x] **3.3 Multi-Model Weight Clarification (Prompt 11)**: Audited ensemble across repo; reconciled Figure 1 ("Ensemble Stacking" / "RF 20%" -> "Convex Model Blending" / "HydroRAG 20%"), Table notation ($w_{\text{LSTM}} \to w_{\text{HydroRAG}}$), and manuscript text. Evaluated 14 configurations across all 5 catchments. Proved matched numerical LSTM ensemble outperforms multimodal ensemble ($\text{NSE} = 0.9436$ vs $0.9408$). Confirmed 70% tree dominance ($r=-0.54$ to $-0.77$ between tree weight and validation error). Demonstrated L2 Ridge regression superiority ($\text{NSE}=0.9586$, $\text{RMSE}=0.0671$\,m). Derived validation-optimized convex weights ($\text{NSE}=0.9552$). Delivered `ENSEMBLE_AUDIT.md`, `results/ENSEMBLE_WEIGHT_RESULTS.csv`, and 6 unit tests in `tests/test_ensemble_architecture.py` (42/42 total tests passing).
- [x] **3.4 Attention Collapse Documentation (Prompt 14)**: Forensically reproduced historical boundary concentration ($A_0 = 0.7203 \pm 0.3334$, up to $0.9240$, 272–323 of 327 argmax samples, matching historical $89.20\% \pm 22.90\%$, 312/327 days). Proved mathematical mechanism: static text query ($\sigma^2 \approx 0.0026$), LSTM $h_0=\mathbf{0}$ initial boundary discontinuity, logit differential $\Delta S = +12.23$, $22,026\times$ softmax multiplier, and gradient vanishing. Demonstrated that setting text to zero yields superior skill ($\text{NSE}=0.9923$ vs $0.9908$) and that forced uniform attention does not improve accuracy. Stratified by flow regime (flood $A_0=0.8641$ vs normal $A_0=0.7158$). Regenerated Figure 4 (PNG+PDF), exported `results/attention_matrices.npz` and `results/attention_diagnostics_summary.json`, delivered `ATTENTION_DIAGNOSTICS.md`, and passed 6 unit tests in `tests/test_attention_diagnostics.py` (59/59 total repository tests passing).

---

## Phase 4: Statistical Verification & Figure Preservation
- [ ] **4.1 Verify Benchmark Master CSV**: Re-verify 325 rows of `results/global_11_models_benchmark_master.csv`.
- [ ] **4.2 Verify Ablation Master CSV**: Re-verify 175 rows of `results/hydrorag_ablation_study_master.csv`.
- [ ] **4.3 Verify Wilcoxon Master CSV**: Re-verify 60 rows of `results/wilcoxon_statistical_tests_master.csv`.
- [ ] **4.4 Verify Conformal Coverage CSV**: Re-verify 15 rows of `results/conformal_coverage_analysis.csv`.
- [ ] **4.5 High-Resolution Figure Regeneration**: Confirm Figures 0, 1, 2, 3, 4, 5 meet 300 DPI PLOS ONE layout rules with zero clipping.
- [x] **4.6 Fair and Rigorous Model Comparison (Prompt 13)**: Retained and documented full 14-model baseline taxonomy (Persistence, Seasonal Naive, AR-Stage/AR-Q, OLS, Ridge, ElasticNet, SVR-RBF, KNN, MLP, Extra Trees, Random Forest, HGB, Kratzert-style LSTM adaptation, and HydroRAG). Transparently distinguished Kratzert single-basin LSTM adaptation from published 531-basin CAMELS EA-LSTM. Implemented discharge-only autoregressive baseline ($NSE=0.9696$). Prohibited zero-shot Prediction in Ungauged Basins (PUB) claims without held-out regional transfer. Established lead-24h as primary operational horizon ($h=1$). Evaluated strongest baselines on authentic USGS streamflow at Allegheny River (03049500) and Gunnison River (09114500) on 327 untouched test samples ($NSE_{\text{RF}}=0.9801$, $NSE_{\text{Blend}}=0.9772$, $NSE_{\text{AR-Q}}=0.9696$). Delivered `EXPERIMENT_PROTOCOL.md`, `configs/experiment_config.json`, `configs/model_hyperparameters.json`, `results/OBSERVATIONAL_BENCHMARK_RESULTS.csv`, and 5 unit tests in `tests/test_model_comparison_protocol.py` (53/53 total tests passing).

---

## Phase 5: Manuscript v9 Delivery (PLOS ONE Ready)
- [ ] **5.1 PLOS ONE Structure Compliance**: Ensure Title, Abstract, Introduction, Materials and Methods, Results, Discussion, Conclusion, Supporting Information, References.
- [ ] **5.2 Bibliography & Citation Integrity**: Verify 69 sequential Vancouver bracketed citations `[1]`-`[69]` with zero gaps, missing numbers, or uncited references.
- [ ] **5.3 Word DOCX & LaTeX Synchronization**: Build synchronized `HydroRAG_PLOS_ONE_manuscript_v9.docx` and `HydroRAG_PLOS_ONE_manuscript_v9.tex`.
- [ ] **5.4 Final Independent Verification Report**: Run automated verification suite to generate final pass report.
