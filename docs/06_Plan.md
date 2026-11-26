# Atomic Dependency-Ordered Implementation Plan: HydroRAG v9

- [x] **Phase 1: Workspace Architecture & Asset Preservation (Rule 12)**
  - [x] Create separate `v9_workspace/` preserving root v8 intact.
  - [x] Mirror `src/`, `scripts/`, `results/`, `figures/`, `manuscript/` into v9.
  - [x] Verify Python 3.12 `.venv` environment and package versions.

- [x] **Phase 2: Data Provenance & Leakage Firewall Audit (Rules 3, 6, 7)**
  - [x] Create `v9_workspace/logs/DATA_PROVENANCE.md`.
  - [x] Categorize all data assets (meteorological reanalysis, semi-synthetic benchmark, linear discharge rating, curated bulletins, DEMs).
  - [x] Audit chronological partitions (1,523 train / 326 val / 327 test days).
  - [x] Verify zero lookahead leakage across normalizers, flood thresholds, and causal text queries ($t_{\text{pub}} < t$).

- [x] **Phase 3: Code & Mathematical Synchronization (Rules 4, 5)**
  - [x] Align input feature dimension $D_x=36$ in `src/hydrorag_net.py`.
  - [x] Align latent hidden dimension $d_h=64$ in Table 2, Table 3, and source code.
  - [x] Align key dimension $d_k=32$ in Table 2, Table 3, and source code.
  - [x] Align text embedding dimension $d_e=64$ in Table 2 and source code.
  - [x] Align Huber loss threshold $\delta=0.25$ in normalized target standard deviations.

- [x] **Phase 4: Independent Numerical & Statistical Verification (Rules 1, 2, 8, 9, 10)**
  - [x] Execute `v9_workspace/scripts/run_independent_verification.py`.
  - [x] Verify 13 models across 5 catchments $\times$ 5 seeds ($N=325$ runs).
  - [x] Verify 7 ablation variants across 5 catchments $\times$ 5 seeds ($N=175$ runs).
  - [x] Verify Wilcoxon signed-rank and Diebold-Mariano tests with Holm-Bonferroni correction ($m=12$ comparisons).
  - [x] Verify Split Conformal and Adaptive Conformal Inference (ACI) coverage and interval widths.
  - [x] Verify CM-TAF attention collapse diagnostics (mean weight $0.8920 \pm 0.2290$ on $t-30$).
  - [x] Verify CPU latency benchmark ($3.97 \pm 0.94\text{ ms}$).

- [x] **Phase 5: Revision Logging & Q1 Reviewer Audit (Rules 8, 11)**
  - [x] Create `v9_workspace/logs/EXPERIMENT_LOG.md`.
  - [x] Create `v9_workspace/logs/REVISION_LOG.md`.
  - [x] Create `v9_workspace/logs/INDEPENDENT_VERIFICATION_REPORT.md`.

- [x] **Phase 6: Final Manuscript Generation & Packaging**
  - [x] Generate `v9_workspace/HydroRAG_PLOS_ONE_manuscript_v9.docx` with clean title page and PLOS ONE section hierarchy.
  - [x] Generate `v9_workspace/manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex` and `references.bib`.
  - [x] Verify 100% Vancouver citation sequence [1] to [69] without gaps or orphan entries.
  - [x] Ensure all 6 figures in `v9_workspace/figures/` are 300 DPI, Wong (2011) colorblind-safe, and unclipped.
