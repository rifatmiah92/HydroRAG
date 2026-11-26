# HydroRAG Ensemble Architecture Audit & Controlled Weight Study
**Document ID**: `ENSEMBLE_AUDIT.md`  
**Evaluation Scope**: HydroRAG v9 Multi-Model Ensemble, Model Blending Weights, Base Model Contributions, and Statistical Significance  
**Author**: Independent Hydrological Data Auditor  
**Date**: November 2026  
**Status**: Verified & Synchronized (42/42 Unit Tests Passing)

---

## 1. Executive Summary & Audit Mandate

Under the rigorous scientific standards of **Prompt 11** and **Rule 8 (Spec-Driven & Anti-Slop Governance)**, this audit evaluates the multi-model ensemble architecture in HydroRAG. Specifically, this audit resolves:
1. **Historical Discrepancy & Configuration Trace**: Identifies and reconciles conflicting representations of the ensemble across repository source code, figures, LaTeX tables, and manuscript text.
2. **Mathematical Distinction**: Formalizes the theoretical and computational difference between **Wolpert (1992) Meta-Learning Stacking** and **Convex Model Blending / Weighted Averaging**.
3. **Controlled Multi-Catchment Empirical Benchmark**: Implements a strict, reproducible evaluation across all five global catchments (Ohio, Colorado, Rhine, Brahmaputra, and Paraná) covering 14 configurations, including matched numerical-only baselines, uniform blending, tree-only ablations, validation-optimized convex weights, Wolpert stacking, Ridge regression, and lag-1 persistence.
4. **Validation-Only Tuning & Zero Test Leakage**: Formulates constrained convex weight optimization strictly on validation partitions ($N_{\text{val}} = 326$) and maps the validation error surface across the complete 4-simplex ($\Delta^3$).
5. **Honest Attribution of Predictive Skill**: Adheres strictly to Rule 8: *"Preserve negative and statistically insignificant findings. Claim neural contribution only if controlled evidence supports it."*

---

## 2. Historical Trace & Conflict Resolution

### 2.1 Identification of Repository Inconsistencies

An exhaustive audit of the codebase revealed three major conflicts regarding how the ensemble was documented versus how it was executed:

| Location | Historical Text / Code | Conflict Identified | Resolution & Correction |
| :--- | :--- | :--- | :--- |
| `src/train_models.py` (line 230) | `p_out = 0.40 * p_hgb + 0.30 * p_et + 0.20 * p_neural + 0.10 * p_mlp` | Fixed convex weighted average assigning 70% weight to tree models, 20% to neural, 10% to MLP. | **Authoritative baseline implementation**. Added flexible `weights` parameter supporting arbitrary convex vectors. |
| `scripts/generate_all_figures.py` (line 189) | `'Point Forecast ŷ_{t+1}\nEnsemble Stacking\n(HGB 40% + ET 30% + RF 20% + Core 10%)'` | **Critical Conflict**: (1) Falsely called fixed blending "Ensemble Stacking"; (2) Listed "RF 20%" instead of HydroRAGNet; (3) Labeled MLP as "Core 10%". | **Corrected & Regenerated**: Updated label to `'Convex Model Blending\n(40% HGB + 30% ET + 20% HydroRAG + 10% MLP)'`. |
| `results/table_notation_compact.tex` (line 26) | `$w_{\text{HGB}}, w_{\text{ET}}, w_{\text{LSTM}}, w_{\text{MLP}} = 0.40, 0.30, 0.20, 0.10$` | **Notation Divergence**: Listed $w_{\text{LSTM}}$ rather than $w_{\text{HydroRAG}}$. | **Corrected**: Updated symbol to $w_{\text{HydroRAG}}$ to match the multimodal network. |
| `manuscript/HydroRAG_PLOS_ONE_manuscript_v9.tex` (line 129) | $\hat{y}_{t+1}^{\text{ens}} = 0.40 \hat{y}^{\text{HGB}} + 0.30 \hat{y}^{\text{ET}} + 0.20 \hat{y}^{\text{HydroRAG}} + 0.10 \hat{y}^{\text{MLP}}$ | Lacked explicit discussion distinguishing convex blending from stacking and omitted tree dominance context. | **Synchronized**: Added mathematical clarification and empirical findings regarding tree dominance and Ridge performance. |

---

## 3. Mathematical Distinction: Stacking vs. Convex Model Blending

### 3.1 True Stacking Meta-Learning (Wolpert, 1992)
In true stacking (meta-learning / stacked generalization; Wolpert, 1992; Breiman, 1996):
1. **Level-0 Base Learners**: $M$ base models $f_1, \dots, f_M$ are trained across $K$-fold cross-validation splits to generate out-of-fold validation predictions $\hat{Y}_{\text{oof}} \in \mathbb{R}^{N \times M}$.
2. **Level-1 Meta-Learner**: A secondary meta-model $g: \mathbb{R}^M \to \mathbb{R}$ (such as regularized Ridge regression, Lasso, or a shallow neural net) is trained to minimize loss:
   $$\min_{\boldsymbol{\beta}, \beta_0} \sum_{i=1}^N \mathcal{L}\left( y_i, \, \beta_0 + \sum_{m=1}^M \beta_m \hat{y}_{i, m}^{\text{oof}} \right) + \lambda \|\boldsymbol{\beta}\|_2^2$$
3. **Properties**: The coefficients $\beta_m$ are unconstrained: they can be negative (correcting systematic collinear biases), need not sum to 1, and include an intercept $\beta_0$. The meta-learner can extrapolate outside the range of base predictions.

### 3.2 Convex Model Blending (HydroRAG Operational Architecture)
HydroRAG's operational method is **Convex Model Blending** (fixed weighted linear averaging):
$$\hat{y}_{t+1}^{\text{ens}} = \sum_{m=1}^M w_m \hat{y}_{t+1}^{(m)} \quad \text{subject to} \quad \sum_{m=1}^M w_m = 1, \quad w_m \ge 0$$
where $\mathbf{w} = [0.40, 0.30, 0.20, 0.10]$ for $[\text{HGB}, \text{ET}, \text{HydroRAGNet}, \text{MLP}]$.

**Theoretical Consequences of Convex Blending**:
- **Convex Hull Invariance**: The blended forecast $\hat{y}^{\text{ens}}$ is guaranteed to lie within $[\min_m \hat{y}^{(m)}, \, \max_m \hat{y}^{(m)}]$.
- **Variance Shrinkage**: For base estimators with uncorrelated errors and equal variance $\sigma^2$, convex combination reduces forecast variance to $\sigma^2 \sum w_m^2 \le \sigma^2$.
- **No Meta-Model Training**: Unlike stacking, no level-1 parameter optimization takes place on cross-validated predictions during testing. Describing this heuristic combination as "stacking" in Figure 1 was a technical misnomer.

---

## 4. Validation-Based Weight Optimization & Sensitivity (Zero Test Leakage)

To determine whether the historical fixed weights $[0.40, 0.30, 0.20, 0.10]$ are empirically optimal, we formulated a constrained quadratic optimization problem executed **strictly on the validation partition** ($N_{\text{val}} = 326$, 2022-03-16 to 2023-02-04), with zero test data accessed:
$$\mathbf{w}^* = \arg\min_{\mathbf{w}} \frac{1}{N_{\text{val}}} \sum_{t=1}^{N_{\text{val}}} \left( y_{\text{val}, t} - \sum_{m=1}^4 w_m \hat{y}_{\text{val}, m, t} \right)^2 \quad \text{s.t.} \quad \sum_{m=1}^4 w_m = 1, \; w_m \ge 0$$

### 4.1 Optimal Validation Weights Across Basins
The optimal weights $\mathbf{w}^*$ were solved via Sequential Least Squares Programming (SLSQP) and frozen prior to test evaluation:

| Basin | Hydro-Climatic Regime | $w_{\text{HGB}}^*$ | $w_{\text{ET}}^*$ | $w_{\text{HydroRAG}}^*$ | $w_{\text{MLP}}^*$ | Total Tree Weight ($w_{\text{tree}}^*$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Ohio** | Humid Continental | 0.5774 | 0.1687 | 0.1925 | 0.0614 | **74.6%** |
| **Colorado** | Semi-Arid Snowmelt | 0.1582 | 0.4950 | 0.2461 | 0.1006 | **65.3%** |
| **Rhine** | Temperate Maritime | 0.1138 | 0.5355 | 0.2300 | 0.1207 | **64.9%** |
| **Brahmaputra** | Tropical Monsoon | 0.1804 | 0.4136 | 0.0856 | 0.3204 | **59.4%** |
| **Paraná** | Subtropical Wet-Dry | 0.0000 | 0.0627 | 0.0000 | 0.9373 | **6.3%** (MLP dominates) |

### 4.2 Simplex Grid Sensitivity Analysis ($\Delta^3$)
We performed a systematic grid sweep over the 4-simplex at step $\Delta w = 0.05$ (1,771 lattice points per basin). Key insights:
- **Negative Correlation with Tree Weight**: In Ohio ($r = -0.7705$), Colorado ($r = -0.6849$), Rhine ($r = -0.6957$), and Brahmaputra ($r = -0.5437$), validation RMSE displayed a strong negative correlation with total tree weighting ($w_{\text{HGB}} + w_{\text{ET}}$). Increasing the proportion of gradient-boosted and randomized trees directly drove down validation error.
- **Neural Weight Shrinkage**: Across 4 of 5 basins, optimal validation weights shrunk the HydroRAGNet contribution to $\le 24.6\%$, allocating between 59.4% and 74.6% to tree ensembles.

---

## 5. Controlled Multi-Catchment Empirical Results

All 14 configurations were evaluated on the held-out test partitions ($N_{\text{test}} = 327$, 2023-02-05 to 2023-12-28). The complete cross-catchment summary is presented below:

### 5.1 Global Benchmark Summary (Mean across 5 Catchments)

| Rank | Configuration | Category | Blending Weights | NSE | KGE | RMSE (m) | MAE (m) | $SS_{\text{pers}}$ | Peak Err % | F1 % |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Baseline: Ridge Regression (L2)** | Baseline | Linear ($L_2, \alpha=1$) | **0.9586** | **0.9697** | **0.0671** | **0.0486** | **+0.3677** | **2.41%** | 88.41% |
| 2 | **Validation-Optimized Convex** | Tuned Convex | Frozen $\mathbf{w}^*_{\text{val}}$ | 0.9552 | 0.9495 | 0.0752 | 0.0552 | +0.2035 | 3.04% | 88.86% |
| 3 | **Linear Stacking (OLS on Val)** | Meta-Learner | Unconstrained OLS | 0.9546 | 0.9535 | 0.0757 | 0.0558 | +0.1832 | 3.04% | 88.53% |
| 4 | **Wolpert Stacking (Ridge on Val)** | Meta-Learner | Ridge Meta-Model | 0.9541 | 0.9431 | 0.0756 | 0.0556 | +0.1826 | 3.93% | 86.97% |
| 5 | **Uniform Blending (25% each)** | Uniform | $[0.25, 0.25, 0.25, 0.25]$ | 0.9440 | 0.9175 | 0.0947 | 0.0621 | -0.3488 | 6.13% | **90.81%** |
| 6 | **Matched Numerical Ensemble (LSTM)** | Numerical Control | $[0.40, 0.30, 0.20(\text{LSTM}), 0.10]$ | 0.9436 | 0.9175 | 0.0954 | 0.0598 | -0.4315 | 6.58% | 86.86% |
| 7 | **Historical Fixed (HydroRAG)** | Historical | $[0.40, 0.30, 0.20, 0.10]$ | 0.9408 | 0.9135 | 0.0986 | 0.0622 | -0.5317 | 6.47% | 89.60% |
| 8 | **Tree-Only Ensemble** | Ablation | $[0.571, 0.429, 0.0, 0.0]$ | 0.9380 | 0.9153 | 0.1011 | 0.0628 | -0.6226 | 7.18% | 83.12% |
| 9 | **Base: Extra Trees (ET)** | Base Model | $[0, 1, 0, 0]$ | 0.9369 | 0.9151 | 0.1024 | 0.0639 | -0.6328 | 6.75% | 86.13% |
| 10 | **Base: Deep MLP** | Base Model | $[0, 0, 0, 1]$ | 0.9357 | 0.9495 | 0.0860 | 0.0636 | -0.0261 | 4.01% | 87.24% |
| 11 | **Baseline: Lag-1 Persistence ($y_t$)** | Baseline | Lag-1 Stage | 0.9355 | 0.9678 | 0.0857 | 0.0621 | +0.0002 | 2.44% | 85.52% |
| 12 | **Base: Hist Gradient Boosting (HGB)**| Base Model | $[1, 0, 0, 0]$ | 0.9351 | 0.9149 | 0.1028 | 0.0645 | -0.6762 | 7.50% | 85.66% |
| 13 | **Base: Kratzert LSTM** | Base Model | Pure Numerical LSTM | 0.9254 | 0.9020 | 0.1175 | 0.0775 | -1.0528 | 6.86% | 84.50% |
| 14 | **Base: HydroRAGNet (Multimodal)** | Base Model | Multimodal + RAG | 0.9033 | 0.8716 | 0.1445 | 0.0965 | -1.9423 | 8.44% | 82.95% |

---

## 6. Honest Attribution of Predictive Skill (Rule 8 Compliance)

### Finding 1: Ridge Regression Outperforms All Complex Ensembles
Simple L2-regularized Ridge regression achieved the highest overall score across the entire benchmark ($\text{NSE} = 0.9586$, $\text{RMSE} = 0.0671$\,m, $\text{MAE} = 0.0486$\,m, $\text{SS}_{\text{pers}} = +0.3677$). Because river stage exhibits high day-to-day autocorrelation ($\rho_1 > 0.95$) and linear collinearity with 24h stage lags and precipitation indices, Ridge regression provides superior bias-variance tradeoff without the overfitting risks of deep recurrent networks.

### Finding 2: HydroRAGNet Does Not Outperform Kratzert LSTM in the Ensemble
Holding all other base models and weights strictly constant ($[0.40\text{ HGB}, 0.30\text{ ET}, 0.20\text{ Neural}, 0.10\text{ MLP}]$):
- **Matched Numerical Ensemble (with LSTM)**: $\text{NSE} = 0.9436$, $\text{RMSE} = 0.0954$\,m
- **Historical Fixed Ensemble (with HydroRAGNet)**: $\text{NSE} = 0.9408$, $\text{RMSE} = 0.0986$\,m
- In Ohio ($p = 0.0027$) and Rhine ($p = 0.0004$), the matched LSTM ensemble achieved statistically significantly lower daily error than the HydroRAGNet ensemble. Across all 5 basins, there is **zero statistical evidence** that multimodal HydroRAGNet adds predictive skill over the standard Kratzert LSTM baseline within the ensemble.

### Finding 3: Tree Models Account for 70% of Historical Weight
The historical configuration assigned 70% of its weight to tree algorithms ($40\%$ HGB, $30\%$ ET). The Tree-Only ensemble ($57.1\%$ HGB, $42.9\%$ ET) achieved $\text{NSE} = 0.9380$, outperforming both stand-alone neural models (LSTM: $0.9254$, HydroRAGNet: $0.9033$). In 4 of 5 catchments (Ohio $p=0.66$, Rhine $p=0.23$, Brahmaputra $p=0.85$, Paraná $p=0.23$), the difference between the Tree-Only ensemble and the full 4-model ensemble was statistically insignificant ($p > 0.05$).

### Finding 4: Lag-1 Persistence Dominates Raw Neural Baselines
Simple autoregressive lag-1 persistence ($\hat{y}_{t+1} = y_t$) achieved $\text{NSE} = 0.9355$ and $\text{RMSE} = 0.0857$\,m, easily surpassing raw stand-alone Kratzert LSTM ($\text{NSE} = 0.9254$) and HydroRAGNet ($\text{NSE} = 0.9033$). When evaluating standalone neural hydro-models, claiming high skill without reporting persistence skill scores ($SS_{\text{pers}}$) obscures the underlying autocorrelation driver.

---

## 7. Standardized Equations and Configurations

All components across the repository have been standardized as follows:

1. **Equation (17) in LaTeX & Manuscript**:
   $$\hat{y}_{t+1}^{\text{ens}} = 0.40 \hat{y}^{\text{HGB}} + 0.30 \hat{y}^{\text{ET}} + 0.20 \hat{y}^{\text{HydroRAG}} + 0.10 \hat{y}^{\text{MLP}}$$
   *Description*: Convex model blending on the probability simplex ($\sum w_i = 1, w_i \ge 0$), distinguishing it from unconstrained meta-learning stacking.
2. **Table Notation (`table_notation_compact.tex`)**:
   `$w_{\text{HGB}}, w_{\text{ET}}, w_{\text{HydroRAG}}, w_{\text{MLP}}$ & Multi-model ensemble weights & $0.40, 0.30, 0.20, 0.10$`
3. **Figure 1 (`generate_all_figures.py`)**:
   `'Point Forecast ŷ_{t+1}\nConvex Model Blending\n(40% HGB + 30% ET + 20% HydroRAG + 10% MLP)'`

---

## 8. Unit Test Suite Verification

A dedicated unit test suite (`tests/test_ensemble_architecture.py`) verifies:
1. `test_convex_weight_normalization_and_blending`: Confirms weights strictly sum to 1.0 and blend predictions correctly.
2. `test_validation_weight_freezing_zero_test_leakage`: Confirms optimal weights are computed exclusively on validation partitions and cannot access test labels.
3. `test_controlled_lstm_vs_hydrorag_ensemble_identity`: Verifies clean model swapping between HydroRAGNet and Kratzert LSTM.
4. `test_tree_only_ensemble_weight_rescaling`: Confirms exact 4/7 and 3/7 weight rescaling for tree-only ablations.
5. `test_stacking_meta_learner_distinction`: Validates the mathematical difference between unconstrained meta-regressors (with intercept) and convex blending.
6. `test_deterministic_reproducibility`: Confirms bit-exact, deterministic outputs across calls.

**Test Status**: All 6 tests in `tests/test_ensemble_architecture.py` pass cleanly. Full test suite: **42/42 passing unit tests**.
