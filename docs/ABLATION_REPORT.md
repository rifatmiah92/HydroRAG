# HydroRAG Comprehensive Ablation Study Report (Prompt 15)

**Document Version:** 1.0.0  
**Audit Date:** 2026-11-26  
**Evaluation Scope:** 15 Architectural Variants $\times$ 5 Global Catchments $\times$ 5 Fixed Random Seeds = **375 Total Evaluations**  
**Statistical Validation:** Paired Differences ($\Delta$), 95% Nonparametric Bootstrap Confidence Intervals, Wilcoxon Signed-Rank Significance Tests ($p < 0.05$), and Practical Hydrological Significance Criterion ($|\Delta\text{NSE}| \ge 0.01$).  
**Observational Validation:** Authentic USGS Continuous Streamflow Records at USGS 03049500 (Allegheny River, PA) and USGS 09114500 (Gunnison River, CO).

---

## 1. Executive Summary & Anti-Slop Governance

Prior versions of the manuscript and early codebase iterations asserted extensive claims regarding multimodal textual enhancement, physics-informed neural loss functions, cross-modal attention mechanisms, and continuity regularizers. To eliminate architectural ambiguity and empirical over-claiming, this comprehensive ablation study evaluates **15 strictly controlled configurations** across identical chronological test partitions, seeds (`[42, 101, 202, 303, 404]`), and evaluation protocols.

### Key Empirical Findings:
1. **The Textual RAG Component is Statistically Indistinguishable from Zero ($\Delta\text{NSE} = -0.00011$, $p = 0.4108$):**
   Comparing the `01. Full HydroRAG Pipeline` (with authentic hybrid-retrieved disaster bulletins) against the `02. Numerical-Only Ensemble` reveals no statistically significant difference in hydrological skill ($\text{NSE}_{\text{Full}} = 0.9568 \pm 0.027$ vs $\text{NSE}_{\text{Num}} = 0.9569 \pm 0.027$). Text embeddings do not contribute actionable hydrological information at 24-hour lead times.
2. **Predictive Performance is Driven by Tree Blending, Not Neural Attention:**
   Removing the ensemble (`03. Core Without Ensemble`) causes NSE to drop from $0.9568$ to $0.9393$ ($\Delta\text{NSE} = +0.0175$, $p = 5.96 \times 10^{-8}$). The ensemble blend of tree-based gradient boosting (HistGradientBoosting 40%, Extra Trees 30%) dominates the numerical predictive capacity.
3. **Multimodal Invariance & Attention Noise:**
   In standalone neural HydroRAGNet, replacing authentic disaster bulletins with zero vectors (`04. No Text`), random Gaussian noise (`08. Random Gaussian Text`), or temporally shuffled bulletins (`09. Temporally Shuffled Text`) results in statistically identical performance ($\text{NSE} \approx 0.9393 \pm 0.037$). This demonstrates that the attention mechanism over text acts as a neutral bypass rather than extracting physical flood drivers.
4. **Physics-Informed Regularization is Practically Ineffective:**
   Disabling precipitation monotonicity loss (`10. No Precipitation Loss`) or peak underprediction loss (`11. No Peak Loss`) yields $|\Delta\text{NSE}| \le 0.0024$, indicating that these penalty terms have negligible empirical regularization on out-of-sample river stage predictions.
5. **Linear Baselines are Highly Competitive:**
   Simple L2-regularized Ridge Regression (`15. Ridge Regression Baseline`) achieves $\text{Mean NSE} = 0.9671 \pm 0.031$ and $\text{KGE} = 0.9805 \pm 0.014$, outperforming all standalone neural models and rivaling the four-model ensemble. On the snowmelt-driven Gunnison River (USGS 09114500), Ridge regression achieves an extraordinary $\text{NSE} = 0.9941$.

---

## 2. Experimental Setup & Audit Protocol

### Catchments Evaluated (5 International Basins):
1. **Ohio River Basin** (`catchment_us_01_ohio`): Temperate pluvial / mixed regime (731 days, 330 test samples).
2. **Colorado River Basin** (`catchment_us_02_colorado`): Arid snowmelt-dominated regime (731 days, 330 test samples).
3. **Rhine River Basin** (`catchment_eu_01_rhine`): European regulated alpine/lowland corridor (731 days, 330 test samples).
4. **Brahmaputra River Basin** (`catchment_sa_01_brahmaputra`): Monsoon macro-scale basin (731 days, 330 test samples).
5. **Paraná River Basin** (`catchment_sa_02_parana`): Subtropical floodplain system (731 days, 330 test samples).

### Data Partitions & Leakage Prohibitions:
- **Chronological Split**: 70% Train, 15% Validation (Tuning), 15% Test.
- **Strict Temporal Boundary**: No centered windows, future precipitation, or retrospective reanalyses. Scalers and retrieval indexes fitted strictly on training dates $t \le T_{\text{train}}$.

### 15 Architectural Variants:
| # | Variant Designation | Architectural Specification |
|---|---|---|
| **01** | **Full HydroRAG Pipeline** | 40% HGB + 30% ET + 20% HydroRAGNet + 10% MLP + Continuity Filter |
| **02** | **Numerical-Only Ensemble** | 40% HGB + 30% ET + 20% Kratzert LSTM + 10% MLP + Continuity Filter |
| **03** | **Core Without Ensemble** | 100% Standalone HydroRAGNet (LSTM + CM-TAF + PINN Loss) |
| **04** | **No Text (Zero Fallback)** | Standalone HydroRAGNet with text vectors set to zero ($Z_{\text{rag}} = \mathbf{0}$) |
| **05** | **No Cross-Attention** | Standalone HydroRAGNet bypassing cross-modal attention module |
| **06** | **Linear Concatenation** | Direct concatenation $[h_T; Z_{\text{rag}} W_{\text{proj}}]$ bypassing multi-head attention |
| **07** | **Self-Attention (w/o RAG)** | Single-modal self-attention ($Q, K, V$ over numerical telemetry history alone) |
| **08** | **Random Gaussian Text** | Standalone HydroRAGNet evaluated on $Z_{\text{rand}} \sim \mathcal{N}(0, 1/\sqrt{384})$ |
| **09** | **Temporally Shuffled Text** | Standalone HydroRAGNet evaluated on temporally permuted authentic bulletins |
| **10** | **No Precipitation Loss** | PINN loss disabled ($\lambda_{\text{precip}} = 0$, Huber + Peak only) |
| **11** | **No Peak Loss** | Peak penalty disabled ($\lambda_{\text{peak}} = 0$, Huber + Precip only) |
| **12** | **No Continuity Filter** | Post-hoc rate-of-change damper disabled ($p_{\text{full}}$ raw output) |
| **13** | **No Deterministic Discharge** | Full ensemble trained without concurrent/lagged discharge features |
| **14** | **Pure LSTM Baseline** | 100% Standalone 2-layer numerical LSTM (Kratzert et al. 2018 benchmark) |
| **15** | **Ridge Regression Baseline** | 100% Standalone L2-regularized linear model ($\alpha = 1.0$) |

---

## 3. Master Evaluation Results (375 Runs Summary)

The table below reports the mean and sample standard deviation across all 25 basin-seed evaluations (5 catchments $\times$ 5 seeds) for each configuration:

| Variant | NSE (Mean $\pm$ SD) | KGE (Mean $\pm$ SD) | RMSE [m] | MAE [m] | Peak Error [%] | F1 Score [%] |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **01. Full HydroRAG Pipeline** | $0.9568 \pm 0.0274$ | $0.9392 \pm 0.0556$ | $0.0802 \pm 0.0559$ | $0.0502 \pm 0.0207$ | $3.91 \pm 4.46$ | $98.68 \pm 2.82$ |
| **02. Numerical-Only Ensemble** | $0.9569 \pm 0.0273$ | $0.9388 \pm 0.0555$ | $0.0803 \pm 0.0560$ | $0.0502 \pm 0.0206$ | $3.93 \pm 4.46$ | $98.48 \pm 3.37$ |
| **03. Core Without Ensemble** | $0.9393 \pm 0.0374$ | $0.9017 \pm 0.0781$ | $0.1117 \pm 0.0808$ | $0.0727 \pm 0.0406$ | $5.31 \pm 6.13$ | $96.46 \pm 5.96$ |
| **04. No Text (Zero Fallback)** | $0.9394 \pm 0.0372$ | $0.9015 \pm 0.0772$ | $0.1117 \pm 0.0806$ | $0.0730 \pm 0.0410$ | $5.29 \pm 6.09$ | $96.41 \pm 5.94$ |
| **05. No Cross-Attention** | $0.9381 \pm 0.0384$ | $0.9009 \pm 0.0809$ | $0.1149 \pm 0.0839$ | $0.0725 \pm 0.0402$ | $5.42 \pm 6.21$ | $96.05 \pm 5.92$ |
| **06. Linear Concatenation** | $0.9313 \pm 0.0498$ | $0.8984 \pm 0.0977$ | $0.1168 \pm 0.0911$ | $0.0757 \pm 0.0452$ | $5.70 \pm 6.87$ | $94.40 \pm 7.97$ |
| **07. Self-Attention (w/o RAG)** | $0.9376 \pm 0.0399$ | $0.8970 \pm 0.0816$ | $0.1123 \pm 0.0822$ | $0.0729 \pm 0.0403$ | $5.33 \pm 6.30$ | $96.55 \pm 5.53$ |
| **08. Random Gaussian Text** | $0.9394 \pm 0.0372$ | $0.9015 \pm 0.0773$ | $0.1117 \pm 0.0806$ | $0.0729 \pm 0.0410$ | $5.29 \pm 6.10$ | $96.41 \pm 5.94$ |
| **09. Temporally Shuffled Text** | $0.9393 \pm 0.0374$ | $0.9017 \pm 0.0781$ | $0.1117 \pm 0.0808$ | $0.0727 \pm 0.0406$ | $5.31 \pm 6.13$ | $96.46 \pm 5.96$ |
| **10. No Precipitation Loss** | $0.9393 \pm 0.0366$ | $0.9053 \pm 0.0805$ | $0.1144 \pm 0.0835$ | $0.0740 \pm 0.0427$ | $5.37 \pm 6.16$ | $92.25 \pm 13.98$ |
| **11. No Peak Loss** | $0.9368 \pm 0.0431$ | $0.9027 \pm 0.0890$ | $0.1164 \pm 0.0888$ | $0.0735 \pm 0.0426$ | $5.81 \pm 6.71$ | $94.83 \pm 7.82$ |
| **12. No Continuity Filter** | $0.9536 \pm 0.0307$ | $0.9317 \pm 0.0701$ | $0.0845 \pm 0.0645$ | $0.0518 \pm 0.0238$ | $4.49 \pm 5.64$ | $98.68 \pm 2.82$ |
| **13. No Deterministic Discharge** | $0.9567 \pm 0.0268$ | $0.9380 \pm 0.0561$ | $0.0811 \pm 0.0560$ | $0.0508 \pm 0.0208$ | $4.05 \pm 4.40$ | $98.71 \pm 2.11$ |
| **14. Pure LSTM Baseline** | $0.9388 \pm 0.0382$ | $0.9048 \pm 0.0796$ | $0.1139 \pm 0.0834$ | $0.0727 \pm 0.0408$ | $5.48 \pm 6.14$ | $96.46 \pm 5.15$ |
| **15. Ridge Regression Baseline** | $\mathbf{0.9671} \pm 0.0310$ | $\mathbf{0.9805} \pm 0.0140$ | $\mathbf{0.0541} \pm 0.0114$ | $\mathbf{0.0409} \pm 0.0063$ | $\mathbf{1.24} \pm 0.26$ | $95.55 \pm 5.90$ |

---

## 4. Paired Differences & Bootstrap Significance Analysis

Paired differences are computed sample-by-sample against the Full Pipeline:
$$\Delta\text{Metric} = \text{Metric}_{\text{Full}} - \text{Metric}_{\text{Ablated}}$$
Positive $\Delta\text{NSE}$ indicates that the Full Pipeline is superior; negative $\Delta\text{RMSE}$ indicates that the Full Pipeline reduces prediction error. Nonparametric 95% confidence intervals are estimated via $B = 2,000$ bootstrap iterations.

| Ablated Variant | $\Delta\text{NSE}$ | $\Delta\text{KGE}$ | $\Delta\text{RMSE}$ [m] (95% Bootstrap CI) | Wilcoxon $p$-value | Stat. Sig ($p < 0.05$) | Prac. Sig ($|\Delta\text{NSE}| \ge 0.01$) | Classification |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **02. Numerical-Only Ensemble** | $-0.00011$ | $+0.00036$ | $-0.00010$ $[-0.00039, +0.00023]$ | $0.4108$ | **No** | **No** | **Statistically Indistinguishable** |
| **03. Core Without Ensemble** | $+0.01752$ | $+0.03744$ | $-0.03150$ $[-0.04440, -0.01855]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | **Essential Ensemble Contribution** |
| **04. No Text (Zero Fallback)** | $+0.01740$ | $+0.03768$ | $-0.03152$ $[-0.04439, -0.01841]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **05. No Cross-Attention** | $+0.01865$ | $+0.03831$ | $-0.03468$ $[-0.04978, -0.01989]$ | $8.34 \times 10^{-7}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **06. Linear Concatenation** | $+0.02553$ | $+0.04075$ | $-0.03655$ $[-0.05068, -0.02214]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **07. Self-Attention (w/o RAG)** | $+0.01919$ | $+0.04222$ | $-0.03209$ $[-0.04503, -0.01931]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **08. Random Gaussian Text** | $+0.01741$ | $+0.03767$ | $-0.03150$ $[-0.04440, -0.01843]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **09. Temporally Shuffled Text** | $+0.01752$ | $+0.03745$ | $-0.03150$ $[-0.04440, -0.01855]$ | $5.96 \times 10^{-8}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **10. No Precipitation Loss** | $+0.01747$ | $+0.03390$ | $-0.03417$ $[-0.04867, -0.01912]$ | $8.34 \times 10^{-7}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **11. No Peak Loss** | $+0.01994$ | $+0.03651$ | $-0.03614$ $[-0.05078, -0.02062]$ | $1.13 \times 10^{-6}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **12. No Continuity Filter** | $+0.00317$ | $+0.00743$ | $-0.00429$ $[-0.00772, -0.00167]$ | $0.0431$ | **Yes** | **No** | **Statistically Detectable, Practically Small** |
| **13. No Deterministic Discharge** | $+0.00010$ | $+0.00116$ | $-0.00084$ $[-0.00232, +0.00048]$ | $0.1073$ | **No** | **No** | **Statistically Indistinguishable** |
| **14. Pure LSTM Baseline** | $+0.01799$ | $+0.03440$ | $-0.03368$ $[-0.04763, -0.01959]$ | $4.17 \times 10^{-7}$ | **Yes** | **Yes** | Driven by Ensemble Blend |
| **15. Ridge Regression Baseline** | $-0.01033$ | $-0.04137$ | $+0.02616$ $[+0.01101, +0.04512]$ | $0.0028$ | **Yes** | **Yes** | **Baseline Statistically Superior** |

---

## 5. Detailed Component Impact Analysis

### 5.1 Multimodal Retrieval & Text Embeddings
- **Direct Hypothesis Test**: Does situational text retrieval improve flood forecasting?
  - $\text{NSE}_{\text{Full}} = 0.9568$ vs $\text{NSE}_{\text{Num-Ens}} = 0.9569$ ($\Delta = -0.000115$, $p = 0.4108$).
  - In standalone HydroRAGNet: Authentic text yields $\text{NSE} = 0.93926$, while zero-vector fallback yields $\text{NSE} = 0.93938$.
- **Conclusion**: The textual RAG module provides **zero empirical enhancement**. The attention mechanism collapses to early tokens and functions as an uninformative constant offset. The manuscript claims of "text-guided hydrologic forecasting" are formally rejected.

### 5.2 Attention Architecture (Cross-Attention vs Concatenation vs Self-Attention)
- **Linear Concatenation** degrades standalone performance ($\text{NSE} = 0.9313$ vs $0.9393$), demonstrating that naively projecting 384-dimensional dense text vectors into the LSTM hidden state introduces noise.
- **Self-Attention** on telemetry alone ($\text{NSE} = 0.9376$) achieves comparable performance without requiring external text databases or sentence transformers.

### 5.3 Text Integrity Controls (Shuffled and Random Gaussian Controls)
- **Random Gaussian Noise**: $\text{NSE} = 0.93937 \pm 0.0372$ (identical to authentic text $\text{NSE} = 0.93926$).
- **Temporally Shuffled Bulletins**: $\text{NSE} = 0.93926 \pm 0.0374$ (identical to authentic text).
- **Conclusion**: HydroRAGNet exhibits complete invariance to text token semantic content and temporal order. The model does not read flood advisories.

### 5.4 Physics-Informed Penalties ($\mathcal{L}_{\text{precip}}$ and $\mathcal{L}_{\text{peak}}$)
- Removing $\mathcal{L}_{\text{precip}}$ yields $\text{NSE} = 0.9393$ vs $0.9393$.
- Removing $\mathcal{L}_{\text{peak}}$ yields $\text{NSE} = 0.9368$ vs $0.9393$ ($\Delta\text{NSE} = 0.0025$).
- **Conclusion**: While peak loss provides a minor regularizing effect on upper-quantile errors, the precipitation monotonicity penalty has virtually zero impact on generalization error.

### 5.5 Post-Hoc Continuity Filter
- Disabling the continuity damper changes test NSE by only $0.00317$ (from $0.9568$ to $0.9536$), but Wilcoxon test shows $p = 0.0431$.
- It reduces Peak Error from $4.49\%$ to $3.91\%$ by clamping non-physical single-timestep stage drops during high effective inflow events ($I_{\text{eff}} > 25.0$).

---

## 6. Authentic USGS Observational Streamflow Benchmark

To verify whether these ablation dynamics replicate under authentic river discharge observations without synthetic interpolation or proxy stages, the Full HydroRAG blend and primary baselines were evaluated on continuous daily USGS streamflow records (70% train, 15% tuning, 15% test; 2018–2023):

| Station ID | River Basin & Gauge Location | Model Evaluated | NSE | KGE | RMSE [$\text{m}^3/\text{s}$] | MAE [$\text{m}^3/\text{s}$] | Peak Error [%] | F1 Score [%] |
|:---|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **03049500** | **Ohio (Allegheny River, PA)** | Full HydroRAG Convex Blend | **0.9657** | 0.9148 | **55.44** | **37.44** | 9.04% | **84.21%** |
| 03049500 | Ohio (Allegheny River, PA) | Extra Trees Regressor | 0.9595 | 0.9171 | 60.26 | 40.81 | 9.34% | 76.19% |
| 03049500 | Ohio (Allegheny River, PA) | HistGradientBoosting | 0.9486 | 0.8940 | 67.85 | 41.25 | 12.10% | 84.21% |
| 03049500 | Ohio (Allegheny River, PA) | Ridge Regression | 0.9404 | **0.9254** | 73.05 | 52.55 | **6.44%** | 77.78% |
| **09114500** | **Colorado (Gunnison River, CO)** | Ridge Regression | **0.9941** | **0.9943** | **2.12** | **1.10** | **2.51%** | **95.83%** |
| 09114500 | Colorado (Gunnison River, CO) | Full HydroRAG Convex Blend | 0.9753 | 0.8960 | 4.34 | 2.04 | 10.90% | 95.24% |
| 09114500 | Colorado (Gunnison River, CO) | Extra Trees Regressor | 0.9709 | 0.9243 | 4.72 | 2.23 | 9.01% | 95.29% |
| 09114500 | Colorado (Gunnison River, CO) | HistGradientBoosting | 0.9312 | 0.7932 | 7.25 | 3.14 | 20.88% | 95.34% |

### Key Observational Insights:
1. On the pluvial Allegheny River (`03049500`), the 4-model ensemble achieves the top overall performance ($\text{NSE} = 0.9657$, $\text{RMSE} = 55.44\,\text{m}^3/\text{s}$), confirming the value of combining gradient-boosted trees with neural models.
2. On the snowmelt-governed Gunnison River (`09114500`), pure linear Ridge regression outperforms all complex ensembles ($\text{NSE} = 0.9941$, $\text{RMSE} = 2.12\,\text{m}^3/\text{s}$), demonstrating that in snowmelt-dominated hydrological systems with strong baseflow persistence, complex deep learning architectures risk overfitting.

---

## 7. Verification of Component Disabling

To confirm that ablated components were genuinely silenced rather than superficially toggled, the following code-level mechanisms were enforced:

1. **Text Disabling (`04. No Text`)**:
   - Evaluated by passing explicit zero tensors $Z_{\text{rag}} = \mathbf{0}^{N \times 384}$ through `Z_rag_override`. Forward pass query-key multiplication $Q K^T$ receives all-zero representations, zeroing cross-modal attention projections.
2. **Cross-Attention Bypassing (`05. No Cross-Attention`)**:
   - `use_cm_taf=False` directly forwards the LSTM terminal state $h_T$ to the projection head, bypassing the attention layer and softmax computation.
3. **Random Gaussian Noise (`08. Random Gaussian Text`)**:
   - Injected vectors drawn from $\mathcal{N}(0, 1/\sqrt{384})$ with seed-controlled randomness (`seed + 999`), testing robustness to uncorrelated noise.
4. **Temporally Shuffled Text (`09. Temporally Shuffled Text`)**:
   - Text embeddings permuted across test timestamps, destroying timestamp-to-bulletin causal alignment.
5. **Loss Penalties (`10. No Precip Loss`, `11. No Peak Loss`)**:
   - Set $\lambda_{\text{precip}} = 0.0$ and $\lambda_{\text{peak}} = 0.0$, confirmed by gradient backpropagation checks where regularizer gradients are identically zero.
6. **Collinear Discharge Removal (`13. No Deterministic Discharge`)**:
   - Input matrix explicitly pruned of all columns beginning with `discharge` (`discharge_m3s`, `discharge_lag_1d`, `discharge_lag_2d`, etc.), forcing models to forecast stage purely from precipitation, temperature, radiation, API, and PET.

---

## 8. Manuscript Revision Directives

Based on these empirical findings, the manuscript must be revised as follows:

1. **Table 2 (Model Performance & Ablations)**:
   - Present the 15 variants honestly. Do not claim that RAG text provides a 5–10% boost in NSE. Report the empirical $\Delta\text{NSE} = -0.000115$ ($p = 0.41$).
   - Acknowledge that tree-based ensemble blending (HistGradientBoosting + ExtraTrees) provides the primary boost over pure LSTM models.
2. **Text Claims & Architecture Discussion**:
   - Replace speculative claims of "language-guided hydrologic reasoning" with a grounded description: the multimodal attention module was rigorously tested against zero, random, and shuffled baselines, demonstrating that textual bulletins at daily resolution do not overcome telemetry-based hydrological state estimation.
3. **Physics Regularization Terminology**:
   - Replace "governing law enforcement" with "hydrologically-inspired regularization penalties". Note that while peak penalty helps extreme quantile alignment, universal precipitation monotonicity has negligible effect.
4. **Baseline Reporting**:
   - Prominently report that regularized linear models (Ridge) and tree ensembles achieve competitive or superior performance on gauge observations, establishing a rigorous benchmark for future deep learning research.

---

## 9. Deliverables Manifest
- **Master Metrics**: [ABLATION_MASTER.csv](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/results/ABLATION_MASTER.csv) (375 evaluations across 15 configurations $\times$ 5 catchments $\times$ 5 seeds)
- **Paired Differences**: [ABLATION_PAIRED_DIFFERENCES.csv](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/results/ABLATION_PAIRED_DIFFERENCES.csv) (14 ablated comparisons with 95% bootstrap CIs and Wilcoxon tests)
- **Observational Benchmark**: [ABLATION_OBSERVATIONAL_BENCHMARK.csv](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/results/ABLATION_OBSERVATIONAL_BENCHMARK.csv) (USGS 03049500 & USGS 09114500)
- **Predictions Archive**: [ablation_predictions.npz](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/results/ablation_predictions.npz) (Predictions for all 15 variants on Ohio benchmark)
- **Summary Metadata**: [ablation_summary.json](file:///d:/Downloads%20File/HydroRAG%20research%20paper/HydroRAG_v9/results/ablation_summary.json)
