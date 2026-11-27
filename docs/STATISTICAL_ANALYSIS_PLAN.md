# Statistical Analysis Plan & Verification Protocol
## Rigorous Significance Testing, Serial Autocorrelation Correction, and Effect Size Architecture

---

### Executive Summary

This document establishes the definitive, peer-review-grade statistical testing framework for the HydroRAG benchmark. Following the comprehensive audits of `train_models.py`, `src/feature_engineering.py`, and the 490-run benchmark master (`results/FINAL_BENCHMARK_MASTER.csv`, `results/DAILY_PREDICTIONS/daily_predictions_master.csv`), this protocol resolves fundamental flaws in traditional hydrological machine learning evaluations:

1. **Serial Autocorrelation Distortion**: Daily streamflow and stage errors exhibit substantial positive autocorrelation ($\rho_1 \approx 0.60 - 0.85$). Standard i.i.d. tests (e.g., vanilla Wilcoxon signed-rank test) severely deflate standard errors and generate astronomically false significance levels ($p < 10^{-20}$). We deploy **Moving-Block Bootstrap (MBB)** with dynamic block length $b = \lceil T^{1/3} \rceil$ to preserve temporal dependence.
2. **Diebold-Mariano Rigor**: Standard implementations rely on asymptotic standard normal distributions ($z$-test). In finite samples ($T = 327$), we enforce the **Harvey-Leybourne-Newbold (HLN, 1997)** small-sample correction factor and evaluate against a **Student's $t$-distribution with $T-1$ degrees of freedom**.
3. **Kling-Gupta Metric Audit**: We formally distinguish **Original KGE (Gupta et al., 2009)** from **Modified KGE' (Kling et al., 2012)**. We mathematically demonstrate that while NSE and RMSE are invariant to gauge datum shifts, KGE's mean bias ratio ($\beta$) is highly sensitive to arbitrary gauge datum offsets.
4. **Pseudo-Replication Prevention**: Multi-seed evaluations ($S=5$) on the same test period ($T=327$) share identical physical observations. Treating $S \times T = 1,635$ daily predictions as independent draws is statistically invalid. We implement within-basin seed averaging and hierarchical variance partitioning.
5. **Multiple Comparison Family Control**: We structure hypotheses into closed families and apply the **Holm-Bonferroni step-down correction** to strictly bound Family-Wise Error Rate ($\text{FWER} \le 0.05$).
6. **Practical Equivalence vs. Statistical Significance**: We establish Two One-Sided Tests (TOST) and Regions of Practical Equivalence (ROPE) on $\Delta\text{NSE}$ and $\Delta\text{RMSE}$ to distinguish trivial statistical differences from hydrologically meaningful gains.

---

## 1. Mathematical Metric Definitions & Code Audit

### 1.1 Nash-Sutcliffe Efficiency (NSE)
For observed series $y_t$ and simulated series $\hat{y}_t$ over evaluation window $t \in \{1, \dots, T\}$:

$$\text{NSE} = 1 - \frac{\sum_{t=1}^T (y_t - \hat{y}_t)^2}{\sum_{t=1}^T (y_t - \bar{y})^2}, \quad \text{where } \bar{y} = \frac{1}{T} \sum_{t=1}^T y_t$$

- **Range**: $(-\infty, 1.0]$. An NSE of $1.0$ indicates perfect prediction; $\text{NSE} = 0$ indicates predictive skill equivalent to the historical sample mean $\bar{y}$.
- **Datum Invariance**: If an arbitrary datum constant $c$ is added to observations and predictions ($y_t' = y_t + c, \hat{y}_t' = \hat{y}_t + c$):
  $$y_t' - \hat{y}_t' = y_t - \hat{y}_t, \quad y_t' - \bar{y}' = y_t - \bar{y} \implies \text{NSE}(y', \hat{y}') = \text{NSE}(y, \hat{y})$$
  NSE is strictly datum-invariant.

### 1.2 Kling-Gupta Efficiency (KGE): 2009 vs. 2012 Formulations

#### Original KGE (Gupta et al., 2009)
$$\text{KGE}_{2009} = 1 - \sqrt{(r - 1)^2 + (\alpha - 1)^2 + (\beta - 1)^2}$$
where:
$$r = \frac{\sum_{t=1}^T (y_t - \bar{y})(\hat{y}_t - \bar{\hat{y}})}{\sqrt{\sum_{t=1}^T (y_t - \bar{y})^2 \sum_{t=1}^T (\hat{y}_t - \bar{\hat{y}})^2}}, \quad \alpha = \frac{\sigma_{\hat{y}}}{\sigma_y}, \quad \beta = \frac{\mu_{\hat{y}}}{\mu_y}$$

#### Modified KGE' (Kling et al., 2012)
Kling et al. (2012) identified that because $\sigma$ and $\mu$ are mutually cross-correlated, $\alpha$ penalizes variability in a way that conflates with mean bias $\beta$. They substituted the relative coefficient of variation ($CV = \sigma / \mu$):
$$\gamma = \frac{CV_{\hat{y}}}{CV_y} = \frac{\sigma_{\hat{y}} / \mu_{\hat{y}}}{\sigma_y / \mu_y} = \frac{\sigma_{\hat{y}} \mu_y}{\sigma_y \mu_{\hat{y}}} = \frac{\alpha}{\beta}$$
$$\text{KGE}'_{2012} = 1 - \sqrt{(r - 1)^2 + (\gamma - 1)^2 + (\beta - 1)^2}$$

#### Code Audit Finding:
In `HydroRAG_v9/src/train_models.py`, lines 39–43:
```python
alpha = np.std(sim) / (np.std(obs) + 1e-6)
beta = np.mean(sim) / (np.mean(obs) + 1e-6)
kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
```
The comment claimed "Kling-Gupta Efficiency (KGE, 2012 benchmark formulation)", but the mathematical code implements $\alpha = \sigma_{\hat{y}} / \sigma_y$, which is the **2009 formulation (Gupta et al.)**. We resolve this discrepancy by calculating and reporting both $\text{KGE}_{2009}$ and $\text{KGE}'_{2012}$ across all benchmark comparisons.

### 1.3 Gauge Datum Sensitivity of KGE on River Stage
For discharge $Q$ ($m^3/s$), $Q = 0$ is a physical lower bound (dry riverbed), making $\beta = \mu_{\hat{Q}} / \mu_Q$ a meaningful volumetric water balance ratio.
However, for river stage $y$ ($m$), the zero elevation is arbitrarily defined by local survey datums (e.g., arbitrary gauge zero or NAVD88 elevation):
$$y_t' = y_t + c, \quad \hat{y}_t' = \hat{y}_t + c$$
As datum shift $c \to \infty$:
$$\beta' = \frac{\mu_{\hat{y}} + c}{\mu_y + c} \to 1.0$$
$$\gamma' = \frac{\sigma_{\hat{y}}(\mu_y + c)}{\sigma_y(\mu_{\hat{y}} + c)} \to \frac{\sigma_{\hat{y}}}{\sigma_y} = \alpha$$
**Critical Hydrological Implication**: Reporting KGE on stage in meters without datum normalization is sensitive to gauge datum definition. Adding a 10m datum offset artificially forces $\beta \to 1.0$, boosting KGE even if volumetric predictions are biased. Therefore, KGE must be interpreted with caution on stage, while remaining robust on discharge ($m^3/s$).

### 1.4 Dimensional Errors & Persistence Skill Score
- **Root Mean Squared Error (RMSE)**:
  $$\text{RMSE} = \sqrt{\frac{1}{T} \sum_{t=1}^T (y_t - \hat{y}_t)^2}$$
- **Mean Absolute Error (MAE)**:
  $$\text{MAE} = \frac{1}{T} \sum_{t=1}^T |y_t - \hat{y}_t|$$
- **Range-Normalized RMSE (NRMSE)**:
  $$\text{NRMSE} = \frac{\text{RMSE}}{y_{\max} - y_{\min}}$$
- **Persistence Skill Score ($SS_{\text{pers}}$)**:
  $$SS_{\text{pers}} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{pers}}} = 1 - \frac{\sum_{t=1}^T (y_t - \hat{y}_t)^2}{\sum_{t=1}^T (y_t - y_{t-1})^2}$$
  A model achieves true forecasting skill if and only if $SS_{\text{pers}} > 0$.

### 1.5 Persistence Baseline Alignment Verification
- Forecast issuance time: $t$
- Primary verification target: $t + 24\text{h}$ ($h = 1$ day ahead, $y_{t+1}$)
- Operational persistence forecast:
  $$\hat{y}_{t+1|t}^{\text{pers}} = y_t$$
- Causal audit: In `HydroRAG_v9/src/train_models.py` and `scripts/run_full_benchmark_execution.py`, the persistence vector is constructed strictly by lagging observations by 1 day:
  `p_pers = stage_lag1[n_tr + n_val:]`
  This strictly ensures zero lookahead leakage ($t$ predicting $t+1$).

### 1.6 Contingency Table & Flood Event Metrics
Given flood threshold $\tau$ (e.g., $y_{90}$ training percentile or official flood action stage):
$$\text{Observed Event: } O_t = \mathbb{I}(y_t \ge \tau), \quad \text{Forecast Event: } F_t = \mathbb{I}(\hat{y}_t \ge \tau)$$

| | $F_t = 1$ (Forecast Flood) | $F_t = 0$ (Forecast Normal) |
| :---: | :---: | :---: |
| **$O_t = 1$ (Observed Flood)** | True Positive ($TP$) | False Negative ($FN$) |
| **$O_t = 0$ (Observed Normal)** | False Positive ($FP$) | True Negative ($TN$) |

- **Probability of Detection (POD / Recall)**:
  $$\text{POD} = \frac{TP}{TP + FN}$$
- **False Alarm Ratio (FAR)**:
  $$\text{FAR} = \frac{FP}{TP + FP}$$
- **Critical Success Index (CSI / Threat Score)**:
  $$\text{CSI} = \frac{TP}{TP + FP + FN}$$
- **Harmonic F1-Score**:
  $$\text{F1} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN} = \frac{2 \cdot \text{Precision} \cdot \text{POD}}{\text{Precision} + \text{POD}}$$

---

## 2. Diebold-Mariano (DM) Hypothesis Testing Architecture

### 2.1 Loss Differential & Directionality
For candidate model 1 (Baseline) and candidate model 2 (HydroRAG), daily forecast errors are $e_{1,t} = y_t - \hat{y}_{1,t}$ and $e_{2,t} = y_t - \hat{y}_{2,t}$.
Under quadratic loss $L(e) = e^2$:
$$d_t = L(e_{1,t}) - L(e_{2,t}) = e_{1,t}^2 - e_{2,t}^2$$
- Sample mean loss differential:
  $$\bar{d} = \frac{1}{T} \sum_{t=1}^T d_t = \text{MSE}_1 - \text{MSE}_2$$
- **Directional Convention**:
  - $\bar{d} > 0 \implies \text{MSE}_1 > \text{MSE}_2 \implies$ **HydroRAG is superior (lower squared error)**.
  - $\bar{d} < 0 \implies \text{MSE}_1 < \text{MSE}_2 \implies$ **Baseline is superior**.
  - Under absolute error loss $L(e) = |e|$, $d_t = |e_{1,t}| - |e_{2,t}|$, and $\bar{d} > 0$ indicates HydroRAG reduces MAE.

### 2.2 Newey-West Spectral Variance Estimator
Because forecast loss differentials $d_t$ are serially correlated up to horizon $h$, we estimate long-run variance using the **Newey-West HAC spectral estimator** with a Bartlett kernel:
$$\hat{\sigma}^2_d = \hat{\gamma}_0 + 2 \sum_{k=1}^q \left( 1 - \frac{k}{q + 1} \right) \hat{\gamma}_k$$
where $\hat{\gamma}_k = \frac{1}{T} \sum_{t=k+1}^T (d_t - \bar{d})(d_{t-k} - \bar{d})$.
- **Bandwidth Selection ($q$)**:
  For horizon $h=1$, theoretical forecast error correlation is $h-1=0$. However, in empirical hydrological series with persistence, errors retain multi-lag memory. We employ the data-driven Newey-West bandwidth:
  $$q = \max\left( h - 1, \, \left\lfloor 4 \cdot \left( \frac{T}{100} \right)^{2/9} \right\rfloor \right)$$
  For $T = 327$, $q = \lfloor 4 \cdot (3.27)^{0.222} \rfloor = 5$.

### 2.3 Harvey-Leybourne-Newbold (HLN, 1997) Small-Sample Correction
In moderate sample sizes ($T \approx 300$), the asymptotic DM statistic over-rejects the null. Harvey, Leybourne, and Newbold (1997) introduced the small-sample multiplier:
$$k_{\text{HLN}} = \sqrt{\frac{T + 1 - 2h + h(h - 1)/T}{T}}$$
For $h=1$:
$$k_{\text{HLN}} = \sqrt{\frac{T - 1}{T}}$$
$$DM_{\text{HLN}} = k_{\text{HLN}} \cdot \frac{\bar{d}}{\sqrt{\hat{\sigma}^2_d / T}}$$

### 2.4 Reference Null Distribution
HLN proved that $DM_{\text{HLN}}$ is accurately modeled by a **Student's $t$-distribution with $T-1$ degrees of freedom**, rather than standard normal $N(0, 1)$.
The two-tailed $p$-value is:
$$p = 2 \cdot \left[ 1 - F_{t, T-1}(|DM_{\text{HLN}}|) \right]$$

---

## 3. Serial Autocorrelation & The Moving-Block Bootstrap (MBB)

### 3.1 Failure of the Classical Wilcoxon Signed-Rank Test
The classical Wilcoxon signed-rank test tests $H_0: \text{median}(|e_{1,t}| - |e_{2,t}|) = 0$ under the fundamental assumption that paired differences $D_t = |e_{1,t}| - |e_{2,t}|$ are independent and identically distributed (i.i.d.).
In daily streamflow:
$$\text{Autocorrelation of } D_t: \quad \rho_1 = \text{Corr}(D_t, D_{t-1}) \in [0.55, 0.85]$$
Positive serial correlation drastically reduces the effective sample size:
$$T_{\text{eff}} = T \cdot \frac{1 - \rho_1}{1 + \rho_1} \approx 327 \cdot \frac{1 - 0.70}{1 + 0.70} \approx 58$$
Standard Wilcoxon algorithms underestimate the variance of the signed rank statistic $W$ by a factor of 4 to 6, inflating $z$-scores to extreme values ($z > 15$) and generating false $p$-values ($p < 10^{-50}$).

### 3.2 Moving-Block Bootstrap (MBB) Algorithm
To rigorously test paired performance differences under serial dependence, we implement the **Moving-Block Bootstrap (MBB)** (Künsch, 1989; Politis & Romano, 1994):

1. **Block Length Selection**:
   Block length $b$ must capture the decaying memory of the hydrograph:
   $$b = \left\lceil T^{1/3} \right\rceil = \lceil 327^{1/3} \rceil = 7 \text{ days}$$
   A 7-day block length corresponds directly to the physical synoptic weather and catchment drainage timescale.
2. **Block Construction**:
   Generate all $K = T - b + 1 = 327 - 7 + 1 = 321$ overlapping contiguous temporal blocks:
   $$B_j = \{D_j, D_{j+1}, \dots, D_{j+b-1}\}, \quad j \in \{1, \dots, K\}$$
3. **Resampling**:
   Draw $k = \lceil T / b \rceil = 47$ blocks uniformly with replacement and concatenate to form a bootstrap series $D^{*(m)}$ of length $T$.
4. **Bootstrap Replication**:
   Perform $B = 2,000$ iterations.
5. **Confidence Interval Estimation**:
   For statistic $\theta \in \{\Delta\text{RMSE}, \Delta\text{MAE}, \Delta\text{NSE}\}$:
   Compute the empirical bootstrap distribution $\{\theta^{*(1)}, \dots, \theta^{*(B)}\}$.
   Extract two-sided 95% Percentile Confidence Interval $[\theta^*_{0.025}, \theta^*_{0.975}]$.
6. **Empirical Bootstrap $p$-value**:
   $$p_{\text{MBB}} = 2 \cdot \min\left( \frac{1}{B} \sum_{m=1}^B \mathbb{I}(\theta^{*(m)} \le 0), \, \frac{1}{B} \sum_{m=1}^B \mathbb{I}(\theta^{*(m)} \ge 0) \right)$$

---

## 4. Multi-Seed & Multi-Basin Hierarchy (Preventing Pseudo-Replication)

### 4.1 The Pseudo-Replication Trap
In our frozen benchmark, 5 random seeds ($S=5$) were evaluated across 7 catchments. Each seed yields $T=327$ daily predictions.
Pooling all seeds to claim $N = 5 \times 327 = 1,635$ independent test samples is **pseudo-replication**:
- All 5 seeds evaluate the **exact same physical catchment on the exact same dates**.
- The targets $y_t$ and meteorological drivers are identical across seeds.

### 4.2 Two-Level Aggregation Protocol
To preserve mathematical validity:
1. **Level 1 (Within-Basin Mean Forecast)**:
   For each model $m$, catchment $c$, and day $t$, compute the ensemble mean prediction across the 5 seeds:
   $$\bar{\hat{y}}_{m, c, t} = \frac{1}{S} \sum_{s=1}^S \hat{y}_{m, c, t, s}$$
   Paired daily differentials $d_t$ are evaluated against this seed-stabilized forecast.
2. **Seed Variance Quantification**:
   Quantify model stochasticity by calculating the standard deviation across seeds:
   $$\sigma_{\text{seed}}(m, c) = \sqrt{\frac{1}{S-1} \sum_{s=1}^S (\text{NSE}_{m, c, s} - \overline{\text{NSE}}_{m, c})^2}$$
3. **Level 2 (Basin-Specific vs. Global Testing)**:
   Conduct significance testing independently per catchment family, followed by pooled global meta-analysis.

---

## 5. Multiple Comparison Families & Holm-Bonferroni Correction

### 5.1 Comparison Families
Testing multiple baselines simultaneously inflates false discovery rates. We partition comparisons into 3 pre-registered families:

- **Family 1: Primary Observational Streamflow Family ($M=13$ tests)**:
  Global HydroRAG vs. each of the 13 baseline architectures on Authentic Continuous USGS River Streamflow records.
- **Family 2: International Catchment Stage Family ($M=13$ tests)**:
  Global HydroRAG vs. each of the 13 baseline architectures on International Semi-Synthetic River Basins.
- **Family 3: Benchmark Models vs. Persistence ($M=13$ tests)**:
  Verification of non-trivial skill ($SS_{\text{pers}} > 0$) for all models against lag-1 persistence.

### 5.2 Holm-Bonferroni Step-Down Procedure
To control the Family-Wise Error Rate at $\alpha = 0.05$:
1. Sort raw $p$-values in ascending order: $p_{(1)} \le p_{(2)} \le \dots \le p_{(M)}$.
2. For $k = 1, \dots, M$, evaluate whether $p_{(k)} \le \frac{\alpha}{M - k + 1}$.
3. Adjusted $p$-values:
   $$p_{\text{adj},(k)} = \min\left(1, \, \max_{j \le k} \{ (M - j + 1) \cdot p_{(j)} \} \right)$$
4. A hypothesis is rejected if and only if $p_{\text{adj}} < 0.05$.

---

## 6. Effect Sizes & Practical Equivalence Testing (TOST)

### 6.1 Standardized Effect Sizes
- **Paired Cohen's $d_z$**:
  $$d_z = \frac{\bar{D}}{s_D} = \frac{\frac{1}{T} \sum_{t=1}^T D_t}{\sqrt{\frac{1}{T-1} \sum_{t=1}^T (D_t - \bar{D})^2}}$$
  Classification: $|d_z| < 0.2$ (Negligible), $0.2 \le |d_z| < 0.5$ (Small), $0.5 \le |d_z| < 0.8$ (Medium), $|d_z| \ge 0.8$ (Large).
- **Nonparametric Cliff's Delta ($\delta$)**:
  $$\delta = \frac{\sum_{i=1}^T \sum_{j=1}^T \text{sign}(e_{1,i} - e_{2,j})}{T^2}$$
- **Relative Percentage Error Reduction**:
  $$\%\Delta\text{RMSE} = \frac{\text{RMSE}_{\text{base}} - \text{RMSE}_{\text{ours}}}{\text{RMSE}_{\text{base}}} \times 100\%$$

### 6.2 Region of Practical Equivalence (ROPE) & TOST
Statistical significance ($p < 0.05$) does not guarantee operational hydrological significance. We define explicit boundaries for practical equivalence:

$$\text{ROPE}(\Delta\text{NSE}) = [-0.010, \, +0.010], \quad \text{ROPE}(\%\Delta\text{RMSE}) = [-2.0\%, \, +2.0\%]$$

- **Equivalence**: If the 95% MBB confidence interval $[\theta^*_L, \theta^*_U]$ lies entirely within the ROPE, the models are declared **Practically Equivalent**.
- **Practical Superiority**: If $\theta^*_L > +0.010$, HydroRAG has **Practically Significant Superiority**.
- **Practical Inferiority**: If $\theta^*_U < -0.010$, the Baseline has **Practically Significant Superiority**.
- **Inconclusive**: If the confidence interval spans both inside and outside the ROPE boundary.

---

## 7. Execution Architecture & Output Manifest

The statistical protocol is executed programmatically by `scripts/run_statistical_significance_tests.py`, directly querying the raw daily predictions in `results/DAILY_PREDICTIONS/daily_predictions_master.csv`.

Outputs generated:
1. `STATISTICAL_ANALYSIS_PLAN.md` (this protocol document)
2. `results/STATISTICAL_RESULTS_MASTER.csv` (comprehensive statistical metrics, HLN-DM tests, MBB $p$-values, Holm-adjusted values)
3. `results/EFFECT_SIZE_RESULTS.csv` (Cohen's $d_z$, Cliff's $\delta$, 95% CIs, ROPE equivalence classification)
4. `STATISTICAL_VERIFICATION.md` (detailed verification report and findings)
5. `tests/test_statistical_analysis.py` (unit testing suite validating all statistical algorithms)
