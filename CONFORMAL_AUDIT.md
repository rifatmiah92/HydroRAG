# Conformal Prediction Audit & Mathematical Specification
## Finite-Sample Order Statistics, Adaptive Conformal Inference (ACI), and Hydrological Uncertainty

---

### Executive Summary

This document presents the complete mathematical audit, causal partitioning protocol, and empirical evaluation of **Conformal Prediction** for the HydroRAG benchmark (Prompt 19). Addressing previous ambiguities in `train_models.py` and `scripts/run_full_benchmark_execution.py`, this protocol resolves four critical methodological challenges:

1. **Finite-Sample Order Statistic vs. Library Indexing Trap**:
   Standard split-conformal theory establishes that exact finite-sample coverage guarantees require evaluating the order statistic at index $k = \lceil (n+1)(1-\alpha) \rceil$. We show that common library calls like `np.quantile(..., method='higher')` suffer from subtle fractional interpolation mismatches, leading to off-by-one errors in small calibration sets. We implement exact zero-based rank selection: $k_{\text{idx}} = \min(n-1, \, \lceil (n+1)(1-\alpha) \rceil - 1)$ on sorted nonconformity scores.
2. **Strict Separation of Calibration from Tuning**:
   Tuning the adaptive learning rate $\gamma$ on the same partition used to compute nonconformity scores creates subtle calibration leakage. We enforce a **4-stage chronological pipeline**: Model Training ($N_{\text{tr}}$) $\to$ ACI Parameter Tuning ($N_{\text{tune}}$) $\to$ Calibration Residuals ($N_{\text{cal}}$) $\to$ Holdout Test Set ($N_{\text{test}}$).
3. **Causal Issuance & Adaptive Conformal Inference (ACI)**:
   We mathematically audit Gibbs & Candès (2021) ACI. Prediction intervals $[L_t, U_t]$ must be issued strictly **prior** to observing ground truth target $y_t$. We document exact parameter initialization ($\alpha_1 = \alpha$), symmetric probability clipping $[\frac{1}{n_{\text{cal}}+1}, \frac{n_{\text{cal}}}{n_{\text{cal}}+1}]$, and directionality of learning rate updates.
4. **Exchangeability Breakdown & Operational Guarantees**:
   Conformal prediction's finite-sample validity theorem $P(Y_{n+1} \in C(X_{n+1})) \ge 1 - \alpha$ relies fundamentally on the **exchangeability** of calibration and test samples. In non-stationary hydrology, exchangeability is systematically violated during rising limbs, flash floods, and seasonal shifts. We transparently report conditional coverage across four dynamic regimes (Baseflow, Rising Limb, Peak Crest, Recession) and evaluate the **Winkler Interval Score** ($IS_\alpha$).

---

## 1. Split Conformal Prediction Mathematics

### 1.1 Nonconformity Scores & Units
Let $\hat{f}(X)$ be a point prediction model trained on the training partition $\mathcal{D}_{\text{tr}}$.
On the calibration set $\mathcal{D}_{\text{cal}} = \{(X_i, Y_i)\}_{i=1}^{n_{\text{cal}}}$, we compute the absolute residual nonconformity score:

$$s_i = |Y_i - \hat{f}(X_i)|, \quad i \in \{1, \dots, n_{\text{cal}}\}$$

#### Dimensional Units:
- **International Semi-Synthetic River Basins**: Stage is measured in **meters ($m$)**. The nonconformity scores $s_i$ and interval widths are expressed strictly in meters ($m$).
- **Authentic Continuous USGS River Records**: Streamflow is measured in **cubic meters per second ($m^3/s$)**. Nonconformity scores and interval bounds are expressed strictly in $m^3/s$.
- **Physical Bounding**: Because river streamflow discharge cannot be negative, lower interval bounds are physically bounded:
  $$L_t = \max(0.0, \, \hat{y}_t - q), \quad U_t = \hat{y}_t + q$$

---

### 1.2 Finite-Sample Order Statistic vs. Library Indexing Trap

#### Mathematical Theorem (Vovk et al., 2005; Lei et al., 2018):
Sort calibration nonconformity scores in ascending order:
$$s_{(1)} \le s_{(2)} \le \dots \le s_{(n_{\text{cal}})}$$
To guarantee marginal coverage $P(Y \in C(X)) \ge 1 - \alpha$ under exchangeability, the conformal quantile must be the $k$-th order statistic where:

$$k = \left\lceil (n_{\text{cal}} + 1)(1 - \alpha) \right\rceil$$

If $k > n_{\text{cal}}$, the conformal prediction interval is theoretically infinite (or bounded by the support).
In Python 0-based array indexing, the $k$-th order statistic corresponds to index:

$$k_{\text{0-based}} = \min(n_{\text{cal}} - 1, \, k - 1)$$

#### The NumPy Quantile Trap:
In `HydroRAG_v9/src/train_models.py` (lines 251–253), the quantile was computed as:
```python
p_level = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha)) / n))
q_hat = float(np.quantile(abs_res, p_level, method='higher'))
```
**Audit Finding**:
In NumPy, `np.quantile(s, p, method='higher')` computes the virtual index as $j = p \cdot (n - 1)$.
For example, with $n = 100$ and $1 - \alpha = 0.90$:
- Theoretical conformal order statistic index: $k = \lceil 101 \times 0.90 \rceil = 91 \implies \text{index } 90$.
- NumPy `p_level`: $91 / 100 = 0.91$.
- Virtual index: $0.91 \times 99 = 90.09$.
- Under `method='higher'`: $\lceil 90.09 \rceil = 91 \implies \text{index } 91$.

This results in an **off-by-one error**, selecting the 92nd order statistic instead of the 91st!
To guarantee exact mathematical fidelity, we implement explicit sorted indexing:
```python
s_sorted = np.sort(abs_res)
k = int(np.ceil((n + 1) * (1.0 - alpha)))
idx = min(n - 1, max(0, k - 1))
q_hat = float(s_sorted[idx])
```

---

## 2. Adaptive Conformal Inference (ACI) Architecture

### 2.1 Online State Equations & Directionality
When streamflow distribution shifts due to seasonal weather transitions or hydrograph peaks, fixed conformal prediction suffers from localized miscoverage.
Gibbs & Candès (2021) introduced **Adaptive Conformal Inference (ACI)**, which dynamically adapts the nominal miscoverage level $\alpha_t$:

$$\alpha_{t+1} = \text{clip}\left( \alpha_t + \gamma (\alpha - \text{err}_t), \, \alpha_{\min}, \, \alpha_{\max} \right)$$

where:
- $\alpha$: Target nominal miscoverage level (e.g., $0.10$ for $90\%$ coverage, $0.05$ for $95\%$ coverage).
- $\gamma > 0$: Adaptive learning rate (step size).
- $\text{err}_t$: Miscoverage error indicator:
  $$\text{err}_t = \begin{cases} 0 & \text{if } y_t \in [L_t, U_t] \quad (\text{Covered}) \\ 1 & \text{if } y_t \notin [L_t, U_t] \quad (\text{Miscoverage}) \end{cases}$$

#### Step-by-Step Directionality Proof:
1. **Under-coverage Scenario ($\text{err}_t = 1$)**:
   The prediction interval was too narrow and failed to cover $y_t$.
   $$\alpha_{t+1} = \alpha_t + \gamma(\alpha - 1) < \alpha_t \quad (\text{since } \alpha < 1)$$
   Decreasing $\alpha_t$ increases the required quantile $(1 - \alpha_{t+1})$, which increases $q_{t+1}$ and **widens future intervals**.
2. **Over-coverage Scenario ($\text{err}_t = 0$)**:
   The prediction interval successfully covered $y_t$.
   $$\alpha_{t+1} = \alpha_t + \gamma(\alpha - 0) > \alpha_t \quad (\text{since } \alpha > 0)$$
   Increasing $\alpha_t$ decreases $(1 - \alpha_{t+1})$, which narrows future intervals and prevents over-conservative inefficiency.

### 2.2 Boundary Clipping
To ensure that the quantile calculation always targets a valid order statistic within the calibration set support:
$$\alpha_{\min} = \frac{1}{n_{\text{cal}} + 1}, \quad \alpha_{\max} = \frac{n_{\text{cal}}}{n_{\text{cal}} + 1}$$
This guarantees $k_t = \lceil (n_{\text{cal}} + 1)(1 - \alpha_t) \rceil \in \{1, \dots, n_{\text{cal}}\}$.

### 2.3 Strict Causal Issuance Sequence
To prevent lookahead leakage, intervals must be issued prior to target arrival:
1. **Time $t$ (Forecast Issuance)**:
   Receive inputs $X_t$. Generate point forecast $\hat{y}_t = \hat{f}(X_t)$.
   Given current state $\alpha_t$, compute $k_t = \lceil (n_{\text{cal}} + 1)(1 - \alpha_t) \rceil$ and $q_t = s_{(\min(n_{\text{cal}}, k_t))}$.
   Construct and issue interval:
   $$C_t = [L_t, U_t] = [\hat{y}_t - q_t, \, \hat{y}_t + q_t]$$
2. **Time $t$ (Verification)**:
   Target $y_t$ is observed.
   Evaluate coverage: $\text{err}_t = \mathbb{I}(y_t < L_t \lor y_t > U_t)$.
3. **Time $t \to t+1$ (Update)**:
   Update adaptive state: $\alpha_{t+1} = \text{clip}(\alpha_t + \gamma(\alpha - \text{err}_t), \alpha_{\min}, \alpha_{\max})$.

---

## 3. Strict 4-Stage Chronological Partitioning

To guarantee zero data leakage between model fitting, hyperparameter tuning, and conformal calibration:

```
|----------------------- TOTAL AVAILABLE TIME SERIES (100%) -----------------------|
|  Train (70%)  | Tuning (7.5%) | Calibration (7.5%) |      Test Holdout (15%)      |
|  N = 1,521 d  |  N = 163 d    |     N = 163 d      |          N = 327 d           |
|  Fit Models   | Tune ACI γ    | Nonconformity s_i   | Strictly Untouched Evaluation |
```

- **Tuning Set ($N_{\text{tune}} = 163$ days)**: Used exclusively to select the optimal ACI learning rate $\gamma^* \in \{0.001, 0.005, 0.010, 0.020, 0.050, 0.100\}$ by minimizing tracking error $|\text{Coverage} - (1 - \alpha)|$.
- **Calibration Set ($N_{\text{cal}} = 163$ days)**: Used exclusively to compute the empirical nonconformity residuals $s_i = |Y_i - \hat{f}(X_i)|$.
- **Holdout Test Set ($N_{\text{test}} = 327$ days)**: Evaluates fixed conformal and ACI with parameters completely frozen. Zero tuning is permitted on test data.

---

## 4. Evaluation Metrics & Regime-Conditioned Analysis

### 4.1 Global Metrics
- **Empirical Coverage Rate ($\%$ )**:
  $$\text{Coverage} = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(L_t \le y_t \le U_t) \times 100\%$$
- **Mean & Median Interval Width**:
  $$\overline{\text{Width}} = \frac{1}{T} \sum_{t=1}^T (U_t - L_t), \quad \text{Median Width} = \text{median}(U_t - L_t)$$
- **Winkler Interval Score ($IS_\alpha$)** (Gneiting & Raftery, 2007):
  Penalizes both interval width and severity of miscoverage:
  $$IS_\alpha(L_t, U_t, y_t) = (U_t - L_t) + \frac{2}{\alpha}(L_t - y_t)\mathbb{I}(y_t < L_t) + \frac{2}{\alpha}(y_t - U_t)\mathbb{I}(y_t > U_t)$$
  $$\overline{IS_\alpha} = \frac{1}{T} \sum_{t=1}^T IS_\alpha(L_t, U_t, y_t)$$
  Lower values reflect superior uncertainty calibration.

### 4.2 Conditional Coverage by Hydrological Regime
In operational flood forecasting, overall marginal coverage can mask critical failures during extreme events. We evaluate conditional coverage across four mutually exclusive hydrological regimes:

1. **Baseflow / Normal Flow**: $y_t \le y_{75}$ (75th percentile of historical calibration stage).
2. **Rising Limb**: Days where river stage rises rapidly: $y_t - y_{t-1} \ge 0.05 \sigma_y$.
3. **Peak Crest / Extreme Flow**: Days where river stage exceeds the 90th percentile: $y_t \ge y_{90}$.
4. **Recession Limb**: Days where river stage declines rapidly: $y_t - y_{t-1} \le -0.05 \sigma_y$.

---

## 5. Deliverables & Verification Suite

- **`results/CONFORMAL_RESULTS_MASTER.csv`**: Complete summary of empirical coverage, mean/median width, Winkler score, and conditional regime coverage across 5 models, 2 confidence levels (90% & 95%), and 2 conformal modes (Fixed & ACI) across all 7 catchments and 2 aggregated strata (180 total evaluations).
- **`results/DAILY_PREDICTION_INTERVALS.csv`**: Daily record of forecast issuance date, target date, catchment ID, model ID, nominal confidence level, conformal mode, point prediction $\hat{y}_t$, interval bounds $[L_t, U_t]$, interval width, binary coverage indicator $C_t$, adaptive $\alpha_t$, and Winkler penalty.
- **`tests/test_conformal_prediction.py`**: Unit test suite validating finite-sample order statistic indexing, causal update ordering, and Winkler metric scoring.
