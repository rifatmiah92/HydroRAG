# Technical Requirements Document (TRD): HydroRAG v9

## 1. Technical Stack & Hardware Specification
- **Operating System**: Windows 11 Enterprise x64 (Build 26100)
- **Python Runtime**: CPython 3.12.16 (64-bit)
- **Execution Engine**: Virtual Environment (`.venv`) managed via `uv 0.13.8`
- **CPU Specifications**: AMD Ryzen 7 PRO 5850U with Radeon Graphics (8 Cores, 16 Threads @ 1.90 GHz, Boost to 4.40 GHz)
- **RAM**: 16.0 GB DDR4 @ 3200 MHz
- **GPU Acceleration**: None (CPU-only execution budget enforced)

---

## 2. Locked Package Dependencies
```toml
[dependencies]
python = ">=3.12,<3.13"
numpy = ">=2.1.0,<2.3.0"
scipy = ">=1.15.0,<1.16.0"
pandas = ">=2.2.0,<2.3.0"
scikit-learn = ">=1.6.0,<1.7.0"
statsmodels = ">=0.14.0,<0.15.0"
matplotlib = ">=3.10.0,<3.11.0"
python-docx = ">=1.1.2,<1.2.0"
torch = ">=2.6.0"
```

---

## 3. Performance & Computational Latency Budgets
- **Preprocessing & Normalization**: $< 0.10\text{ ms}$ per sample (Actual: $0.04 \pm 0.02\text{ ms}$)
- **Causal Retrieval & IDF Scoring**: $< 2.00\text{ ms}$ per sample (Actual: $1.04 \pm 0.29\text{ ms}$)
- **Neural Forward Pass (LSTM + CM-TAF)**: $< 5.00\text{ ms}$ per sample (Actual: $2.88 \pm 0.81\text{ ms}$)
- **Conformal Interval Lookup**: $< 0.01\text{ ms}$ per sample (Actual: $0.001\text{ ms}$)
- **Total Single-Sample Budget**: $< 10.00\text{ ms}$ per sample (Actual: $3.97 \pm 0.94\text{ ms}$, Median: $3.65\text{ ms}$)
- **Full Seasonal Sequence (327 days)**: $< 2.50\text{ s}$ per catchment (Actual: $1.30\text{ s}$)
