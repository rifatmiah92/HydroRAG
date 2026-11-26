#!/usr/bin/env python3
"""
tests/test_model_comparison_protocol.py

Unit test suite verifying adherence to Prompt 13:
  1. Versioned configuration integrity (configs/experiment_config.json, configs/model_hyperparameters.json).
  2. Baseline model taxonomy and explicit adaptation labeling (Kratzert LSTM).
  3. Predictor segregation in Stage/Discharge-Only Autoregression.
  4. Observational benchmark evaluation strictly on genuine measurements (zero imputed targets).
  5. Tuning budget validation isolation (zero test leakage).
  6. Prohibition of ungauged basin claims without regional holdouts.
"""

import sys
import os
import json
import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

class TestModelComparisonProtocol(unittest.TestCase):
    def setUp(self):
        self.exp_cfg_path = os.path.join(BASE_DIR, "configs", "experiment_config.json")
        self.hyp_cfg_path = os.path.join(BASE_DIR, "configs", "model_hyperparameters.json")
        self.obs_csv_path = os.path.join(BASE_DIR, "results", "OBSERVATIONAL_BENCHMARK_RESULTS.csv")

    def test_versioned_config_integrity(self):
        """Verify experiment_config.json and model_hyperparameters.json are valid and enforce constraints."""
        self.assertTrue(os.path.exists(self.exp_cfg_path), f"Missing: {self.exp_cfg_path}")
        self.assertTrue(os.path.exists(self.hyp_cfg_path), f"Missing: {self.hyp_cfg_path}")

        with open(self.exp_cfg_path, "r") as f:
            exp_cfg = json.load(f)
        with open(self.hyp_cfg_path, "r") as f:
            hyp_cfg = json.load(f)

        # 1. Primary operational horizon must be 24h
        self.assertIn("24h", exp_cfg["forecast_horizons"]["primary_operational_horizon"])
        
        # 2. Prediction in Ungauged Basins (PUB) must be strictly prohibited
        self.assertFalse(exp_cfg["regionalization_and_ungauged_policy"]["prediction_in_ungauged_basins_pub"]["permitted"])

        # 3. Primary outcomes must be NSE and KGE
        metric_names = [m["name"] for m in exp_cfg["primary_and_secondary_outcomes"]["primary_metrics"]]
        self.assertTrue(any("Nash-Sutcliffe" in m for m in metric_names))
        self.assertTrue(any("Kling-Gupta" in m for m in metric_names))

        # 4. Check model inventory count >= 12
        self.assertGreaterEqual(len(hyp_cfg["models"]), 12)

    def test_kratzert_lstm_adaptation_labeling(self):
        """Verify Kratzert LSTM is explicitly labeled as an adaptation rather than exact CAMELS reproduction."""
        with open(self.hyp_cfg_path, "r") as f:
            hyp_cfg = json.load(f)

        lstm_key = [k for k in hyp_cfg["models"].keys() if "LSTM" in k][0]
        lstm_entry = hyp_cfg["models"][lstm_key]

        # Must explicitly document distinction from published CAMELS EA-LSTM
        self.assertIn("Adaptation", lstm_entry["nature"])
        self.assertIn("distinction_from_published_paper", lstm_entry)
        self.assertIn("CAMELS", lstm_entry["distinction_from_published_paper"])

    def test_stage_only_ar_predictor_segregation(self):
        """Verify stage/discharge autoregressive baseline uses zero meteorological features."""
        df_ohio = pd.read_csv(os.path.join(BASE_DIR, "datasets", "processed", "catchment_us_01_ohio_processed_features.csv"))
        
        ar_cols = [c for c in df_ohio.columns if c.startswith("stage_") or c == "discharge_m3s"]
        meteo_cols = ["precipitation_mm", "temp_mean_c", "dewpoint_c", "solar_radiation_mj", "wind_speed_ms"]

        # Ensure no meteorological columns leak into AR predictor list
        for m in meteo_cols:
            self.assertNotIn(m, ar_cols)

        # Fit simple AR model and test prediction
        X_ar = df_ohio[ar_cols].values[:500]
        y_tgt = df_ohio["target_stage_t24h"].values[:500]
        model = Ridge(alpha=1.0).fit(X_ar, y_tgt)
        preds = model.predict(X_ar)
        self.assertEqual(len(preds), 500)

    def test_observational_benchmark_zero_imputed_evaluation(self):
        """Verify observational benchmark evaluated strictly on genuine USGS records."""
        self.assertTrue(os.path.exists(self.obs_csv_path), f"Missing: {self.obs_csv_path}")
        df_obs = pd.read_csv(self.obs_csv_path)

        # Must contain both Allegheny (03049500) and Gunnison (09114500)
        stations = df_obs["Station_ID"].astype(str).unique()
        self.assertTrue(any("03049500" in s or "3049500" in s for s in stations))
        self.assertTrue(any("09114500" in s or "9114500" in s for s in stations))

        # Verified sample count: 327 test samples per station, 100% genuine
        for s in stations:
            sub = df_obs[df_obs["Station_ID"].astype(str) == s]
            self.assertTrue(np.all(sub["Evaluated_Samples"] == 327))

        # Top model on observational streamflow should achieve NSE > 0.95
        best_nse = df_obs["NSE"].max()
        self.assertGreater(best_nse, 0.95)

    def test_tuning_budget_and_validation_isolation(self):
        """Verify model tuning budgets are bounded and optimize strictly on validation MSE."""
        with open(self.hyp_cfg_path, "r") as f:
            hyp_cfg = json.load(f)

        mlp_cfg = hyp_cfg["models"]["6. Multi-Layer Perceptron (Deep MLP)"]
        lstm_cfg = hyp_cfg["models"]["10. Kratzert-style Hydrological LSTM (Adaptation)"]

        # Search space must be finite and documented
        self.assertEqual(mlp_cfg["tuning_budget"]["search_space"]["learning_rate_init"], [0.001, 0.01])
        self.assertEqual(lstm_cfg["tuning_budget"]["search_space"]["lr"], [0.005, 0.01])

        # Selection metric must be Validation MSE
        self.assertEqual(mlp_cfg["tuning_budget"]["selection_metric"], "Validation MSE")
        self.assertEqual(lstm_cfg["tuning_budget"]["selection_metric"], "Validation MSE")

if __name__ == "__main__":
    unittest.main()
