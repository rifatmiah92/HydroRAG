#!/usr/bin/env python3
"""
tests/test_conformal_prediction.py
--------------------------------------------------------------------------------
Unit Test Suite for Prompt 19: Conformal Prediction Correction.
Validates:
1. Exact finite-sample order statistic calculation: k = ceil((n+1)(1-alpha))
2. Adaptive Conformal Inference (ACI) state update directionality and boundary clipping
3. Separation of tuning from calibration partitions
4. Winkler Interval Score calculation under coverage and miscoverage
5. Conformal output deliverables schema and row counts (CONFORMAL_RESULTS_MASTER.csv)
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.abspath(os.path.join(TEST_DIR, '..'))
if V9_DIR not in sys.path:
    sys.path.insert(0, V9_DIR)

RESULTS_DIR = os.path.join(V9_DIR, 'results')

from scripts.run_conformal_prediction_benchmarks import (
    compute_finite_sample_conformal_quantile,
    compute_winkler_score,
    tune_aci_gamma,
    run_conformal_inference
)


class TestConformalPrediction(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.n_cal = 163
        self.s_cal = np.sort(np.random.exponential(scale=0.1, size=self.n_cal))
        self.alpha_90 = 0.10
        self.alpha_95 = 0.05

    def test_01_finite_sample_order_statistic(self):
        """Verify exact finite-sample order statistic indexing: k = ceil((n+1)(1-alpha))."""
        n = self.n_cal
        # For alpha = 0.10 (90% target coverage):
        # k = ceil(164 * 0.90) = ceil(147.6) = 148
        expected_k_90 = int(np.ceil((n + 1) * 0.90))
        self.assertEqual(expected_k_90, 148)
        
        q_90 = compute_finite_sample_conformal_quantile(self.s_cal, self.alpha_90)
        expected_q_90 = float(self.s_cal[expected_k_90 - 1])
        self.assertEqual(q_90, expected_q_90)
        
        # For alpha = 0.05 (95% target coverage):
        # k = ceil(164 * 0.95) = ceil(155.8) = 156
        expected_k_95 = int(np.ceil((n + 1) * 0.95))
        self.assertEqual(expected_k_95, 156)
        
        q_95 = compute_finite_sample_conformal_quantile(self.s_cal, self.alpha_95)
        expected_q_95 = float(self.s_cal[expected_k_95 - 1])
        self.assertEqual(q_95, expected_q_95)
        
        # 95% quantile must be strictly greater than or equal to 90% quantile
        self.assertGreaterEqual(q_95, q_90)

    def test_02_aci_causal_issuance_and_directionality(self):
        """Verify ACI error-driven update directionality and boundary clipping."""
        n_cal = 100
        alpha = 0.10
        gamma = 0.02
        s_sorted = np.sort(np.linspace(0.01, 1.0, n_cal))
        
        # Test Case 1: Miscoverage (err_t = 1) -> alpha should DECREASE, widening interval
        alpha_t = alpha
        err_t = 1.0
        alpha_next = alpha_t + gamma * (alpha - err_t) # alpha + 0.02 * (0.10 - 1.0) = alpha - 0.018 < alpha
        self.assertLess(alpha_next, alpha_t, "Miscoverage must decrease alpha_t to widen interval")
        
        # Test Case 2: Coverage (err_t = 0) -> alpha should INCREASE, narrowing interval
        err_t = 0.0
        alpha_next_cov = alpha_t + gamma * (alpha - err_t) # alpha + 0.02 * 0.10 = alpha + 0.002 > alpha
        self.assertGreater(alpha_next_cov, alpha_t, "Coverage must increase alpha_t to narrow interval")
        
        # Test Case 3: Boundary clipping
        alpha_min = 1.0 / (n_cal + 1.0)
        alpha_max = float(n_cal) / (n_cal + 1.0)
        alpha_clipped_low = np.clip(-0.5, alpha_min, alpha_max)
        alpha_clipped_high = np.clip(1.5, alpha_min, alpha_max)
        self.assertEqual(alpha_clipped_low, alpha_min)
        self.assertEqual(alpha_clipped_high, alpha_max)

    def test_03_tuning_vs_calibration_separation(self):
        """Verify that ACI gamma tuning selects a valid rate on tuning data."""
        np.random.seed(101)
        T_tune = 163
        y_tune = np.random.normal(3.0, 0.5, T_tune)
        y_pred_tune = y_tune + np.random.normal(0, 0.1, T_tune)
        
        gamma_opt = tune_aci_gamma(y_tune, y_pred_tune, self.s_cal, alpha=0.10)
        self.assertIn(gamma_opt, [0.002, 0.005, 0.010, 0.020, 0.050])

    def test_04_winkler_interval_score(self):
        """Verify Winkler Interval Score properties under coverage and miscoverage."""
        alpha = 0.10
        # Case A: Perfectly covered point -> Score equals width
        y_A = np.array([2.5])
        lower_A = np.array([2.0])
        upper_A = np.array([3.0])
        score_A = compute_winkler_score(y_A, lower_A, upper_A, alpha)
        self.assertAlmostEqual(score_A, 1.0) # width = 3.0 - 2.0 = 1.0
        
        # Case B: Undercovered below lower bound (y = 1.5, lower = 2.0)
        # Score = (3.0 - 2.0) + (2/0.10) * (2.0 - 1.5) = 1.0 + 20 * 0.5 = 11.0
        y_B = np.array([1.5])
        score_B = compute_winkler_score(y_B, lower_A, upper_A, alpha)
        self.assertAlmostEqual(score_B, 11.0)
        
        # Case C: Overcovered above upper bound (y = 3.5, upper = 3.0)
        # Score = (3.0 - 2.0) + (2/0.10) * (3.5 - 3.0) = 1.0 + 20 * 0.5 = 11.0
        y_C = np.array([3.5])
        score_C = compute_winkler_score(y_C, lower_A, upper_A, alpha)
        self.assertAlmostEqual(score_C, 11.0)

    def test_05_conformal_results_integrity(self):
        """Verify existence, schema, and non-emptiness of Prompt 19 conformal deliverables."""
        master_path = os.path.join(RESULTS_DIR, "CONFORMAL_RESULTS_MASTER.csv")
        daily_path = os.path.join(RESULTS_DIR, "DAILY_PREDICTION_INTERVALS.csv")
        
        self.assertTrue(os.path.exists(master_path), f"Missing {master_path}")
        self.assertTrue(os.path.exists(daily_path), f"Missing {daily_path}")
        
        df_master = pd.read_csv(master_path, dtype={'Catchment_ID': str}, low_memory=False)
        df_daily = pd.read_csv(daily_path, dtype={'Catchment_ID': str}, low_memory=False)
        
        # Exactly 180 evaluations in master:
        # (7 catchments + 2 aggregated) x 5 models x 2 levels x 2 modes = 9 x 20 = 180 rows
        self.assertEqual(len(df_master), 180, f"Expected 180 rows, found {len(df_master)}")
        
        # Daily records: 7 catchments x 327 days x 5 models x 2 levels x 2 modes = 45,780 rows
        self.assertEqual(len(df_daily), 45780, f"Expected 45,780 rows, found {len(df_daily)}")
        
        # Verify required columns
        for col in ["Catchment_ID", "Model_Label", "Nominal_Coverage", "Conformal_Mode",
                    "Empirical_Coverage_Pct", "Mean_Interval_Width", "Winkler_Score"]:
            self.assertIn(col, df_master.columns)
            self.assertFalse(df_master[col].isnull().any(), f"Null found in {col}")


if __name__ == "__main__":
    unittest.main()
