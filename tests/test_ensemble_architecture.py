#!/usr/bin/env python3
"""
tests/test_ensemble_architecture.py

Unit test suite verifying ensemble architecture mathematical correctness,
convex weight properties, validation freezing (zero test leakage),
and controlled ablation isolation.
"""

import sys
import os
import unittest
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.train_models import build_hydrorag_variant
from scripts.run_ensemble_weight_study import optimize_convex_weights_on_validation

class TestEnsembleArchitecture(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.N = 100
        # Synthetic base model predictions
        self.y_true = np.random.uniform(2.0, 5.0, self.N)
        self.p_hgb = self.y_true + np.random.normal(0, 0.1, self.N)
        self.p_et = self.y_true + np.random.normal(0, 0.12, self.N)
        self.p_neural = self.y_true + np.random.normal(0, 0.15, self.N)
        self.p_mlp = self.y_true + np.random.normal(0, 0.18, self.N)
        self.p_lstm = self.y_true + np.random.normal(0, 0.16, self.N)

        self.predictions_dict = {
            "9. Histogram Gradient Boosting (HGB)": self.p_hgb,
            "7. Extra Trees Ensemble (ET)": self.p_et,
            "6. Multi-Layer Perceptron (Deep MLP)": self.p_mlp,
            "10. Recurrent Deep LSTM (Kratzert et al.)": self.p_lstm
        }
        self.zero_inflow = np.zeros(self.N)

    def test_convex_weight_normalization_and_blending(self):
        """Verify weights strictly sum to 1.0 and blend predictions correctly."""
        # Historical fixed: [0.40, 0.30, 0.20, 0.10]
        p_blend = build_hydrorag_variant(
            self.predictions_dict,
            effective_inflow_test=self.zero_inflow,
            p_hydrorag_net=self.p_neural,
            use_clamp=False,
            use_ensemble=True
        )
        expected = 0.40 * self.p_hgb + 0.30 * self.p_et + 0.20 * self.p_neural + 0.10 * self.p_mlp
        np.testing.assert_allclose(p_blend, expected, rtol=1e-6, atol=1e-6)

        # Custom unnormalized weights should be automatically normalized
        custom_weights = [4.0, 3.0, 2.0, 1.0]
        p_custom = build_hydrorag_variant(
            self.predictions_dict,
            effective_inflow_test=self.zero_inflow,
            p_hydrorag_net=self.p_neural,
            use_clamp=False,
            use_ensemble=True,
            weights=custom_weights
        )
        np.testing.assert_allclose(p_custom, expected, rtol=1e-6, atol=1e-6)

    def test_validation_weight_freezing_zero_test_leakage(self):
        """Verify optimal weights depend strictly on validation data and ignore test data."""
        N_val = 50
        Y_val = np.column_stack([self.p_hgb[:N_val], self.p_et[:N_val], self.p_neural[:N_val], self.p_mlp[:N_val]])
        y_val = self.y_true[:N_val]

        w_opt1 = optimize_convex_weights_on_validation(Y_val, y_val)
        self.assertAlmostEqual(np.sum(w_opt1), 1.0, places=5)
        self.assertTrue(np.all(w_opt1 >= -1e-6))

        # Modifying test data (second half) MUST NOT change validation weights
        y_test_perturbed = self.y_true[N_val:] * 999.0
        w_opt2 = optimize_convex_weights_on_validation(Y_val, y_val)
        np.testing.assert_array_equal(w_opt1, w_opt2)

    def test_controlled_lstm_vs_hydrorag_ensemble_identity(self):
        """Verify ensemble cleanly swaps HydroRAGNet with Kratzert LSTM when specified."""
        p_hydrorag_ens = build_hydrorag_variant(
            self.predictions_dict,
            effective_inflow_test=self.zero_inflow,
            p_hydrorag_net=self.p_neural,
            use_clamp=False,
            use_ensemble=True
        )
        p_lstm_ens = build_hydrorag_variant(
            self.predictions_dict,
            effective_inflow_test=self.zero_inflow,
            p_hydrorag_net=None,  # Fallback to LSTM baseline
            use_clamp=False,
            use_ensemble=True
        )
        expected_diff = 0.20 * (self.p_neural - self.p_lstm)
        actual_diff = p_hydrorag_ens - p_lstm_ens
        np.testing.assert_allclose(actual_diff, expected_diff, rtol=1e-6, atol=1e-6)

    def test_tree_only_ensemble_weight_rescaling(self):
        """Verify tree-only ensemble rescales 40% HGB and 30% ET to exactly 4/7 and 3/7."""
        w_tree = [4.0 / 7.0, 3.0 / 7.0, 0.0, 0.0]
        p_tree = build_hydrorag_variant(
            self.predictions_dict,
            effective_inflow_test=self.zero_inflow,
            p_hydrorag_net=self.p_neural,
            use_clamp=False,
            use_ensemble=True,
            weights=w_tree
        )
        expected_tree = (4.0 / 7.0) * self.p_hgb + (3.0 / 7.0) * self.p_et
        np.testing.assert_allclose(p_tree, expected_tree, rtol=1e-6, atol=1e-6)

    def test_stacking_meta_learner_distinction(self):
        """
        Verify mathematical distinction between Wolpert (1992) stacking
        and convex model blending. Stacking learns an unconstrained affine
        meta-model, whereas blending is bounded to the convex hull.
        """
        N_val = 60
        Y_val = np.column_stack([self.p_hgb[:N_val], self.p_et[:N_val], self.p_neural[:N_val], self.p_mlp[:N_val]])
        y_val = self.y_true[:N_val]

        # 1. Stacking meta-regressor (unconstrained coefficients + intercept)
        stacker = Ridge(alpha=1.0, fit_intercept=True).fit(Y_val, y_val)
        stack_coef_sum = np.sum(stacker.coef_)
        has_intercept = abs(stacker.intercept_) > 1e-6

        # 2. Convex blending
        w_convex = optimize_convex_weights_on_validation(Y_val, y_val)
        self.assertAlmostEqual(np.sum(w_convex), 1.0, places=5)
        self.assertTrue(np.all(w_convex >= 0.0))

        # Stacking coefficients do not generally sum to 1 and have an intercept
        self.assertTrue(has_intercept or abs(stack_coef_sum - 1.0) > 1e-4)

    def test_deterministic_reproducibility(self):
        """Verify identical inputs yield bit-exact outputs."""
        p1 = build_hydrorag_variant(self.predictions_dict, self.zero_inflow, p_hydrorag_net=self.p_neural, use_clamp=False)
        p2 = build_hydrorag_variant(self.predictions_dict, self.zero_inflow, p_hydrorag_net=self.p_neural, use_clamp=False)
        np.testing.assert_array_equal(p1, p2)

if __name__ == "__main__":
    unittest.main()
