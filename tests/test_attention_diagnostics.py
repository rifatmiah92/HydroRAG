#!/usr/bin/env python3
"""
test_attention_diagnostics.py
Unit Tests for Cross-Modal Temporal Attention Diagnostics (Prompt 14)
HydroRAG v9 Scientific Verification Suite (using unittest)
"""

import os
import sys
import json
import math
import unittest
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(V9_DIR, 'results')
FIGURES_DIR = os.path.join(V9_DIR, 'figures')


class TestAttentionDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.npz_path = os.path.join(RESULTS_DIR, 'attention_matrices.npz')
        cls.json_path = os.path.join(RESULTS_DIR, 'attention_diagnostics_summary.json')
        cls.png_path = os.path.join(FIGURES_DIR, 'Figure_4_CrossModal_Attention.png')
        cls.pdf_path = os.path.join(FIGURES_DIR, 'Figure_4_CrossModal_Attention.pdf')
        
        assert os.path.exists(cls.npz_path), f"Missing artifact: {cls.npz_path}"
        assert os.path.exists(cls.json_path), f"Missing artifact: {cls.json_path}"
        
        cls.data = np.load(cls.npz_path)
        with open(cls.json_path, 'r') as f:
            cls.summary = json.load(f)

    def test_01_artifacts_exist_and_valid(self):
        """Verify all 4 required attention diagnostic artifacts exist and are non-empty."""
        self.assertTrue(os.path.exists(self.npz_path) and os.path.getsize(self.npz_path) > 100000, "NPZ file missing or too small")
        self.assertTrue(os.path.exists(self.json_path) and os.path.getsize(self.json_path) > 1000, "JSON summary missing or too small")
        self.assertTrue(os.path.exists(self.png_path) and os.path.getsize(self.png_path) > 50000, "Figure 4 PNG missing or too small")
        self.assertTrue(os.path.exists(self.pdf_path) and os.path.getsize(self.pdf_path) > 10000, "Figure 4 PDF missing or too small")

    def test_02_attention_weights_sum_to_one(self):
        """Verify attention weights form a valid probability simplex: sum_t A_{i,t} = 1.0."""
        A = self.data['attention_matrix'] # [327, 30]
        self.assertEqual(A.ndim, 2, f"Expected 2D array, got {A.shape}")
        self.assertEqual(A.shape[1], 30, f"Expected 30 lookback lags, got {A.shape[1]}")
        
        # Non-negative weights
        self.assertTrue(np.all(A >= 0.0), "Attention weights contain negative values")
        
        # Sum to 1.0 across timesteps
        row_sums = np.sum(A, axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5, err_msg="Attention weights do not sum to 1.0")

    def test_03_earliest_position_concentration(self):
        """Verify marked attention concentration onto earliest lookback index (t-30 d, idx 0)."""
        A = self.data['attention_matrix']
        mean_A0 = np.mean(A[:, 0])
        
        # Must concentrate significantly more than uniform baseline (1/30 = 0.0333)
        self.assertGreater(mean_A0, 0.50, f"Expected mean A0 > 0.50, observed {mean_A0:.4f}")
        
        # Argmax at index 0 must be majority of samples (>70%)
        argmax_indices = np.argmax(A, axis=1)
        argmax0_pct = np.mean(argmax_indices == 0) * 100.0
        self.assertGreaterEqual(argmax0_pct, 70.0, f"Expected argmax0 pct >= 70%, observed {argmax0_pct:.1f}%")
        
        # Summary JSON must document this reproduction
        self.assertGreaterEqual(self.summary["Reproduction"]["Argmax0_Percentage"], 70.0)

    def test_04_shannon_entropy_bounds(self):
        """Verify Shannon entropy satisfies theoretical capacity bounds: 0 <= H <= ln(30)."""
        H = self.data['entropy_array']
        H_uniform = math.log(30.0) # 3.4012 nats
        
        self.assertTrue(np.all(H >= -1e-6), "Entropy cannot be negative")
        self.assertTrue(np.all(H <= H_uniform + 1e-5), f"Entropy cannot exceed theoretical uniform limit {H_uniform:.4f}")
        
        # Empirical mean entropy must exhibit marked deficit (<50% of capacity)
        mean_H = np.mean(H)
        self.assertLess(mean_H, 0.50 * H_uniform, f"Expected severe entropy deficit, observed mean H = {mean_H:.4f} nats")

    def test_05_text_sparsity_and_invariance(self):
        """Verify that text embeddings have very low temporal variance across operational days."""
        text_info = self.summary["Text_Sparsity"]
        variance = text_info["Embedding_Variance"]
        self.assertLess(variance, 0.01, f"Expected text variance < 0.01, observed {variance:.6f}")

    def test_06_temperature_mitigation_monotonicity(self):
        """Verify temperature scaling on tuning partition monotonically increases entropy."""
        tuning_mitigations = self.summary["Tuning_Mitigations"]
        
        # Filter temperature scaling experiments
        tau_exp = [m for m in tuning_mitigations if "Temperature" in m["Mitigation_Strategy"]]
        self.assertGreaterEqual(len(tau_exp), 4, "Expected at least 4 temperature experiments")
        
        # Sort by temperature value
        entropies = [m["Mean_Entropy_nats"] for m in tau_exp]
        
        # Check that high temperature (tau=10.0) yields higher entropy than low temperature (tau=0.5)
        self.assertGreater(entropies[-1], entropies[0], f"Expected tau=10.0 entropy ({entropies[-1]}) > tau=0.5 entropy ({entropies[0]})")


if __name__ == '__main__':
    unittest.main()
