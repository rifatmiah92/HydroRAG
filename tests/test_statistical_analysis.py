#!/usr/bin/env python3
"""
tests/test_statistical_analysis.py
--------------------------------------------------------------------------------
Unit Test Suite for Prompt 18: Statistical Analysis and Significance Testing.
Validates:
1. KGE-2009 vs KGE'-2012 formulations and gauge datum sensitivity
2. Diebold-Mariano test with Newey-West HAC, HLN factor, and Student's t reference distribution
3. Moving-Block Bootstrap (MBB) block preservation of autocorrelation
4. Holm-Bonferroni step-down FWER adjustment monotonicity
5. Effect size calculations (Cohen's d_z, Cliff's delta) and ROPE equivalence classification
6. Statistical deliverables integrity (STATISTICAL_RESULTS_MASTER.csv, EFFECT_SIZE_RESULTS.csv)
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from scipy import stats

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.abspath(os.path.join(TEST_DIR, '..'))
if V9_DIR not in sys.path:
    sys.path.insert(0, V9_DIR)

RESULTS_DIR = os.path.join(V9_DIR, 'results')

from scripts.run_statistical_significance_tests import (
    compute_hydrology_metrics,
    compute_diebold_mariano_test,
    compute_wilcoxon_with_autocorr,
    compute_moving_block_bootstrap,
    compute_effect_sizes_and_tost,
    apply_holm_bonferroni
)


class TestStatisticalAnalysis(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        self.T = 327
        # Generate synthetic smooth hydrograph series
        t_arr = np.linspace(0, 10 * np.pi, self.T)
        self.y_true = 3.0 + 1.5 * np.sin(t_arr) + np.random.normal(0, 0.1, self.T)
        self.y_ours = self.y_true + np.random.normal(0, 0.08, self.T)
        self.y_base = self.y_true + np.random.normal(0, 0.18, self.T)

    def test_01_kge_formulations_and_datum_sensitivity(self):
        """Verify KGE-2009 vs KGE-2012 and prove gauge datum sensitivity on stage."""
        obs = self.y_true
        sim = self.y_ours
        
        m_raw = compute_hydrology_metrics(obs, sim)
        
        # 1. Formulation verification
        alpha = m_raw["alpha"]
        beta = m_raw["beta"]
        gamma = m_raw["gamma"]
        self.assertAlmostEqual(gamma, alpha / beta, places=5)
        
        # 2. Datum sensitivity: Shift by +10 meters
        c = 10.0
        m_shifted = compute_hydrology_metrics(obs + c, sim + c)
        
        # Invariant metrics
        self.assertAlmostEqual(m_raw["NSE"], m_shifted["NSE"], places=6,
                               msg="NSE must be strictly datum-invariant")
        self.assertAlmostEqual(m_raw["RMSE"], m_shifted["RMSE"], places=6,
                               msg="RMSE must be strictly datum-invariant")
        self.assertAlmostEqual(m_raw["MAE"], m_shifted["MAE"], places=6,
                               msg="MAE must be strictly datum-invariant")
        self.assertAlmostEqual(m_raw["r"], m_shifted["r"], places=6,
                               msg="Correlation r must be datum-invariant")
        self.assertAlmostEqual(m_raw["alpha"], m_shifted["alpha"], places=6,
                               msg="Alpha must be datum-invariant")
                               
        # Sensitive metrics
        self.assertNotEqual(m_raw["beta"], m_shifted["beta"],
                            msg="Beta mean bias must change under datum shift")
        self.assertNotEqual(m_raw["KGE_2012"], m_shifted["KGE_2012"],
                            msg="Modified KGE-2012 must change under datum shift")
        self.assertGreater(m_shifted["beta"], min(m_raw["beta"], 1.0) - 1e-6)

    def test_02_diebold_mariano_hln_small_sample_and_t_dist(self):
        """Verify DM test HLN factor and Student's t distribution lookup."""
        T = self.T
        h = 1
        dm_res = compute_diebold_mariano_test(self.y_true, self.y_ours, self.y_base, h=h)
        
        # HLN factor for h=1 is sqrt((T-1)/T)
        expected_hln = np.sqrt((T - 1.0) / T)
        self.assertAlmostEqual(dm_res["HLN_factor"], expected_hln, places=6)
        
        # Reference distribution df must be T - 1
        self.assertEqual(dm_res["Degrees_of_Freedom"], T - 1)
        
        # HydroRAG has lower MSE -> DM stat must be positive (Favors HydroRAG)
        self.assertGreater(dm_res["DM_stat"], 0.0)
        self.assertLess(dm_res["DM_p_value"], 0.05)

    def test_03_moving_block_bootstrap_preserves_autocorrelation(self):
        """Verify Moving-Block Bootstrap block length and CI bounds."""
        T = self.T
        expected_b = int(np.ceil(T ** (1.0 / 3.0))) # 7
        
        mbb_res = compute_moving_block_bootstrap(self.y_true, self.y_ours, self.y_base, B=1000, seed=42)
        
        self.assertEqual(mbb_res["Block_Length_b"], expected_b)
        self.assertGreater(mbb_res["Mean_Delta_RMSE"], 0.0)
        
        # CI must contain the mean
        self.assertLess(mbb_res["CI_Delta_RMSE_025"], mbb_res["Mean_Delta_RMSE"])
        self.assertGreater(mbb_res["CI_Delta_RMSE_975"], mbb_res["Mean_Delta_RMSE"])
        self.assertLessEqual(mbb_res["MBB_p_value_RMSE"], 0.05)

    def test_04_holm_bonferroni_adjustment(self):
        """Verify monotonicity and validity of Holm-Bonferroni step-down correction."""
        raw_p = [0.001, 0.012, 0.035, 0.040, 0.500]
        adj_p = apply_holm_bonferroni(raw_p)
        
        self.assertEqual(len(raw_p), len(adj_p))
        # Monotonicity with sorted raw
        sorted_pairs = sorted(zip(raw_p, adj_p), key=lambda x: x[0])
        sorted_adj = [p[1] for p in sorted_pairs]
        for i in range(len(sorted_adj) - 1):
            self.assertLessEqual(sorted_adj[i], sorted_adj[i + 1])
            
        # Upper bound 1.0
        for p in adj_p:
            self.assertLessEqual(p, 1.0)
            self.assertGreaterEqual(p, 0.0)
            
        # First p-value should be multiplied by m=5
        self.assertAlmostEqual(adj_p[0], 0.001 * 5, places=6)

    def test_05_effect_size_calculations_and_rope(self):
        """Verify Cohen's d_z, Cliff's delta, and ROPE classification."""
        # Case 1: Identical series -> Practically Equivalent
        eff_equiv = compute_effect_sizes_and_tost(
            y_true=self.y_true, y_pred_ours=self.y_ours, y_pred_base=self.y_ours,
            ci_nse_025=-0.002, ci_nse_975=0.002,
            rmse_ours=0.08, rmse_base=0.08, mbb_p_rmse=0.99
        )
        self.assertEqual(eff_equiv["Cohen_Magnitude"], "Negligible")
        self.assertEqual(eff_equiv["ROPE_Status_DeltaNSE"], "Practically Equivalent")
        
        # Case 2: Superior series -> Practically Superior
        eff_sup = compute_effect_sizes_and_tost(
            y_true=self.y_true, y_pred_ours=self.y_ours, y_pred_base=self.y_base,
            ci_nse_025=0.015, ci_nse_975=0.045,
            rmse_ours=0.08, rmse_base=0.18, mbb_p_rmse=0.001
        )
        self.assertEqual(eff_sup["ROPE_Status_DeltaNSE"], "Practically Superior (HydroRAG)")
        self.assertGreater(eff_sup["Pct_RMSE_Reduction"], 0.0)

    def test_06_statistical_output_files_integrity(self):
        """Verify existence, schema, and non-emptiness of Prompt 18 statistical deliverables."""
        master_path = os.path.join(RESULTS_DIR, "STATISTICAL_RESULTS_MASTER.csv")
        effect_path = os.path.join(RESULTS_DIR, "EFFECT_SIZE_RESULTS.csv")
        datum_path = os.path.join(RESULTS_DIR, "DATUM_SENSITIVITY_ANALYSIS.csv")
        
        self.assertTrue(os.path.exists(master_path), f"Missing {master_path}")
        self.assertTrue(os.path.exists(effect_path), f"Missing {effect_path}")
        self.assertTrue(os.path.exists(datum_path), f"Missing {datum_path}")
        
        df_master = pd.read_csv(master_path)
        df_effect = pd.read_csv(effect_path)
        df_datum = pd.read_csv(datum_path)
        
        # Exactly 13 baselines x 9 strata = 117 rows
        self.assertEqual(len(df_master), 117, f"Expected 117 rows, got {len(df_master)}")
        self.assertEqual(len(df_effect), 117, f"Expected 117 rows, got {len(df_effect)}")
        self.assertEqual(len(df_datum), 6, f"Expected 6 rows, got {len(df_datum)}")
        
        # Check required columns
        for col in ["Stratum_ID", "Baseline_ID", "DM_Stat", "DM_p_value_Holm", "MBB_p_value_RMSE_Holm", "Cohen_d_z", "ROPE_Equivalence_Status"]:
            self.assertIn(col, df_master.columns)
            self.assertFalse(df_master[col].isnull().any(), f"Null found in {col}")


if __name__ == "__main__":
    unittest.main()
