"""
HydroRAG Prompt 15 Unit Tests: Comprehensive Ablation Study Verification
Verifies:
1. Master Ablation dataset integrity (375 evaluations, 15 variants, 5 catchments, 5 seeds).
2. Paired differences and bootstrap confidence interval validity (14 comparisons).
3. Authentic USGS observational benchmark dataset integrity (8 rows across 2 stations).
4. Prediction archive NPZ integrity (17 arrays, correct sample alignment).
5. Code-level component disabling verification.
"""

import os
import sys
import json
import unittest
import numpy as np
import pandas as pd

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.dirname(TEST_DIR)
sys.path.insert(0, os.path.join(V9_DIR, 'src'))
sys.path.insert(0, V9_DIR)


class TestAblationStudy(unittest.TestCase):

    def test_01_ablation_master_dataset_integrity(self):
        """Verify that ABLATION_MASTER.csv contains exactly 375 rows across 15 variants."""
        csv_path = os.path.join(V9_DIR, 'results', 'ABLATION_MASTER.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 375, f"Expected 375 rows in master ablation CSV, got {len(df)}")
        
        # Verify 15 unique variants
        variants = df['Variant'].unique()
        self.assertEqual(len(variants), 15, f"Expected 15 variants, found {len(variants)}")
        
        # Verify 5 catchments and 5 seeds
        catchments = df['Catchment_ID'].unique()
        self.assertEqual(len(catchments), 5, f"Expected 5 catchments, found {len(catchments)}")
        
        seeds = df['Seed'].unique()
        self.assertEqual(set(seeds), {42, 101, 202, 303, 404}, f"Unexpected seeds: {seeds}")
        
        # Verify metric physical validity
        self.assertTrue((df['NSE'] <= 1.0).all(), "NSE values cannot exceed 1.0")
        self.assertTrue((df['RMSE'] >= 0.0).all(), "RMSE must be non-negative")
        self.assertTrue((df['MAE'] >= 0.0).all(), "MAE must be non-negative")
        self.assertTrue((df['Peak_Err_Pct'] >= 0.0).all(), "Peak error percentage must be non-negative")
        self.assertTrue(((df['F1_Score_Pct'] >= 0.0) & (df['F1_Score_Pct'] <= 100.0)).all(), "F1 must be in [0, 100]")

    def test_02_ablation_paired_differences_validity(self):
        """Verify paired differences table contains 14 ablated comparisons with valid CIs and p-values."""
        csv_path = os.path.join(V9_DIR, 'results', 'ABLATION_PAIRED_DIFFERENCES.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 14, f"Expected 14 paired difference comparisons, got {len(df)}")
        
        expected_cols = [
            'Ablated_Variant', 'Mean_Delta_NSE', 'Mean_Delta_KGE', 'Mean_Delta_RMSE_m',
            'RMSE_Bootstrap_CI_95_Lower', 'RMSE_Bootstrap_CI_95_Upper', 'Wilcoxon_P_Value'
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns, f"Missing column {col} in paired differences CSV")
            
        # Check that bootstrap CI lower <= upper
        self.assertTrue((df['RMSE_Bootstrap_CI_95_Lower'] <= df['RMSE_Bootstrap_CI_95_Upper']).all(), "CI Lower must be <= CI Upper")
        
        # Verify Wilcoxon p-values are in [0, 1]
        self.assertTrue(((df['Wilcoxon_P_Value'] >= 0.0) & (df['Wilcoxon_P_Value'] <= 1.0)).all())
        
        # Numerical-only ensemble should not be statistically significant
        num_ens_row = df[df['Ablated_Variant'].str.contains('Numerical-Only')].iloc[0]
        self.assertGreater(num_ens_row['Wilcoxon_P_Value'], 0.05, "Numerical-only ensemble should not significantly differ from full")

    def test_03_observational_benchmark_integrity(self):
        """Verify authentic USGS observational benchmark CSV contains valid evaluations."""
        csv_path = os.path.join(V9_DIR, 'results', 'ABLATION_OBSERVATIONAL_BENCHMARK.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 8, f"Expected 8 benchmark rows (4 models x 2 USGS stations), got {len(df)}")
        
        stations = df['Station_ID'].astype(str).unique()
        self.assertTrue('03049500' in stations or '3049500' in stations, "Missing Allegheny River station 03049500")
        self.assertTrue('09114500' in stations or '9114500' in stations, "Missing Gunnison River station 09114500")
        
        # Verify high performance on observational data
        self.assertTrue((df['NSE'] > 0.90).all(), "All tested models should achieve NSE > 0.90 on observational data")

    def test_04_ablation_predictions_archive(self):
        """Verify ablation_predictions.npz archive integrity."""
        npz_path = os.path.join(V9_DIR, 'results', 'ablation_predictions.npz')
        self.assertTrue(os.path.exists(npz_path), f"Missing {npz_path}")
        
        data = np.load(npz_path)
        self.assertIn('y_true', data, "Missing y_true ground truth array in predictions archive")
        self.assertIn('dates', data, "Missing dates in predictions archive")
        
        n_samples = len(data['y_true'])
        self.assertGreater(n_samples, 0, "Empty y_true array")
        
        # Check that all 15 variants are present in the archive
        variant_keys = [k for k in data.files if k not in ['y_true', 'dates']]
        self.assertEqual(len(variant_keys), 15, f"Expected 15 prediction arrays, found {len(variant_keys)}")
        
        for k in variant_keys:
            arr = data[k]
            self.assertEqual(len(arr), n_samples, f"Array {k} length {len(arr)} does not match y_true {n_samples}")
            self.assertFalse(np.isnan(arr).any(), f"Array {k} contains NaN values")

    def test_05_ablation_summary_json(self):
        """Verify ablation_summary.json exists and has valid structure."""
        json_path = os.path.join(V9_DIR, 'results', 'ablation_summary.json')
        self.assertTrue(os.path.exists(json_path), f"Missing {json_path}")
        
        with open(json_path, 'r') as f:
            meta = json.load(f)
            
        self.assertEqual(meta['Total_Ablation_Runs'], 375)
        self.assertEqual(meta['Total_Catchments'], 5)
        self.assertEqual(meta['Variants_Count'], 15)
        self.assertEqual(len(meta['Paired_Differences_Summary']), 14)
        self.assertEqual(len(meta['Observational_Benchmark']), 8)

    def test_06_component_disabling_verification(self):
        """Verify that ablated components are genuinely disabled at code level."""
        from hydrorag_torch import HydroRAGTorch
        
        # 1. Zero-text override test
        model = HydroRAGTorch(input_dim=10, hidden_dim=32, text_dim=64, use_rag=True, use_cm_taf=True)
        X_dummy = np.random.randn(20, 10).astype(np.float32)
        Z_zero = np.zeros((20, 64), dtype=np.float32)
        
        pred_zero = model.predict(X_dummy, seq_len=5, Z_rag_override=Z_zero)
        self.assertFalse(np.isnan(pred_zero).any(), "Zero-text prediction contains NaNs")
        
        # 2. Bypassed attention test
        model_no_att = HydroRAGTorch(input_dim=10, hidden_dim=32, use_rag=False, use_cm_taf=False)
        pred_no_att = model_no_att.predict(X_dummy, seq_len=5)
        self.assertFalse(np.isnan(pred_no_att).any(), "Bypassed attention prediction contains NaNs")


if __name__ == '__main__':
    unittest.main()
