"""
HydroRAG Prompt 16 Unit Tests: Flood Extreme and Robustness Experiments
------------------------------------------------------------------------
Verifies:
1. EXTREME_EVENT_RESULTS.csv dataset integrity and regime coverage.
2. ROBUSTNESS_RESULTS.csv scenario definitions and degradation bounds.
3. extreme_event_predictions.npz prediction archive structure and shape consistency.
4. Publication Figures 6 and 7 file existence, valid formats (PNG + PDF), and non-zero size.
5. Discrete event segmentation and contingency math correctness.
6. Authentic USGS observational benchmark inclusion.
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


class TestExtremeAndRobustness(unittest.TestCase):

    def test_01_extreme_event_results_dataset_integrity(self):
        """Verify EXTREME_EVENT_RESULTS.csv structure, rows, and metric ranges."""
        csv_path = os.path.join(V9_DIR, 'results', 'EXTREME_EVENT_RESULTS.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertGreaterEqual(len(df), 250, f"Expected at least 250 rows, got {len(df)}")
        
        required_cols = [
            'Dataset_Type', 'Catchment_ID', 'Catchment_Name', 'Model', 'Regime',
            'Sample_Count', 'Action_Threshold_y85', 'Extreme_Threshold_y95',
            'NSE', 'RMSE', 'MAE', 'Discrete_Events_Count',
            'Mean_Peak_Mag_Err_Pct', 'Mean_Peak_Timing_Err_Days',
            'POD_y85', 'FAR_y85', 'CSI_y85', 'F1_y85'
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing required column {col} in extreme event CSV")
            
        # Verify required models are present
        models = df['Model'].unique().tolist()
        for exp_m in ['Full HydroRAG Pipeline', 'Ridge Regression', 'HistGradientBoosting', 'Extra Trees', 'Persistence']:
            self.assertIn(exp_m, models, f"Model {exp_m} missing from extreme results")
            
        # Verify hydrograph regimes
        regimes = df['Regime'].unique().tolist()
        expected_regimes = [
            'All Flow (Overall)', 'Normal Flow (y <= y_85)',
            'Rising Limb (y > y_75, dy > 0)', 'Peak Crests (Local Max > y_85)',
            'Recession Limb (y > y_75, dy < 0)', 'Extreme Flow (y > y_95)'
        ]
        for exp_r in expected_regimes:
            self.assertIn(exp_r, regimes, f"Regime {exp_r} missing from extreme results")
            
        # Verify contingency ranges [0, 1]
        valid_f1 = df['F1_y85'].dropna()
        self.assertTrue(((valid_f1 >= 0.0) & (valid_f1 <= 1.0)).all(), "F1 must be bounded in [0, 1]")
        valid_csi = df['CSI_y85'].dropna()
        self.assertTrue(((valid_csi >= 0.0) & (valid_csi <= 1.0)).all(), "CSI must be bounded in [0, 1]")

    def test_02_robustness_results_dataset_integrity(self):
        """Verify ROBUSTNESS_RESULTS.csv scenarios, outage domains, and degradation bounds."""
        csv_path = os.path.join(V9_DIR, 'results', 'ROBUSTNESS_RESULTS.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertGreaterEqual(len(df), 200, f"Expected at least 200 rows, got {len(df)}")
        
        required_cols = [
            'Dataset_Type', 'Catchment_ID', 'Model', 'Scenario_ID', 'Scenario_Name',
            'Outage_Domain', 'NSE', 'RMSE', 'MAE', 'Peak_Err_Pct', 'F1_Score', 'Delta_NSE_vs_Clean'
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing required column {col} in robustness CSV")
            
        # Verify all 6 scenarios exist
        scenarios = df['Scenario_ID'].unique().tolist()
        expected_scens = [
            'SCEN_01_Clean_Baseline', 'SCEN_02_Telemetry_Gap_3d', 'SCEN_03_Telemetry_Gap_7d',
            'SCEN_04_NWP_Met_Dropout', 'SCEN_05_Text_Advisory_Loss', 'SCEN_06_Compound_Telemetry_Text'
        ]
        for s in expected_scens:
            self.assertIn(s, scenarios, f"Scenario {s} missing from robustness CSV")
            
        # Clean baseline delta must be exactly 0.0
        clean_deltas = df[df['Scenario_ID'] == 'SCEN_01_Clean_Baseline']['Delta_NSE_vs_Clean']
        self.assertTrue(np.allclose(clean_deltas, 0.0), "Clean baseline delta NSE must be 0.0")

    def test_03_prediction_archive_npz_integrity(self):
        """Verify extreme_event_predictions.npz archive contents and sample alignment."""
        npz_path = os.path.join(V9_DIR, 'results', 'extreme_event_predictions.npz')
        self.assertTrue(os.path.exists(npz_path), f"Missing {npz_path}")
        
        data = np.load(npz_path, allow_pickle=True)
        self.assertIn('ohio_y_true', data.files)
        self.assertIn('ohio_dates', data.files)
        
        y_true = data['ohio_y_true']
        n_samples = len(y_true)
        self.assertGreater(n_samples, 0)
        
        # Verify clean model predictions match sample count
        clean_keys = [k for k in data.files if k.startswith('ohio_clean_')]
        self.assertGreaterEqual(len(clean_keys), 6)
        for k in clean_keys:
            arr = data[k]
            self.assertEqual(len(arr), n_samples, f"Array {k} length mismatch")
            self.assertFalse(np.isnan(arr).any(), f"Array {k} contains NaNs")

    def test_04_publication_figures_exist_and_valid(self):
        """Verify Figure 6 and Figure 7 exist in PNG and PDF formats with publication size."""
        fig_files = [
            'Figure_6_Extreme_Event_Hydrographs.png',
            'Figure_6_Extreme_Event_Hydrographs.pdf',
            'Figure_7_Robustness_Stress_Degradation.png',
            'Figure_7_Robustness_Stress_Degradation.pdf'
        ]
        for f in fig_files:
            f_path = os.path.join(V9_DIR, 'figures', f)
            self.assertTrue(os.path.exists(f_path), f"Missing figure file {f}")
            size_kb = os.path.getsize(f_path) / 1024.0
            self.assertGreater(size_kb, 30.0, f"Figure {f} size {size_kb:.1f} KB is suspiciously small")

    def test_05_contingency_and_event_math(self):
        """Verify contingency metrics and event extraction mathematical logic."""
        from scripts.run_extreme_and_robustness_experiments import (
            compute_contingency_metrics, identify_discrete_flood_events
        )
        
        y_obs = np.array([1.0, 2.0, 5.0, 6.0, 4.0, 1.0, 1.0, 7.0, 8.0, 2.0])
        y_pred = np.array([1.1, 1.9, 4.8, 6.2, 3.8, 1.2, 1.0, 6.5, 7.5, 2.1])
        thresh = 3.0
        
        cont = compute_contingency_metrics(y_obs, y_pred, thresh)
        self.assertEqual(cont['Hits'], 5)  # indices 2, 3, 4, 7, 8
        self.assertEqual(cont['Misses'], 0)
        self.assertEqual(cont['False_Alarms'], 0)
        self.assertEqual(cont['Correct_Negatives'], 5)
        self.assertAlmostEqual(cont['POD'], 1.0)
        self.assertAlmostEqual(cont['FAR'], 0.0)
        self.assertAlmostEqual(cont['CSI'], 1.0)
        
        # Test discrete event extraction
        events = identify_discrete_flood_events(y_obs, y_pred, thresh, min_separation=1)
        self.assertEqual(len(events), 2)  # Two discrete flood pulses
        self.assertEqual(events[0]['Obs_Peak_Val'], 6.0)
        self.assertEqual(events[1]['Obs_Peak_Val'], 8.0)

    def test_06_observational_benchmark_inclusion(self):
        """Verify authentic USGS streamflow gauges are evaluated and logged."""
        csv_path = os.path.join(V9_DIR, 'results', 'EXTREME_EVENT_RESULTS.csv')
        df = pd.read_csv(csv_path)
        
        obs_df = df[df['Dataset_Type'] == 'Authentic_USGS_Observational']
        self.assertGreater(len(obs_df), 0, "No observational USGS rows found in extreme results")
        
        stations = obs_df['Catchment_ID'].astype(str).unique()
        self.assertTrue('03049500' in stations or '3049500' in stations)
        self.assertTrue('09114500' in stations or '9114500' in stations)


if __name__ == '__main__':
    unittest.main()
