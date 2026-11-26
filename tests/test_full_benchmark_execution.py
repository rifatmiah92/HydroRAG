"""
HydroRAG Prompt 17 Unit Tests: Full Benchmark Execution Verification
--------------------------------------------------------------------
Verifies:
1. FINAL_BENCHMARK_MASTER.csv completeness (exactly 490 unique combinations).
2. All 14 models, 7 catchments, and 5 seeds accounted for.
3. DAILY_PREDICTIONS archive integrity (160,230 rows, zero NaNs).
4. TRAINING_LOGS existence and non-empty content.
5. MODEL_CHECKPOINTS existence of fitted scalers for all 7 catchments.
6. EXPERIMENT_MANIFEST.json schema and validation status ("PASSED").
7. Independent mathematical verification of metrics from raw daily predictions.
"""

import os
import sys
import json
import math
import unittest
import numpy as np
import pandas as pd

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
V9_DIR = os.path.dirname(TEST_DIR)
sys.path.insert(0, os.path.join(V9_DIR, 'src'))
sys.path.insert(0, V9_DIR)


class TestFullBenchmarkExecution(unittest.TestCase):

    def test_01_final_benchmark_master_completeness(self):
        """Verify FINAL_BENCHMARK_MASTER.csv has exactly 490 rows and no missing values."""
        csv_path = os.path.join(V9_DIR, 'results', 'FINAL_BENCHMARK_MASTER.csv')
        self.assertTrue(os.path.exists(csv_path), f"Missing {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 490, f"Expected exactly 490 unique runs, got {len(df)}")
        
        # Check required columns
        required_cols = [
            'Catchment_ID', 'Catchment_Name', 'Dataset_Type', 'Model_ID', 'Model_Name',
            'Seed', 'Horizon_Lead', 'Samples_Train', 'Samples_Val', 'Samples_Test',
            'NSE', 'KGE', 'RMSE', 'MAE', 'Peak_Err_Pct', 'Precision_Pct', 'Recall_Pct',
            'F1_Score_Pct', 'Balanced_Acc_Pct', 'Status', 'Execution_Time_Sec'
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing column {col} in master CSV")
            
        # Verify no NaN values in metric columns
        for metric in ['NSE', 'KGE', 'RMSE', 'MAE', 'Peak_Err_Pct', 'F1_Score_Pct']:
            self.assertEqual(df[metric].isnull().sum(), 0, f"NaN values detected in {metric}")
            
        # Verify status is COMPLETED for all
        self.assertTrue((df['Status'] == 'COMPLETED').all(), "Not all runs have COMPLETED status")

    def test_02_model_catchment_seed_inventory(self):
        """Verify all 14 models, 7 catchments, and 5 documented seeds are present."""
        csv_path = os.path.join(V9_DIR, 'results', 'FINAL_BENCHMARK_MASTER.csv')
        df = pd.read_csv(csv_path)
        
        # 14 unique models
        models = df['Model_ID'].unique()
        self.assertEqual(len(models), 14, f"Expected 14 models, found {len(models)}")
        
        # 7 catchments (5 synthetic + 2 observational)
        catchments = df['Catchment_ID'].astype(str).unique()
        self.assertEqual(len(catchments), 7, f"Expected 7 catchments, found {len(catchments)}")
        
        # 5 seeds
        seeds = df['Seed'].unique()
        self.assertEqual(set(seeds), {42, 101, 202, 303, 404}, f"Unexpected seeds: {seeds}")
        
        # Check partition counts
        type_counts = df['Dataset_Type'].value_counts().to_dict()
        self.assertEqual(type_counts.get('International_Semi_Synthetic', 0), 350)
        self.assertEqual(type_counts.get('Authentic_USGS_Observational', 0), 140)

    def test_03_daily_predictions_archive_integrity(self):
        """Verify DAILY_PREDICTIONS master archive contains 160,230 predictions."""
        daily_path = os.path.join(V9_DIR, 'results', 'DAILY_PREDICTIONS', 'daily_predictions_master.csv')
        self.assertTrue(os.path.exists(daily_path), f"Missing {daily_path}")
        
        df_daily = pd.read_csv(daily_path, dtype={'Catchment_ID': str}, low_memory=False)
        self.assertEqual(len(df_daily), 160230, f"Expected 160,230 daily predictions, got {len(df_daily)}")
        
        expected_cols = [
            'Date', 'Catchment_ID', 'Dataset_Type', 'Model_ID', 'Model_Name',
            'Seed', 'Observed_Target', 'Predicted_Target', 'Residual', 'Abs_Error'
        ]
        for col in expected_cols:
            self.assertIn(col, df_daily.columns, f"Missing column {col} in daily predictions")
            
        self.assertEqual(df_daily['Predicted_Target'].isnull().sum(), 0, "NaN predictions detected")
        self.assertEqual(df_daily['Observed_Target'].isnull().sum(), 0, "NaN targets detected")

    def test_04_training_logs_and_checkpoints(self):
        """Verify TRAINING_LOGS and MODEL_CHECKPOINTS artifacts exist on disk."""
        log_path = os.path.join(V9_DIR, 'results', 'TRAINING_LOGS', 'benchmark_training_execution.log')
        self.assertTrue(os.path.exists(log_path), f"Missing {log_path}")
        self.assertGreater(os.path.getsize(log_path), 1000, "Log file is suspiciously small")
        
        ckpt_dir = os.path.join(V9_DIR, 'results', 'MODEL_CHECKPOINTS')
        self.assertTrue(os.path.exists(ckpt_dir), f"Missing {ckpt_dir}")
        
        # Verify scalers for all 7 catchments
        scaler_files = [f for f in os.listdir(ckpt_dir) if f.startswith('scaler_')]
        self.assertEqual(len(scaler_files), 7, f"Expected 7 scalers, found {len(scaler_files)}")

    def test_05_experiment_manifest_schema(self):
        """Verify EXPERIMENT_MANIFEST.json is valid and status is PASSED."""
        manifest_path = os.path.join(V9_DIR, 'results', 'EXPERIMENT_MANIFEST.json')
        self.assertTrue(os.path.exists(manifest_path), f"Missing {manifest_path}")
        
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
            
        self.assertEqual(manifest['verification_status'], 'PASSED')
        self.assertEqual(manifest['total_unique_runs'], 490)
        self.assertEqual(manifest['expected_unique_runs'], 490)
        self.assertEqual(manifest['models_count'], 14)
        self.assertEqual(manifest['catchments_count'], 7)
        self.assertEqual(len(manifest['seeds_list']), 5)

    def test_06_independent_metric_recalculation(self):
        """Independently recalculate metrics from daily predictions and compare against master CSV."""
        master_path = os.path.join(V9_DIR, 'results', 'FINAL_BENCHMARK_MASTER.csv')
        df_master = pd.read_csv(master_path, dtype={'Catchment_ID': str})
        
        daily_path = os.path.join(V9_DIR, 'results', 'DAILY_PREDICTIONS', 'daily_predictions_master.csv')
        df_daily = pd.read_csv(daily_path, dtype={'Catchment_ID': str}, low_memory=False)
        
        # Sample 5 distinct runs to verify
        sample_runs = [
            ("catchment_us_01_ohio", "03", 42),
            ("catchment_us_01_ohio", "11", 404),
            ("catchment_eu_01_rhine", "09", 101),
            ("03049500", "00-A", 42),
            ("09114500", "03", 303)
        ]
        
        for c_id, m_id, seed in sample_runs:
            row_master = df_master[
                (df_master['Catchment_ID'].astype(str) == str(c_id)) &
                (df_master['Model_ID'] == m_id) &
                (df_master['Seed'] == seed)
            ].iloc[0]
            
            sub_daily = df_daily[
                (df_daily['Catchment_ID'].astype(str) == str(c_id)) &
                (df_daily['Model_ID'] == m_id) &
                (df_daily['Seed'] == seed)
            ]
            
            y_true = sub_daily['Observed_Target'].values
            y_pred = sub_daily['Predicted_Target'].values
            
            # Recalculate RMSE
            recalc_rmse = math.sqrt(np.mean((y_true - y_pred) ** 2))
            self.assertAlmostEqual(recalc_rmse, row_master['RMSE'], places=6,
                                   msg=f"RMSE recalculation mismatch for {c_id}-{m_id}-s{seed}")
            
            # Recalculate MAE
            recalc_mae = np.mean(np.abs(y_true - y_pred))
            self.assertAlmostEqual(recalc_mae, row_master['MAE'], places=6,
                                   msg=f"MAE recalculation mismatch for {c_id}-{m_id}-s{seed}")
            
            # Recalculate NSE
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            recalc_nse = 1.0 - (ss_res / ss_tot)
            self.assertAlmostEqual(recalc_nse, row_master['NSE'], places=6,
                                   msg=f"NSE recalculation mismatch for {c_id}-{m_id}-s{seed}")


if __name__ == '__main__':
    unittest.main()
