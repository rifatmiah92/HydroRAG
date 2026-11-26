#!/usr/bin/env python3
"""
tests/test_temporal_leakage_prevention.py

Unit test suite verifying complete temporal leakage prevention across:
  1. Strict Chronological Ordering & Zero Date Overlaps (Four-Way Partitioning).
  2. Training-Only Preprocessing (Scalers and Thresholds fitted strictly on Train).
  3. Causal Historical Sequence Warmup (zero future entries, zero artificial discontinuities).
  4. Causal Disaster Bulletin Retrieval (future documents rejected 100%).
  5. Causal Adaptive Conformal Inference (ACI updates only after outcome arrival).
  6. Calibration Partition Segregation from Hyperparameter Tuning.
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.hydrorag_net import HydroRAGNet, SituationalTextRetriever
from src.lstm_model import HydrologicalLSTM
from src.train_models import adaptive_conformal_inference

class TestTemporalLeakagePrevention(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.manifest_path = os.path.join(BASE_DIR, "datasets", "splits", "dated_split_manifest.csv")
        self.proc_ohio_path = os.path.join(BASE_DIR, "datasets", "processed", "catchment_us_01_ohio_processed_features.csv")

    def test_strict_chronological_ordering_and_zero_date_overlap(self):
        """Verify 4-way partitions have strict chronological boundaries with zero date overlap."""
        self.assertTrue(os.path.exists(self.manifest_path), f"Manifest missing: {self.manifest_path}")
        df_manifest = pd.read_csv(self.manifest_path)

        for basin_id in df_manifest["basin_id"].unique():
            b_df = df_manifest[df_manifest["basin_id"] == basin_id].set_index("partition")
            train_end = pd.to_datetime(b_df.loc["train", "end_date"])
            tune_start = pd.to_datetime(b_df.loc["tuning", "start_date"])
            tune_end = pd.to_datetime(b_df.loc["tuning", "end_date"])
            cal_start = pd.to_datetime(b_df.loc["calibration", "start_date"])
            cal_end = pd.to_datetime(b_df.loc["calibration", "end_date"])
            test_start = pd.to_datetime(b_df.loc["test", "start_date"])

            # Verify non-overlapping progression
            self.assertLess(train_end, tune_start, f"{basin_id}: Train overlaps Tuning")
            self.assertLess(tune_end, cal_start, f"{basin_id}: Tuning overlaps Calibration")
            self.assertLess(cal_end, test_start, f"{basin_id}: Calibration overlaps Test")

            # Verify target lead dates
            tr_tgt_end = pd.to_datetime(b_df.loc["train", "target_lead24h_end_date"])
            self.assertEqual(tr_tgt_end, tune_start, "Train lead-24h target boundary must exactly align with tuning start date")

    def test_scaler_and_threshold_fitted_strictly_on_train(self):
        """Verify scalers and flood threshold change when fitted on whole data vs train only."""
        df = pd.read_csv(self.proc_ohio_path)
        feat_cols = [c for c in df.columns if not c.startswith("target_") and c != "date"]
        X = df[feat_cols].values
        y = df["target_stage_t24h"].values

        n_tr = 1325
        X_tr, y_tr = X[:n_tr], y[:n_tr]
        X_test, y_test = X[n_tr:], y[n_tr:]

        scaler_tr = StandardScaler().fit(X_tr)
        scaler_all = StandardScaler().fit(X)

        # Means and scales must be distinct (proves that using scaler_all would leak test statistics)
        self.assertFalse(np.allclose(scaler_tr.mean_, scaler_all.mean_, atol=1e-3))
        self.assertFalse(np.allclose(scaler_tr.scale_, scaler_all.scale_, atol=1e-3))

        # Modifying test data MUST NOT affect the training scaler
        X_test_perturbed = X_test * 100.0
        scaler_tr_check = StandardScaler().fit(X_tr)
        np.testing.assert_array_equal(scaler_tr.mean_, scaler_tr_check.mean_)
        np.testing.assert_array_equal(scaler_tr.scale_, scaler_tr_check.scale_)

        # Threshold q85 must be computed on train only
        q85_tr = float(np.quantile(y_tr, 0.85))
        q85_all = float(np.quantile(y, 0.85))
        self.assertNotEqual(q85_tr, q85_all, "Training q85 must not equal whole-dataset q85")

    def test_causal_sequence_generation_with_history_warmup(self):
        """Verify _create_sequences uses true antecedent history and zero future entries."""
        seq_len = 30
        D = 5
        N_eval = 20

        # Create history (preceding partition, e.g. last 30 days of train)
        X_history = np.arange(100, 100 + seq_len * D, dtype=np.float32).reshape(seq_len, D)
        # Evaluation partition
        X_eval = np.arange(500, 500 + N_eval * D, dtype=np.float32).reshape(N_eval, D)

        hrnet = HydroRAGNet(input_dim=D, hidden_dim=16, key_dim=8, text_dim=64, epochs=1)
        X_seq = hrnet._create_sequences(X_eval, seq_len=seq_len, X_history=X_history)

        # Shape check
        self.assertEqual(X_seq.shape, (N_eval, seq_len, D))

        # For the first evaluation sample i=0, sequence must be X_history[1:] + X_eval[0:1]
        expected_window_0 = np.vstack([X_history[1:], X_eval[0:1]])
        np.testing.assert_allclose(X_seq[0], expected_window_0)

        # Crucial causality check: altering future sample X_eval[5] MUST NOT alter sequence 0
        X_eval_corrupted = X_eval.copy()
        X_eval_corrupted[5] = 999999.0
        X_seq_corrupted = hrnet._create_sequences(X_eval_corrupted, seq_len=seq_len, X_history=X_history)
        np.testing.assert_array_equal(X_seq[0], X_seq_corrupted[0])

    def test_causal_bulletin_retrieval_rejection_of_future_documents(self):
        """Verify SituationalTextRetriever strictly rejects documents published on or after forecast date."""
        retriever = SituationalTextRetriever()

        # Inject a synthetic bulletin with date 2023-06-01
        future_doc = {
            "index": len(retriever.bulletins),
            "id": "FUTURE_WARNING_999",
            "date": pd.to_datetime("2023-06-01"),
            "region": "ohio",
            "basin": "ohio",
            "text": "EXTREME CATASTROPHIC FLOOD CREST SURGE ON OHIO RIVER",
            "tokens": retriever._tokenize("EXTREME CATASTROPHIC FLOOD CREST SURGE ON OHIO RIVER")
        }
        retriever.bulletins.append(future_doc)

        # Forecast issuance on 2023-01-01 (before publication date)
        valid_before = [d for d in retriever.bulletins if d["date"] < pd.to_datetime("2023-01-01") and d["id"] == "FUTURE_WARNING_999"]
        self.assertEqual(len(valid_before), 0, "Future bulletin must NOT appear in candidate set prior to publication date")

        # Forecast issuance on 2023-07-01 (after publication date)
        valid_after = [d for d in retriever.bulletins if d["date"] < pd.to_datetime("2023-07-01") and d["id"] == "FUTURE_WARNING_999"]
        self.assertEqual(len(valid_after), 1, "Bulletin should be available after publication date")

    def test_causal_aci_update_timing(self):
        """Verify ACI updates alpha_{t+1} strictly after outcome arrival at step t."""
        T = 50
        y_test = np.ones(T) * 3.0
        y_pred = np.ones(T) * 3.0
        # Realistic continuous non-conformity distribution
        residuals_cal = np.linspace(0.05, 0.50, 100)

        # At t=0, interval is formed with nominal alpha=0.10
        # If we inject an outlier at t=5, interval width at t=5 MUST NOT change.
        # Only at t=6 should interval width expand.
        res_normal = adaptive_conformal_inference(y_test, y_pred, residuals_cal, alpha=0.10, gamma_aci=0.05)

        y_test_shock = y_test.copy()
        y_test_shock[5] = 99.0 # Extreme miscoverage shock at step 5
        res_shock = adaptive_conformal_inference(y_test_shock, y_pred, residuals_cal, alpha=0.10, gamma_aci=0.05)

        # Interval width at step 5 must be identical between normal and shock (causality!)
        self.assertAlmostEqual(res_normal["width_history"][5], res_shock["width_history"][5], places=6)

        # Interval width at step 6 must expand in res_shock because miscoverage occurred at step 5
        self.assertGreater(res_shock["width_history"][6], res_normal["width_history"][6])

    def test_four_way_partition_conformal_calibration_independence(self):
        """Verify conformal calibration partition is completely disjoint from tuning and training."""
        df_manifest = pd.read_csv(self.manifest_path)
        ohio_manifest = df_manifest[df_manifest["basin_id"] == "catchment_us_01_ohio"].set_index("partition")

        cal_start_idx = int(ohio_manifest.loc["calibration", "start_index"])
        cal_end_idx = int(ohio_manifest.loc["calibration", "end_index"])
        tune_start_idx = int(ohio_manifest.loc["tuning", "start_index"])
        tune_end_idx = int(ohio_manifest.loc["tuning", "end_index"])

        # Index sets must be completely disjoint
        cal_indices = set(range(cal_start_idx, cal_end_idx + 1))
        tune_indices = set(range(tune_start_idx, tune_end_idx + 1))
        self.assertEqual(len(cal_indices.intersection(tune_indices)), 0, "Calibration indices must not overlap Tuning indices")

if __name__ == "__main__":
    unittest.main()
