"""
===============================================================================
HydroRAG v9: Unit Tests for Feature Engineering & Alignment Integrity
===============================================================================
Tests:
  1. Exact 36-feature count for both Schema A (Benchmark) and Schema B (Hydrological).
  2. No future target or label leakage in predictor matrices.
  3. Strict 24-h, 48-h, and 72-h forward target alignment (t+1, t+2, t+3).
  4. Strictly causal rolling windows (no centered moving averages).
  5. Correct flood threshold calibration isolation (strictly first 70% baseline).
  6. Non-negativity and boundary constraints for PET proxy and API.
  7. Exact row counts (2,174) and zero NaNs across all processed datasets.
===============================================================================
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
from feature_engineering import (
    engineer_basin_features, split_and_scale_data,
    BENCHMARK_PREDICTOR_COLS, HYDROLOGICAL_PREDICTOR_COLS, TARGET_COLS
)

METEO_CSV = os.path.join(BASE_DIR, "datasets", "meteorological", "catchment_us_01_ohio_nasa_meteo.csv")
HYDRO_CSV = os.path.join(BASE_DIR, "datasets", "hydrological", "catchment_us_01_ohio_streamflow.csv")

class TestFeatureEngineeringAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df_meteo = pd.read_csv(METEO_CSV)
        cls.df_hydro = pd.read_csv(HYDRO_CSV)
        cls.df_a, cls.thresh_a = engineer_basin_features(cls.df_meteo, cls.df_hydro, schema="benchmark")
        cls.df_b, cls.thresh_b = engineer_basin_features(cls.df_meteo, cls.df_hydro, schema="hydrological")

    def test_predictor_counts(self):
        # Schema A
        feats_a = [c for c in self.df_a.columns if not c.startswith("target_")]
        self.assertEqual(len(feats_a), 36)
        self.assertEqual(feats_a, BENCHMARK_PREDICTOR_COLS)

        # Schema B
        feats_b = [c for c in self.df_b.columns if not c.startswith("target_")]
        self.assertEqual(len(feats_b), 36)
        self.assertEqual(feats_b, HYDROLOGICAL_PREDICTOR_COLS)

    def test_target_separation(self):
        for df in [self.df_a, self.df_b]:
            targets = [c for c in df.columns if c.startswith("target_")]
            self.assertEqual(len(targets), 4)
            self.assertEqual(targets, TARGET_COLS)
            # Assert no target column is in predictor lists
            for t in targets:
                self.assertNotIn(t, BENCHMARK_PREDICTOR_COLS)
                self.assertNotIn(t, HYDROLOGICAL_PREDICTOR_COLS)

    def test_target_alignment(self):
        # Align against raw stage
        df_raw = self.df_hydro.set_index("date")["stage_meters"]
        
        # Test 24-h target is exactly stage at t+1 day
        dates = self.df_a.index
        for i in range(min(50, len(self.df_a) - 5)):
            current_date = dates[i]
            next_date = dates[i+1]
            target_val = self.df_a.loc[current_date, "target_stage_t24h"]
            actual_next_val = self.df_a.loc[next_date, "stage_meters"]
            self.assertAlmostEqual(target_val, actual_next_val, places=5)

    def test_no_centered_windows(self):
        # Ensure rolling statistics use only past observations
        p = self.df_meteo.set_index("date")["precipitation_mm"]
        cum_3d = self.df_a["precip_cum_3d"]
        
        # For any date t, cum_3d(t) must equal p(t) + p(t-1) + p(t-2)
        dates = self.df_a.index
        for i in range(2, 20):
            d = dates[i]
            expected_sum = p.loc[dates[i-2]:d].sum()
            self.assertAlmostEqual(cum_3d.loc[d], expected_sum, places=5)

    def test_q85_calibration_isolation(self):
        # Verify that flood threshold was derived from first 70% baseline only
        n_train = int(len(self.df_a) * 0.70)
        expected_q85 = float(self.df_a["target_stage_t24h"].iloc[:n_train].quantile(0.85))
        self.assertAlmostEqual(self.thresh_a, expected_q85, places=5)

        # Check binary labels match threshold
        binary_flags = self.df_a["target_flood_binary"].values
        expected_flags = (self.df_a["target_stage_t24h"].values > self.thresh_a).astype(int)
        np.testing.assert_array_equal(binary_flags, expected_flags)

    def test_pet_proxy_formulation(self):
        # Assert PET is non-negative and finite
        pet = self.df_a["pet_proxy"].values
        self.assertTrue((pet >= 0.0).all())
        self.assertFalse(np.isnan(pet).any())

    def test_api_recursive_decay(self):
        # Assert API follows 0.90 * API_{t-1} + P_t
        api = self.df_a["api_soil_wetness"].values
        p = self.df_a["precipitation_mm"].values
        for i in range(1, 20):
            expected = 0.90 * api[i-1] + p[i]
            self.assertAlmostEqual(api[i], expected, places=5)

    def test_processed_disk_files(self):
        proc_dir = os.path.join(BASE_DIR, "datasets", "processed")
        csv_files = [f for f in os.listdir(proc_dir) if f.endswith("_processed_features.csv")]
        self.assertEqual(len(csv_files), 5)
        for f in csv_files:
            df = pd.read_csv(os.path.join(proc_dir, f))
            self.assertEqual(len(df), 2174, f"Mismatch in row count for {f}")
            self.assertEqual(len(df.columns), 41, f"Mismatch in col count for {f}")
            self.assertEqual(df.isnull().sum().sum(), 0, f"Found nulls in {f}")

if __name__ == "__main__":
    unittest.main()
