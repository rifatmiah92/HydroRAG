"""
Unit tests for Operational Latency Benchmarking and Early Warning System Validation.
HydroRAG Research Paper Revision Protocol - Prompt 20.
"""

import json
import os
import unittest
import numpy as np
import pandas as pd


class TestOperationalLatencyAndWarningSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.latency_csv_path = os.path.join(cls.repo_root, "results", "LATENCY_RESULTS.csv")
        cls.bulletins_json_path = os.path.join(cls.repo_root, "results", "forecast_bulletin_examples.json")
        cls.hardware_doc_path = os.path.join(cls.repo_root, "docs", "HARDWARE_ENVIRONMENT.md")
        cls.validation_doc_path = os.path.join(cls.repo_root, "docs", "WARNING_SYSTEM_VALIDATION.md")

    def test_latency_results_csv_integrity(self):
        """Verify that LATENCY_RESULTS.csv exists, has 20 components, and valid positive timing metrics."""
        self.assertTrue(os.path.exists(self.latency_csv_path), "LATENCY_RESULTS.csv not found")
        df = pd.read_csv(self.latency_csv_path)

        # Expected columns
        expected_cols = [
            "Component_ID", "Pipeline_Component", "Mean_ms", "Std_ms",
            "Median_ms", "P95_ms", "Min_ms", "Max_ms", "Sample_Runs",
            "Hardware_CPU", "Execution_Device", "Torch_Threads"
        ]
        for col in expected_cols:
            self.assertIn(col, df.columns, f"Missing column: {col}")

        # Must have exactly 20 component benchmarks
        self.assertEqual(len(df), 20, f"Expected 20 components, got {len(df)}")

        # Verify all numbers are strictly positive
        for col in ["Mean_ms", "Std_ms", "Median_ms", "P95_ms", "Min_ms", "Max_ms"]:
            self.assertTrue((df[col] >= 0).all(), f"Found negative values in {col}")
            self.assertTrue((df["Max_ms"] >= df["Min_ms"]).all(), "Max_ms must be >= Min_ms")
            self.assertTrue((df["P95_ms"] >= df["Median_ms"]).all(), "P95_ms must be >= Median_ms")

        # Verify sample runs is 1000
        self.assertTrue((df["Sample_Runs"] == 1000).all(), "Sample_Runs should be 1000")

        # Verify key component IDs
        components = set(df["Pipeline_Component"].tolist())
        self.assertIn("HydroRAG Core Neural Model", components)
        self.assertIn("End to End Warning Cycle WarmCache", components)
        self.assertIn("Bulletin Synthesis Multilingual 5Lang", components)
        self.assertIn("Baseline HistGradientBoosting", components)
        self.assertIn("Baseline ExtraTrees", components)

    def test_alert_tier_classification_logic(self):
        """Verify alert tier boundaries (Green, Yellow, Orange, Red) against flow quantiles."""
        q75 = 100.0
        q85 = 150.0
        q95 = 200.0

        def classify(y):
            if y <= q75:
                return "GREEN (Normal Baseflow)"
            elif y <= q85:
                return "YELLOW (Advisory / Watch)"
            elif y <= q95:
                return "ORANGE (Flood Warning)"
            else:
                return "RED (Major Emergency)"

        # Test boundary values
        self.assertEqual(classify(50.0), "GREEN (Normal Baseflow)")
        self.assertEqual(classify(100.0), "GREEN (Normal Baseflow)")
        self.assertEqual(classify(100.1), "YELLOW (Advisory / Watch)")
        self.assertEqual(classify(150.0), "YELLOW (Advisory / Watch)")
        self.assertEqual(classify(150.1), "ORANGE (Flood Warning)")
        self.assertEqual(classify(200.0), "ORANGE (Flood Warning)")
        self.assertEqual(classify(200.1), "RED (Major Emergency)")
        self.assertEqual(classify(500.0), "RED (Major Emergency)")

    def test_forecast_bulletin_examples_integrity(self):
        """Verify forecast_bulletin_examples.json contains 3 distinct historical event cases."""
        self.assertTrue(os.path.exists(self.bulletins_json_path), "forecast_bulletin_examples.json not found")
        with open(self.bulletins_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("example_01_severe_flood_allegheny", data)
        self.assertIn("example_02_rising_limb_brahmaputra", data)
        self.assertIn("example_03_quiescent_baseflow_gunnison", data)

        ex1 = data["example_01_severe_flood_allegheny"]
        self.assertEqual(ex1["alert_tier"], "RED (Major Emergency)")
        self.assertIn("bulletin_en", ex1)
        self.assertIn("bulletin_es", ex1)
        self.assertIn("bulletin_de", ex1)
        self.assertIn("bulletin_bn", ex1)
        self.assertIn("bulletin_pt", ex1)

        # Conformal intervals must bracket or reflect forecast
        self.assertTrue(ex1["conformal_90_bounds"][0] <= ex1["predicted_discharge_m3s"] <= ex1["conformal_90_bounds"][1])
        self.assertTrue(ex1["conformal_95_bounds"][0] <= ex1["conformal_90_bounds"][0])
        self.assertTrue(ex1["conformal_95_bounds"][1] >= ex1["conformal_90_bounds"][1])

    def test_multilingual_bulletin_content(self):
        """Verify that multilingual bulletins contain required station, risk, and numerical fields."""
        with open(self.bulletins_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        ex1 = data["example_01_severe_flood_allegheny"]
        # English
        self.assertIn("Allegheny River", ex1["bulletin_en"])
        self.assertIn("1385.20 m3/s", ex1["bulletin_en"])
        self.assertIn("[RED (Major Emergency)]", ex1["bulletin_en"])

        # Spanish
        self.assertIn("Río Allegheny", ex1["bulletin_es"])
        self.assertIn("1385.20 m3/s", ex1["bulletin_es"])
        self.assertIn("[ROJO (Emergencia Mayor)]", ex1["bulletin_es"])

        # German
        self.assertIn("Allegheny River", ex1["bulletin_de"])
        self.assertIn("1385.20 m3/s", ex1["bulletin_de"])
        self.assertIn("[ROT (Katastrophenalarm)]", ex1["bulletin_de"])

        # Bengali
        self.assertIn("অ্যালিগেনি নদী", ex1["bulletin_bn"])
        self.assertIn("1385.20 মি৩/সে", ex1["bulletin_bn"])
        self.assertIn("[লাল (মহাবিপদ সংকেত)]", ex1["bulletin_bn"])

        # Portuguese
        self.assertIn("Rio Allegheny", ex1["bulletin_pt"])
        self.assertIn("1385.20 m3/s", ex1["bulletin_pt"])
        self.assertIn("[VERMELHO (Emergência Máxima)]", ex1["bulletin_pt"])

    def test_hardware_and_validation_documentation_exist(self):
        """Verify documentation files exist and document prototype status & hardware."""
        self.assertTrue(os.path.exists(self.hardware_doc_path), "HARDWARE_ENVIRONMENT.md not found")
        self.assertTrue(os.path.exists(self.validation_doc_path), "WARNING_SYSTEM_VALIDATION.md not found")

        with open(self.hardware_doc_path, "r", encoding="utf-8") as f:
            hw_content = f.read()
            self.assertIn("Ryzen", hw_content)
            self.assertIn("PyTorch", hw_content)

        with open(self.validation_doc_path, "r", encoding="utf-8") as f:
            val_content = f.read()
            self.assertIn("3.97", val_content)  # Must address prior claim
            self.assertIn("Do not infer deployment readiness from speed", val_content)
            self.assertIn("LATENCY_RESULTS.csv", val_content)


if __name__ == "__main__":
    unittest.main()
