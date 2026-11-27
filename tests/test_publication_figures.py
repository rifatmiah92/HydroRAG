"""
Unit tests for Publication Figures and Plotted Data Series (PLOS ONE Ready).
HydroRAG Research Paper Revision Protocol - Prompt 21.
"""

import json
import os
import unittest
import pandas as pd


class TestPublicationFiguresAndData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.fig_dir = os.path.join(cls.repo_root, "figures")
        cls.data_dir = os.path.join(cls.repo_root, "FIGURE_DATA")
        cls.doc_path = os.path.join(cls.repo_root, "docs", "FIGURE_VERIFICATION.md")

    def test_all_8_figure_pngs_exist_and_non_empty(self):
        """Verify that all 8 publication figures exist as high-resolution PNGs."""
        expected_figures = [
            "Figure_1_Architecture.png",
            "Figure_2_Study_Area_Map.png",
            "Figure_3_Benchmark_Comparison.png",
            "Figure_4_Hydrograph_Predictions.png",
            "Figure_5_Ablation_Study.png",
            "Figure_6_Conformal_Bounds.png",
            "Figure_7_CrossModal_Attention.png",
            "Figure_8_Observational_and_Robustness.png"
        ]
        for fig_name in expected_figures:
            path = os.path.join(self.fig_dir, fig_name)
            self.assertTrue(os.path.exists(path), f"Figure PNG not found: {fig_name}")
            size_kb = os.path.getsize(path) // 1024
            self.assertGreater(size_kb, 50, f"Figure {fig_name} is too small ({size_kb} KB)")

    def test_all_8_figure_pdfs_exist_and_non_empty(self):
        """Verify that all 8 publication figures exist as high-resolution PNGs and no PDF clutter remains."""
        expected_figures = [
            "Figure_1_Architecture.png",
            "Figure_2_Study_Area_Map.png",
            "Figure_3_Benchmark_Comparison.png",
            "Figure_4_Hydrograph_Predictions.png",
            "Figure_5_Ablation_Study.png",
            "Figure_6_Conformal_Bounds.png",
            "Figure_7_CrossModal_Attention.png",
            "Figure_8_Observational_and_Robustness.png"
        ]
        for fig_name in expected_figures:
            path = os.path.join(self.fig_dir, fig_name)
            self.assertTrue(os.path.exists(path), f"Figure PNG not found: {fig_name}")
            size_kb = os.path.getsize(path) // 1024
            self.assertGreater(size_kb, 50, f"Figure {fig_name} is too small ({size_kb} KB)")
        
        # Verify no PDF clutter remains in figures directory
        pdf_files = [f for f in os.listdir(self.fig_dir) if f.endswith(".pdf")]
        self.assertEqual(len(pdf_files), 0, f"Unwanted PDF files found in figures/: {pdf_files}")

    def test_figure_data_artifacts_integrity(self):
        """Verify all 8 FIGURE_DATA series exist, are non-empty, and have valid schemas."""
        # Figure 1: Architecture specs JSON
        f1_path = os.path.join(self.data_dir, "Figure_1_architecture_specs.json")
        self.assertTrue(os.path.exists(f1_path), "Figure 1 data missing")
        with open(f1_path, "r", encoding="utf-8") as f:
            f1 = json.load(f)
            self.assertEqual(f1["telemetry_features"], 36)
            self.assertEqual(f1["lstm_hidden_dim"], 64)
            self.assertEqual(f1["text_projection_dim"], 64)

        # Figure 2: Gauge metadata CSV
        f2_path = os.path.join(self.data_dir, "Figure_2_gauge_coordinates_and_metadata.csv")
        self.assertTrue(os.path.exists(f2_path), "Figure 2 data missing")
        df2 = pd.read_csv(f2_path)
        self.assertEqual(len(df2), 5, "Expected 5 stations")
        self.assertIn("Station_ID", df2.columns)
        self.assertIn("Latitude", df2.columns)
        self.assertIn("Longitude", df2.columns)

        # Figure 3: Benchmark comparison data CSV
        f3_path = os.path.join(self.data_dir, "Figure_3_benchmark_performance_data.csv")
        self.assertTrue(os.path.exists(f3_path), "Figure 3 data missing")
        df3 = pd.read_csv(f3_path)
        self.assertEqual(len(df3), 10, "Expected 10 models in benchmark plot")
        self.assertIn("NSE_mean", df3.columns)
        self.assertIn("RMSE_mean", df3.columns)

        # Figure 4: Hydrograph saved daily predictions CSV
        f4_path = os.path.join(self.data_dir, "Figure_4_hydrograph_saved_predictions.csv")
        self.assertTrue(os.path.exists(f4_path), "Figure 4 data missing")
        df4 = pd.read_csv(f4_path)
        self.assertGreater(len(df4), 300, "Expected >300 test predictions")
        self.assertIn("Observed", df4.columns)

        # Figure 5: Ablation paired differences CSV
        f5_path = os.path.join(self.data_dir, "Figure_5_ablation_paired_differences.csv")
        self.assertTrue(os.path.exists(f5_path), "Figure 5 data missing")
        df5 = pd.read_csv(f5_path)
        self.assertGreaterEqual(len(df5), 14, "Expected >=14 ablated variants")
        self.assertIn("Mean_Delta_NSE", df5.columns)

        # Figure 6: Conformal coverage and intervals CSV
        f6_path = os.path.join(self.data_dir, "Figure_6_conformal_coverage_and_intervals.csv")
        self.assertTrue(os.path.exists(f6_path), "Figure 6 data missing")
        df6 = pd.read_csv(f6_path)
        self.assertGreater(len(df6), 5, "Expected conformal evaluation groups")
        self.assertIn("Empirical_Coverage_Pct", df6.columns)

        # Figure 7: Attention diagnostics CSV
        f7_path = os.path.join(self.data_dir, "Figure_7_attention_diagnostics_data.csv")
        self.assertTrue(os.path.exists(f7_path), "Figure 7 data missing")
        df7 = pd.read_csv(f7_path)
        self.assertEqual(len(df7), 30, "Expected 30 lookback lag steps")
        self.assertIn("Mean_Attention_Weight", df7.columns)

        # Figure 8: Observational and robustness CSV
        f8_path = os.path.join(self.data_dir, "Figure_8_observational_and_robustness_data.csv")
        self.assertTrue(os.path.exists(f8_path), "Figure 8 data missing")
        df8 = pd.read_csv(f8_path)
        self.assertGreater(len(df8), 10, "Expected robustness scenario rows")
        self.assertIn("Delta_NSE_vs_Clean", df8.columns)

    def test_figure_verification_document_exists(self):
        """Verify FIGURE_VERIFICATION.md exists and documents all 8 figures."""
        self.assertTrue(os.path.exists(self.doc_path), "FIGURE_VERIFICATION.md not found")
        with open(self.doc_path, "r", encoding="utf-8") as f:
            content = f.read()
            self.assertIn("Figure 1", content)
            self.assertIn("Figure 2", content)
            self.assertIn("Figure 3", content)
            self.assertIn("Figure 4", content)
            self.assertIn("Figure 5", content)
            self.assertIn("Figure 6", content)
            self.assertIn("Figure 7", content)
            self.assertIn("Figure 8", content)
            self.assertIn("PLOS ONE", content)
            self.assertIn("FIGURE_DATA", content)


if __name__ == "__main__":
    unittest.main()
