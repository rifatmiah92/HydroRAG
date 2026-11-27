"""
test_mathematical_equations_and_tables.py — Unit Tests for Mathematical Equations & Final Tables
=================================================================================================
Validates Prompt 22 requirements:
  1. Complete 29-equation verification matrix with 100% PASS status.
  2. Existence and non-emptiness of all 10 tables across .tex, .md, and .csv (30 total files).
  3. Resolution of swapped PINN and Temporal Transformer references in Table 1.
  4. Balance of delimiters and continuity correction in Equation 28.
  5. Correct formulation of Modified KGE'-2012 (CV ratio gamma).
  6. Inclusion of all equations and summary table in the main manuscript.
"""

import os
import unittest
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TABLES_DIR = os.path.join(ROOT_DIR, "FINAL_TABLES")
MATRIX_CSV = os.path.join(ROOT_DIR, "EQUATION_VERIFICATION_MATRIX.csv")
MANUSCRIPT_TEX = os.path.join(ROOT_DIR, "manuscript", "HydroRAG_PLOS_ONE_manuscript_v9.tex")


class TestMathematicalEquationsAndTables(unittest.TestCase):
    """Test suite for mathematical equations audit and publication tables generation."""

    def test_equation_verification_matrix_completeness(self):
        """Test that EQUATION_VERIFICATION_MATRIX.csv contains all 29 audited equations with PASS."""
        self.assertTrue(os.path.isfile(MATRIX_CSV), f"Missing matrix CSV: {MATRIX_CSV}")
        df = pd.read_csv(MATRIX_CSV)

        self.assertEqual(len(df), 29, f"Expected 29 equations, found {len(df)}")
        self.assertListEqual(list(df["Eq_Number"]), list(range(1, 30)), "Equations must be numbered 1 through 29")

        # Check all status are PASS
        non_pass = df[df["Status"] != "PASS"]
        self.assertEqual(len(non_pass), 0, f"Found non-PASS equations:\n{non_pass}")

        # Check required columns have non-empty values
        required_cols = [
            "Eq_Number", "Equation_Label", "Component_Name",
            "Mathematical_LaTeX", "Parameter_Bounds_Units",
            "Source_Code_File_and_Line", "Status", "Audit_Notes"
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing column: {col}")
            self.assertTrue(df[col].notnull().all(), f"Null values found in {col}")
            self.assertTrue((df[col].astype(str).str.strip() != "").all(), f"Empty string values in {col}")

    def test_all_ten_tables_exist_in_all_three_formats(self):
        """Test that all 10 numerical tables exist in .csv, .tex, and .md in FINAL_TABLES/."""
        self.assertTrue(os.path.isdir(TABLES_DIR), f"Missing tables directory: {TABLES_DIR}")

        expected_tables = [
            "Table_1_Literature_Taxonomy",
            "Table_2_Catchments_Attributes",
            "Table_3_Hyperparameters_and_Loss_Weights",
            "Table_4_Equations_Summary",
            "Table_5_Benchmark_Master_Results",
            "Table_6_Ablation_Study_Results",
            "Table_7_Conformal_Prediction_Coverage",
            "Table_8_Extreme_and_Robustness_Results",
            "Table_9_Statistical_Significance_Matrix",
            "Table_10_Operational_Latency",
        ]

        for table_base in expected_tables:
            for ext in [".csv", ".tex", ".md"]:
                fname = f"{table_base}{ext}"
                fpath = os.path.join(TABLES_DIR, fname)
                self.assertTrue(os.path.isfile(fpath), f"Missing table file: {fpath}")
                self.assertGreater(os.path.getsize(fpath), 50, f"Table file too small / empty: {fpath}")

    def test_table_1_pinn_and_transformer_attribution(self):
        """Test that Table 1 correctly segregates and attributes PINN vs Temporal Transformers."""
        t1_csv = os.path.join(TABLES_DIR, "Table_1_Literature_Taxonomy.csv")
        self.assertTrue(os.path.isfile(t1_csv))
        df = pd.read_csv(t1_csv)

        # PINN row
        pinn_rows = df[df["Paradigm"].str.contains("PINN|Physics-Informed", case=False, na=False)]
        self.assertGreater(len(pinn_rows), 0, "Missing PINN paradigm row in Table 1")
        pinn_text = pinn_rows.iloc[0]["Representative_Studies"]
        self.assertTrue(
            "Daw" in pinn_text or "Fang" in pinn_text or "Raissi" in pinn_text,
            f"PINN studies must cite Daw/Fang/Raissi, found: {pinn_text}"
        )
        self.assertNotIn("Informer", pinn_text, "Informer must not be cited under PINN")
        self.assertNotIn("PatchTST", pinn_text, "PatchTST must not be cited under PINN")

        # Transformer row
        trans_rows = df[df["Paradigm"].str.contains("Transformer", case=False, na=False)]
        self.assertGreater(len(trans_rows), 0, "Missing Transformer paradigm row in Table 1")
        trans_text = trans_rows.iloc[0]["Representative_Studies"]
        self.assertTrue(
            "Zhou" in trans_text or "Informer" in trans_text or "Nie" in trans_text or "PatchTST" in trans_text,
            f"Transformer studies must cite Informer/PatchTST, found: {trans_text}"
        )
        self.assertNotIn("Daw", trans_text, "Daw must not be cited under Transformers")
        self.assertNotIn("Raissi", trans_text, "Raissi must not be cited under Transformers")

    def test_equation_28_delimiters_and_formulation(self):
        """Test that Equation 28 has balanced delimiters, continuity correction, and MBB."""
        df = pd.read_csv(MATRIX_CSV)
        eq28 = df[df["Eq_Number"] == 28].iloc[0]
        math_str = eq28["Mathematical_LaTeX"]

        # Check delimiter balance
        open_parens = math_str.count("(")
        close_parens = math_str.count(")")
        self.assertEqual(open_parens, close_parens, f"Unbalanced parentheses in Eq 28: {open_parens} vs {close_parens}")

        open_braces = math_str.count("{")
        close_braces = math_str.count("}")
        self.assertEqual(open_braces, close_braces, f"Unbalanced curly braces in Eq 28: {open_braces} vs {close_braces}")

        # Check key components
        self.assertIn("0.5", math_str, "Eq 28 must include 0.5 continuity correction")
        self.assertIn("W^+", math_str, "Eq 28 must include Wilcoxon positive signed-rank sum W^+")
        self.assertIn("t_j", math_str, "Eq 28 must include tie correction factor in variance")

        # Check audit notes mention MBB
        notes = eq28["Audit_Notes"]
        self.assertIn("Moving-Block Bootstrap", notes, "Eq 28 audit notes must document MBB")

    def test_modified_kge_2012_formulation(self):
        """Test that Equation 23 explicitly specifies Modified KGE'-2012 with gamma CV ratio."""
        df = pd.read_csv(MATRIX_CSV)
        eq23 = df[df["Eq_Number"] == 23].iloc[0]

        self.assertIn("2012", eq23["Component_Name"], "Eq 23 must specify KGE'-2012")
        math_str = eq23["Mathematical_LaTeX"]
        self.assertIn(r"\gamma", math_str, "Eq 23 must use gamma for variability ratio")
        self.assertIn(r"\beta", math_str, "Eq 23 must use beta for bias ratio")

        # Verify gamma formulation uses ratio of CVs (sigma / mu)
        self.assertIn(r"\sigma", math_str)
        self.assertIn(r"\mu", math_str)
        notes = eq23["Audit_Notes"].lower()
        self.assertTrue("coefficient of variation" in notes or "cv" in notes, "Eq 23 must document CV ratio")

    def test_manuscript_contains_all_equations_and_table_summary(self):
        """Test that the main manuscript LaTeX file contains all equations and table inclusion."""
        self.assertTrue(os.path.isfile(MANUSCRIPT_TEX), f"Missing manuscript: {MANUSCRIPT_TEX}")
        with open(MANUSCRIPT_TEX, "r", encoding="utf-8") as f:
            content = f.read()

        # Check inclusion or reference of Table 4 equations summary
        self.assertTrue(
            "table_equations_summary.tex" in content or "tab:equations_summary_all" in content,
            "Manuscript must include or reference the complete equations summary table"
        )

        # Check key mathematical markers in manuscript
        self.assertIn("Score}_{\\text{hybrid}}", content)
        self.assertIn("IDF}_t", content)
        self.assertIn("LayerNorm", content)
        self.assertIn("Huber", content)
        self.assertIn("precip}", content)
        self.assertIn("peak}", content)
        self.assertIn("ens}", content)
        self.assertIn("alpha_{t+1}", content)
        self.assertIn("KGE}'-2012", content)
        self.assertIn("DM^*", content)
        self.assertIn("W^+", content)
        self.assertIn("p_{\\text{MBB}}", content)
        self.assertIn("p_{(i)}^{\\text{adj}}", content)


if __name__ == "__main__":
    unittest.main()
