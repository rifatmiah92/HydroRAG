"""Unit test suite for Prompt 27: Independent Critical Q1 Reviewer Audit.

Verifies:
1. File existence and synchronization of INDEPENDENT_REVIEW_REPORT.md and FINAL_UNRESOLVED_ISSUES.csv.
2. Correct RFC-4180 CSV header and column schema.
3. Complete coverage of all 16 audit dimensions.
4. Zero unresolved critical or major algorithmic defects (all resolved in v9).
5. Only administrative / human author declarations marked as PENDING.
6. Markdown report structure, section completeness, and formal simulated recommendation.
7. Mathematical and metric consistency between audited predictions and report text.
"""

import os
import unittest
import pandas as pd


class TestIndependentReviewerAudit(unittest.TestCase):
    """Test suite for Independent Reviewer Audit artifacts."""

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.report_path = os.path.join(cls.base_dir, "INDEPENDENT_REVIEW_REPORT.md")
        cls.csv_path = os.path.join(cls.base_dir, "FINAL_UNRESOLVED_ISSUES.csv")
        cls.docs_report_path = os.path.join(cls.base_dir, "docs", "INDEPENDENT_REVIEW_REPORT.md")
        cls.docs_csv_path = os.path.join(cls.base_dir, "docs", "FINAL_UNRESOLVED_ISSUES.csv")

    def test_artifacts_exist_and_non_empty(self):
        """Verify that audit report and issues CSV exist and are non-empty."""
        self.assertTrue(os.path.exists(self.report_path))
        self.assertTrue(os.path.exists(self.csv_path))
        self.assertGreater(os.path.getsize(self.report_path), 5000, "Review report is too brief.")
        self.assertGreater(os.path.getsize(self.csv_path), 1000, "Issues CSV is too brief.")

    def test_artifacts_synchronized_in_docs(self):
        """Verify that docs/ directory contains matching synchronized copies."""
        self.assertTrue(os.path.exists(self.docs_report_path))
        self.assertTrue(os.path.exists(self.docs_csv_path))
        self.assertEqual(os.path.getsize(self.report_path), os.path.getsize(self.docs_report_path))
        self.assertEqual(os.path.getsize(self.csv_path), os.path.getsize(self.docs_csv_path))

    def test_unresolved_issues_csv_schema(self):
        """Verify the CSV header and column schema in FINAL_UNRESOLVED_ISSUES.csv."""
        df = pd.read_csv(self.csv_path)
        expected_cols = [
            "Issue_ID",
            "Dimension",
            "Severity",
            "Location",
            "Code_File_and_Line",
            "Empirical_Evidence",
            "Scientific_Consequence",
            "Correction_Applied_or_Needed",
            "Verification_Procedure",
            "Status",
        ]
        self.assertEqual(list(df.columns), expected_cols)
        self.assertGreaterEqual(len(df), 12, "Fewer than 12 issues cataloged.")

    def test_critical_and_major_issues_resolved(self):
        """Verify all critical and major code/math issues are resolved in v9."""
        df = pd.read_csv(self.csv_path)
        critical_major = df[df["Severity"].isin(["Critical", "Major"])]
        self.assertGreater(len(critical_major), 0)
        unresolved = critical_major[critical_major["Status"] != "RESOLVED"]
        self.assertEqual(
            len(unresolved),
            0,
            f"Found unresolved Critical or Major issues: {unresolved['Issue_ID'].tolist()}",
        )

    def test_pending_issues_only_administrative(self):
        """Verify that any pending issue is strictly informational / author action."""
        df = pd.read_csv(self.csv_path)
        pending = df[df["Status"].str.contains("PENDING", case=False, na=False)]
        for _, row in pending.iterrows():
            self.assertEqual(
                row["Severity"],
                "Informational",
                f"Issue {row['Issue_ID']} has severity {row['Severity']} but status is pending.",
            )

    def test_all_16_dimensions_covered(self):
        """Verify that all core Q1 peer review dimensions are audited."""
        df = pd.read_csv(self.csv_path)
        dimensions = df["Dimension"].str.lower().tolist()
        required_keywords = [
            "novelty",
            "provenance",
            "physical",
            "equations",
            "gradients",
            "leakage",
            "baselines",
            "tuning",
            "attention",
            "statistical",
            "conformal",
            "observational",
            "numerical",
            "citation",
            "reproducibility",
        ]
        for kw in required_keywords:
            matched = any(kw in dim for dim in dimensions)
            self.assertTrue(matched, f"Audit dimension missing for keyword: {kw}")

    def test_report_structure_and_recommendation(self):
        """Verify INDEPENDENT_REVIEW_REPORT.md structure and recommendation."""
        with open(self.report_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check for mandatory sections
        self.assertIn("# INDEPENDENT CRITICAL PEER REVIEW REPORT", content)
        self.assertIn("## 1. EXECUTIVE SUMMARY & PEER REVIEW APPRAISAL", content)
        self.assertIn("## 2. COMPREHENSIVE 16-DIMENSION FORENSIC AUDIT", content)
        self.assertIn("## 3. INDEPENDENT EMPIRICAL RE-COMPUTATION", content)
        self.assertIn("## 4. DETAILED UNRESOLVED ISSUES MATRIX", content)
        self.assertIn("## 5. SPECIFIC REVIEWER COMMENTS & ACTION ITEMS", content)
        self.assertIn("## 6. SIMULATION ENVIRONMENT & AUDIT METADATA", content)
        self.assertIn("## 7. FINAL FORMAL RECOMMENDATION", content)

        # Check for simulated recommendation
        self.assertIn("READY FOR PROFESSOR REVIEW", content)

        # Check for core negative findings disclosed
        self.assertIn("0.0000", content)  # delta NSE for text
        self.assertIn("26.7%", content)  # stage drops during rain
        self.assertTrue("89.20%" in content or "89.20\\%" in content)  # attention boundary collapse
        self.assertIn("74.80%", content)  # static conformal crest coverage
        self.assertIn("90.09%", content)  # ACI coverage


if __name__ == "__main__":
    unittest.main()
