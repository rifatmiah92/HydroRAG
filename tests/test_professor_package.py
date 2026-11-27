"""Unit test suite for Prompt 30: Final Package for Academic Supervisor Review.

Verifies:
1. Existence and non-empty status of PROFESSOR_REVIEW_PACKAGE.md across required locations.
2. Presence of all 10 mandatory sections in PROFESSOR_REVIEW_PACKAGE.md.
3. Existence and integrity of all production documents referenced in the index.
4. Existence of verified publication figures and final tables.
5. Verification of completed experiments vs out-of-scope future work distinction.
6. Verification of the supervisor email draft with all key academic components.
"""

import os
import unittest


class TestProfessorPackage(unittest.TestCase):
    """Test suite for Prompt 30 supervisor review package."""

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.manuscript_dir = os.path.join(cls.base_dir, "manuscript")
        cls.package_path = os.path.join(cls.base_dir, "PROFESSOR_REVIEW_PACKAGE.md")

    def test_professor_package_file_exists_and_non_empty(self):
        """Verify PROFESSOR_REVIEW_PACKAGE.md exists and exceeds minimum size."""
        self.assertTrue(os.path.isfile(self.package_path), "Missing PROFESSOR_REVIEW_PACKAGE.md")
        self.assertGreater(
            os.path.getsize(self.package_path),
            8000,
            f"Package report too brief: {os.path.getsize(self.package_path)} bytes",
        )

    def test_all_10_sections_present(self):
        """Verify all 10 required sections are present in the package report."""
        with open(self.package_path, "r", encoding="utf-8") as f:
            content = f.read()

        required_sections = [
            "1. Professional Package Index",
            "2. One-Page Executive Research Summary",
            "3. Technical Architecture Walkthrough",
            "4. Complete Publication Figures & Tables Inventory",
            "5. Code Provenance, Data Access, and Reproduction Guide",
            "6. Independent Q1 Review Audit Summary",
            "7. Evolution from Manuscript v8 to Final Manuscript",
            "8. Completed Experiments vs. Future Research Scope",
            "9. Specific Strategic Questions for Academic Supervisor",
            "10. Professional Email Draft to Academic Supervisor",
        ]
        for sec in required_sections:
            self.assertIn(sec, content, f"Missing section in PROFESSOR_REVIEW_PACKAGE.md: {sec}")

    def test_primary_artifacts_exist_and_non_empty(self):
        """Verify all primary production artifacts referenced in the index exist and are non-empty."""
        core_files = [
            os.path.join(self.manuscript_dir, "HydroRAG_PLOS_ONE_FINAL.docx"),
            os.path.join(self.manuscript_dir, "HydroRAG_PLOS_ONE_FINAL.pdf"),
            os.path.join(self.manuscript_dir, "S1_Supporting_Information.docx"),
            os.path.join(self.manuscript_dir, "S1_Supporting_Information.pdf"),
            os.path.join(self.base_dir, "FINAL_DOCUMENT_QA_REPORT.md"),
            os.path.join(self.base_dir, "FINAL_ISSUE_RESOLUTION_REPORT.md"),
            os.path.join(self.base_dir, "INDEPENDENT_REVIEW_REPORT.md"),
            os.path.join(self.base_dir, "REPRODUCIBILITY_REPORT.md"),
            os.path.join(self.base_dir, "PLOS_ONE_COMPLIANCE_REPORT.md"),
            os.path.join(self.base_dir, "REFERENCE_VERIFICATION_REPORT.md"),
            os.path.join(self.base_dir, "RELEASE_MANIFEST.md"),
        ]
        for path in core_files:
            self.assertTrue(os.path.isfile(path), f"Referenced artifact does not exist: {path}")
            self.assertGreater(os.path.getsize(path), 1000, f"Artifact is too small: {path}")

    def test_all_8_figures_and_10_tables_exist(self):
        """Verify all 8 publication figures and 10 publication tables exist in repository."""
        figures_dir = os.path.join(self.base_dir, "figures")
        tables_dir = os.path.join(self.base_dir, "FINAL_TABLES")

        for fig_num in range(1, 9):
            matching = [
                f for f in os.listdir(figures_dir)
                if (f.startswith(f"Figure_{fig_num}_") or f.startswith(f"Fig{fig_num}_"))
                and f.endswith(".png")
            ]
            self.assertTrue(len(matching) > 0, f"Missing Figure {fig_num} in figures directory.")

        for tbl_num in range(1, 11):
            matching = [f for f in os.listdir(tables_dir) if f.startswith(f"Table_{tbl_num}_") and f.endswith(".csv")]
            self.assertTrue(len(matching) > 0, f"Missing Table {tbl_num} in FINAL_TABLES directory.")

    def test_completed_vs_future_work_distinction(self):
        """Verify clear separation between completed experiments and future research."""
        with open(self.package_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("Completed & Independently Verified in this Study", content)
        self.assertIn("Future Research Scope (Explicitly Out of Scope for Current Manuscript)", content)
        self.assertIn("Multi-day forecasting horizons", content)
        self.assertIn("Regionalization and ungauged basin transfer", content)

    def test_supervisor_email_draft_components(self):
        """Verify supervisor email draft contains all professional and academic elements."""
        with open(self.package_path, "r", encoding="utf-8") as f:
            content = f.read()

        email_keywords = [
            "Subject:",
            "Dear Professor",
            "HydroRAG",
            "PLOS ONE",
            "Ridge regression",
            "conformal",
            "routing delay",
            "Sincerely,",
            "Md. Rifat Hossain",
        ]
        for kw in email_keywords:
            self.assertIn(kw, content, f"Missing email draft component: {kw}")


if __name__ == "__main__":
    unittest.main()
