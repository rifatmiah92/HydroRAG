"""
test_manuscript_v9_integrity.py — Unit Tests for Complete Manuscript v9 Rewriting
===================================================================================
Validates Prompt 23 requirements:
  1. Existence and non-emptiness of HydroRAG_PLOS_ONE_manuscript_v9 in DOCX, PDF, and LaTeX.
  2. Complete 15-claim Claim-to-Evidence Matrix with 100% VERIFIED status.
  3. Comprehensive Manuscript Revision Report preserving all negative findings.
  4. PLOS ONE structural compliance in LaTeX manuscript (Title, Abstract, Methods, Results,
     Discussion, Limitations, Conclusion, Declarations, 69 Vancouver citations).
  5. Structural integrity of the generated Word document (DOCX paragraphs, tables, headings).
"""

import os
import unittest
import docx
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANUSCRIPT_DIR = os.path.join(ROOT_DIR, "manuscript")
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))


class TestManuscriptV9Integrity(unittest.TestCase):
    """Test suite for Manuscript v9 rewriting, documentation, and formatting."""

    def test_manuscript_files_exist_and_non_empty(self):
        """Test that DOCX, PDF, and LaTeX manuscript files exist and are substantial."""
        expected_files = [
            os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx"),
            os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.pdf"),
            os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.tex"),
            os.path.join(PARENT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx"),
            os.path.join(PARENT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.pdf"),
        ]
        for fpath in expected_files:
            self.assertTrue(os.path.isfile(fpath), f"Missing manuscript file: {fpath}")
            fsize = os.path.getsize(fpath)
            self.assertGreater(fsize, 10000, f"Manuscript file too small ({fsize} bytes): {fpath}")

    def test_claim_to_evidence_matrix_completeness(self):
        """Test that CLAIM_TO_EVIDENCE_MATRIX.csv contains all 15 core claims with VERIFIED status."""
        matrix_csv = os.path.join(ROOT_DIR, "CLAIM_TO_EVIDENCE_MATRIX.csv")
        self.assertTrue(os.path.isfile(matrix_csv), f"Missing matrix CSV: {matrix_csv}")
        df = pd.read_csv(matrix_csv)

        self.assertEqual(len(df), 15, f"Expected 15 audited claims, found {len(df)}")
        self.assertTrue((df["Verification_Status"] == "VERIFIED").all(), "All claims must be VERIFIED")

        required_cols = [
            "Claim_ID", "Manuscript_Section", "Legacy_V8_Claim",
            "Revised_V9_Claim", "Evidence_Source_File",
            "Numerical_Value_or_Metric", "Verification_Status", "Audit_Note"
        ]
        for col in required_cols:
            self.assertIn(col, df.columns, f"Missing column in claim matrix: {col}")
            self.assertTrue(df[col].notnull().all(), f"Null values in column: {col}")

    def test_revision_report_preserves_negative_findings(self):
        """Test that MANUSCRIPT_REVISION_REPORT_V9.md documents all critical negative findings."""
        report_path = os.path.join(ROOT_DIR, "MANUSCRIPT_REVISION_REPORT_V9.md")
        self.assertTrue(os.path.isfile(report_path), f"Missing revision report: {report_path}")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()

        negative_findings_keywords = [
            "Ridge", "persistence", "70%", "tree",
            "0.0000", "precipitation", "damper",
            "89.20%", "boundary", "undercover", "ACI",
            "0.959", "semi-synthetic", "125"
        ]
        for kw in negative_findings_keywords:
            self.assertIn(kw.lower(), content.lower(), f"Revision report missing keyword: {kw}")

    def test_manuscript_tex_structure_and_citations(self):
        """Test that the LaTeX manuscript conforms to PLOS ONE structure and has 69 references."""
        tex_path = os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.tex")
        self.assertTrue(os.path.isfile(tex_path))
        with open(tex_path, "r", encoding="utf-8") as f:
            tex_content = f.read()

        # Check title
        self.assertIn("Evaluating Retrieval-Augmented Multimodal Deep Learning", tex_content)

        # Check required sections
        required_sections = [
            "Abstract",
            "Introduction",
            "Related Work",
            "Materials and Methods",
            "Results",
            "Discussion",
            "Limitations",
            "Conclusion",
            "Supporting Information",
            "Declarations",
            "Data Availability Statement",
            "Code Availability Statement",
            "Funding Statement",
            "Competing Interests",
            "CRediT Author Contributions",
            "Generative AI Disclosure"
        ]
        for sec in required_sections:
            self.assertIn(sec, tex_content, f"Missing required section in LaTeX: {sec}")

        # Check bibliography contains 69 items
        bib_count = tex_content.count(r"\bibitem{")
        self.assertEqual(bib_count, 69, f"Expected exactly 69 bibliography items, found {bib_count}")

    def test_docx_document_structure(self):
        """Test that the generated Word document is structured properly with tables and headings."""
        docx_path = os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx")
        self.assertTrue(os.path.isfile(docx_path))
        doc = docx.Document(docx_path)

        # Check paragraphs count
        self.assertGreater(len(doc.paragraphs), 30, "DOCX has too few paragraphs")

        # Check tables count
        self.assertGreaterEqual(len(doc.tables), 7, f"DOCX expected at least 7 tables, found {len(doc.tables)}")

        # Check title in text
        doc_text = "\n".join([p.text for p in doc.paragraphs[:10]])
        self.assertIn("HydroRAG", doc_text)
        self.assertIn("Evaluating Retrieval-Augmented Multimodal Deep Learning", doc_text)


if __name__ == "__main__":
    unittest.main()
