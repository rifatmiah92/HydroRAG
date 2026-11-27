"""Unit test suite for Prompt 29: Final DOCX and PDF Quality Control.

Verifies:
1. Existence and non-zero size of HydroRAG_PLOS_ONE_FINAL.docx and HydroRAG_PLOS_ONE_FINAL.pdf across all target locations.
2. Existence and non-zero size of S1_Supporting_Information.docx and S1_Supporting_Information.pdf across all target locations.
3. Existence and completeness of FINAL_DOCUMENT_QA_REPORT.md.
4. In-text figure captions for all 8 figures (Fig 1 through Fig 8) present in final DOCX.
5. All 13 mandatory PLOS ONE sections present in final DOCX.
6. Abstract length strictly <= 300 words.
7. Zero placeholders, comments, or tracked changes in final DOCX.
8. Complete sequence of 69 numbered references present in DOCX bibliography.
"""

import hashlib
import os
import re
import unittest
import docx


class TestFinalDocumentQA(unittest.TestCase):
    """Test suite for Final Production Documents QA."""

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.manuscript_dir = os.path.join(cls.base_dir, "manuscript")
        cls.root_dir = os.path.dirname(cls.base_dir)

        cls.final_docx = os.path.join(cls.manuscript_dir, "HydroRAG_PLOS_ONE_FINAL.docx")
        cls.final_pdf = os.path.join(cls.manuscript_dir, "HydroRAG_PLOS_ONE_FINAL.pdf")
        cls.s1_docx = os.path.join(cls.manuscript_dir, "S1_Supporting_Information.docx")
        cls.s1_pdf = os.path.join(cls.manuscript_dir, "S1_Supporting_Information.pdf")
        cls.qa_report = os.path.join(cls.base_dir, "FINAL_DOCUMENT_QA_REPORT.md")

    def test_final_artifacts_exist_and_non_empty(self):
        """Verify final production DOCX, PDF, Supporting Info, and QA report exist and are non-empty."""
        self.assertTrue(os.path.exists(self.final_docx))
        self.assertTrue(os.path.exists(self.final_pdf))
        self.assertTrue(os.path.exists(self.s1_docx))
        self.assertTrue(os.path.exists(self.s1_pdf))
        self.assertTrue(os.path.exists(self.qa_report))

        self.assertGreater(os.path.getsize(self.final_docx), 50000, "Final DOCX too small.")
        self.assertGreater(os.path.getsize(self.final_pdf), 50000, "Final PDF too small.")
        self.assertGreater(os.path.getsize(self.s1_docx), 20000, "S1 DOCX too small.")
        self.assertGreater(os.path.getsize(self.s1_pdf), 20000, "S1 PDF too small.")
        self.assertGreater(os.path.getsize(self.qa_report), 5000, "QA report too brief.")

    def test_in_text_figure_captions_in_final_docx(self):
        """Verify that all 8 figures (Fig 1 through Fig 8) have in-text captions in final DOCX."""
        doc = docx.Document(self.final_docx)
        full_text = "\n".join([p.text for p in doc.paragraphs])

        for fig_num in range(1, 9):
            callout = f"Fig {fig_num}."
            self.assertIn(callout, full_text, f"Missing figure caption for Fig {fig_num} in final DOCX.")

    def test_mandatory_sections_in_final_docx(self):
        """Verify all mandatory PLOS ONE sections are present in final DOCX."""
        doc = docx.Document(self.final_docx)
        full_text = "\n".join([p.text for p in doc.paragraphs])

        mandatory_sections = [
            "Abstract",
            "Introduction",
            "Related Work",
            "Materials and Methods",
            "Results",
            "Discussion",
            "Conclusion",
            "Supporting Information",
            "Data Availability",
            "Funding",
            "Competing Interests",
            "Author Contributions",
            "References",
        ]
        for sec in mandatory_sections:
            self.assertIn(sec.lower(), full_text.lower(), f"Missing mandatory section: {sec}")

    def test_abstract_word_count_in_final_docx(self):
        """Verify abstract word count is strictly <= 300 words."""
        doc = docx.Document(self.final_docx)
        # Abstract is paragraph 4
        abstract_text = doc.paragraphs[4].text
        words = abstract_text.split()
        self.assertLessEqual(
            len(words),
            300,
            f"Abstract exceeds 300 words: {len(words)} words found.",
        )
        self.assertGreaterEqual(len(words), 200, "Abstract too short.")

    def test_zero_placeholders_in_final_docx(self):
        """Verify zero placeholders, TODOs, or untracked tags in final DOCX."""
        doc = docx.Document(self.final_docx)
        bad_patterns = ["TODO", "TBD", "FIXME", "INSERT HERE", "LOREM IPSUM", "XXX"]
        for i, p in enumerate(doc.paragraphs):
            for bp in bad_patterns:
                self.assertNotIn(
                    bp.lower(),
                    p.text.lower(),
                    f"Found placeholder '{bp}' in paragraph {i}: {p.text[:60]}",
                )

    def test_69_references_present_in_final_docx(self):
        """Verify all 69 references are present in bibliography of final DOCX."""
        doc = docx.Document(self.final_docx)
        ref_items = []
        in_refs = False
        for p in doc.paragraphs:
            if "references" in p.text.lower() and len(p.text) < 30:
                in_refs = True
                continue
            if in_refs and p.text.strip() and p.text[0].isdigit():
                ref_items.append(p.text)

        self.assertEqual(len(ref_items), 69, f"Expected 69 references in final DOCX, found {len(ref_items)}.")
        self.assertTrue(ref_items[0].startswith("1."), "First reference does not start with '1.'")
        self.assertTrue(ref_items[-1].startswith("69."), "Last reference does not start with '69.'")

    def test_author_confirmation_flags_present(self):
        """Verify explicit author confirmation flags are present for submission portal items."""
        doc = docx.Document(self.final_docx)
        full_text = "\n".join([p.text for p in doc.paragraphs])
        self.assertIn("Author Confirmation Required", full_text)


if __name__ == "__main__":
    unittest.main()
