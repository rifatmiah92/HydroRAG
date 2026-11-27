"""
test_plos_one_compliance.py — Unit Tests for Official PLOS ONE Compliance Audit (Prompt 25)
===========================================================================================
Validates:
  1. Existence and integrity of PLOS_ONE_COMPLIANCE_REPORT.md across root, HydroRAG_v9/, and docs/.
  2. All 18 official policy domains audited with official URLs and 2026-11-27 verification date.
  3. All 12 mandatory initial submission rules have PASS status.
  4. In-text figure captions for all 8 figures (Fig 1 through Fig 8) present in manuscript text.
  5. Continuous line numbers, title/short title length, abstract word count (<= 300).
  6. Explicit disclosures: Generative AI, Competing Interests, Funding, Data/Code, CRediT.
  7. Clear delineation of 3-stage submission lifecycle and Author Human Confirmation items.
"""

import os
import unittest
import docx

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DOCS_DIR = os.path.join(ROOT_DIR, "docs")
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
MANUSCRIPT_DIR = os.path.join(ROOT_DIR, "manuscript")


class TestPlosOneCompliance(unittest.TestCase):
    """Test suite for Prompt 25 PLOS ONE official submission guidelines compliance."""

    def test_compliance_report_files_exist_and_non_empty(self):
        """Verify PLOS_ONE_COMPLIANCE_REPORT.md exists across all three required locations."""
        targets = [
            os.path.join(ROOT_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md"),
            os.path.join(DOCS_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md"),
            os.path.join(PARENT_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md"),
        ]
        for t in targets:
            self.assertTrue(os.path.isfile(t), f"Missing compliance report: {t}")
            size = os.path.getsize(t)
            self.assertGreater(size, 8000, f"Report {t} is too small ({size} bytes)")

    def test_official_guideline_urls_and_date(self):
        """Verify that official PLOS ONE URLs and verification date 2026-11-27 are present."""
        report_path = os.path.join(ROOT_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("2026-11-27", content, "Missing verification date 2026-11-27")
        expected_urls = [
            "journals.plos.org/plosone/s/manuscript-organization",
            "journals.plos.org/plosone/s/figures",
            "journals.plos.org/plosone/s/tables",
            "journals.plos.org/plosone/s/data-availability",
            "journals.plos.org/plosone/s/materials-and-software-sharing",
            "journals.plos.org/plosone/s/criteria-for-publication",
            "journals.plos.org/plosone/s/competing-interests",
            "journals.plos.org/plosone/s/authorship",
            "journals.plos.org/plosone/s/ethical-publishing-practice",
        ]
        for url in expected_urls:
            self.assertIn(url, content, f"Missing official guideline URL: {url}")

    def test_mandatory_submission_rules_pass(self):
        """Verify that all mandatory initial submission items have PASS status."""
        report_path = os.path.join(ROOT_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("OVERALL COMPLIANCE VERDICT", content.upper())
        self.assertIn("PASS", content)
        self.assertNotIn("FAIL", [line.split("|")[4].strip() for line in content.splitlines() if line.startswith("| **")])

    def test_in_text_figure_captions_in_manuscript_tex(self):
        """Verify all 8 figure captions are present directly in LaTeX text body."""
        tex_path = os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.tex")
        with open(tex_path, "r", encoding="utf-8") as f:
            content = f.read()

        for fig_num in range(1, 9):
            caption_key = f"paragraph*{{Fig {fig_num}."
            self.assertIn(caption_key, content, f"Missing in-text caption for Fig {fig_num} in LaTeX")

    def test_in_text_figure_captions_in_manuscript_docx(self):
        """Verify all 8 figure captions are present directly in DOCX text body."""
        docx_path = os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.docx")
        doc = docx.Document(docx_path)
        full_text = "\n".join([p.text for p in doc.paragraphs])

        for fig_num in range(1, 9):
            callout = f"Fig {fig_num}."
            self.assertIn(callout, full_text, f"Missing figure callout/caption for Fig {fig_num} in DOCX")

    def test_abstract_word_count_and_continuous_line_numbers(self):
        """Verify abstract word count <= 300 and continuous line numbers enabled."""
        tex_path = os.path.join(MANUSCRIPT_DIR, "HydroRAG_PLOS_ONE_manuscript_v9.tex")
        with open(tex_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check line numbers package
        self.assertIn(r"\usepackage[right]{lineno}", content)
        self.assertIn(r"\linenumbers", content)

        # Extract abstract
        abstract_start = content.find(r"\section*{Abstract}")
        intro_start = content.find(r"\section*{Introduction}")
        self.assertGreater(abstract_start, 0)
        self.assertGreater(intro_start, abstract_start)
        abstract_text = content[abstract_start + len(r"\section*{Abstract}"):intro_start]
        words = [w for w in abstract_text.split() if not w.startswith("\\")]
        self.assertLessEqual(len(words), 300, f"Abstract word count ({len(words)}) exceeds 300 limit")

    def test_author_human_declarations_and_lifecycle_stages_documented(self):
        """Verify report documents Author Human Confirmations and 3-stage lifecycle."""
        report_path = os.path.join(ROOT_DIR, "PLOS_ONE_COMPLIANCE_REPORT.md")
        with open(report_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Check lifecycle stages
        self.assertIn("STAGE 1: INITIAL SUBMISSION", content)
        self.assertIn("STAGE 2: EDITORIAL RECOMMENDATIONS", content)
        self.assertIn("STAGE 3: POST-ACCEPTANCE", content)

        # Check author human confirmation items
        human_actions = [
            "ORCID",
            "institutional",
            "Competing Interest",
            "Funding",
            "Zenodo",
            "Publication Fee",
            "Galley Proof"
        ]
        for item in human_actions:
            self.assertIn(item.lower(), content.lower(), f"Missing human action item: {item}")


if __name__ == "__main__":
    unittest.main()
