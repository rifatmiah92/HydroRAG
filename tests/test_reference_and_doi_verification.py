"""
Unit tests for Prompt 24: Reference and DOI Verification.
Verifies:
1. REFERENCE_VERIFICATION_MASTER.csv schema and completeness (69 rows).
2. references.bib integrity and valid BibTeX syntax (69 entries).
3. DOI resolution and authoritative URL validity.
4. Strict Vancouver numerical first-appearance order in DOCX [1]-[69].
5. Strict Vancouver numerical first-appearance order in LaTeX [1]-[69].
6. Reference verification report and claim support mapping.
"""

import unittest
import os
import csv
import re
import docx

class TestReferenceAndDOIVerification(unittest.TestCase):

    def setUp(self):
        self.repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.csv_path = os.path.join(self.repo_root, "REFERENCE_VERIFICATION_MASTER.csv")
        self.bib_path = os.path.join(self.repo_root, "manuscript", "references.bib")
        self.tex_path = os.path.join(self.repo_root, "manuscript", "HydroRAG_PLOS_ONE_manuscript_v9.tex")
        self.docx_path = os.path.join(self.repo_root, "manuscript", "HydroRAG_PLOS_ONE_manuscript_v9.docx")
        self.report_path = os.path.join(self.repo_root, "REFERENCE_VERIFICATION_REPORT.md")

    def test_01_reference_verification_master_exists_and_valid(self):
        """Verify that REFERENCE_VERIFICATION_MASTER.csv exists and has exactly 69 valid rows."""
        self.assertTrue(os.path.exists(self.csv_path), f"Missing {self.csv_path}")
        with open(self.csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 69, f"Expected exactly 69 references, found {len(rows)}")

        required_cols = [
            "Ref_ID", "Citation_Key", "Publication_Type", "Verified_Authors",
            "Verified_Title", "Verified_Journal_Or_Publisher", "Verified_Year",
            "DOI_Status", "Authoritative_URL", "Claim_In_Manuscript", "Claim_Support_Status"
        ]
        for col in required_cols:
            self.assertIn(col, rows[0].keys(), f"Missing required column: {col}")

        # Check contiguous IDs 1 to 69
        ids = [int(r["Ref_ID"]) for r in rows]
        self.assertEqual(ids, list(range(1, 70)), "Ref_IDs must be contiguous from 1 to 69")

        # Check non-empty mandatory fields
        for r in rows:
            self.assertTrue(r["Citation_Key"].strip(), f"Empty key for Ref {r['Ref_ID']}")
            self.assertTrue(r["Verified_Authors"].strip(), f"Empty authors for Ref {r['Ref_ID']}")
            self.assertTrue(r["Verified_Title"].strip(), f"Empty title for Ref {r['Ref_ID']}")
            self.assertTrue(r["Verified_Year"].strip(), f"Empty year for Ref {r['Ref_ID']}")
            self.assertTrue(r["Authoritative_URL"].strip(), f"Empty URL for Ref {r['Ref_ID']}")
            self.assertTrue(r["Claim_In_Manuscript"].strip(), f"Empty claim for Ref {r['Ref_ID']}")

    def test_02_references_bib_integrity(self):
        """Verify that references.bib exists and contains 69 valid BibTeX entries."""
        self.assertTrue(os.path.exists(self.bib_path), f"Missing {self.bib_path}")
        with open(self.bib_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Find all @type{key,
        entries = re.findall(r'@(\w+)\s*\{\s*([^,]+),', content)
        self.assertEqual(len(entries), 69, f"Expected 69 BibTeX entries, found {len(entries)}")

        valid_types = {"article", "book", "inproceedings", "techreport", "misc"}
        for t, k in entries:
            self.assertIn(t.lower(), valid_types, f"Invalid BibTeX entry type: @{t} for key {k}")

    def test_03_doi_and_url_validity(self):
        """Verify DOI formats and official repository URLs."""
        with open(self.csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        doi_regex = re.compile(r'^10\.\d{4,9}/[-._;()/:A-Za-z0-9]+$')
        resolved_count = 0

        for r in rows:
            status = r["DOI_Status"]
            doi = r["DOI"].strip()
            url = r["Authoritative_URL"].strip()

            if status == "RESOLVED_VALID":
                self.assertTrue(doi_regex.match(doi), f"Malformed DOI: {doi} in Ref {r['Ref_ID']}")
                self.assertTrue(url.startswith("https://doi.org/") or url.startswith("https://arxiv.org/"),
                                f"Invalid URL for resolved DOI in Ref {r['Ref_ID']}: {url}")
                resolved_count += 1
            else:
                self.assertTrue(url.startswith("http://") or url.startswith("https://"),
                                f"Missing valid HTTP URL in Ref {r['Ref_ID']}: {url}")

        self.assertGreaterEqual(resolved_count, 50, f"Expected at least 50 resolved DOIs, found {resolved_count}")

    def test_04_docx_vancouver_strict_first_appearance_order(self):
        """Verify that HydroRAG_PLOS_ONE_manuscript_v9.docx satisfies strict Vancouver ordering [1]-[69]."""
        self.assertTrue(os.path.exists(self.docx_path), f"Missing {self.docx_path}")
        doc = docx.Document(self.docx_path)

        # Separate body paragraphs from references
        ref_heading_idx = -1
        for i, p in enumerate(doc.paragraphs):
            if re.match(r'^(References|REFERENCES)\b', p.text.strip()):
                ref_heading_idx = i
                break

        self.assertGreater(ref_heading_idx, 0, "References heading not found in DOCX")
        body_paras = doc.paragraphs[:ref_heading_idx]
        ref_paras = doc.paragraphs[ref_heading_idx + 1:]

        # Extract citation numbers in reading order
        first_appearance = []
        seen = set()

        for p in body_paras:
            text = p.text
            # Match bracketed citations e.g. [1], [2, 3], [4-6]
            matches = re.findall(r'\[(\d+(?:[,\s–-]+\d+)*)\]', text)
            for m in matches:
                # Expand ranges e.g. 4-6
                parts = re.split(r'[,;]', m)
                for part in parts:
                    part = part.strip()
                    if '-' in part or '–' in part:
                        subparts = re.split(r'[-–]', part)
                        if len(subparts) == 2 and subparts[0].isdigit() and subparts[1].isdigit():
                            start, end = int(subparts[0]), int(subparts[1])
                            for num in range(start, end + 1):
                                if num <= 69 and num not in seen:
                                    first_appearance.append(num)
                                    seen.add(num)
                    elif part.isdigit():
                        num = int(part)
                        if num <= 69 and num not in seen:
                            first_appearance.append(num)
                            seen.add(num)

        expected_sequence = list(range(1, 70))
        self.assertEqual(first_appearance, expected_sequence,
                         f"DOCX citations first appearance is not strictly [1] to [69]!\nGot: {first_appearance}")
        self.assertEqual(len(ref_paras), 69, f"Expected 69 reference paragraphs in DOCX, got {len(ref_paras)}")

    def test_05_latex_vancouver_strict_first_appearance_order(self):
        """Verify that HydroRAG_PLOS_ONE_manuscript_v9.tex satisfies strict Vancouver ordering [1]-[69]."""
        self.assertTrue(os.path.exists(self.tex_path), f"Missing {self.tex_path}")
        with open(self.tex_path, "r", encoding="utf-8") as f:
            tex_content = f.read()

        parts = tex_content.split(r'\begin{thebibliography}')
        self.assertEqual(len(parts), 2, "Expected exactly one thebibliography environment in tex file")
        body_text = parts[0]
        bib_text = parts[1]

        # Extract bibitem keys in order to get key -> number mapping
        bibitem_keys = re.findall(r'\\bibitem\{([^}]+)\}', bib_text)
        self.assertEqual(len(bibitem_keys), 69, f"Expected 69 bibitems in LaTeX, got {len(bibitem_keys)}")
        key_to_num = {k: i for i, k in enumerate(bibitem_keys, 1)}

        # Extract \cite{...} from body text in order
        cites = re.findall(r'\\cite\{([^}]+)\}', body_text)
        first_appearance = []
        seen = set()

        for c in cites:
            for k in c.split(','):
                k = k.strip()
                if k in key_to_num:
                    num = key_to_num[k]
                    if num not in seen:
                        first_appearance.append(num)
                        seen.add(num)

        expected_sequence = list(range(1, 70))
        self.assertEqual(first_appearance, expected_sequence,
                         f"LaTeX citations first appearance is not strictly [1] to [69]!\nGot: {first_appearance}")

    def test_06_reference_report_and_claim_support(self):
        """Verify that REFERENCE_VERIFICATION_REPORT.md exists and documents all 69 references."""
        self.assertTrue(os.path.exists(self.report_path), f"Missing {self.report_path}")
        with open(self.report_path, "r", encoding="utf-8") as f:
            report_text = f.read()

        for r_num in range(1, 70):
            self.assertIn(f"**[{r_num}]**", report_text, f"Ref [{r_num}] missing from verification report")

        self.assertIn("Vancouver strict order check", report_text)
        self.assertIn("100% Strict Monotonic Vancouver Order", report_text)

if __name__ == "__main__":
    unittest.main()
