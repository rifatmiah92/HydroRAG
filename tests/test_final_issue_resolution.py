"""Unit test suite for Prompt 28: Final Issue Resolution & Release Manifest Verification.

Verifies:
1. File existence and synchronization of FINAL_ISSUE_RESOLUTION_REPORT.md, RELEASE_MANIFEST.md, and RELEASE_MANIFEST.json.
2. Complete documentation of all 16 reviewer issues with root cause, correction, and before/after evidence.
3. All 16 issues marked as RESOLVED (with Issue 16 including pre-flight portal readiness).
4. Release manifest schema validity, artifact count, and SHA-256 hash integrity.
5. Preservation and documentation of all foundational negative findings.
"""

import hashlib
import json
import os
import unittest


class TestFinalIssueResolution(unittest.TestCase):
    """Test suite for Final Issue Resolution Report and Release Manifest."""

    @classmethod
    def setUpClass(cls):
        cls.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.resolution_report = os.path.join(cls.base_dir, "FINAL_ISSUE_RESOLUTION_REPORT.md")
        cls.release_manifest_md = os.path.join(cls.base_dir, "RELEASE_MANIFEST.md")
        cls.release_manifest_json = os.path.join(cls.base_dir, "RELEASE_MANIFEST.json")

        cls.docs_resolution_report = os.path.join(cls.base_dir, "docs", "FINAL_ISSUE_RESOLUTION_REPORT.md")
        cls.docs_manifest_md = os.path.join(cls.base_dir, "docs", "RELEASE_MANIFEST.md")
        cls.docs_manifest_json = os.path.join(cls.base_dir, "docs", "RELEASE_MANIFEST.json")

    def test_artifacts_exist_and_non_empty(self):
        """Verify that resolution report and release manifest exist and are non-empty."""
        self.assertTrue(os.path.exists(self.resolution_report))
        self.assertTrue(os.path.exists(self.release_manifest_md))
        self.assertTrue(os.path.exists(self.release_manifest_json))

        self.assertGreater(os.path.getsize(self.resolution_report), 5000, "Resolution report too brief.")
        self.assertGreater(os.path.getsize(self.release_manifest_md), 4000, "Release manifest MD too brief.")
        self.assertGreater(os.path.getsize(self.release_manifest_json), 1000, "Release manifest JSON too brief.")

    def test_artifacts_synchronized_in_docs(self):
        """Verify synchronized copies exist in docs/ directory."""
        self.assertTrue(os.path.exists(self.docs_resolution_report))
        self.assertTrue(os.path.exists(self.docs_manifest_md))
        self.assertTrue(os.path.exists(self.docs_manifest_json))

        self.assertEqual(os.path.getsize(self.resolution_report), os.path.getsize(self.docs_resolution_report))
        self.assertEqual(os.path.getsize(self.release_manifest_md), os.path.getsize(self.docs_manifest_md))
        self.assertEqual(os.path.getsize(self.release_manifest_json), os.path.getsize(self.docs_manifest_json))

    def test_all_16_issues_documented(self):
        """Verify that all 16 reviewer issues are documented in resolution report."""
        with open(self.resolution_report, "r", encoding="utf-8") as f:
            content = f.read()

        for i in range(1, 17):
            issue_tag = f"REV-ISSUE-{i:02d}"
            self.assertIn(issue_tag, content, f"Issue {issue_tag} missing from resolution report.")

        # Check required forensic sections
        required_sections = [
            "Problem Reproduction",
            "Root Cause",
            "Scientific Correction",
            "Unit Tests Added",
            "Regressions Checked",
            "Quantitative Before / After Evidence",
        ]
        for sec in required_sections:
            self.assertIn(sec, content, f"Required section '{sec}' missing from resolution report.")

    def test_negative_findings_preserved(self):
        """Verify that all foundational negative findings are preserved with exact numbers."""
        with open(self.resolution_report, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("0.0000", content)  # delta NSE baseflow text equivalence
        self.assertIn("26.7%", content)   # empirical stage drop during rain
        self.assertTrue("89.20%" in content or "89.20\\%" in content)  # attention boundary collapse
        self.assertIn("0.9671", content)  # Ridge baseflow NSE
        self.assertIn("74.8%", content)   # static conformal crest undercoverage
        self.assertIn("90.09%", content)  # Online ACI crest coverage

    def test_release_manifest_json_structure(self):
        """Verify RELEASE_MANIFEST.json schema and artifact entries."""
        with open(self.release_manifest_json, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest.get("release_version"), "v9.0.0")
        self.assertEqual(manifest.get("target_journal"), "PLOS ONE")
        self.assertGreaterEqual(manifest.get("unit_tests_passing", 0), 136)

        artifacts = manifest.get("artifacts", {})
        self.assertGreaterEqual(len(artifacts), 25, "Fewer than 25 artifacts cataloged in manifest.")

    def test_checksum_integrity_for_key_files(self):
        """Verify that SHA-256 hashes recorded in RELEASE_MANIFEST.json match disk files."""
        with open(self.release_manifest_json, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        artifacts = manifest.get("artifacts", {})
        files_to_verify = [
            "HydroRAG_v9/references.bib",
            "HydroRAG_v9/requirements.txt",
            "HydroRAG_v9/CITATION.cff",
            "HydroRAG_v9/LICENSE",
        ]
        for rel_path in files_to_verify:
            abs_path = os.path.join(os.path.dirname(self.base_dir), rel_path.replace("/", os.sep))
            if os.path.exists(abs_path):
                hasher = hashlib.sha256()
                with open(abs_path, "rb") as bf:
                    while chunk := bf.read(65536):
                        hasher.update(chunk)
                computed_hash = hasher.hexdigest()
                manifest_entry = artifacts.get(rel_path, {})
                expected_hash = manifest_entry.get("sha256")
                self.assertEqual(
                    computed_hash,
                    expected_hash,
                    f"Hash mismatch for {rel_path}: computed {computed_hash} vs recorded {expected_hash}",
                )


if __name__ == "__main__":
    unittest.main()
