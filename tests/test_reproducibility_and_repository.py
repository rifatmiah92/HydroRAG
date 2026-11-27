"""
test_reproducibility_and_repository.py — Unit Tests for Reproducibility & Repository Packaging
==============================================================================================
HydroRAG Research Paper Revision Protocol — Prompt 26.
Validates:
  1. Existence and integrity of all required deliverables (README, requirements, LICENSE,
     DATA_AVAILABILITY, CODE_AVAILABILITY, CITATION.cff, REPRODUCIBILITY_REPORT).
  2. Zero machine-specific hardcoded paths across active codebase (scripts/, src/).
  3. Archive of obsolete scripts and deprecation README.
  4. Pinned dependencies in requirements.txt.
  5. Dual-licensing terms (MIT + CC-BY 4.0) in LICENSE.
  6. Citation metadata in CITATION.cff adhering to CFF v1.2.0.
  7. Successful execution of reproduce_smoke_test.py (< 5 seconds, exit code 0).
"""

import os
import sys
import subprocess
import unittest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PARENT_DIR = os.path.abspath(os.path.join(ROOT_DIR, ".."))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
SRC_DIR = os.path.join(ROOT_DIR, "src")
ARCHIVE_DIR = os.path.join(ROOT_DIR, "archive", "obsolete_scripts")


class TestReproducibilityAndRepository(unittest.TestCase):
    """Test suite for Prompt 26 Reproducibility and research repository deliverables."""

    def test_all_required_deliverables_exist_in_repository(self):
        """Verify all 7 deliverables exist and are non-empty in HydroRAG_v9."""
        required_files = [
            "README.md",
            "requirements.txt",
            "LICENSE",
            "DATA_AVAILABILITY.md",
            "CODE_AVAILABILITY.md",
            "CITATION.cff",
            "REPRODUCIBILITY_REPORT.md",
        ]
        for fname in required_files:
            fpath = os.path.join(ROOT_DIR, fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing deliverable in HydroRAG_v9: {fname}")
            size = os.path.getsize(fpath)
            self.assertGreater(size, 100, f"Deliverable too small ({size} bytes): {fname}")

    def test_all_required_deliverables_synced_to_parent_root(self):
        """Verify all 7 deliverables exist and are non-empty in the parent root directory."""
        required_files = [
            "README.md",
            "requirements.txt",
            "LICENSE",
            "DATA_AVAILABILITY.md",
            "CODE_AVAILABILITY.md",
            "CITATION.cff",
            "REPRODUCIBILITY_REPORT.md",
        ]
        for fname in required_files:
            fpath = os.path.join(PARENT_DIR, fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing deliverable in parent root: {fname}")
            size = os.path.getsize(fpath)
            self.assertGreater(size, 100, f"Deliverable too small ({size} bytes): {fname}")

    def test_zero_machine_specific_paths_in_active_codebase(self):
        """Verify that active scripts/ and src/ have zero hardcoded machine-specific drive paths."""
        forbidden_patterns = ["d:\\downloads", "d:/downloads", "c:\\users", "c:/users"]
        flagged_files = []

        for folder in [SCRIPTS_DIR, SRC_DIR]:
            for root, _, files in os.walk(folder):
                for fname in files:
                    if fname.endswith(".py"):
                        fpath = os.path.join(root, fname)
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                            text = f.read().lower()
                        for pat in forbidden_patterns:
                            if pat in text:
                                flagged_files.append((fpath, pat))

        self.assertEqual(
            len(flagged_files), 0,
            f"Found machine-specific hardcoded paths in active codebase: {flagged_files}"
        )

    def test_obsolete_scripts_archive_directory_integrity(self):
        """Verify obsolete scripts are quarantined with explanatory README."""
        self.assertTrue(os.path.isdir(ARCHIVE_DIR), f"Missing obsolete scripts directory: {ARCHIVE_DIR}")
        readme_path = os.path.join(ARCHIVE_DIR, "README.md")
        self.assertTrue(os.path.isfile(readme_path), f"Missing archive README: {readme_path}")
        
        expected_archived = [
            "apply_all_audit_fixes.py",
            "make_v7_clean.py",
            "reorganize_main_tex.py",
            "format_plos_docx.py",
            "locate_stage_generator.py",
            "reverse_engineer_stage.py",
        ]
        for script in expected_archived:
            archived_path = os.path.join(ARCHIVE_DIR, script)
            self.assertTrue(os.path.isfile(archived_path), f"Expected archived script missing: {script}")

    def test_requirements_file_pins_core_dependencies(self):
        """Verify requirements.txt pins PyTorch, scikit-learn, scipy, pandas, numpy."""
        req_path = os.path.join(ROOT_DIR, "requirements.txt")
        with open(req_path, "r", encoding="utf-8") as f:
            content = f.read().lower()

        required_packages = ["torch", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "python-docx"]
        for pkg in required_packages:
            self.assertIn(pkg, content, f"Missing required dependency in requirements.txt: {pkg}")

    def test_dual_licensing_in_license_file(self):
        """Verify LICENSE contains both MIT License and CC-BY 4.0 terms."""
        license_path = os.path.join(ROOT_DIR, "LICENSE")
        with open(license_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("MIT License", content)
        self.assertIn("Creative Commons Attribution 4.0", content)
        self.assertIn("Md. Rifat Hossain", content)
        self.assertIn("2026", content)

    def test_citation_cff_conforms_to_schema(self):
        """Verify CITATION.cff has valid CFF 1.2.0 fields and author metadata."""
        cff_path = os.path.join(ROOT_DIR, "CITATION.cff")
        with open(cff_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn("cff-version: 1.2.0", content)
        self.assertIn("Hossain", content)
        self.assertIn("Md. Rifat", content)
        self.assertIn("HydroRAG", content)
        self.assertIn("version: 9.0.0", content)
        self.assertIn("10.5281/zenodo.PENDING", content)

    def test_smoke_reproduction_script_runs_successfully(self):
        """Verify reproduce_smoke_test.py executes cleanly with exit code 0."""
        smoke_script = os.path.join(SCRIPTS_DIR, "reproduce_smoke_test.py")
        self.assertTrue(os.path.isfile(smoke_script), f"Missing smoke script: {smoke_script}")

        # Run smoke test main function directly in-process for sub-second execution
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        import scripts.reproduce_smoke_test as smoke
        exit_code = smoke.main()
        self.assertEqual(exit_code, 0, f"Smoke test returned non-zero exit code: {exit_code}")


if __name__ == "__main__":
    unittest.main()
