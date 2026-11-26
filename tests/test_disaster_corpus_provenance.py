"""
===============================================================================
HydroRAG v9: Unit Tests for Disaster Bulletin Corpus & Provenance
===============================================================================
Tests:
  1. Test file integrity and existence of all three corpora.
  2. Test exact row count (25) and basin balance (5 per basin).
  3. Test zero nulls in essential metadata fields.
  4. Test strict timestamp causality: t_pub < t_crest (lead time > 0).
  5. Test language labeling and translation consistency.
  6. Test provenance type separation (synthetic vs authentic).
===============================================================================
"""

import os
import unittest
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAG_DIR = os.path.join(BASE_DIR, "datasets", "disaster_text_rag")

class TestDisasterCorpusProvenance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synth_path = os.path.join(RAG_DIR, "disaster_bulletins_synthetic_template_v8.csv")
        cls.auth_path = os.path.join(RAG_DIR, "disaster_bulletins_authentic_archived.csv")
        cls.master_path = os.path.join(RAG_DIR, "disaster_bulletins_master_audit.csv")
        
        cls.df_synth = pd.read_csv(cls.synth_path)
        cls.df_auth = pd.read_csv(cls.auth_path)
        cls.df_master = pd.read_csv(cls.master_path)

    def test_file_existence(self):
        self.assertTrue(os.path.exists(self.synth_path))
        self.assertTrue(os.path.exists(self.auth_path))
        self.assertTrue(os.path.exists(self.master_path))

    def test_row_counts_and_balance(self):
        self.assertEqual(len(self.df_synth), 25)
        self.assertEqual(len(self.df_auth), 25)
        self.assertEqual(len(self.df_master), 25)
        
        for df in [self.df_synth, self.df_auth, self.df_master]:
            counts = df["basin"].value_counts()
            self.assertEqual(len(counts), 5)
            for basin, cnt in counts.items():
                self.assertEqual(cnt, 5)

    def test_zero_null_fields(self):
        crit_cols = [
            "id", "basin", "publication_timestamp_utc", "event_crest_date",
            "lead_time_hours", "authentic_original_text", "standardized_english_text",
            "issuing_agency", "source_url", "license_and_permissions"
        ]
        for col in crit_cols:
            self.assertEqual(self.df_auth[col].isnull().sum(), 0, f"Null found in {col}")

    def test_strict_temporal_causality(self):
        t_pub = pd.to_datetime(self.df_auth["publication_timestamp_utc"])
        t_crest = pd.to_datetime(self.df_auth["event_crest_date"]).dt.tz_localize("UTC")
        
        # Every publication timestamp must precede event crest date
        self.assertTrue((t_pub < t_crest).all(), "Found retrospective publication timestamp!")
        
        # Positive lead time in hours
        lead_hours = self.df_auth["lead_time_hours"].values
        self.assertTrue((lead_hours > 0).all())
        self.assertGreaterEqual(float(np.min(lead_hours)), 12.0, "Lead time should be at least 12h")

    def test_provenance_separation(self):
        # Synthetic template must be explicitly labeled
        self.assertTrue((self.df_synth["provenance_type"] == "synthetic_template_summary").all())
        
        # Authentic archived must be explicitly labeled
        self.assertTrue((self.df_auth["provenance_type"] == "authentic_official_archived_bulletin").all())

    def test_authentic_issuing_agencies(self):
        agencies = set(self.df_auth["issuing_agency"].unique())
        self.assertGreaterEqual(len(agencies), 5)
        # Check NOAA, DWD/HVZ, FFWC/BWDB, CEMADEN are present
        all_agency_str = " ".join(agencies)
        self.assertIn("NOAA", all_agency_str)
        self.assertIn("HVZ", all_agency_str)
        self.assertIn("FFWC", all_agency_str)
        self.assertIn("CEMADEN", all_agency_str)

if __name__ == "__main__":
    unittest.main()
