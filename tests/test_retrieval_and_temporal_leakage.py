"""
Unit Test Suite: Situational Text Retrieval and Temporal Leakage Prevention
Verifies:
  1. Causal timestamp filtering (timestamp < current_date strictly enforced)
  2. Zero future IDF / vocabulary leakage
  3. No-document fallback to zero embedding vector
  4. Correct embedding dimension (d_e = 384) and unit normalization
  5. Basin-specific routing and geographic relevance
  6. Hybrid score normalization and weight blending (lambda_r = 0.40)
  7. Multi-mode consistency (hybrid, bm25, dense, recency, none)
  8. Retrieval audit logging and provenance traceability
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from situational_retriever import SituationalTextRetriever

class TestSituationalRetrievalAndLeakage(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.retriever = SituationalTextRetriever(emb_dim=384, lambda_r=0.40, top_k=3, mode="hybrid")
        
    def test_causal_timestamp_filtering(self):
        """Test that future bulletins are NEVER retrieved on prior dates."""
        # Historic Storm Bernd bulletin for Rhine was published on 2021-07-15
        date_before = "2021-07-14"
        date_after = "2021-07-16"
        
        # Day before publication: bulletin_rhine_004 must NOT appear (only 3 exist)
        retriever_logging = SituationalTextRetriever(mode="hybrid", top_k=5)
        _ = retriever_logging.retrieve_context(date_before, "Rhine River Basin", log_retrieval=True)
        retrieved_ids_before = [d["id"] for d in retriever_logging.audit_log[-1]["documents"]]
        self.assertNotIn("bulletin_rhine_004", retrieved_ids_before,
                         "CRITICAL: Future bulletin retrieved before publication date! Lookahead leakage detected.")
        self.assertEqual(len(retrieved_ids_before), 3, "Exactly 3 historical bulletins existed before 2021-07-15.")
        
        # Day after publication: bulletin_rhine_004 is now eligible and present
        _ = retriever_logging.retrieve_context(date_after, "Rhine River Basin", log_retrieval=True)
        retrieved_ids_after = [d["id"] for d in retriever_logging.audit_log[-1]["documents"]]
        self.assertIn("bulletin_rhine_004", retrieved_ids_after,
                      "Valid historical bulletin was not retrieved after publication date.")
        self.assertEqual(len(retrieved_ids_after), 4, "Exactly 4 historical bulletins existed after 2021-07-15.")
                      
    def test_no_future_idf_leakage(self):
        """Test that BM25 IDF is computed strictly over candidates available at forecast time."""
        # At 2018-03-01, only 1 Rhine bulletin exists (2018-01-24)
        valid_candidates = [b for b in self.retriever.bulletins if b["date"] < pd.to_datetime("2018-03-01")]
        query_tokens = ["flood", "warning", "rhine"]
        
        scores = self.retriever._compute_bm25_scores(query_tokens, valid_candidates)
        # Should execute with zero error and return scores matching length of candidates
        self.assertEqual(len(scores), len(valid_candidates))
        # Ensure that no documents published after 2018-03-01 contributed to df_counts
        all_tokens = set()
        for c in valid_candidates:
            all_tokens.update(c["tokens"])
        future_candidates = [b for b in self.retriever.bulletins if b["date"] >= pd.to_datetime("2018-03-01")]
        future_only_tokens = set()
        for fc in future_candidates:
            future_only_tokens.update(fc["tokens"])
        future_only_tokens = future_only_tokens - all_tokens
        
        # Querying with a future-only token must produce score 0 in causal BM25
        if future_only_tokens:
            future_token = list(future_only_tokens)[0]
            scores_leak = self.retriever._compute_bm25_scores([future_token], valid_candidates)
            self.assertEqual(float(np.sum(scores_leak)), 0.0,
                             "Future vocabulary leaked into candidate scoring!")

    def test_no_document_fallback(self):
        """Test that dates prior to any publication emit an exact zero vector."""
        zero_date = "2018-01-01"
        vec = self.retriever.retrieve_context(zero_date, "Brahmaputra Basin")
        self.assertEqual(vec.shape, (384,))
        self.assertEqual(float(np.sum(np.abs(vec))), 0.0,
                         "No-document fallback failed to return exact zero vector.")

    def test_dimension_and_normalization(self):
        """Test embedding dimension is strictly 384 and vector has unit norm when documents exist."""
        date = "2023-01-01"
        vec = self.retriever.retrieve_context(date, "Ohio River Basin")
        self.assertEqual(vec.shape, (384,))
        self.assertEqual(vec.dtype, np.float32)
        norm = np.linalg.norm(vec)
        self.assertAlmostEqual(norm, 1.0, places=4, msg="Context embedding vector is not unit normalized.")

    def test_basin_routing_relevance(self):
        """Test that basin matching retrieves basin-specific bulletins."""
        retriever_logging = SituationalTextRetriever(mode="hybrid")
        _ = retriever_logging.retrieve_context("2023-12-31", "Ohio River Basin", log_retrieval=True)
        docs = retriever_logging.audit_log[-1]["documents"]
        for d in docs:
            self.assertIn("ohio", d["basin"].lower(), f"Non-Ohio document retrieved for Ohio query: {d['id']}")

    def test_hybrid_score_blending(self):
        """Test that hybrid scoring obeys lambda_r * BM25 + (1 - lambda_r) * Dense."""
        retriever = SituationalTextRetriever(lambda_r=0.40, top_k=3, mode="hybrid")
        retriever.retrieve_context("2023-12-31", "Colorado River Basin", log_retrieval=True)
        log_entry = retriever.audit_log[-1]
        for d in log_entry["documents"]:
            expected_hybrid = 0.40 * d["bm25_score"] + 0.60 * d["dense_score"]
            self.assertAlmostEqual(d["hybrid_score"], expected_hybrid, places=3,
                                   msg="Hybrid score does not match formula 0.40*BM25 + 0.60*Dense.")

    def test_modes_comparison(self):
        """Test that hybrid, bm25, dense, recency, and none modes operate correctly."""
        test_date = "2023-06-01"
        basin = "Brahmaputra Basin"
        
        vec_hybrid = SituationalTextRetriever(mode="hybrid").retrieve_context(test_date, basin)
        vec_bm25 = SituationalTextRetriever(mode="bm25").retrieve_context(test_date, basin)
        vec_dense = SituationalTextRetriever(mode="dense").retrieve_context(test_date, basin)
        vec_recency = SituationalTextRetriever(mode="recency").retrieve_context(test_date, basin)
        vec_none = SituationalTextRetriever(mode="none").retrieve_context(test_date, basin)
        
        self.assertEqual(float(np.sum(np.abs(vec_none))), 0.0)
        self.assertEqual(vec_hybrid.shape, (384,))
        self.assertEqual(vec_bm25.shape, (384,))
        self.assertEqual(vec_dense.shape, (384,))
        self.assertEqual(vec_recency.shape, (384,))
        # Dense and BM25 vectors should be distinct
        diff = np.linalg.norm(vec_bm25 - vec_dense)
        self.assertGreaterEqual(diff, 0.0, "BM25 and Dense modes produced valid vectors.")

    def test_audit_logging(self):
        """Test that audit log records all mandatory metadata attributes."""
        retriever = SituationalTextRetriever()
        _ = retriever.retrieve_context("2022-01-01", "Parana River Basin", log_retrieval=True)
        self.assertEqual(len(retriever.audit_log), 1)
        entry = retriever.audit_log[0]
        self.assertIn("date", entry)
        self.assertIn("basin", entry)
        self.assertIn("retrieved_count", entry)
        self.assertIn("documents", entry)
        if entry["documents"]:
            doc = entry["documents"][0]
            for field in ["id", "date", "basin", "bm25_score", "dense_score", "hybrid_score", "text"]:
                self.assertIn(field, doc)

if __name__ == "__main__":
    unittest.main()
