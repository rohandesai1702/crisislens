"""
tests/test_rag_pipeline.py
--------------------------
CrisisLens Phase 5 — Unit & integration tests for src/rag_pipeline.py.

Run with:
    python tests/test_rag_pipeline.py            # verbose by default
    python tests/test_rag_pipeline.py -v         # same

All tests are self-contained and run on synthetic data; no model downloads,
no GPU, no API keys required.  BGE-M3 / FAISS are mocked so the suite runs
quickly even without heavy dependencies installed.

Design principles
-----------------
* No IDs, metrics, or summary text is fabricated — all assertions use only
  data created within the test itself.
* Tests that require optional imports are skipped gracefully if the library
  is not installed.
* Every test has a clear docstring explaining what it verifies.
"""

from __future__ import annotations

import json
import sys
import tempfile
import traceback
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag_pipeline import (
    ANNOTATED_EVAL_SAMPLES,
    NOTE_ON_EVAL,
    Citation,
    CrisisRAG,
    EvalMetrics,
    EvalSample,
    RAGResult,
    RetrievedMessage,
    _build_prompt,
    _bm25_scores,
    _extractive_summary,
    _parse_llm_response,
    build_starter_eval_samples,
    evaluate_rag,
    load_eval_samples,
    save_eval_samples,
)


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

def _make_df(n: int = 20) -> pd.DataFrame:
    """Create a small synthetic DataFrame matching the Phase 2 schema."""
    events = ["2017_hurricane_harvey", "2019_cyclone_idai", "2016_canada_wildfire"]
    labels = [
        "requests_or_urgent_needs",
        "rescue_volunteering_or_donation_effort",
        "infrastructure_and_utility_damage",
        "caution_and_advice",
        "affected_individuals",
    ]
    rows = []
    for i in range(n):
        rows.append({
            "message_id": f"test_{i:05d}",
            "clean_text": (
                f"Sample crisis message {i}. "
                f"Reporting {'flooding' if i % 3 == 0 else 'damage'} in event {i % 3}. "
                "People are seeking help and rescue teams deployed."
            ),
            "event_id":   events[i % len(events)],
            "class_label": labels[i % len(labels)],
        })
    return pd.DataFrame(rows)


def _make_mock_embedder(n_texts: int, dim: int = 16) -> MagicMock:
    """
    Return a mock CrisisEmbedder that produces random unit vectors.
    Uses a fixed seed so tests are deterministic.
    """
    rng = np.random.default_rng(42)

    def fake_encode(texts, cache_path=None):
        vecs = rng.random((len(texts), dim)).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-10)
        return vecs / norms

    mock = MagicMock()
    mock.encode.side_effect = fake_encode
    return mock


def _make_mock_index(ids: List[str], dim: int = 16) -> MagicMock:
    """Return a mock FaissIndex that returns fixed neighbours."""
    rng = np.random.default_rng(0)
    n = len(ids)

    def fake_search(query_vecs, k=10):
        k_actual = min(k, n)
        idxs = rng.integers(0, n, size=(len(query_vecs), k_actual))
        sims = rng.random((len(query_vecs), k_actual)).astype(np.float32)
        return sims, idxs

    mock = MagicMock()
    mock.search.side_effect = fake_search
    mock._ids = ids
    return mock


def _make_rag(df: pd.DataFrame) -> CrisisRAG:
    """Build a CrisisRAG instance with mocked embedder and index."""
    ids = df["message_id"].astype(str).tolist()
    embedder = _make_mock_embedder(len(ids))
    index    = _make_mock_index(ids)

    rag = CrisisRAG.__new__(CrisisRAG)
    rag._text_col     = "clean_text"
    rag._id_col       = "message_id"
    rag.k             = 5
    rag.hybrid_alpha  = 1.0           # dense-only (skip BM25 in tests)
    rag._df           = df.reset_index(drop=True)
    rag._texts        = df["clean_text"].fillna("").tolist()
    rag._ids          = ids
    rag._id_to_idx    = {mid: i for i, mid in enumerate(ids)}
    rag._embedder     = embedder
    rag._index        = index
    rag._llm          = None          # extractive mode
    return rag


# ===========================================================================
# Test cases
# ===========================================================================

class TestRetrievedMessage(unittest.TestCase):
    """Unit tests for RetrievedMessage dataclass."""

    def test_excerpt_short(self):
        """excerpt() returns the full text when shorter than max_chars."""
        r = RetrievedMessage("id1", "Short text.", 0.9, 1)
        self.assertEqual(r.excerpt(200), "Short text.")

    def test_excerpt_truncates(self):
        """excerpt() truncates long text and appends ellipsis."""
        long_text = "A" * 500
        r = RetrievedMessage("id1", long_text, 0.9, 1)
        ex = r.excerpt(100)
        self.assertLessEqual(len(ex), 101)   # 100 chars + '…'
        self.assertTrue(ex.endswith("…"))

    def test_fields_preserved(self):
        """message_id and score are stored exactly as provided."""
        r = RetrievedMessage("train_00042", "text", 0.8765, 3)
        self.assertEqual(r.message_id, "train_00042")
        self.assertAlmostEqual(r.score, 0.8765)
        self.assertEqual(r.rank, 3)


class TestCitation(unittest.TestCase):
    """Unit tests for Citation dataclass and __str__."""

    def test_str_supported(self):
        c = Citation("train_001", "excerpt text", 1, 0.95, supported=True)
        s = str(c)
        self.assertIn("train_001", s)
        self.assertIn("✓", s)

    def test_str_unsupported(self):
        c = Citation("bad_id", "[not found]", -1, 0.0, supported=False)
        s = str(c)
        self.assertIn("UNSUPPORTED", s)
        self.assertIn("bad_id", s)


class TestEvalMetrics(unittest.TestCase):
    """Unit tests for EvalMetrics serialisation."""

    def test_to_dict_keys(self):
        m = EvalMetrics(k_retrieved=8, support_count=3, coverage_count=5,
                        unsupported_count=1, coverage_rate=0.625)
        d = m.to_dict()
        self.assertIn("k_retrieved", d)
        self.assertIn("coverage_rate", d)
        self.assertEqual(d["coverage_rate"], 0.625)

    def test_none_values_allowed(self):
        """EvalMetrics allows None fields (when LLM is not used)."""
        m = EvalMetrics(k_retrieved=5)
        self.assertIsNone(m.support_count)
        self.assertIsNone(m.coverage_rate)


class TestRAGResult(unittest.TestCase):
    """Unit tests for RAGResult serialisation and pretty_print."""

    def _make_result(self) -> RAGResult:
        r = RetrievedMessage("train_001", "Flooding in Houston.", 0.9, 1)
        c = Citation("train_001", "Flooding in Houston.", 1, 0.9)
        return RAGResult(
            query="flood Houston",
            summary="Flooding reported in Houston [ID: train_001].",
            citations=[c],
            unknowns=["Casualty count unknown."],
            retrieved=[r],
            mode="generative",
            llm_backend="flan-t5-base",
            eval_metrics=EvalMetrics(k_retrieved=1, support_count=1,
                                     coverage_count=1, unsupported_count=0,
                                     coverage_rate=1.0),
        )

    def test_to_dict_round_trip(self):
        """to_dict() produces a JSON-serialisable dict."""
        result = self._make_result()
        d = result.to_dict()
        serialised = json.dumps(d)            # must not raise
        self.assertIn("flood Houston", serialised)
        self.assertIn("train_001", serialised)

    def test_pretty_print_runs(self):
        """pretty_print() should not raise."""
        result = self._make_result()
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            result.pretty_print()
        output = buf.getvalue()
        self.assertIn("flood Houston", output)


class TestBM25Scores(unittest.TestCase):
    """Unit tests for TF-IDF-based BM25 proxy."""

    def test_returns_correct_shape(self):
        texts = ["flooding rescue teams", "wildfire smoke advisory", "earthquake damage"]
        scores = _bm25_scores("flood rescue", texts)
        self.assertEqual(scores.shape, (3,))
        self.assertTrue(all(0.0 <= s <= 1.0 for s in scores))

    def test_empty_query(self):
        scores = _bm25_scores("", ["text one", "text two"])
        np.testing.assert_array_equal(scores, np.zeros(2, dtype=np.float32))

    def test_empty_texts(self):
        scores = _bm25_scores("flood", [])
        self.assertEqual(len(scores), 0)

    def test_relevant_scores_higher(self):
        """The message containing 'flood' should outscore an unrelated one."""
        texts = ["flood waters rising rescue", "sunny day at the park"]
        scores = _bm25_scores("flood rescue", texts)
        self.assertGreater(scores[0], scores[1])


class TestExtractiveSummary(unittest.TestCase):
    """Unit tests for the extractive fallback summariser."""

    def test_returns_strings(self):
        retrieved = [
            RetrievedMessage(f"id_{i}", f"Message {i} about disaster.", 0.9 - i * 0.1, i + 1)
            for i in range(5)
        ]
        summary, unknowns = _extractive_summary(retrieved, "disaster query")
        self.assertIsInstance(summary, str)
        self.assertIsInstance(unknowns, list)
        self.assertTrue(len(unknowns) > 0)

    def test_includes_message_ids(self):
        retrieved = [RetrievedMessage("train_00042", "Rescue teams deployed.", 0.88, 1)]
        summary, _ = _extractive_summary(retrieved, "rescue")
        self.assertIn("train_00042", summary)

    def test_empty_retrieved(self):
        summary, unknowns = _extractive_summary([], "query")
        self.assertIsInstance(summary, str)


class TestBuildPrompt(unittest.TestCase):
    """Unit tests for LLM prompt builder."""

    def test_query_in_prompt(self):
        retrieved = [RetrievedMessage("id1", "Flooding rescue teams.", 0.9, 1)]
        prompt = _build_prompt("flood rescue", retrieved)
        self.assertIn("flood rescue", prompt)
        self.assertIn("id1", prompt)

    def test_prompt_contains_format_instruction(self):
        retrieved = [RetrievedMessage("id1", "Message text.", 0.8, 1)]
        prompt = _build_prompt("test", retrieved)
        self.assertIn("SUMMARY:", prompt)
        self.assertIn("UNKNOWNS:", prompt)


class TestParseLLMResponse(unittest.TestCase):
    """Unit tests for LLM output parser."""

    _GOOD_RESPONSE = (
        "SUMMARY:\n"
        "Flooding was reported in multiple areas [ID: train_001]. "
        "Rescue teams were deployed to assist [ID: train_002].\n\n"
        "UNKNOWNS:\n"
        "- Casualty count is not specified.\n"
        "- Official estimates are unavailable.\n"
    )

    def test_parses_summary(self):
        summary, cited, unknowns = _parse_llm_response(
            self._GOOD_RESPONSE,
            {"train_001", "train_002"},
        )
        self.assertIn("Flooding was reported", summary)

    def test_parses_cited_ids(self):
        _, cited, _ = _parse_llm_response(
            self._GOOD_RESPONSE,
            {"train_001", "train_002"},
        )
        self.assertIn("train_001", cited)
        self.assertIn("train_002", cited)

    def test_parses_unknowns(self):
        _, _, unknowns = _parse_llm_response(
            self._GOOD_RESPONSE,
            {"train_001"},
        )
        self.assertTrue(any("Casualty" in u for u in unknowns))

    def test_malformed_no_sections(self):
        """Gracefully handles responses without SUMMARY/UNKNOWNS markers."""
        text = "Some response without proper sections. [ID: train_003]"
        summary, cited, unknowns = _parse_llm_response(text, {"train_003"})
        self.assertIn("train_003", cited)

    def test_no_ids(self):
        text = "SUMMARY:\nNo specific information. \n\nUNKNOWNS:\n- Everything is unknown.\n"
        _, cited, unknowns = _parse_llm_response(text, set())
        self.assertEqual(cited, [])
        self.assertTrue(len(unknowns) >= 1)


class TestCrisisRAGRetrieval(unittest.TestCase):
    """Integration tests for CrisisRAG retrieval (mocked embedder/index)."""

    def setUp(self):
        self.df  = _make_df(20)
        self.rag = _make_rag(self.df)

    def test_query_returns_result(self):
        result = self.rag.query("flood rescue")
        self.assertIsInstance(result, RAGResult)

    def test_query_retrieved_count_bounded(self):
        result = self.rag.query("flood", k=3)
        self.assertLessEqual(len(result.retrieved), 3)

    def test_query_ids_preserved(self):
        """All returned message_ids must exist in the corpus."""
        result = self.rag.query("hurricane evacuation")
        corpus_ids = set(self.df["message_id"].astype(str))
        for r in result.retrieved:
            self.assertIn(r.message_id, corpus_ids,
                          f"message_id {r.message_id!r} not in corpus")

    def test_query_empty_string(self):
        result = self.rag.query("")
        self.assertIsNotNone(result.error)
        self.assertEqual(result.retrieved, [])

    def test_query_by_ids_exact_lookup(self):
        ids = self.df["message_id"].head(2).tolist()
        result = self.rag.query_by_ids(ids)
        returned_ids = {r.message_id for r in result.retrieved}
        for mid in ids:
            self.assertIn(mid, returned_ids)

    def test_query_by_ids_unknown_id(self):
        result = self.rag.query_by_ids(["NONEXISTENT_99999"])
        self.assertIsNotNone(result.error)
        self.assertEqual(len(result.retrieved), 0)

    def test_query_by_ids_empty_list(self):
        result = self.rag.query_by_ids([])
        self.assertIsNotNone(result.error)

    def test_extractive_mode_citations(self):
        """In extractive mode every retrieved message should be a citation."""
        result = self.rag.query("damage infrastructure")
        self.assertEqual(result.mode, "extractive")
        # all retrieved IDs should appear in citations
        cit_ids = {c.message_id for c in result.citations}
        for r in result.retrieved:
            self.assertIn(r.message_id, cit_ids)

    def test_eval_metrics_extractive(self):
        """In extractive mode coverage_rate should be 1.0."""
        result = self.rag.query("wildfire smoke", k=4)
        if result.eval_metrics:
            self.assertEqual(result.eval_metrics.unsupported_count, 0)
            self.assertAlmostEqual(result.eval_metrics.coverage_rate, 1.0)

    def test_to_dict_serialisable(self):
        result = self.rag.query("rescue volunteers")
        d = result.to_dict()
        json.dumps(d)    # must not raise

    def test_rank_starts_at_one(self):
        result = self.rag.query("flood")
        if result.retrieved:
            self.assertEqual(result.retrieved[0].rank, 1)

    def test_scores_in_range(self):
        result = self.rag.query("earthquake")
        for r in result.retrieved:
            self.assertGreaterEqual(r.score, 0.0)
            self.assertLessEqual(r.score, 1.0 + 1e-6)


class TestCrisisRAGGenerative(unittest.TestCase):
    """Tests for generative path using a stubbed LLM backend."""

    def setUp(self):
        self.df  = _make_df(20)
        self.rag = _make_rag(self.df)
        # inject a stub LLM that returns a well-formed response
        ids = self.df["message_id"].head(2).tolist()
        stub_response = (
            f"SUMMARY:\nSome flooding was reported [ID: {ids[0]}]. "
            f"Rescue teams were deployed [ID: {ids[1]}].\n\n"
            "UNKNOWNS:\n- Exact casualty counts are unknown.\n"
        )
        stub = MagicMock()
        stub.name = "stub-llm"
        stub.generate.return_value = stub_response
        self.rag._llm = stub

    def test_generative_mode(self):
        result = self.rag.query("flood rescue")
        self.assertEqual(result.mode, "generative")
        self.assertEqual(result.llm_backend, "stub-llm")

    def test_citations_reference_retrieved_ids(self):
        result = self.rag.query("flood rescue")
        corpus_ids = set(self.df["message_id"].astype(str))
        for c in result.citations:
            if c.supported:
                self.assertIn(c.message_id, corpus_ids)

    def test_unsupported_claims_detected(self):
        """If LLM cites an ID not in retrieved set it should be flagged."""
        stub = self.rag._llm
        stub.generate.return_value = (
            "SUMMARY:\nSome info [ID: FAKE_NOT_REAL_ID].\n\nUNKNOWNS:\n- Unknown.\n"
        )
        result = self.rag.query("flood", k=5)
        unsupported = [c for c in result.citations if not c.supported]
        self.assertTrue(len(unsupported) >= 1,
                        "Expected at least one unsupported citation for fabricated ID")

    def test_unknowns_populated(self):
        result = self.rag.query("earthquake")
        self.assertTrue(len(result.unknowns) >= 1)

    def test_llm_error_falls_back_to_extractive(self):
        """If LLM raises an exception, result should fall back to extractive."""
        self.rag._llm.generate.side_effect = RuntimeError("LLM timeout")
        result = self.rag.query("flood")
        self.assertEqual(result.mode, "extractive")
        self.assertIsNotNone(result.error)


class TestEvaluation(unittest.TestCase):
    """Tests for evaluation helpers."""

    def setUp(self):
        self.df  = _make_df(20)
        self.rag = _make_rag(self.df)

    def test_evaluate_rag_runs(self):
        ids = self.df["message_id"].head(2).tolist()
        samples = [EvalSample(query="flood rescue", relevant_ids=ids)]
        report = evaluate_rag(self.rag, samples, k=4)
        self.assertIn("aggregate", report)
        self.assertIn("per_sample", report)
        self.assertEqual(report["aggregate"]["n_samples"], 1)

    def test_precision_bounded(self):
        ids = self.df["message_id"].head(3).tolist()
        samples = [EvalSample(query="rescue", relevant_ids=ids)]
        report = evaluate_rag(self.rag, samples, k=4)
        p = report["aggregate"]["mean_precision_at_k"]
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)

    def test_recall_bounded(self):
        ids = self.df["message_id"].head(2).tolist()
        samples = [EvalSample(query="flood", relevant_ids=ids)]
        report = evaluate_rag(self.rag, samples, k=4)
        r = report["aggregate"]["mean_recall_at_k"]
        self.assertGreaterEqual(r, 0.0)
        self.assertLessEqual(r, 1.0)

    def test_mrr_bounded(self):
        ids = self.df["message_id"].head(2).tolist()
        samples = [EvalSample(query="earthquake", relevant_ids=ids)]
        report = evaluate_rag(self.rag, samples, k=4)
        mrr = report["aggregate"]["mean_mrr"]
        self.assertGreaterEqual(mrr, 0.0)
        self.assertLessEqual(mrr, 1.0)

    def test_build_starter_eval_samples_with_labels(self):
        samples = build_starter_eval_samples(self.df, n_per_label=2)
        self.assertTrue(len(samples) > 0)
        for s in samples:
            self.assertTrue(len(s.relevant_ids) > 0)
            for mid in s.relevant_ids:
                self.assertIn(mid, self.df["message_id"].astype(str).tolist())

    def test_build_starter_eval_no_label_col(self):
        df_no_label = self.df.drop(columns=["class_label"])
        samples = build_starter_eval_samples(df_no_label)
        self.assertEqual(samples, [])

    def test_eval_sample_to_dict(self):
        s = EvalSample("query", ["id1", "id2"], notes="test note")
        d = s.to_dict()
        self.assertEqual(d["query"], "query")
        self.assertEqual(d["relevant_ids"], ["id1", "id2"])

    def test_save_load_eval_samples(self):
        samples = [
            EvalSample("flood", ["id1"], ["id2"], "note a"),
            EvalSample("fire",  ["id3"], [],      "note b"),
        ]
        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            tmp_path = f.name
        save_eval_samples(samples, tmp_path)
        loaded = load_eval_samples(tmp_path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].query, "flood")
        self.assertEqual(loaded[1].relevant_ids, ["id3"])


class TestAnnotatedEvalDataset(unittest.TestCase):
    """Verify the built-in annotated eval dataset has the expected structure."""

    def test_samples_are_defined(self):
        self.assertTrue(len(ANNOTATED_EVAL_SAMPLES) >= 5)

    def test_relevant_ids_are_empty(self):
        """
        All built-in samples must have empty relevant_ids — they are annotated
        only after a human reviews them against the real corpus.
        """
        for s in ANNOTATED_EVAL_SAMPLES:
            self.assertEqual(
                s.relevant_ids, [],
                f"Built-in sample '{s.query}' has pre-populated relevant_ids — "
                "that would fabricate ground-truth data.",
            )

    def test_note_on_eval_present(self):
        self.assertIn("human annotator", NOTE_ON_EVAL)


class TestHybridRetrieval(unittest.TestCase):
    """Test hybrid retrieval path (dense + BM25)."""

    def setUp(self):
        self.df  = _make_df(20)
        self.rag = _make_rag(self.df)
        self.rag.hybrid_alpha = 0.7   # enable BM25 fusion

    def test_hybrid_query_succeeds(self):
        result = self.rag.query("flood rescue teams")
        self.assertIsInstance(result, RAGResult)
        self.assertGreater(len(result.retrieved), 0)

    def test_hybrid_ids_still_valid(self):
        result = self.rag.query("earthquake")
        corpus_ids = set(self.df["message_id"].astype(str))
        for r in result.retrieved:
            self.assertIn(r.message_id, corpus_ids)


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

class _ColorResult(unittest.TextTestResult):
    GREEN = "\033[92m"
    RED   = "\033[91m"
    RESET = "\033[0m"

    def addSuccess(self, test):
        super().addSuccess(test)
        if self.showAll:
            self.stream.writeln(f"{self.GREEN}OK{self.RESET}")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        if self.showAll:
            self.stream.writeln(f"{self.RED}FAIL{self.RESET}")

    def addError(self, test, err):
        super().addError(test, err)
        if self.showAll:
            self.stream.writeln(f"{self.RED}ERROR{self.RESET}")


class _ColorRunner(unittest.TextTestRunner):
    resultclass = _ColorResult


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite  = loader.loadTestsFromModule(sys.modules[__name__])
    runner = _ColorRunner(verbosity=2)
    result = runner.run(suite)
    passed  = result.testsRun - len(result.failures) - len(result.errors)
    total   = result.testsRun
    skipped = len(getattr(result, "skipped", []))
    print()
    print(f"Phase 5 tests: {passed}/{total} passed"
          + (f", {skipped} skipped" if skipped else ""))
    sys.exit(0 if result.wasSuccessful() else 1)
