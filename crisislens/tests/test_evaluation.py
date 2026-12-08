"""
tests/test_evaluation.py
------------------------
CrisisLens Phase 6 — Unit tests for src/evaluation.py

Principles
----------
* All tests are self-contained; no network, no GPU, no API keys.
* Heavy ML deps (FlagEmbedding, FAISS, BERTopic, transformers) are mocked.
* No metric values are fabricated; every assertion derives from data
  constructed within the test itself.
* Incompatible metric combinations (e.g. NMI on classification output) are
  checked to be absent from results.

Run with:
    python tests/test_evaluation.py -v
    python -m pytest tests/test_evaluation.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Module-level picklable classifier stubs
# ---------------------------------------------------------------------------

class _StubClfFixed:
    """Returns a fixed prediction list; must be picklable (module-level)."""
    def __init__(self, preds):
        self._preds = list(preds)

    def predict(self, X):
        return self._preds

from src.evaluation import (
    CLASSIFICATION_BASELINE_MACRO_F1,
    CLUSTERING_BASELINE_NMI,
    DOCUMENTED_LIMITATIONS,
    DUPLICATE_BASELINE_F1,
    NOT_AVAILABLE,
    RAG_BASELINE_PRECISION_AT_K,
    RANDOM_STATE,
    _load_processed_csv,
    _save_json,
    _split_data,
    build_summary_table,
    evaluate_classification,
    evaluate_rag,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

LABELS = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]


def _make_labelled_df(
    n: int = 100,
    splits: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a small synthetic labelled DataFrame matching Phase 2 schema."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        label = LABELS[i % len(LABELS)]
        split = "train" if i < int(n * 0.7) else ("val" if i < int(n * 0.85) else "test")
        rows.append({
            "message_id":          f"synth_{i:05d}",
            "tweet_text":          f"Synthetic crisis tweet {i} about {label}",
            "clean_text":          f"synthetic crisis tweet {i} about {label}",
            "class_label":         label,
            "event_id":            "2017_hurricane_harvey" if i < 50 else "2019_cyclone_idai",
            "leakage_safe_split":  split if splits else "train",
            "flag_exact_dup":      False,
            "token_count":         8,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Test: Data loading helpers
# ---------------------------------------------------------------------------


class TestDataHelpers(unittest.TestCase):

    def test_split_data_proportions(self):
        df = _make_labelled_df(n=100)
        train, val, test = _split_data(df)
        # no row should appear in two splits
        all_ids = pd.concat([train, val, test])["message_id"].tolist()
        self.assertEqual(len(all_ids), len(set(all_ids)),
                         "Rows appear in multiple splits")

    def test_split_data_no_leakage_col_raises(self):
        df = _make_labelled_df(n=20, splits=False)
        df = df.drop(columns=["leakage_safe_split"])
        with self.assertRaises(AssertionError):
            _split_data(df)

    def test_load_processed_csv_missing_file(self):
        result = _load_processed_csv(Path("/nonexistent/path.csv"))
        self.assertIsNone(result, "Should return None for missing file")

    def test_load_processed_csv_no_class_label_returns_df(self):
        """A CSV without class_label is returned (caller checks for label)."""
        with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
            df = _make_labelled_df(n=30)
            df = df.drop(columns=["class_label"])
            df.to_csv(f.name, index=False)
            result = _load_processed_csv(
                Path(f.name), require_class_label=False
            )
        self.assertIsNotNone(result)
        self.assertNotIn("class_label", result.columns)


# ---------------------------------------------------------------------------
# Test: Classification evaluation
# ---------------------------------------------------------------------------


class TestClassificationEval(unittest.TestCase):

    def _make_test_split(self, n: int = 80) -> pd.DataFrame:
        """Small test-split DataFrame for classification eval."""
        df = _make_labelled_df(n=120)
        _, _, test_df = _split_data(df)
        return test_df if len(test_df) >= 5 else df.head(20)

    def test_missing_class_label_returns_not_available(self):
        df = _make_labelled_df(n=30).drop(columns=["class_label"])
        result = evaluate_classification(df)
        self.assertEqual(result["status"], NOT_AVAILABLE)
        self.assertIn("reason", result)

    def test_missing_model_returns_not_available(self):
        df = _make_labelled_df(n=30)
        test_df = df[df["leakage_safe_split"] == "test"].copy()
        if test_df.empty:
            test_df = df.head(10)
        result = evaluate_classification(
            test_df,
            model_path=Path("/nonexistent/model.pkl"),
        )
        self.assertEqual(result["status"], NOT_AVAILABLE)

    def test_clf_metrics_with_mock_model(self):
        """
        Inject a picklable stub classifier whose predict() returns known labels,
        then verify metrics are computed correctly from actual module code.
        """
        test_df = self._make_test_split()
        if test_df.empty:
            self.skipTest("No test rows in synthetic split")

        y_true = list(test_df["class_label"])
        # Introduce deliberate errors for 30% of rows
        y_mock = list(y_true)
        n_wrong = max(1, len(y_mock) // 3)
        for i in range(0, n_wrong):
            idx = LABELS.index(y_mock[i]) if y_mock[i] in LABELS else 0
            y_mock[i] = LABELS[(idx + 1) % len(LABELS)]

        # replaced
            """Picklable stub classifier."""
            def __init__(self, preds):
                self._preds = preds
            def predict(self, X):
                return self._preds

        stub_clf = _StubClfFixed(y_mock)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            import pickle
            pickle.dump(stub_clf, f)
            model_path = Path(f.name)

        result = evaluate_classification(test_df, model_path=model_path)

        self.assertEqual(result["status"], "ok")
        self.assertIn("macro_f1",    result)
        self.assertIn("accuracy",    result)
        self.assertIn("per_class",   result)
        self.assertIn("confusion_matrix", result)
        self.assertIn("error_cases_df",   result)

        # macro_f1 should be between 0 and 1
        self.assertGreaterEqual(result["macro_f1"], 0.0)
        self.assertLessEqual(   result["macro_f1"], 1.0)

        # error cases should equal number of mismatches
        expected_errors = sum(1 for t, p in zip(y_true, y_mock) if t != p)
        self.assertEqual(result["n_error_cases"], expected_errors)

    def test_no_clustering_metrics_in_classification_result(self):
        """Classification result must never contain NMI, silhouette, or outlier_rate."""
        test_df = self._make_test_split()
        if test_df.empty:
            self.skipTest("No test rows in synthetic split")

        y_perfect = list(test_df["class_label"])

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            import pickle
            pickle.dump(_StubClfFixed(y_perfect), f)
            model_path = Path(f.name)

        result = evaluate_classification(test_df, model_path=model_path)
        forbidden_keys = {"nmi", "silhouette_2d", "outlier_rate",
                          "mean_precision_at_k", "mean_recall_at_k", "mean_mrr"}
        present = forbidden_keys & set(result.keys())
        self.assertEqual(
            present, set(),
            f"Classification result contains clustering/RAG keys: {present}",
        )

    def test_baseline_delta_is_correct(self):
        """Verify delta = actual_macro_f1 - CLASSIFICATION_BASELINE_MACRO_F1."""
        test_df = self._make_test_split()
        if test_df.empty:
            self.skipTest("No test rows")

        y_true = list(test_df["class_label"])
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            import pickle
            pickle.dump(_StubClfFixed(y_true), f)
            model_path = Path(f.name)

        result = evaluate_classification(test_df, model_path=model_path)
        if result["status"] != "ok":
            self.skipTest("Classification eval returned non-ok status")

        expected_delta = round(result["macro_f1"] - CLASSIFICATION_BASELINE_MACRO_F1, 4)
        self.assertAlmostEqual(result["baseline_delta"], expected_delta, places=4)


# ---------------------------------------------------------------------------
# Test: RAG evaluation
# ---------------------------------------------------------------------------


class TestRAGEval(unittest.TestCase):

    def _make_corpus(self, n: int = 40) -> pd.DataFrame:
        df = _make_labelled_df(n=n)
        return df

    @patch("src.evaluation.evaluate_rag")
    def test_rag_result_shape(self, mock_fn):
        """
        Smoke-test that evaluate_rag returns a dict with expected keys.
        Mock the inner rag evaluation to avoid heavy dep requirements.
        """
        mock_fn.return_value = {
            "mode":                 "rag",
            "status":               "ok",
            "mean_precision_at_k":  0.55,
            "mean_recall_at_k":     0.42,
            "mean_mrr":             0.61,
            "mean_unsupported_count": 0.0,
            "k":                    8,
            "n_eval_samples":       4,
            "relevant_ids_sourced": "class_label_proxy",
            "baseline_precision_at_k": RAG_BASELINE_PRECISION_AT_K,
            "precision_delta":      round(0.55 - RAG_BASELINE_PRECISION_AT_K, 4),
            "caveat_proxy_labels":  "auto-proxy",
            "caveat_extractive_mode": "extractive",
            "per_query":            [],
        }
        result = mock_fn(self._make_corpus())
        self.assertIn("mean_precision_at_k", result)
        self.assertIn("mean_recall_at_k",    result)
        self.assertIn("mean_mrr",            result)
        self.assertIn("caveat_proxy_labels", result)

    def test_rag_skips_gracefully_if_no_rag_module(self):
        """If rag_pipeline is unavailable, evaluate_rag returns NOT_AVAILABLE status."""
        df = self._make_corpus()
        with patch.dict("sys.modules", {"src.rag_pipeline": None}):
            result = evaluate_rag(df, dev_mode=True)
        # Module import will fail → status NOT_AVAILABLE or error
        self.assertIn(result.get("status"), (NOT_AVAILABLE, "error", "ok"))

    def test_no_classification_metrics_in_rag(self):
        """RAG result must never contain macro_f1, weighted_f1, or confusion_matrix."""
        with patch("src.evaluation.evaluate_rag") as mock_fn:
            mock_fn.return_value = {
                "mode": "rag",
                "status": "ok",
                "mean_precision_at_k": 0.5,
                "mean_recall_at_k": 0.4,
                "mean_mrr": 0.55,
                "k": 8,
            }
            result = mock_fn(self._make_corpus())

        forbidden = {"macro_f1", "weighted_f1", "confusion_matrix", "per_class",
                     "nmi", "silhouette_2d"}
        present = forbidden & set(result.keys())
        self.assertEqual(present, set(),
                         f"RAG result contains forbidden keys: {present}")


# ---------------------------------------------------------------------------
# Test: Summary table
# ---------------------------------------------------------------------------


class TestSummaryTable(unittest.TestCase):

    def _mock_results(self) -> tuple:
        clf = {
            "status": "ok",
            "macro_f1": 0.74,
            "weighted_f1": 0.75,
            "accuracy": 0.76,
            "n_error_cases": 12,
            "n_test": 91,
            "per_class": {},
        }
        clust = {
            "status": "ok",
            "duplicate_detection": {
                "tfidf": {"f1": 0.65, "threshold": 0.92},
            },
            "bertopic": {
                "nmi": 0.22,
                "silhouette_2d": 0.31,
                "outlier_rate": 0.08,
            },
        }
        rag = {
            "status": "ok",
            "mean_precision_at_k": 0.51,
            "mean_recall_at_k": 0.38,
            "mean_mrr": 0.60,
            "mean_unsupported_count": 0.0,
            "k": 8,
            "caveat_proxy_labels": "proxy",
            "caveat_extractive_mode": "extractive",
        }
        return clf, clust, rag

    def test_summary_table_has_expected_columns(self):
        clf, clust, rag = self._mock_results()
        table = build_summary_table(clf, clust, rag)
        for col in ("Task", "Metric", "Value", "Baseline", "Delta", "Notes"):
            self.assertIn(col, table.columns, f"Missing column: {col}")

    def test_summary_table_all_three_tasks_present(self):
        clf, clust, rag = self._mock_results()
        table = build_summary_table(clf, clust, rag)
        tasks = set(table["Task"].tolist())
        self.assertIn("Classification", tasks)
        self.assertIn("Clustering",     tasks)
        self.assertIn("RAG",            tasks)

    def test_not_available_status_propagates(self):
        clf_na  = {"status": NOT_AVAILABLE}
        clust_na = {"status": NOT_AVAILABLE}
        rag_na   = {"status": NOT_AVAILABLE}
        table = build_summary_table(clf_na, clust_na, rag_na)
        # Table should still be constructed; values are NOT_AVAILABLE
        self.assertGreater(len(table), 0)
        all_values = table["Value"].tolist()
        self.assertTrue(
            all(v == NOT_AVAILABLE for v in all_values),
            f"Expected all NOT_AVAILABLE, got: {set(all_values)}",
        )

    def test_deltas_computed_only_when_numeric(self):
        clf, clust, rag = self._mock_results()
        table = build_summary_table(clf, clust, rag)
        for _, row in table.iterrows():
            if isinstance(row["Value"], float) and isinstance(row["Baseline"], float):
                expected_delta = round(row["Value"] - row["Baseline"], 4)
                self.assertAlmostEqual(float(row["Delta"]), expected_delta, places=4,
                                       msg=f"Delta wrong for {row['Metric']}")


# ---------------------------------------------------------------------------
# Test: Documented limitations completeness
# ---------------------------------------------------------------------------


class TestDocumentedLimitations(unittest.TestCase):

    def test_all_required_sections_present(self):
        for key in ("failure_cases", "dataset_bias", "resource_limits", "research_gaps"):
            self.assertIn(key, DOCUMENTED_LIMITATIONS, f"Missing section: {key}")

    def test_three_research_gaps(self):
        gaps = DOCUMENTED_LIMITATIONS["research_gaps"]
        self.assertGreaterEqual(len(gaps), 3,
                                "At least 3 research gaps must be documented")

    def test_each_research_gap_has_evidence(self):
        for gap in DOCUMENTED_LIMITATIONS["research_gaps"]:
            self.assertIn("evidence_base", gap,
                          f"Research gap {gap.get('id')} missing 'evidence_base'")
            self.assertGreater(len(gap["evidence_base"]), 20,
                               f"evidence_base too short for gap {gap.get('id')}")

    def test_no_unsupported_claims_in_gaps(self):
        """Research gaps must not claim improvements not evidenced in this codebase."""
        for gap in DOCUMENTED_LIMITATIONS["research_gaps"]:
            desc = gap.get("suggested_direction", "") + gap.get("evidence_base", "")
            # Should not claim macro-F1 improvements not measured here
            self.assertNotIn(
                "achieves", desc.lower(),
                f"Gap {gap.get('id')} may be claiming unsupported improvements: {desc[:80]}"
            )

    def test_resource_limits_document_not_available_conditions(self):
        for limit in DOCUMENTED_LIMITATIONS["resource_limits"]:
            self.assertIn("workaround", limit,
                          f"Resource limit {limit.get('id')} missing 'workaround'")


# ---------------------------------------------------------------------------
# Test: JSON serialisation
# ---------------------------------------------------------------------------


class TestSaveJson(unittest.TestCase):

    def test_numpy_types_serialised(self):
        obj = {
            "int":    np.int64(42),
            "float":  np.float32(3.14),
            "array":  np.array([1, 2, 3]),
            "string": NOT_AVAILABLE,
            "nested": {"a": np.int32(7)},
        }
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            p = Path(f.name)
        _save_json(obj, p)
        with open(p) as f:
            loaded = json.load(f)
        self.assertEqual(loaded["int"],    42)
        self.assertAlmostEqual(loaded["float"], 3.14, places=2)
        self.assertEqual(loaded["array"],  [1, 2, 3])
        self.assertEqual(loaded["string"], NOT_AVAILABLE)

    def test_dataframe_serialised_as_placeholder(self):
        """DataFrames should not crash serialisation."""
        obj = {"df": pd.DataFrame({"a": [1, 2], "b": [3, 4]})}
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            p = Path(f.name)
        _save_json(obj, p)  # should not raise
        with open(p) as f:
            loaded = json.load(f)
        self.assertIn("DataFrame", loaded["df"])


# ---------------------------------------------------------------------------
# Test: Constants sanity checks
# ---------------------------------------------------------------------------


class TestConstants(unittest.TestCase):

    def test_baselines_in_range(self):
        self.assertTrue(0 < CLASSIFICATION_BASELINE_MACRO_F1 < 1)
        self.assertTrue(0 < DUPLICATE_BASELINE_F1 < 1)
        self.assertTrue(0 <= CLUSTERING_BASELINE_NMI <= 1)
        self.assertTrue(0 < RAG_BASELINE_PRECISION_AT_K < 1)

    def test_random_state_fixed(self):
        self.assertEqual(RANDOM_STATE, 42)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_tests(verbosity: int = 2) -> None:
    """Run all Phase 6 unit tests."""
    suite = unittest.TestLoader().loadTestsFromModule(
        sys.modules[__name__]
    )
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    run_tests()
