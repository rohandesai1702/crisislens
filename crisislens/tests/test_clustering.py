"""
tests/test_clustering.py
------------------------
CrisisLens Phase 4 unit tests.

Tests run without network access, GPU, or heavy ML libraries.
All BGE-M3 / FAISS / BERTopic calls are patched with lightweight stubs.

Run:
    python -m pytest tests/test_clustering.py -v
    python tests/run_tests_v4.py            # no pytest required
"""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Lightweight stubs (no heavy deps required for tests)
# ---------------------------------------------------------------------------

def _make_random_vecs(n: int, dim: int = 32, seed: int = 0) -> np.ndarray:
    """Return L2-normalised random float32 vectors (small dim for speed)."""
    rng = np.random.RandomState(seed)
    v   = rng.randn(n, dim).astype(np.float32)
    v  /= np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-10)
    return v


def _make_df(n: int = 40, add_labels: bool = True, seed: int = 42) -> pd.DataFrame:
    """Synthetic DataFrame mimicking Phase-2 schema."""
    rng  = np.random.RandomState(seed)
    cats = [
        "caution_and_advice", "injured_or_dead_people",
        "rescue_volunteering_or_donation_effort", "sympathy_and_support",
        "not_humanitarian",
    ]
    texts = [
        "Rescue teams deployed to flood zone near bridge",
        "Hospital overwhelmed with injured patients earthquake",
        "Volunteers distributing food water to survivors",
        "Thoughts and prayers for victims of the storm",
        "Celebrity tweets unrelated to the disaster",
    ]
    rows = []
    for i in range(n):
        rows.append({
            "message_id":         f"train_{i:06d}",
            "tweet_text":         texts[i % len(texts)] + f" ({i})",
            "clean_text":         texts[i % len(texts)] + f" {i}",
            "event_id":           "2017_hurricane_harvey",
            "leakage_safe_split": "train" if i < 30 else "val",
            "class_label":        cats[i % len(cats)] if add_labels else None,
        })
    # Add a few exact-text duplicates for ground-truth positive set
    for i in range(3):
        rows.append({
            "message_id":         f"dup_{i:06d}",
            "tweet_text":         texts[0],
            "clean_text":         texts[0],
            "event_id":           "2017_hurricane_harvey",
            "leakage_safe_split": "train",
            "class_label":        cats[0] if add_labels else None,
        })
    df = pd.DataFrame(rows)
    if not add_labels:
        df = df.drop(columns=["class_label"])
    return df


# ---------------------------------------------------------------------------
# CrisisEmbedder tests (model is patched; we test the wrapping logic)
# ---------------------------------------------------------------------------

class TestCrisisEmbedder:

    def _make_embedder_with_stub(self, dim: int = 32):
        from src.clustering import CrisisEmbedder
        embedder = CrisisEmbedder.__new__(CrisisEmbedder)
        embedder.model_name = "BAAI/bge-m3"
        embedder.batch_size = 8
        embedder.use_fp16   = False
        embedder.device     = "cpu"
        embedder._model     = None

        # Patch _load_model and _encode_batched
        def _fake_load():
            embedder._backend = "stub"
        def _fake_encode(texts, show_progress=True):
            return _make_random_vecs(len(texts), dim)

        embedder._load_model    = _fake_load
        embedder._encode_batched = _fake_encode
        return embedder

    def test_encode_returns_correct_shape(self):
        from src.clustering import CrisisEmbedder
        embedder = self._make_embedder_with_stub(dim=32)
        texts = ["hello world", "earthquake flood relief", "rescue teams"]
        vecs  = embedder.encode(texts)
        assert vecs.shape == (3, 32)
        assert vecs.dtype == np.float32

    def test_encode_l2_normalised(self):
        from src.clustering import CrisisEmbedder
        embedder = self._make_embedder_with_stub(dim=32)
        texts = [f"text {i}" for i in range(10)]
        vecs  = embedder.encode(texts)
        norms = np.linalg.norm(vecs, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_encode_uses_cache(self, tmp_path):
        from src.clustering import CrisisEmbedder
        embedder = self._make_embedder_with_stub(dim=32)
        texts = ["flood rescue", "earthquake survivors"]
        cache = tmp_path / "test_cache.npy"

        # First call → creates cache
        vecs1 = embedder.encode(texts, cache_path=cache)
        assert cache.exists()

        # Patch _encode_batched to raise if called again
        def _should_not_call(*a, **kw):
            raise AssertionError("_encode_batched called when cache should be used")
        embedder._encode_batched = _should_not_call

        # Second call → loads from cache
        vecs2 = embedder.encode(texts, cache_path=cache)
        np.testing.assert_array_equal(vecs1, vecs2)

    def test_cache_shape_mismatch_reencodes(self, tmp_path):
        """If cache has wrong row count, it should re-encode without crashing."""
        from src.clustering import CrisisEmbedder
        embedder = self._make_embedder_with_stub(dim=32)
        cache = tmp_path / "stale_cache.npy"
        np.save(cache, _make_random_vecs(5, 32))  # stale: 5 rows

        texts  = [f"text {i}" for i in range(10)]
        vecs   = embedder.encode(texts, cache_path=cache)
        assert vecs.shape[0] == 10  # fresh encode

    def test_memory_estimate(self):
        from src.clustering import CrisisEmbedder
        est = CrisisEmbedder().memory_estimate_mb(n_texts=2000, dim=1024)
        # 2000 × 1024 × 4 bytes = 8 192 000 bytes ≈ 7.8 MB
        assert 7 < est < 9


# ---------------------------------------------------------------------------
# FaissIndex tests (faiss-cpu must be installed; skip otherwise)
# ---------------------------------------------------------------------------

try:
    import faiss as _faiss_check
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
class TestFaissIndex:

    def test_build_and_search(self):
        from src.clustering import FaissIndex
        vecs = _make_random_vecs(50, 32)
        ids  = [f"msg_{i:03d}" for i in range(50)]
        idx  = FaissIndex.build(vecs, message_ids=ids)

        sims, positions = idx.search(vecs[:5], k=3)
        assert sims.shape == (5, 3)
        assert positions.shape == (5, 3)
        # Self should be rank-0 with similarity ≈ 1.0
        np.testing.assert_allclose(sims[:, 0], 1.0, atol=1e-5)

    def test_get_id_roundtrip(self):
        from src.clustering import FaissIndex
        vecs = _make_random_vecs(10, 32)
        ids  = [f"id_{i}" for i in range(10)]
        idx  = FaissIndex.build(vecs, message_ids=ids)
        for i, mid in enumerate(ids):
            assert idx.get_id(i) == mid

    def test_all_pairs_above_threshold_upper_triangle(self):
        """Verify no (a,b)/(b,a) duplicates and no self-pairs."""
        from src.clustering import FaissIndex
        vecs = _make_random_vecs(20, 32)
        ids  = [f"m_{i}" for i in range(20)]
        idx  = FaissIndex.build(vecs, message_ids=ids)
        pairs = idx.all_pairs_above_threshold(vecs, threshold=0.0, k=20)
        pair_set = set()
        for id_a, id_b, _ in pairs:
            assert id_a != id_b, "Self-pair detected"
            key = (min(id_a, id_b), max(id_a, id_b))
            assert key not in pair_set, f"Duplicate pair: {key}"
            pair_set.add(key)

    def test_threshold_filters_pairs(self):
        from src.clustering import FaissIndex
        vecs = _make_random_vecs(20, 32)
        idx  = FaissIndex.build(vecs)
        pairs_low  = idx.all_pairs_above_threshold(vecs, threshold=0.0,  k=20)
        pairs_high = idx.all_pairs_above_threshold(vecs, threshold=0.99, k=20)
        assert len(pairs_low) >= len(pairs_high)
        for _, _, sim in pairs_high:
            assert sim >= 0.99

    def test_ids_preserved(self):
        """message_ids must not be modified by FaissIndex."""
        from src.clustering import FaissIndex
        original_ids = ["train_000001", "test_000002", "val_000003"]
        vecs = _make_random_vecs(3, 32)
        idx  = FaissIndex.build(vecs, message_ids=original_ids)
        for i, mid in enumerate(original_ids):
            assert idx.get_id(i) == mid, f"ID modified at position {i}"


# ---------------------------------------------------------------------------
# Duplicate detection helpers
# ---------------------------------------------------------------------------

class TestDuplicateHelpers:

    def test_build_positive_set_finds_exact_text_duplicates(self):
        from src.clustering import _build_positive_set
        df = pd.DataFrame({
            "message_id": ["a", "b", "c", "d"],
            "clean_text": ["hello world", "hello world", "different text", "hello world"],
        })
        pos = _build_positive_set(df)
        # (a,b), (a,d), (b,d) — 3 positive pairs
        assert len(pos) == 3
        assert ("a", "b") in pos or ("b", "a") in pos

    def test_build_positive_set_no_dups(self):
        from src.clustering import _build_positive_set
        df = pd.DataFrame({
            "message_id": ["a", "b", "c"],
            "clean_text": ["text one", "text two", "text three"],
        })
        pos = _build_positive_set(df)
        assert len(pos) == 0

    def test_eval_pairs_perfect_recall(self):
        from src.clustering import _eval_pairs
        gt = {("a", "b"), ("c", "d")}
        pairs = [("a", "b", 0.95), ("c", "d", 0.97)]
        m = _eval_pairs(pairs, gt, threshold=0.90)
        assert m["recall"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)

    def test_eval_pairs_no_predictions(self):
        from src.clustering import _eval_pairs
        gt = {("a", "b")}
        m  = _eval_pairs([], gt, threshold=0.90)
        assert m["f1"] == 0.0
        assert m["recall"] == 0.0

    def test_eval_pairs_empty_gt(self):
        from src.clustering import _eval_pairs
        pairs = [("a", "b", 0.95)]
        m     = _eval_pairs(pairs, set(), threshold=0.90)
        assert m["f1"] == 0.0

    def test_eval_pairs_precision_recall(self):
        from src.clustering import _eval_pairs
        gt    = {("a", "b"), ("c", "d"), ("e", "f")}
        pairs = [("a", "b", 0.95), ("x", "y", 0.93)]  # 1 TP, 1 FP, 2 FN
        m     = _eval_pairs(pairs, gt, threshold=0.90)
        assert m["precision"] == pytest.approx(0.5, abs=1e-3)
        assert m["recall"]    == pytest.approx(1/3, abs=1e-3)

    def test_comparison_df_structure(self):
        from src.clustering import _make_comparison_df
        bm = {"precision": 0.9, "recall": 0.8, "f1": 0.85, "n_pairs": 50}
        tm = {"precision": 0.7, "recall": 0.6, "f1": 0.65, "n_pairs": 40}
        df = _make_comparison_df(bm, tm)
        assert "BGE-M3" in df.columns
        assert "TF-IDF" in df.columns
        assert len(df) == 4


# ---------------------------------------------------------------------------
# DuplicateDetector (with stubbed embedder)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
class TestDuplicateDetector:

    def _make_detector(self, dim: int = 32) -> "DuplicateDetector":
        from src.clustering import CrisisEmbedder, DuplicateDetector

        embedder = MagicMock(spec=CrisisEmbedder)

        def fake_encode(texts, cache_path=None, show_progress=True):
            vecs = _make_random_vecs(len(texts), dim)
            # Force first two identical texts to have identical vectors
            # (simulates exact duplicates)
            return vecs

        embedder.encode.side_effect = fake_encode
        return DuplicateDetector(embedder=embedder)

    def test_run_returns_required_keys(self):
        from src.clustering import DuplicateDetector
        detector = self._make_detector()
        df       = _make_df(n=20)
        result   = detector.run(df, threshold=0.0)  # 0.0 → all pairs
        for key in ["bge_pairs", "tfidf_pairs", "bge_metrics", "tfidf_metrics",
                    "threshold_used", "comparison_df", "annotated_df"]:
            assert key in result, f"Missing key: {key}"

    def test_annotated_df_has_required_cols(self):
        from src.clustering import DuplicateDetector
        detector = self._make_detector()
        df       = _make_df(n=20)
        result   = detector.run(df, threshold=0.0)
        ann      = result["annotated_df"]
        for col in ["id_a", "id_b", "bge_similarity", "is_positive_dup"]:
            assert col in ann.columns

    def test_ids_not_modified(self):
        """message_id values must be preserved exactly."""
        from src.clustering import DuplicateDetector
        detector = self._make_detector()
        df       = _make_df(n=10)
        orig_ids = set(df["message_id"])
        result   = detector.run(df, threshold=0.0)
        ann      = result["annotated_df"]
        if not ann.empty:
            all_ids = set(ann["id_a"]) | set(ann["id_b"])
            assert all_ids.issubset(orig_ids), "Pair IDs not in original message_ids"

    def test_threshold_filters_results(self):
        from src.clustering import DuplicateDetector
        detector = self._make_detector()
        df       = _make_df(n=15)
        low  = detector.run(df, threshold=0.0)
        high = detector.run(df, threshold=0.9999)
        assert len(low["bge_pairs"]) >= len(high["bge_pairs"])

    def test_missing_column_raises(self):
        from src.clustering import DuplicateDetector
        detector = self._make_detector()
        bad_df = pd.DataFrame({"clean_text": ["a", "b"]})  # no message_id
        with pytest.raises(ValueError, match="message_id"):
            detector.run(bad_df)


# ---------------------------------------------------------------------------
# Normalisation / L2 helper
# ---------------------------------------------------------------------------

class TestL2Normalise:

    def test_unit_norms(self):
        from src.clustering import _l2_normalize
        v = np.random.randn(20, 64).astype(np.float32)
        n = _l2_normalize(v)
        norms = np.linalg.norm(n, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_zero_vector_handled(self):
        """Zero vectors should not produce NaN/Inf."""
        from src.clustering import _l2_normalize
        v = np.zeros((3, 8), dtype=np.float32)
        n = _l2_normalize(v)
        assert not np.any(np.isnan(n))
        assert not np.any(np.isinf(n))

    def test_preserves_direction(self):
        """Normalised vector should have same direction as original."""
        from src.clustering import _l2_normalize
        v  = np.array([[3.0, 4.0]], dtype=np.float32)
        n  = _l2_normalize(v)
        expected = np.array([[0.6, 0.8]], dtype=np.float32)
        np.testing.assert_allclose(n, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# save_clustering_results
# ---------------------------------------------------------------------------

class TestSaveClusteringResults:

    def test_creates_expected_files(self, tmp_path):
        from src.clustering import save_clustering_results
        topic_df = pd.DataFrame({
            "message_id": ["a", "b"],
            "topic_id":   [0, 1],
            "topic_label": ["topic_0", "topic_1"],
            "probability": [0.9, 0.8],
            "is_outlier":  [False, False],
        })
        ann_df = pd.DataFrame({"id_a": ["a"], "id_b": ["b"],
                                "bge_similarity": [0.95], "is_positive_dup": [True]})
        cmp_df = pd.DataFrame({"metric": ["F1"], "BGE-M3": [0.9], "TF-IDF": [0.8]})
        eval_m = {"n_topics": 2, "n_outliers": 0, "outlier_rate": 0.0}

        save_clustering_results(
            topic_df=topic_df,
            eval_metrics=eval_m,
            annotated_df=ann_df,
            comparison_df=cmp_df,
            threshold_results=None,
            output_dir=tmp_path,
        )
        assert (tmp_path / "topic_assignments.csv").exists()
        assert (tmp_path / "annotated_duplicate_pairs.csv").exists()
        assert (tmp_path / "similarity_comparison.csv").exists()
        assert (tmp_path / "clustering_eval_metrics.json").exists()

    def test_threshold_json_saved_when_provided(self, tmp_path):
        from src.clustering import save_clustering_results
        thresh = {"best_bge_threshold": 0.92, "results_table": []}
        save_clustering_results(
            topic_df=pd.DataFrame(),
            eval_metrics={},
            annotated_df=pd.DataFrame(),
            comparison_df=pd.DataFrame(),
            threshold_results=thresh,
            output_dir=tmp_path,
        )
        assert (tmp_path / "threshold_search_results.json").exists()

    def test_topic_csv_preserves_ids(self, tmp_path):
        """message_id values must survive the CSV round-trip unchanged."""
        from src.clustering import save_clustering_results
        orig_ids = ["train_000001", "val_000007", "test_000042"]
        topic_df = pd.DataFrame({
            "message_id": orig_ids,
            "topic_id":   [0, 1, -1],
            "topic_label": ["t0", "t1", "outlier"],
            "probability": [0.9, 0.8, 0.0],
            "is_outlier":  [False, False, True],
        })
        save_clustering_results(
            topic_df=topic_df,
            eval_metrics={},
            annotated_df=pd.DataFrame(),
            comparison_df=pd.DataFrame(),
            threshold_results=None,
            output_dir=tmp_path,
        )
        loaded = pd.read_csv(tmp_path / "topic_assignments.csv")
        assert list(loaded["message_id"]) == orig_ids


# ---------------------------------------------------------------------------
# Integration smoke test (patched, no GPU/faiss required)
# ---------------------------------------------------------------------------

class TestIntegrationSmoke:

    @pytest.mark.skipif(not FAISS_AVAILABLE, reason="faiss-cpu not installed")
    def test_duplicate_detector_smoke(self, tmp_path):
        from src.clustering import CrisisEmbedder, DuplicateDetector
        embedder = MagicMock(spec=CrisisEmbedder)
        embedder.encode.side_effect = lambda texts, **kw: _make_random_vecs(len(texts), 32)

        df       = _make_df(n=30)
        detector = DuplicateDetector(embedder=embedder)
        result   = detector.run(df, threshold=0.5)

        assert "bge_metrics" in result
        assert isinstance(result["annotated_df"], pd.DataFrame)

    def test_save_reload_json_roundtrip(self, tmp_path):
        import json
        from src.clustering import save_clustering_results
        eval_m = {
            "n_topics": 3, "n_outliers": 2, "outlier_rate": 0.05,
            "nmi": 0.42, "silhouette_2d": 0.31,
            "top_words_per_topic": {0: ["flood", "rescue"], 1: ["earthquake", "damaged"]},
        }
        save_clustering_results(
            topic_df=pd.DataFrame({"message_id": [], "topic_id": []}),
            eval_metrics=eval_m,
            annotated_df=pd.DataFrame(),
            comparison_df=pd.DataFrame(),
            threshold_results=None,
            output_dir=tmp_path,
        )
        with open(tmp_path / "clustering_eval_metrics.json") as fh:
            loaded = json.load(fh)
        assert loaded["nmi"] == pytest.approx(0.42)
        assert loaded["n_topics"] == 3
