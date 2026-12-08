"""
tests/test_classification.py
-----------------------------
Phase 3 unit tests — BaselineClassifier, metrics, data utilities.

No GPU, no network, no raw HumAID JSONL required.
All tests use a synthetic 60-row DataFrame that mimics the schema.

Run:
    python -m pytest tests/test_classification.py -v
    python tests/run_tests.py          # legacy runner
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# --- make project importable from any working directory ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import (
    BaselineClassifier,
    HUMAID_LABELS,
    compute_metrics,
    save_predictions,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

LABELS = [
    "caution_and_advice",
    "injured_or_dead_people",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
    "not_humanitarian",
]

TEST_EVENTS = {"2019_cyclone_idai", "2019_pakistan_earthquake"}
TRAIN_EVENTS = {
    "2017_hurricane_harvey", "2018_kerala_floods", "2016_ecuador_earthquake"
}


def _make_df(n_per_label: int = 12, leakage_safe_split: str = "train",
             events: set = None) -> pd.DataFrame:
    """Create synthetic DataFrame with class_label column."""
    import random
    random.seed(42)
    texts = [
        "People need rescue after flooding destroyed homes",
        "Roads blocked by earthquake debris dangerous driving",
        "Volunteers distributing food and water to survivors",
        "Thoughts and prayers for the victims of the storm",
        "Celebrity posts unrelated to the disaster",
        "Missing persons reported in affected area",
        "Hospital overwhelmed with injured patients flood",
        "Donate now to help hurricane relief efforts",
        "Government warning: avoid coastal areas",
        "Infrastructure damage widespread power outage",
        "Many dead and injured confirmed by officials",
        "Emergency shelter opened at local school",
    ]
    events_list = list(events or TRAIN_EVENTS)
    rows = []
    for label in LABELS:
        for i in range(n_per_label):
            base = texts[i % len(texts)]
            rows.append({
                "message_id":        f"{leakage_safe_split}_{label[:5]}_{i:04d}",
                "tweet_text":        f"{base} #{label} event{i}",
                "clean_text":        f"{base} {label} event{i}",
                "class_label":       label,
                "event_id":          events_list[i % len(events_list)],
                "leakage_safe_split": leakage_safe_split,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def train_df():
    return _make_df(n_per_label=20, leakage_safe_split="train", events=TRAIN_EVENTS)


@pytest.fixture
def val_df():
    return _make_df(n_per_label=10, leakage_safe_split="val",
                    events={"2018_hurricane_florence"})


@pytest.fixture
def test_df():
    return _make_df(n_per_label=10, leakage_safe_split="test", events=TEST_EVENTS)


@pytest.fixture
def fitted_baseline(train_df):
    clf = BaselineClassifier(max_features=500, max_iter=100)
    clf.fit(train_df["clean_text"], train_df["class_label"])
    return clf


# ---------------------------------------------------------------------------
# BaselineClassifier tests
# ---------------------------------------------------------------------------

class TestBaselineClassifier:

    def test_fit_sets_classes(self, train_df):
        clf = BaselineClassifier(max_features=200, max_iter=50)
        clf.fit(train_df["clean_text"], train_df["class_label"])
        assert clf.classes_ is not None
        assert set(clf.classes_) == set(LABELS)

    def test_predict_returns_correct_length(self, fitted_baseline, test_df):
        preds = fitted_baseline.predict(test_df["clean_text"])
        assert len(preds) == len(test_df)

    def test_predict_returns_valid_labels(self, fitted_baseline, test_df):
        preds = fitted_baseline.predict(test_df["clean_text"])
        assert all(p in LABELS for p in preds)

    def test_predict_proba_shape(self, fitted_baseline, test_df):
        proba = fitted_baseline.predict_proba(test_df["clean_text"])
        assert proba.shape == (len(test_df), len(LABELS))
        # Rows should sum to ~1
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_before_fit_raises(self):
        clf = BaselineClassifier()
        with pytest.raises(RuntimeError, match="fit()"):
            clf.predict(["some text"])

    def test_evaluate_returns_macro_f1(self, fitted_baseline, test_df):
        metrics = fitted_baseline.evaluate(test_df["clean_text"], test_df["class_label"])
        assert "macro_f1" in metrics
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    def test_evaluate_returns_all_required_keys(self, fitted_baseline, test_df):
        metrics = fitted_baseline.evaluate(test_df["clean_text"], test_df["class_label"])
        for key in ["macro_f1", "macro_precision", "macro_recall", "weighted_f1",
                    "accuracy", "per_class", "confusion_matrix", "label_order"]:
            assert key in metrics, f"Missing key: {key}"

    def test_per_class_keys(self, fitted_baseline, test_df):
        metrics = fitted_baseline.evaluate(test_df["clean_text"], test_df["class_label"])
        for label in LABELS:
            assert label in metrics["per_class"]
            pc = metrics["per_class"][label]
            for subkey in ["precision", "recall", "f1", "support"]:
                assert subkey in pc

    def test_confusion_matrix_shape(self, fitted_baseline, test_df):
        metrics = fitted_baseline.evaluate(test_df["clean_text"], test_df["class_label"])
        cm = metrics["confusion_matrix"]
        n = len(LABELS)
        assert len(cm) == n
        assert all(len(row) == n for row in cm)

    def test_save_load_roundtrip(self, fitted_baseline, test_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "baseline.pkl"
            fitted_baseline.save(path)
            assert path.exists()

            loaded = BaselineClassifier.load(path)
            orig_preds   = fitted_baseline.predict(test_df["clean_text"])
            loaded_preds = loaded.predict(test_df["clean_text"])
            assert orig_preds == loaded_preds

    def test_identical_predictions_after_reload(self, train_df, test_df):
        """Ensure serialisation is deterministic."""
        clf = BaselineClassifier(max_features=300, max_iter=100, random_state=42
                                  if hasattr(BaselineClassifier, "random_state") else 42)
        clf.fit(train_df["clean_text"], train_df["class_label"])
        preds1 = clf.predict(test_df["clean_text"])

        with tempfile.TemporaryDirectory() as tmpdir:
            clf.save(Path(tmpdir) / "clf.pkl")
            clf2 = BaselineClassifier.load(Path(tmpdir) / "clf.pkl")
        preds2 = clf2.predict(test_df["clean_text"])
        assert preds1 == preds2


# ---------------------------------------------------------------------------
# compute_metrics tests
# ---------------------------------------------------------------------------

class TestComputeMetrics:

    def test_perfect_predictions(self):
        y = ["a", "b", "c", "a", "b"]
        metrics = compute_metrics(y, y, label_names=["a", "b", "c"])
        assert metrics["macro_f1"] == pytest.approx(1.0)
        assert metrics["accuracy"] == pytest.approx(1.0)

    def test_all_wrong_predictions(self):
        y_true = ["a", "a", "b", "b"]
        y_pred = ["b", "b", "a", "a"]
        metrics = compute_metrics(y_true, y_pred, label_names=["a", "b"])
        assert metrics["accuracy"] == pytest.approx(0.0)

    def test_macro_f1_range(self):
        y_true = ["a", "b", "c", "a", "b", "c"]
        y_pred = ["a", "b", "a", "c", "b", "c"]
        metrics = compute_metrics(y_true, y_pred)
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    def test_label_order_preserved(self):
        labels = ["sympathy_and_support", "caution_and_advice", "not_humanitarian"]
        y_true = labels * 3
        y_pred = y_true[:]
        metrics = compute_metrics(y_true, y_pred, label_names=labels)
        assert metrics["label_order"] == labels

    def test_missing_label_in_pred(self):
        """Label present in y_true but not predicted — F1 should be 0, not crash."""
        y_true = ["a", "b", "c"]
        y_pred = ["a", "a", "a"]
        metrics = compute_metrics(y_true, y_pred, label_names=["a", "b", "c"])
        assert metrics["per_class"]["b"]["f1"] == 0.0
        assert metrics["per_class"]["c"]["f1"] == 0.0

    def test_classification_report_in_output(self):
        y = ["a", "b"]
        metrics = compute_metrics(y, y)
        assert "classification_report" in metrics
        assert "precision" in metrics["classification_report"]

    def test_confusion_matrix_sums(self):
        y_true = ["a", "b", "a", "b", "b"]
        y_pred = ["a", "b", "b", "a", "b"]
        metrics = compute_metrics(y_true, y_pred, label_names=["a", "b"])
        cm = np.array(metrics["confusion_matrix"])
        assert cm.sum() == len(y_true)


# ---------------------------------------------------------------------------
# save_predictions tests
# ---------------------------------------------------------------------------

class TestSavePredictions:

    def test_creates_csv_and_json(self, test_df):
        y_pred = ["sympathy_and_support"] * len(test_df)
        metrics = compute_metrics(
            list(test_df["class_label"]), y_pred,
            label_names=list(test_df["class_label"].unique()),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            save_predictions(test_df, y_pred, metrics, tmpdir, model_name="test_model")
            assert (Path(tmpdir) / "test_model_predictions.csv").exists()
            assert (Path(tmpdir) / "test_model_metrics.json").exists()

    def test_predictions_csv_has_required_cols(self, test_df):
        y_pred = list(test_df["class_label"])  # perfect
        metrics = compute_metrics(list(test_df["class_label"]), y_pred)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_predictions(test_df, y_pred, metrics, tmpdir, model_name="m")
            df_out = pd.read_csv(Path(tmpdir) / "m_predictions.csv")
        for col in ["true_label", "predicted_label", "correct"]:
            assert col in df_out.columns

    def test_metrics_json_valid(self, test_df):
        y_pred = list(test_df["class_label"])
        metrics = compute_metrics(list(test_df["class_label"]), y_pred)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_predictions(test_df, y_pred, metrics, tmpdir, model_name="m")
            with open(Path(tmpdir) / "m_metrics.json") as fh:
                loaded = json.load(fh)
        assert "macro_f1" in loaded
        assert "per_class" in loaded


# ---------------------------------------------------------------------------
# HUMAID_LABELS completeness
# ---------------------------------------------------------------------------

class TestHumaidLabels:

    def test_ten_labels(self):
        assert len(HUMAID_LABELS) == 10

    def test_no_duplicates(self):
        assert len(HUMAID_LABELS) == len(set(HUMAID_LABELS))

    def test_known_labels_present(self):
        required = {
            "rescue_volunteering_or_donation_effort",
            "injured_or_dead_people",
            "caution_and_advice",
            "not_humanitarian",
        }
        assert required.issubset(set(HUMAID_LABELS))


# ---------------------------------------------------------------------------
# Leakage guard
# ---------------------------------------------------------------------------

class TestLeakageGuard:
    """Verify that the synthetic test helper itself respects event separation."""

    def test_train_test_events_disjoint(self):
        train = _make_df(leakage_safe_split="train", events=TRAIN_EVENTS)
        test  = _make_df(leakage_safe_split="test",  events=TEST_EVENTS)
        train_events = set(train["event_id"])
        test_events  = set(test["event_id"])
        assert train_events.isdisjoint(test_events), (
            f"Leakage: shared events = {train_events & test_events}"
        )

    def test_test_events_expected(self):
        test = _make_df(leakage_safe_split="test", events=TEST_EVENTS)
        assert set(test["event_id"]) == TEST_EVENTS


# ---------------------------------------------------------------------------
# Integration smoke test
# ---------------------------------------------------------------------------

class TestIntegrationSmoke:
    """End-to-end smoke test: fit → predict → evaluate → save."""

    def test_full_pipeline(self, tmp_path):
        train = _make_df(n_per_label=20, leakage_safe_split="train", events=TRAIN_EVENTS)
        test  = _make_df(n_per_label=10, leakage_safe_split="test",  events=TEST_EVENTS)

        clf = BaselineClassifier(max_features=300, max_iter=100)
        clf.fit(train["clean_text"], train["class_label"])
        y_pred = clf.predict(test["clean_text"])
        metrics = compute_metrics(list(test["class_label"]), y_pred, label_names=clf.classes_)

        assert 0.0 <= metrics["macro_f1"] <= 1.0
        assert len(y_pred) == len(test)

        save_predictions(test, y_pred, metrics, tmp_path, model_name="smoke")
        assert (tmp_path / "smoke_predictions.csv").exists()
        assert (tmp_path / "smoke_metrics.json").exists()

        # Reload and re-predict
        clf.save(tmp_path / "smoke_clf.pkl")
        clf2 = BaselineClassifier.load(tmp_path / "smoke_clf.pkl")
        y_pred2 = clf2.predict(test["clean_text"])
        assert y_pred == y_pred2
