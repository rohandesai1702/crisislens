"""
tests/test_schema_verify.py
----------------------------
Unit tests for src/schema_verify.py

All tests use synthetic DataFrames and temporary files — no network, no GPU.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schema_verify import (
    EXPECTED_TEST_EVENTS,
    HUMAID_LABELS,
    REQUIRED_COLUMNS,
    verify_schema_and_splits,
)


def _make_valid_df(n: int = 40) -> pd.DataFrame:
    labels = sorted(HUMAID_LABELS)
    rows = []
    for i in range(n):
        label = labels[i % len(labels)]
        event = "2017_hurricane_harvey" if i < n // 2 else "2016_ecuador_earthquake"
        split = "train"
        rows.append({
            "message_id":         f"train_{i:04d}",
            "tweet_text":         f"Tweet text {i} about {label}",
            "clean_text":         f"Tweet text {i} about {label}",
            "class_label":        label,
            "event_id":           event,
            "leakage_safe_split": split,
        })
    # Add val rows
    for i, event in enumerate(["2018_hurricane_florence", "2018_hurricane_florence"]):
        rows.append({
            "message_id": f"val_{i:04d}",
            "tweet_text": f"Val tweet {i}",
            "clean_text": f"val tweet {i}",
            "class_label": labels[i % len(labels)],
            "event_id": event,
            "leakage_safe_split": "val",
        })
    # Add test rows
    for event in EXPECTED_TEST_EVENTS:
        for i in range(5):
            rows.append({
                "message_id": f"test_{event}_{i}",
                "tweet_text": f"Test tweet {event} {i}",
                "clean_text": f"test tweet {event} {i}",
                "class_label": labels[i % len(labels)],
                "event_id": event,
                "leakage_safe_split": "test",
            })
    return pd.DataFrame(rows)


def _make_manifest(events: list) -> dict:
    return [
        {"event_id": e, "n_rows": 10, "leakage_safe_split": s, "label_counts": {}}
        for e, s in events
    ]


class TestVerifySchemaAndSplits:

    def test_valid_df_passes(self):
        df = _make_valid_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "processed.csv"
            df.to_csv(csv_path, index=False)
            manifest = _make_manifest([
                ("2017_hurricane_harvey", "train"),
                ("2016_ecuador_earthquake", "train"),
                ("2018_hurricane_florence", "val"),
                ("2019_cyclone_idai", "test"),
                ("2019_pakistan_earthquake", "test"),
            ])
            manifest_path = Path(tmpdir) / "manifest.json"
            manifest_path.write_text(json.dumps(manifest))

            result = verify_schema_and_splits(
                processed_csv=str(csv_path),
                manifest_path=str(manifest_path),
            )
        assert result is True

    def test_missing_class_label_fails(self):
        df = _make_valid_df().drop(columns=["class_label"])
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "no_label.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(
                processed_csv=str(csv_path),
                manifest_path="nonexistent_manifest.json",
            )
        assert result is False

    def test_missing_clean_text_fails(self):
        df = _make_valid_df().drop(columns=["clean_text"])
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "no_clean.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_leakage_detected(self):
        """An event appearing in both train and test should fail."""
        df = _make_valid_df()
        # Force a test row to use a train event
        df.loc[df["leakage_safe_split"] == "test", "event_id"] = "2017_hurricane_harvey"
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "leaky.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_wrong_test_events_fails(self):
        """Test set containing unexpected events should fail."""
        df = _make_valid_df()
        df.loc[df["leakage_safe_split"] == "test", "event_id"] = "2018_california_wildfire"
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "wrong_test.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_text_overlap_fails(self):
        """Same tweet text appearing in train and test should fail."""
        df = _make_valid_df()
        # Inject a train text into a test row
        train_text = df[df["leakage_safe_split"] == "train"]["tweet_text"].iloc[0]
        test_idx = df[df["leakage_safe_split"] == "test"].index[0]
        df.at[test_idx, "tweet_text"] = train_text
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "overlap.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_null_class_label_fails(self):
        df = _make_valid_df()
        df.at[0, "class_label"] = None
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "null_label.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_invalid_split_value_fails(self):
        df = _make_valid_df()
        df.at[0, "leakage_safe_split"] = "holdout"  # not in {train, val, test}
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad_split.csv"
            df.to_csv(csv_path, index=False)
            result = verify_schema_and_splits(processed_csv=str(csv_path))
        assert result is False

    def test_nonexistent_csv_fails(self):
        result = verify_schema_and_splits(
            processed_csv="/does/not/exist.csv",
        )
        assert result is False

    def test_raise_on_failure_mode(self):
        df = _make_valid_df().drop(columns=["class_label"])
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "bad.csv"
            df.to_csv(csv_path, index=False)
            with pytest.raises(ValueError):
                verify_schema_and_splits(
                    processed_csv=str(csv_path),
                    raise_on_failure=True,
                )
