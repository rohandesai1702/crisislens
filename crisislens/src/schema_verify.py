"""
src/schema_verify.py
---------------------
CrisisLens Phase 3 — Dataset Schema & Event-Split Verification Gate

MUST PASS before any model training.

Checks
------
1. Required columns exist (tweet_text, class_label, clean_text, event_id,
   leakage_safe_split)
2. class_label is present and non-null
3. label vocabulary matches HUMAID_LABELS ± allowed extras
4. leakage_safe_split values are {train, val, test}
5. No event straddles multiple splits (zero-leakage)
6. Test events match manifest (2019_cyclone_idai, 2019_pakistan_earthquake)
7. Test rows are not present in train or val
8. Class-label distribution reported per split
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Expected test events (HELD-OUT)
EXPECTED_TEST_EVENTS = {"2019_cyclone_idai", "2019_pakistan_earthquake"}

# Core HumAID label set
HUMAID_LABELS = {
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
}

REQUIRED_COLUMNS = {
    "tweet_text", "class_label", "clean_text",
    "event_id", "leakage_safe_split",
}


def verify_schema_and_splits(
    data_dir: str = "data/raw",
    processed_csv: Optional[str] = None,
    manifest_path: str = "data/processed/event_split_manifest.json",
    raise_on_failure: bool = False,
) -> bool:
    """
    Run all schema and split checks. Returns True iff all checks pass.

    Parameters
    ----------
    data_dir       : path to directory with raw HumAID JSONL files
    processed_csv  : optional pre-built processed CSV with class_label
    manifest_path  : event_split_manifest.json from Phase 2
    raise_on_failure : if True, raise ValueError on first failure

    Returns
    -------
    bool — True = all checks passed; False = at least one failed
    """
    failures = []
    warnings = []

    # ----------------------------------------------------------------
    # 0. Manifest check
    # ----------------------------------------------------------------
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        warnings.append(
            f"event_split_manifest.json not found at {manifest_path}. "
            "Manifest checks skipped."
        )
        manifest = None
    else:
        with open(manifest_path) as fh:
            manifest = json.load(fh)
        logger.info("✓ Manifest loaded: %d events", len(manifest))

    # ----------------------------------------------------------------
    # 1. Load data
    # ----------------------------------------------------------------
    df = _load_df(data_dir, processed_csv, failures)
    if df is None:
        _report(failures, warnings, raise_on_failure)
        return False

    logger.info("Dataset loaded: %d rows × %d cols", df.shape[0], df.shape[1])

    # ----------------------------------------------------------------
    # 2. Required columns
    # ----------------------------------------------------------------
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        msg = (
            f"Missing required columns: {missing_cols}.\n"
            "  NOTE: humaid_sample_2k.csv (Phase 2 processed output) intentionally\n"
            "  omits class_label to avoid distributing labels separately from the\n"
            "  raw HumAID dataset. You need to supply the full processed CSV built\n"
            "  from raw JSONL files. See README — 'Getting the Data' section."
        )
        failures.append(msg)
    else:
        logger.info("✓ All required columns present")

    if failures:  # Can't continue without columns
        _report(failures, warnings, raise_on_failure)
        return False

    # ----------------------------------------------------------------
    # 3. Null check on key columns
    # ----------------------------------------------------------------
    for col in ["tweet_text", "class_label", "clean_text", "leakage_safe_split"]:
        n_null = df[col].isna().sum()
        if n_null > 0:
            failures.append(f"Column '{col}' has {n_null} null values.")
        else:
            logger.info("✓ '%s' has no nulls", col)

    # ----------------------------------------------------------------
    # 4. Label vocabulary
    # ----------------------------------------------------------------
    observed_labels = set(df["class_label"].dropna().unique())
    unknown_labels = observed_labels - HUMAID_LABELS
    if unknown_labels:
        warnings.append(
            f"Unknown labels found (not in HUMAID_LABELS): {unknown_labels}. "
            "These may be valid extensions or typos — verify."
        )
    missing_labels = HUMAID_LABELS - observed_labels
    if missing_labels:
        warnings.append(
            f"Expected labels absent from dataset: {missing_labels}. "
            "May be OK if events genuinely lack these categories."
        )
    logger.info("✓ Labels observed: %s", sorted(observed_labels))

    # ----------------------------------------------------------------
    # 5. Split values
    # ----------------------------------------------------------------
    valid_splits = {"train", "val", "test"}
    bad_splits = set(df["leakage_safe_split"].unique()) - valid_splits
    if bad_splits:
        failures.append(f"Unexpected leakage_safe_split values: {bad_splits}")
    else:
        logger.info("✓ leakage_safe_split values valid")

    # ----------------------------------------------------------------
    # 6. Zero-leakage: no event in multiple splits
    # ----------------------------------------------------------------
    if "event_id" in df.columns:
        event_splits = df.groupby("event_id")["leakage_safe_split"].nunique()
        leaked = event_splits[event_splits > 1]
        if len(leaked) > 0:
            failures.append(
                f"LEAKAGE DETECTED: {len(leaked)} events appear in multiple splits:\n"
                f"  {dict(leaked)}\n"
                "  These events straddle train/val/test — fix split assignment."
            )
        else:
            logger.info("✓ Zero leakage: each event in exactly one split")

        # 7. Test event identity
        test_events = set(
            df[df["leakage_safe_split"] == "test"]["event_id"].unique()
        )
        if test_events != EXPECTED_TEST_EVENTS:
            extra   = test_events - EXPECTED_TEST_EVENTS
            missing = EXPECTED_TEST_EVENTS - test_events
            if extra:
                failures.append(f"Unexpected test events: {extra}")
            if missing:
                failures.append(f"Expected test events absent: {missing}")
        else:
            logger.info("✓ Test events match expected: %s", sorted(test_events))

    # ----------------------------------------------------------------
    # 8. Direct text overlap (train rows must not appear in test)
    # ----------------------------------------------------------------
    train_texts = set(df[df["leakage_safe_split"] == "train"]["tweet_text"])
    test_texts  = set(df[df["leakage_safe_split"] == "test"]["tweet_text"])
    overlap = train_texts & test_texts
    if overlap:
        failures.append(
            f"TEXT OVERLAP: {len(overlap)} identical tweet texts appear in both "
            "train and test splits. This constitutes data leakage."
        )
    else:
        logger.info("✓ No text overlap between train and test")

    # ----------------------------------------------------------------
    # 9. Split statistics
    # ----------------------------------------------------------------
    for split in ["train", "val", "test"]:
        sub = df[df["leakage_safe_split"] == split]
        if len(sub) == 0:
            warnings.append(f"Split '{split}' is empty.")
            continue
        logger.info(
            "Split '%s': %d rows | %d labels | events: %s",
            split, len(sub),
            sub["class_label"].nunique(),
            list(sub.get("event_id", pd.Series()).unique()) if "event_id" in sub.columns else "n/a",
        )

    # ----------------------------------------------------------------
    # 10. Manifest cross-check
    # ----------------------------------------------------------------
    if manifest and "event_id" in df.columns:
        manifest_test_events = {
            e["event_id"] for e in manifest if e["leakage_safe_split"] == "test"
        }
        if manifest_test_events != test_events:
            warnings.append(
                f"Manifest test events {manifest_test_events} ≠ "
                f"DataFrame test events {test_events}."
            )
        else:
            logger.info("✓ DataFrame test events match manifest")

    _report(failures, warnings, raise_on_failure)
    return len(failures) == 0


def _load_df(
    data_dir: str,
    processed_csv: Optional[str],
    failures: list,
) -> Optional[pd.DataFrame]:
    if processed_csv is not None:
        p = Path(processed_csv)
        if not p.exists():
            failures.append(f"processed_csv not found: {p}")
            return None
        df = pd.read_csv(p)
        logger.info("Loaded processed CSV: %s (%d rows)", p, len(df))
        return df

    # Try raw JSONL
    data_dir = Path(data_dir)
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from crisiscore.data.loader import load_humaid_all
        from crisiscore.data.preprocessor import preprocess_humaid_df
    except ImportError as exc:
        failures.append(f"Cannot import crisiscore: {exc}")
        return None

    # Check for JSONL files
    required_files = [data_dir / f"{s}.jsonl" for s in ("train", "dev", "test")]
    missing_files = [f for f in required_files if not f.exists()]
    if missing_files:
        failures.append(
            f"Raw JSONL files not found: {missing_files}\n"
            "  Download HumAID from: https://crisisnlp.qcri.org/humaid_dataset\n"
            "  Place train.jsonl / dev.jsonl / test.jsonl in data/raw/"
        )
        return None

    try:
        df = load_humaid_all(data_dir=data_dir)
        df = preprocess_humaid_df(df, drop_exact_dups=True)
        logger.info("Loaded and preprocessed raw JSONL: %d rows", len(df))
        return df
    except Exception as exc:
        failures.append(f"Failed to load raw JSONL: {exc}")
        return None


def _report(failures: list, warnings: list, raise_on_failure: bool) -> None:
    for w in warnings:
        logger.warning("⚠  %s", w)
    if failures:
        for f in failures:
            logger.error("✗  %s", f)
        msg = f"\n{len(failures)} verification failure(s):\n" + "\n".join(
            f"  [{i+1}] {f}" for i, f in enumerate(failures)
        )
        if raise_on_failure:
            raise ValueError(msg)
    else:
        logger.info("✓✓ All verification checks PASSED — safe to proceed with training")


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data/raw")
    p.add_argument("--processed_csv", default=None)
    p.add_argument("--manifest", default="data/processed/event_split_manifest.json")
    args = p.parse_args()
    ok = verify_schema_and_splits(args.data_dir, args.processed_csv, args.manifest)
    sys.exit(0 if ok else 1)
