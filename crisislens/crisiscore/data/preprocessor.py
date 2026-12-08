"""
crisiscore/data/preprocessor.py
--------------------------------
Conservative text-preprocessing pipeline for CrisisLens — Phase 2.

Design principles
-----------------
* Preserve all information useful for downstream NLP:
    - Raw tweet text is kept untouched in 'tweet_text'.
    - Cleaning is written to a new column 'clean_text'.
* IDs are never modified.
* Deduplication keeps ONE representative row per (tweet_text, class_label)
  pair — it does NOT remove intentional repetitions that differ in label.
* No stemming, stopword removal, or lowercasing for the canonical clean
  column; those transformations are left for model-specific pipelines.
* Flags are added as boolean indicator columns so analysts can audit every
  decision.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from typing import List, Optional, Tuple

import pandas as pd

from crisiscore.schema import CrisisMessage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_RT_PREFIX_RE = re.compile(r"^RT\s+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_REPEATED_PUNCT_RE = re.compile(r"([!?.,:;])\1{2,}")  # e.g. "!!!" → "!"
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")

# Minimum token length after cleaning to be considered non-empty
_MIN_TOKENS = 3


# ---------------------------------------------------------------------------
# String-level cleaning helpers (pure functions; accept/return str)
# ---------------------------------------------------------------------------

def remove_urls(text: str) -> str:
    """Strip HTTP/HTTPS URLs and bare www. links."""
    return _URL_RE.sub(" ", text)


def remove_rt_prefix(text: str) -> str:
    """Remove leading 'RT ' retweet marker."""
    return _RT_PREFIX_RE.sub("", text)


def remove_mentions(text: str) -> str:
    """Remove @mention tokens."""
    return _MENTION_RE.sub(" ", text)


def normalise_hashtags(text: str) -> str:
    """Keep the word behind # but drop the symbol: #Harvey → Harvey."""
    return _HASHTAG_RE.sub(r"\1", text)


def normalise_punctuation(text: str) -> str:
    """Collapse repeated punctuation runs: ??? → ?"""
    return _REPEATED_PUNCT_RE.sub(r"\1", text)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of whitespace to a single space and strip."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text(text: str) -> str:
    """
    Full conservative cleaning pipeline.

    Order
    -----
    1. Remove RT prefix
    2. Remove URLs
    3. Remove @mentions
    4. Expand hashtags (strip #)
    5. Normalise repeated punctuation
    6. Collapse whitespace

    Non-ASCII characters (emoji, accented letters) are preserved because
    they can carry humanitarian signal.
    """
    text = remove_rt_prefix(text)
    text = remove_urls(text)
    text = remove_mentions(text)
    text = normalise_hashtags(text)
    text = normalise_punctuation(text)
    text = collapse_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# DataFrame-level preprocessing
# ---------------------------------------------------------------------------

def add_clean_text(df: pd.DataFrame, source_col: str = "tweet_text") -> pd.DataFrame:
    """
    Add a 'clean_text' column derived from *source_col*.

    The original column is NOT modified.
    """
    df = df.copy()
    df["clean_text"] = df[source_col].apply(clean_text)
    logger.info("Added 'clean_text' column (source: '%s').", source_col)
    return df


def add_diagnostic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add boolean indicator columns for data-quality checks.

    Columns added
    -------------
    flag_is_retweet     : original text starts with 'RT '
    flag_has_url        : original text contains a URL
    flag_short_text     : clean_text has fewer than _MIN_TOKENS whitespace-
                          separated tokens
    flag_exact_dup      : exact duplicate of (tweet_text, class_label) seen
                          earlier in the DataFrame (first occurrence = False)
    flag_text_only_dup  : tweet_text is duplicated but class_label differs
                          (potential label conflict)
    """
    df = df.copy()

    df["flag_is_retweet"] = df["tweet_text"].str.startswith("RT ", na=False)
    df["flag_has_url"] = df["tweet_text"].str.contains(
        r"https?://|www\.", regex=True, na=False
    )
    df["flag_short_text"] = (
        df["clean_text"].str.split().str.len().fillna(0) < _MIN_TOKENS
    )

    # Exact duplicate = same text AND same label
    df["flag_exact_dup"] = df.duplicated(
        subset=["tweet_text", "class_label"], keep="first"
    )

    # Text-only duplicate (same text, different label → possible conflict)
    text_dup_mask = df.duplicated(subset=["tweet_text"], keep=False)
    label_dup_mask = df.duplicated(subset=["tweet_text", "class_label"], keep=False)
    df["flag_text_only_dup"] = text_dup_mask & ~label_dup_mask

    logger.info(
        "Diagnostic flags: retweets=%d, has_url=%d, short=%d, "
        "exact_dup=%d, text_only_dup=%d",
        df["flag_is_retweet"].sum(),
        df["flag_has_url"].sum(),
        df["flag_short_text"].sum(),
        df["flag_exact_dup"].sum(),
        df["flag_text_only_dup"].sum(),
    )
    return df


def add_text_length_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add integer feature columns for text-length analysis.

    Columns added
    -------------
    char_len_raw    : character count of tweet_text
    char_len_clean  : character count of clean_text
    token_count     : whitespace-split token count of clean_text
    """
    df = df.copy()
    df["char_len_raw"] = df["tweet_text"].str.len()
    df["char_len_clean"] = df["clean_text"].str.len()
    df["token_count"] = df["clean_text"].str.split().str.len().fillna(0).astype(int)
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove rows where (tweet_text, class_label) is duplicated.

    Returns
    -------
    (cleaned_df, n_removed)

    Notes
    -----
    Rows where the *text* is identical but the *label* differs are NOT removed;
    they are flagged in 'flag_text_only_dup' for analyst review.
    """
    before = len(df)
    df_clean = df[~df["flag_exact_dup"]].copy().reset_index(drop=True)
    n_removed = before - len(df_clean)
    logger.info(
        "remove_exact_duplicates: removed %d rows (%d → %d).",
        n_removed, before, len(df_clean),
    )
    return df_clean, n_removed


def apply_event_based_split(
    df: pd.DataFrame,
    split_map: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Add a 'leakage_safe_split' column based on event membership.

    This replaces the original (presumably random) HumAID split with an
    event-based one that prevents data leakage between train/val/test:
    each disaster event appears in exactly one partition.

    Parameters
    ----------
    df : DataFrame with an 'event_id' column.
    split_map : dict mapping event_id → {'train', 'val', 'test'}.
                If None, uses loader.event_split_map().
    """
    from crisiscore.data.loader import event_split_map

    df = df.copy()
    if split_map is None:
        split_map = event_split_map()
    df["leakage_safe_split"] = df["event_id"].map(split_map).fillna("train")
    counts = df["leakage_safe_split"].value_counts().to_dict()
    logger.info("Event-based split counts: %s", counts)
    return df


# ---------------------------------------------------------------------------
# High-level pipeline entry point
# ---------------------------------------------------------------------------

def preprocess_humaid_df(
    df: pd.DataFrame,
    drop_exact_dups: bool = True,
) -> pd.DataFrame:
    """
    Run the full Phase-2 preprocessing pipeline on a HumAID DataFrame.

    Steps
    -----
    1. Add clean_text
    2. Add diagnostic flags
    3. Add text-length features
    4. (Optionally) remove exact duplicates
    5. Add leakage-safe event-based split column

    Parameters
    ----------
    df : raw DataFrame as returned by loader.load_humaid_all().
    drop_exact_dups : if True, rows flagged as exact duplicates are removed
                      before returning.

    Returns
    -------
    pd.DataFrame  — preprocessed, with all new columns added.
    """
    df = add_clean_text(df)
    df = add_diagnostic_flags(df)
    df = add_text_length_features(df)
    if drop_exact_dups:
        df, _ = remove_exact_duplicates(df)
    df = apply_event_based_split(df)
    return df


# ---------------------------------------------------------------------------
# CrisisMessage-level helpers (kept for API compatibility)
# ---------------------------------------------------------------------------

def preprocess_message(msg: CrisisMessage) -> CrisisMessage:
    """Return a new CrisisMessage with cleaned text. Original is NOT mutated."""
    return dataclasses.replace(msg, text=clean_text(msg.text))


def preprocess_batch(messages: List[CrisisMessage]) -> List[CrisisMessage]:
    """Apply preprocess_message to every message in the list."""
    logger.info("Preprocessing %d messages …", len(messages))
    cleaned = [preprocess_message(m) for m in messages]
    logger.info("Preprocessing complete.")
    return cleaned


def tokenise_for_bert(messages: List[CrisisMessage], model_name: str = "bert-base-uncased"):
    """Placeholder: tokenise cleaned texts for a BERT-style model."""
    raise NotImplementedError(
        "tokenise_for_bert() is a placeholder. "
        "Install transformers and implement in the model training sprint."
    )
