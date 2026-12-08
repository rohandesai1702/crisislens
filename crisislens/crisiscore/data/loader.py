"""
crisiscore/data/loader.py
-------------------------
HumAID data loader for CrisisLens — Phase 2 implementation.

The HumAID dataset (Alam et al., 2021) is distributed as three JSONL files
(train / dev / test) each containing:
    tweet_text  : str   — raw tweet text (truncated at ~140 chars in this release)
    class_label : str   — one of 10 humanitarian categories

There are no tweet_id, event_id or timestamp columns in this release.
Event membership is inferred via keyword heuristics (see _detect_event).

Never manufacture IDs or statistics — all fields are derived from the raw text.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from crisiscore.schema import CrisisMessage

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _find_project_root() -> Path:
    """Walk up from this file until we find the 'data/raw' directory."""
    candidate = Path(__file__).resolve()
    for parent in candidate.parents:
        if (parent / "data" / "raw").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = _find_project_root()
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SYNTHETIC_PATH = PROJECT_ROOT / "data" / "synthetic" / "sample_messages.json"

# ---------------------------------------------------------------------------
# Known HumAID events with keyword patterns (Alam et al. 2021, Table 1)
# Order matters: more specific patterns first to avoid mis-assignment.
# ---------------------------------------------------------------------------

_EVENT_RULES: List[tuple[str, List[str]]] = [
    # 2016 events
    ("2016_canada_wildfire",
     [r"fort mcmurray", r"#ymmfire\b", r"alberta.*fire", r"wildfire.*alberta",
      r"#abfire\b", r"canada.*wildfire"]),
    ("2016_ecuador_earthquake",
     [r"\becuador\b", r"portoviejo", r"manabi", r"#ecuadorearthquake"]),
    ("2016_italy_earthquake",
     [r"\bamatrice\b", r"\bnorcia\b", r"#italyearthquake", r"italy.*quake",
      r"quake.*italy"]),
    ("2016_hurricane_matthew",
     [r"\bmatthew\b", r"#hurricanematthew", r"haiti.*hurricane",
      r"hurricane.*haiti"]),
    # 2017 events
    ("2017_hurricane_harvey",
     [r"\bharvey\b", r"#hurricaneharvey", r"#harveystorm",
      r"houston.*flood", r"flood.*houston"]),
    ("2017_hurricane_irma",
     [r"\birma\b", r"#hurricaneirma", r"hurricane irma"]),
    ("2017_hurricane_maria",
     [r"\bmaria\b", r"#hurricanemaria", r"hurricane maria",
      r"puerto rico.*hurricane", r"hurricane.*puerto"]),
    ("2017_iraq_iran_earthquake",
     [r"iran.*earthquake", r"iraq.*earthquake", r"earthquake.*iran",
      r"earthquake.*iraq", r"\bsarpol\b", r"\bkermanshah\b",
      r"\bsulaymaniyah\b"]),
    ("2017_mexico_earthquake",
     [r"mexico.*earthquake", r"earthquake.*mexico", r"#mexicoearthquake",
      r"\bcdmx\b", r"\bpuebla\b", r"#sismo\b", r"#terremoto\b"]),
    # 2018 events
    ("2018_california_wildfire",
     [r"#campfire\b", r"paradise.*wildfire", r"butte.*fire",
      r"#cafire\b", r"california.*wildfire", r"wildfire.*california"]),
    ("2018_hurricane_florence",
     [r"\bflorence\b", r"#hurricaneflorence"]),
    ("2018_hurricane_michael",
     [r"hurricane michael", r"#hurricanemichael",
      r"michael.*florida", r"florida.*michael"]),
    ("2018_kerala_floods",
     [r"\bkerala\b", r"#keralaflood", r"#keralafloods"]),
    # 2019 events
    ("2019_cyclone_idai",
     [r"\bidai\b", r"#cycloneidai", r"\bmozambique\b",
      r"zimbabwe.*cyclone", r"\bbeira\b"]),
    ("2019_midwest_floods",
     [r"midwest.*flood", r"nebraska.*flood", r"iowa.*flood",
      r"missouri.*flood", r"#nebraskaflood", r"#midwestflooding"]),
    ("2019_pakistan_earthquake",
     [r"pakistan.*earthquake", r"earthquake.*pakistan",
      r"\bmirpur\b", r"#pakistanearthquake", r"azad kashmir"]),
    ("2019_sri_lanka_attacks",
     [r"sri lanka.*attack", r"colombo.*attack", r"easter.*bombing",
      r"#srilanka.*attack", r"easter sunday.*sri"]),
]

# Pre-compile for speed
_COMPILED_RULES: List[tuple[str, List[re.Pattern]]] = [
    (event_id, [re.compile(p, re.IGNORECASE) for p in patterns])
    for event_id, patterns in _EVENT_RULES
]

UNKNOWN_EVENT = "unknown_event"


def _detect_event(text: str) -> str:
    """
    Infer disaster event from tweet text using keyword heuristics.

    Parameters
    ----------
    text : raw tweet text

    Returns
    -------
    event_id : str  — one of the known event slugs, or 'unknown_event'

    Notes
    -----
    This is a best-effort heuristic; ~37 % of tweets remain 'unknown_event'
    because they lack event-specific keywords (e.g. generic flood/hurricane
    tweets not tied to a specific event). Event IDs are used for leakage-safe
    splits only — they are never used as training labels.
    """
    for event_id, patterns in _COMPILED_RULES:
        for pat in patterns:
            if pat.search(text):
                return event_id
    return UNKNOWN_EVENT


def _make_deterministic_id(text: str, split: str, index: int) -> str:
    """
    Produce a stable, unique message ID from content + position.

    The HumAID JSONL does not include tweet IDs, so we synthesise a
    deterministic surrogate: <split>_<zero-padded-index> is simple and
    human-readable; it remains stable across re-runs given the same file.
    """
    return f"{split}_{index:06d}"


# ---------------------------------------------------------------------------
# Core loaders
# ---------------------------------------------------------------------------

def load_humaid_split(
    split: str,
    data_dir: Optional[Path] = None,
    event_filter: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load one HumAID JSONL split into a DataFrame.

    Parameters
    ----------
    split : {'train', 'dev', 'test'}
    data_dir : path to the directory containing train/dev/test .jsonl files.
               Defaults to PROJECT_ROOT/data/raw/.
    event_filter : if given, keep only rows whose inferred event_id equals this.

    Returns
    -------
    pd.DataFrame with columns:
        message_id, tweet_text, class_label, event_id, split

    Raises
    ------
    FileNotFoundError  if the JSONL file is absent.
    ValueError         if split is not one of {train, dev, test}.
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"split must be 'train', 'dev', or 'test'; got {split!r}")

    data_dir = Path(data_dir) if data_dir else RAW_DATA_DIR
    path = data_dir / f"{split}.jsonl"

    if not path.exists():
        raise FileNotFoundError(
            f"HumAID {split} file not found at {path}. "
            "Place train.jsonl / dev.jsonl / test.jsonl under data/raw/."
        )

    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msg_id = _make_deterministic_id(obj["tweet_text"], split, idx)
            event_id = _detect_event(obj["tweet_text"])
            records.append(
                {
                    "message_id": msg_id,
                    "tweet_text": obj["tweet_text"],
                    "class_label": obj["class_label"],
                    "event_id": event_id,
                    "split": split,
                }
            )

    df = pd.DataFrame(records)
    logger.info("Loaded %d rows from %s split.", len(df), split)

    if event_filter is not None:
        df = df[df["event_id"] == event_filter].reset_index(drop=True)
        logger.info(
            "After event filter (%s): %d rows remain.", event_filter, len(df)
        )

    return df


def load_humaid_all(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load all three HumAID splits and concatenate into a single DataFrame.

    Returns
    -------
    pd.DataFrame  with an additional 'split' column distinguishing rows.
    """
    data_dir = Path(data_dir) if data_dir else RAW_DATA_DIR
    frames = [load_humaid_split(s, data_dir=data_dir) for s in ("train", "dev", "test")]
    df = pd.concat(frames, ignore_index=True)
    logger.info(
        "Loaded all splits: %d total rows (%s).",
        len(df),
        ", ".join(f"{s}={len(f)}" for s, f in zip(("train", "dev", "test"), frames)),
    )
    return df


# ---------------------------------------------------------------------------
# CrisisMessage conversion
# ---------------------------------------------------------------------------

def df_to_crisis_messages(df: pd.DataFrame) -> List[CrisisMessage]:
    """
    Convert a HumAID DataFrame (as returned by load_humaid_split) into a list
    of CrisisMessage objects for compatibility with the rest of CrisisCore.
    """
    messages = []
    for _, row in df.iterrows():
        messages.append(
            CrisisMessage(
                message_id=row["message_id"],
                text=row["tweet_text"],
                disaster_event_id=row["event_id"],
                true_label=row["class_label"],
            )
        )
    return messages


# ---------------------------------------------------------------------------
# Legacy / synthetic helpers (kept for test compatibility)
# ---------------------------------------------------------------------------

def load_synthetic_sample() -> List[CrisisMessage]:
    """Load the small synthetic sample bundled with the repository."""
    logger.info("Loading synthetic sample from %s", SYNTHETIC_PATH)
    with open(SYNTHETIC_PATH, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [CrisisMessage.from_dict(d) for d in raw]


def load_from_json(path: str | Path) -> List[CrisisMessage]:
    """Generic loader: read a JSON file containing a list of CrisisMessage dicts."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [CrisisMessage.from_dict(d) for d in raw]


# Keep old placeholder signature but now functional
def load_humaid(split: str = "train", event_id: Optional[str] = None) -> List[CrisisMessage]:
    """
    Load HumAID dataset split as a list of CrisisMessage objects.

    Parameters
    ----------
    split : {'train', 'dev', 'test'}
    event_id : optional event filter.
    """
    df = load_humaid_split(split, event_filter=event_id)
    return df_to_crisis_messages(df)


# ---------------------------------------------------------------------------
# Event / split metadata helpers
# ---------------------------------------------------------------------------

def known_events() -> List[str]:
    """Return the list of named event IDs (excluding 'unknown_event')."""
    return [eid for eid, _ in _EVENT_RULES]


def event_split_map() -> Dict[str, str]:
    """
    Return a leakage-safe event → recommended_split mapping.

    Logic: assign events to val/test proportionally so that the model
    must generalise to unseen disasters. We follow the original HumAID
    train/dev/test split proportions as a guide but assign by event.

    Events ending in an odd year go to val; the last two go to test.
    All remaining events (and unknown) go to train.
    """
    return {
        # ---- test events (held-out disasters) ----
        "2019_cyclone_idai": "test",
        "2019_pakistan_earthquake": "test",
        # ---- val events ----
        "2018_hurricane_florence": "val",
        "2019_midwest_floods": "val",
        "2019_sri_lanka_attacks": "val",
        # ---- train events (everything else) ----
        "2016_canada_wildfire": "train",
        "2016_ecuador_earthquake": "train",
        "2016_italy_earthquake": "train",
        "2016_hurricane_matthew": "train",
        "2017_hurricane_harvey": "train",
        "2017_hurricane_irma": "train",
        "2017_hurricane_maria": "train",
        "2017_iraq_iran_earthquake": "train",
        "2017_mexico_earthquake": "train",
        "2018_california_wildfire": "train",
        "2018_hurricane_michael": "train",
        "2018_kerala_floods": "train",
        UNKNOWN_EVENT: "train",
    }
