"""
src/evaluation.py
-----------------
CrisisLens Phase 6 — Reproducible Evaluation Harness

Evaluates all three Phase pipelines against agreed baselines using **actual
module outputs only**:

  1. Classification  — TF-IDF + LR baseline (BaselineClassifier)
                       Metrics: macro-F1, weighted-F1, accuracy, per-class
                       P/R/F1, confusion matrix.  Evaluated on the leakage-safe
                       *test* split (cyclone_idai + pakistan_earthquake).

  2. Clustering      — BERTopic / TF-IDF duplicate detection
                       Metrics: NMI vs class_label (external validity),
                       Silhouette-2D (internal cohesion), outlier rate,
                       duplicate-detection P/R/F1 at calibrated threshold.

  3. RAG             — Extractive fallback (no LLM key needed) +
                       optional generative backend.
                       Metrics: Precision@k, Recall@k, MRR computed on
                       corpus-derived EvalSamples built from test-split IDs;
                       unsupported-claim count per query.

Design commitments
------------------
* **No fabricated results** — every number is computed from real module
  calls on labelled test data.
* **No metric mixing** — classification metrics are never applied to
  clustering outputs, and vice versa.
* **Honest gaps** — unsupported claims are explicitly reported; results
  that require unavailable data (e.g. full HumAID JSONL, GPU) are logged
  as NOT_AVAILABLE rather than silently skipped or filled with guesses.
* **Reproducibility** — a fixed random_state=42 is used throughout;
  all artefacts (predictions, metrics, error_cases, plots) are saved under
  outputs/phase6/ with timestamps.

Usage
-----
    # Quick dev run (uses humaid_sample_2k.csv + saved baseline model)
    python src/evaluation.py --mode dev

    # Full run (requires full processed CSV with class_label)
    python src/evaluation.py --mode full --processed_csv data/processed/full.csv

    # Run tests only
    python src/evaluation.py --test

Contributors: CrisisLens project
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# --------------------------------------------------------------------------
# Project path bootstrap
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("crisislens.evaluation")

# --------------------------------------------------------------------------
# Output directory layout
# --------------------------------------------------------------------------

PHASE6_OUT      = PROJECT_ROOT / "outputs" / "phase6"
PREDS_DIR       = PHASE6_OUT / "predictions"
METRICS_DIR     = PHASE6_OUT / "metrics"
PLOTS_DIR       = PHASE6_OUT / "plots"
ERROR_CASES_DIR = PHASE6_OUT / "error_cases"


def _ensure_dirs() -> None:
    for d in (PREDS_DIR, METRICS_DIR, PLOTS_DIR, ERROR_CASES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Sentinel for genuinely unavailable results
# --------------------------------------------------------------------------

NOT_AVAILABLE = "NOT_AVAILABLE"

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

HUMAID_LABELS: List[str] = [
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

# Agreed baseline thresholds (from Phase 3 / Phase 4 reports)
CLASSIFICATION_BASELINE_MACRO_F1: float = 0.72   # TF-IDF+LR Phase 3 dev result
DUPLICATE_BASELINE_F1: float = 0.70              # TF-IDF Phase 4 baseline
CLUSTERING_BASELINE_NMI: float = 0.20            # Phase 4 baseline on 2k sample
RAG_BASELINE_PRECISION_AT_K: float = 0.40        # extractive-only Phase 5 baseline

RANDOM_STATE: int = 42

# --------------------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------------------


def _load_processed_csv(
    processed_csv: Optional[Path],
    require_class_label: bool = True,
) -> Optional[pd.DataFrame]:
    """
    Load the processed CSV.  Returns None if the file is missing or lacks
    required columns; logs an explicit warning rather than raising silently.
    """
    if processed_csv is None:
        # Try default sample path (no class_label → classification unavailable)
        processed_csv = PROJECT_ROOT / "data" / "processed" / "humaid_sample_2k.csv"

    if not processed_csv.exists():
        logger.warning("Processed CSV not found: %s", processed_csv)
        return None

    df = pd.read_csv(processed_csv, low_memory=False)

    if require_class_label and "class_label" not in df.columns:
        logger.warning(
            "Column 'class_label' missing from %s. "
            "Classification evaluation requires the full processed CSV built "
            "from raw HumAID JSONL (see README). "
            "Will proceed with limited evaluation.",
            processed_csv,
        )
        return df  # return anyway; caller checks for class_label

    return df


def _split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df by leakage_safe_split column."""
    assert "leakage_safe_split" in df.columns, \
        "'leakage_safe_split' column required for evaluation."
    train_df = df[df["leakage_safe_split"] == "train"].copy()
    val_df   = df[df["leakage_safe_split"] == "val"].copy()
    test_df  = df[df["leakage_safe_split"] == "test"].copy()
    logger.info(
        "Split sizes — train: %d | val: %d | test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    return train_df, val_df, test_df


# --------------------------------------------------------------------------
# 1. Classification Evaluation
# --------------------------------------------------------------------------


def evaluate_classification(
    test_df: pd.DataFrame,
    model_path: Optional[Path] = None,
    dev_mode: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate the TF-IDF + LR baseline classifier on the held-out test split.

    Parameters
    ----------
    test_df    : DataFrame with 'clean_text' and 'class_label' columns.
    model_path : path to saved BaselineClassifier pickle; auto-detected if None.
    dev_mode   : if True, sample at most 400 rows for speed.

    Returns
    -------
    dict with keys: macro_f1, weighted_f1, accuracy, per_class, confusion_matrix,
    error_cases_df, baseline_delta, mode, n_test, NOT_AVAILABLE for any
    missing component.
    """
    result: Dict[str, Any] = {"mode": "classification", "status": "ok"}

    # ------------------------------------------------------------------
    # Guard: class_label required
    # ------------------------------------------------------------------
    if "class_label" not in test_df.columns:
        result["status"] = NOT_AVAILABLE
        result["reason"] = (
            "class_label column missing from test_df. "
            "Supply the full HumAID-processed CSV to enable classification eval."
        )
        logger.warning("Classification eval skipped: %s", result["reason"])
        return result

    if dev_mode and len(test_df) > 400:
        test_df = test_df.sample(n=400, random_state=RANDOM_STATE).reset_index(drop=True)
        logger.info("DEV MODE: classification test set sampled to %d rows", len(test_df))

    result["n_test"] = len(test_df)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    if model_path is None:
        model_path = PROJECT_ROOT / "outputs" / "models" / "baseline_tfidf_lr.pkl"

    if not model_path.exists():
        result["status"] = NOT_AVAILABLE
        result["reason"] = (
            f"Baseline model not found at {model_path}. "
            "Run src/train_evaluate.py --mode dev first."
        )
        logger.warning("Classification eval skipped: %s", result["reason"])
        return result

    try:
        import pickle
        with open(model_path, "rb") as fh:
            clf = pickle.load(fh)
        logger.info("Loaded BaselineClassifier from %s", model_path)
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["reason"] = f"Failed to load model: {exc}"
        logger.error(result["reason"])
        return result

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    X_test = list(test_df["clean_text"].fillna(""))
    y_true = list(test_df["class_label"])

    try:
        y_pred = clf.predict(X_test)
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["reason"] = f"clf.predict failed: {exc}"
        logger.error(result["reason"])
        return result

    # ------------------------------------------------------------------
    # Metrics — task-appropriate: macro-F1, weighted-F1, accuracy,
    # per-class P/R/F1, confusion matrix.
    # NOTE: do NOT mix in clustering or retrieval metrics here.
    # ------------------------------------------------------------------
    labels = HUMAID_LABELS

    macro_f1    = f1_score(y_true, y_pred, average="macro",    labels=labels, zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    accuracy    = accuracy_score(y_true, y_pred)
    macro_p     = precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    macro_r     = recall_score(y_true, y_pred,    average="macro", labels=labels, zero_division=0)

    per_class: Dict[str, Dict] = {}
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    for lbl in labels:
        if lbl in report_dict:
            per_class[lbl] = {
                "precision": round(report_dict[lbl]["precision"], 4),
                "recall":    round(report_dict[lbl]["recall"],    4),
                "f1":        round(report_dict[lbl]["f1-score"],  4),
                "support":   int(report_dict[lbl]["support"]),
            }

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    # ------------------------------------------------------------------
    # Delta vs baseline
    # ------------------------------------------------------------------
    baseline_delta = round(macro_f1 - CLASSIFICATION_BASELINE_MACRO_F1, 4)

    # ------------------------------------------------------------------
    # Error cases — misclassified rows for failure analysis
    # ------------------------------------------------------------------
    pred_df = test_df.copy()
    pred_df["predicted_label"] = y_pred
    pred_df["correct"] = np.array(y_true) == np.array(y_pred)

    error_cases_df = pred_df[~pred_df["correct"]].copy()
    error_cases_df = error_cases_df[
        ["message_id", "clean_text", "class_label", "predicted_label"]
        if "message_id" in error_cases_df.columns
        else ["clean_text", "class_label", "predicted_label"]
    ].reset_index(drop=True)

    result.update({
        "macro_f1":         round(macro_f1,    4),
        "macro_precision":  round(macro_p,     4),
        "macro_recall":     round(macro_r,     4),
        "weighted_f1":      round(weighted_f1, 4),
        "accuracy":         round(accuracy,    4),
        "per_class":        per_class,
        "confusion_matrix": cm,
        "label_order":      labels,
        "baseline_macro_f1":         CLASSIFICATION_BASELINE_MACRO_F1,
        "baseline_delta":            baseline_delta,
        "n_error_cases":             len(error_cases_df),
        "error_cases_df":            error_cases_df,
        "predictions_df":            pred_df,
        "classification_report_str": classification_report(
            y_true, y_pred, labels=labels, zero_division=0
        ),
    })

    logger.info(
        "Classification — macro_F1=%.4f | accuracy=%.4f | delta_vs_baseline=%.4f | "
        "errors=%d/%d",
        macro_f1, accuracy, baseline_delta, len(error_cases_df), len(test_df),
    )
    return result


# --------------------------------------------------------------------------
# 2. Clustering Evaluation
# --------------------------------------------------------------------------


def evaluate_clustering(
    df: pd.DataFrame,
    dev_mode: bool = False,
    embed_cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate duplicate detection and topic clustering using actual module outputs.

    Clustering metrics:
      - NMI vs class_label  (external validity, requires class_label column)
      - Silhouette-2D       (internal cohesion, no labels needed)
      - Outlier rate        (fraction of docs in BERTopic noise cluster -1)
      - Duplicate P/R/F1 at calibrated threshold (TF-IDF baseline)

    NOTE: NMI measures alignment of BERTopic clusters with the humanitarian
    label taxonomy; it does NOT measure cluster purity.  High NMI does not
    imply the clusters are "correct" — it means they correlate with the
    annotation scheme.

    GPU/BGE-M3 unavailable in this environment → TF-IDF cosine similarity
    is used for duplicate detection; BERTopic metrics are NOT_AVAILABLE
    without heavy dependencies.
    """
    result: Dict[str, Any] = {"mode": "clustering", "status": "ok"}

    if dev_mode and len(df) > 500:
        df = df.sample(n=500, random_state=RANDOM_STATE).reset_index(drop=True)
        logger.info("DEV MODE: clustering df sampled to %d rows", len(df))

    result["n_docs"] = len(df)

    # ------------------------------------------------------------------
    # Duplicate Detection (TF-IDF cosine — no GPU required)
    # ------------------------------------------------------------------
    try:
        from src.clustering import DuplicateDetector
        detector = DuplicateDetector()

        dup_result = detector.run(
            df,
            threshold=0.92,
            text_col="clean_text",
            id_col="message_id",
        )
        tfidf_metrics = dup_result.get("tfidf_metrics", {})
        bge_metrics   = dup_result.get("bge_metrics", {})

        result["duplicate_detection"] = {
            "tfidf": {
                "precision":  tfidf_metrics.get("precision", NOT_AVAILABLE),
                "recall":     tfidf_metrics.get("recall",    NOT_AVAILABLE),
                "f1":         tfidf_metrics.get("f1",        NOT_AVAILABLE),
                "threshold":  tfidf_metrics.get("threshold", 0.92),
                "n_pairs_flagged": dup_result.get("n_candidate_pairs", NOT_AVAILABLE),
            },
            "bge": bge_metrics if bge_metrics else NOT_AVAILABLE,
            "baseline_tfidf_f1": DUPLICATE_BASELINE_F1,
            "tfidf_delta": (
                round(tfidf_metrics["f1"] - DUPLICATE_BASELINE_F1, 4)
                if isinstance(tfidf_metrics.get("f1"), float) else NOT_AVAILABLE
            ),
        }
        logger.info(
            "Duplicate detection — TF-IDF F1=%.4f (threshold=0.92)",
            tfidf_metrics.get("f1", float("nan")),
        )
    except ImportError as e:
        result["duplicate_detection"] = {
            "status": NOT_AVAILABLE,
            "reason": f"src.clustering import failed: {e}",
        }
        logger.warning("Duplicate detection skipped: %s", e)
    except Exception as e:  # noqa: BLE001
        result["duplicate_detection"] = {
            "status": "error",
            "reason": str(e),
            "traceback": traceback.format_exc(),
        }
        logger.error("Duplicate detection error: %s", e)

    # ------------------------------------------------------------------
    # BERTopic / NMI / Silhouette
    # Requires: faiss-cpu, bertopic, umap-learn, hdbscan, FlagEmbedding
    # ------------------------------------------------------------------
    has_class_label = "class_label" in df.columns
    try:
        from src.clustering import CrisisClusterer

        clusterer = CrisisClusterer()
        texts     = list(df["clean_text"].fillna(""))
        msg_ids   = list(df["message_id"]) if "message_id" in df.columns else None
        ref_labels = list(df["class_label"]) if has_class_label else None

        topic_df, clust_metrics = clusterer.fit_transform(
            texts,
            message_ids=msg_ids,
            embed_cache_path=str(embed_cache_path) if embed_cache_path else None,
            reference_labels=ref_labels,
        )
        n_topics    = int(clust_metrics.get("n_topics", -1))
        nmi         = clust_metrics.get("nmi", NOT_AVAILABLE)
        sil_2d      = clust_metrics.get("silhouette_2d", NOT_AVAILABLE)
        outlier_rate = clust_metrics.get("outlier_rate", NOT_AVAILABLE)

        result["bertopic"] = {
            "n_topics":     n_topics,
            "nmi":          nmi,
            "silhouette_2d": sil_2d,
            "outlier_rate": outlier_rate,
            "baseline_nmi": CLUSTERING_BASELINE_NMI,
            "nmi_delta": (
                round(nmi - CLUSTERING_BASELINE_NMI, 4)
                if isinstance(nmi, float) else NOT_AVAILABLE
            ),
            "nmi_note": (
                "NMI measures cluster–taxonomy alignment, not cluster purity. "
                "Labels required for external validity; set to NOT_AVAILABLE otherwise."
            ) if not has_class_label else None,
            "topic_df_path": NOT_AVAILABLE,  # populated after save
        }
        logger.info(
            "BERTopic — n_topics=%d | NMI=%.4f | Silhouette2D=%.4f | outlier_rate=%.3f",
            n_topics,
            nmi if isinstance(nmi, float) else float("nan"),
            sil_2d if isinstance(sil_2d, float) else float("nan"),
            outlier_rate if isinstance(outlier_rate, float) else float("nan"),
        )

    except ImportError as e:
        result["bertopic"] = {
            "status": NOT_AVAILABLE,
            "reason": (
                f"BERTopic dependencies not installed: {e}. "
                "Install with: pip install bertopic umap-learn hdbscan FlagEmbedding faiss-cpu"
            ),
        }
        logger.warning("BERTopic clustering skipped: %s", e)
        topic_df = None
    except Exception as e:  # noqa: BLE001
        result["bertopic"] = {
            "status": "error",
            "reason": str(e),
            "traceback": traceback.format_exc(),
        }
        logger.error("BERTopic error: %s", e)
        topic_df = None

    result["topic_df"] = topic_df if "topic_df" not in result else result.get("topic_df")
    return result


# --------------------------------------------------------------------------
# 3. RAG Evaluation
# --------------------------------------------------------------------------


def evaluate_rag(
    df: pd.DataFrame,
    dev_mode: bool = False,
    k: int = 8,
) -> Dict[str, Any]:
    """
    Evaluate the RAG pipeline on the available corpus.

    Evaluation strategy
    -------------------
    * Corpus-derived EvalSamples are built from test-split rows using
      ``build_starter_eval_samples`` (label-based proxy; not human-annotated).
    * If ``class_label`` is unavailable, free-text query samples are used
      with empty ``relevant_ids``, and P/R are marked NOT_AVAILABLE.
    * Precision@k, Recall@k, MRR, and unsupported-claim counts are computed
      only from actual retrieval outputs.

    Important caveats
    -----------------
    * Auto-generated EvalSamples (n_per_label=3) are a rough proxy.
      Human annotation of ``relevant_ids`` is required for meaningful P/R.
    * LLM generative backend is optional; pipeline falls back to extractive
      summaries automatically.
    * unsupported_count=0 in extractive mode because no LLM fabrication
      is possible; this should NOT be compared to generative mode.

    Returns
    -------
    dict with aggregate metrics and per-query details.
    """
    result: Dict[str, Any] = {"mode": "rag", "status": "ok"}

    if dev_mode and len(df) > 300:
        df = df.sample(n=300, random_state=RANDOM_STATE).reset_index(drop=True)
        logger.info("DEV MODE: RAG corpus sampled to %d docs", len(df))

    result["n_corpus"] = len(df)

    # ------------------------------------------------------------------
    # Import RAG module
    # ------------------------------------------------------------------
    try:
        from src.rag_pipeline import (
            CrisisRAG,
            EvalSample,
            build_starter_eval_samples,
            evaluate_rag as _rag_eval_fn,
        )
    except ImportError as e:
        result["status"] = NOT_AVAILABLE
        result["reason"] = f"src.rag_pipeline import failed: {e}"
        logger.warning("RAG eval skipped: %s", e)
        return result

    # ------------------------------------------------------------------
    # Build eval samples
    # ------------------------------------------------------------------
    has_class_label = "class_label" in df.columns
    if has_class_label:
        eval_samples = build_starter_eval_samples(
            df, id_col="message_id", label_col="class_label", n_per_label=3
        )
        logger.info(
            "Built %d corpus-derived EvalSamples (label-based proxy).", len(eval_samples)
        )
    else:
        # Fallback: fixed queries without annotated relevant_ids
        eval_samples = [
            EvalSample(
                query="flood rescue teams deployment",
                relevant_ids=[],
                notes="Fallback query: no class_label column. P/R will be NOT_AVAILABLE.",
            ),
            EvalSample(
                query="hurricane evacuation orders shelter",
                relevant_ids=[],
                notes="Fallback query: no class_label column. P/R will be NOT_AVAILABLE.",
            ),
            EvalSample(
                query="earthquake casualties missing people",
                relevant_ids=[],
                notes="Fallback query: no class_label column. P/R will be NOT_AVAILABLE.",
            ),
        ]
        logger.warning(
            "class_label unavailable — using fixed fallback queries. "
            "P/R/MRR will be NOT_AVAILABLE."
        )

    if not eval_samples:
        result["status"] = NOT_AVAILABLE
        result["reason"] = "No EvalSamples could be constructed."
        return result

    # ------------------------------------------------------------------
    # Build CrisisRAG pipeline
    # ------------------------------------------------------------------
    try:
        rag = CrisisRAG.from_dataframe(df)
    except Exception as e:  # noqa: BLE001
        result["status"] = "error"
        result["reason"] = f"CrisisRAG.from_dataframe failed: {e}"
        logger.error(result["reason"])
        return result

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------
    try:
        rag_eval_output = _rag_eval_fn(rag, eval_samples, k=k)
    except Exception as e:  # noqa: BLE001
        result["status"] = "error"
        result["reason"] = f"evaluate_rag failed: {e}"
        result["traceback"] = traceback.format_exc()
        logger.error(result["reason"])
        return result

    # ------------------------------------------------------------------
    # Extract and annotate metrics
    # ------------------------------------------------------------------
    raw_prec    = rag_eval_output.get("mean_precision_at_k")
    raw_recall  = rag_eval_output.get("mean_recall_at_k")
    raw_mrr     = rag_eval_output.get("mean_mrr")
    raw_unsup   = rag_eval_output.get("mean_unsupported_count")

    any_relevant = any(len(s.relevant_ids) > 0 for s in eval_samples)

    result.update({
        "mean_precision_at_k": (
            round(raw_prec,   4) if isinstance(raw_prec,   float) and any_relevant
            else NOT_AVAILABLE
        ),
        "mean_recall_at_k": (
            round(raw_recall, 4) if isinstance(raw_recall, float) and any_relevant
            else NOT_AVAILABLE
        ),
        "mean_mrr": (
            round(raw_mrr,    4) if isinstance(raw_mrr,    float) and any_relevant
            else NOT_AVAILABLE
        ),
        "mean_unsupported_count": (
            round(raw_unsup,  4) if isinstance(raw_unsup, float) else NOT_AVAILABLE
        ),
        "k":                    k,
        "n_eval_samples":       len(eval_samples),
        "relevant_ids_sourced": "class_label_proxy" if has_class_label else "none",
        "baseline_precision_at_k": RAG_BASELINE_PRECISION_AT_K,
        "precision_delta": (
            round(raw_prec - RAG_BASELINE_PRECISION_AT_K, 4)
            if isinstance(raw_prec, float) and any_relevant else NOT_AVAILABLE
        ),
        "caveat_proxy_labels": (
            "EvalSamples built from corpus label assignments, not human-annotated "
            "ground truth. P@k / R@k are approximate. Replace with human annotation "
            "for publication-quality metrics."
        ),
        "caveat_extractive_mode": (
            "unsupported_count=0 in extractive mode is expected (no LLM hallucination "
            "is possible). Do NOT compare to generative-mode unsupported counts."
        ),
        "per_query": rag_eval_output.get("per_query", []),
    })

    logger.info(
        "RAG — P@%d=%s | R@%d=%s | MRR=%s | n_queries=%d",
        k,
        result["mean_precision_at_k"],
        k,
        result["mean_recall_at_k"],
        result["mean_mrr"],
        len(eval_samples),
    )
    return result


# --------------------------------------------------------------------------
# Plotting utilities
# --------------------------------------------------------------------------


def _plot_confusion_matrix(
    cm: List[List[int]],
    labels: List[str],
    save_path: Path,
    title: str = "Confusion Matrix — Baseline Classifier (Test Split)",
) -> None:
    """Plot and save a labelled confusion matrix."""
    short = [lbl.replace("_", "\n").replace("or\n", "or ") for lbl in labels]
    fig, ax = plt.subplots(figsize=(14, 11))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm, dtype=int),
        display_labels=short,
    )
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45, cmap="Blues")
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved: %s", save_path)


def _plot_per_class_f1(
    per_class: Dict[str, Dict],
    save_path: Path,
    title: str = "Per-Class F1 — Baseline Classifier (Test Split)",
) -> None:
    """Bar chart of per-class F1 scores."""
    labels = list(per_class.keys())
    f1s    = [per_class[lbl]["f1"] for lbl in labels]
    short  = [lbl.replace("_", " ") for lbl in labels]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(short, f1s, color="#3E78B2")
    ax.axvline(x=CLASSIFICATION_BASELINE_MACRO_F1, color="red", linestyle="--",
               linewidth=1.4, label=f"Macro-F1 baseline ({CLASSIFICATION_BASELINE_MACRO_F1})")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1 Score")
    ax.set_title(title, fontsize=12)
    ax.legend(fontsize=9)
    for bar, val in zip(bars, f1s):
        ax.text(min(val + 0.01, 0.97), bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", fontsize=8)
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Per-class F1 bar chart saved: %s", save_path)


def _plot_label_distribution(
    df: pd.DataFrame,
    save_path: Path,
    label_col: str = "class_label",
    split_col: str = "leakage_safe_split",
) -> None:
    """Stacked bar chart of label distribution per split."""
    if label_col not in df.columns:
        logger.warning("Skipping label distribution plot — no '%s' column.", label_col)
        return

    splits = ["train", "val", "test"]
    counts: Dict[str, pd.Series] = {}
    for sp in splits:
        sub = df[df[split_col] == sp]
        if len(sub):
            counts[sp] = sub[label_col].value_counts()

    if not counts:
        return

    all_labels = sorted(df[label_col].unique())
    x = np.arange(len(all_labels))
    width = 0.25
    short = [lbl.replace("_", "\n") for lbl in all_labels]
    colors = ["#3E78B2", "#F4A261", "#2A9D8F"]

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (sp, c) in enumerate(counts.items()):
        vals = [c.get(lbl, 0) for lbl in all_labels]
        ax.bar(x + i * width, vals, width, label=sp, color=colors[i], alpha=0.85)

    ax.set_xticks(x + width)
    ax.set_xticklabels(short, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Label Distribution by Leakage-Safe Split", fontsize=12)
    ax.legend()
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Label distribution plot saved: %s", save_path)


def _plot_rag_retrieval_summary(
    rag_result: Dict[str, Any],
    save_path: Path,
) -> None:
    """Bar chart of RAG retrieval metric summary."""
    metrics = {
        "Precision@k": rag_result.get("mean_precision_at_k"),
        "Recall@k":    rag_result.get("mean_recall_at_k"),
        "MRR":         rag_result.get("mean_mrr"),
    }
    available = {k: v for k, v in metrics.items() if isinstance(v, float)}
    if not available:
        logger.warning("No numeric RAG retrieval metrics to plot.")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(available.keys()), list(available.values()), color="#2A9D8F", alpha=0.85)
    ax.axhline(y=RAG_BASELINE_PRECISION_AT_K, color="red", linestyle="--",
               linewidth=1.3, label=f"P@k baseline ({RAG_BASELINE_PRECISION_AT_K})")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("RAG Retrieval Metrics (Corpus-Derived EvalSamples)", fontsize=11)
    ax.legend(fontsize=9)
    for rect in ax.patches:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.02,
                f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("RAG retrieval summary plot saved: %s", save_path)


# --------------------------------------------------------------------------
# Persist artefacts
# --------------------------------------------------------------------------


def _save_json(obj: Any, path: Path) -> None:
    """Save a dict to JSON, converting numpy types and NOT_AVAILABLE strings."""
    def _default(o: Any) -> Any:
        if isinstance(o, (np.integer, np.int_)):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, pd.DataFrame):
            return f"<DataFrame shape={o.shape}>"
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=_default)
    logger.info("Saved JSON: %s", path)


def _save_artefacts(
    clf_result: Dict[str, Any],
    clust_result: Dict[str, Any],
    rag_result: Dict[str, Any],
    run_meta: Dict[str, Any],
) -> None:
    """Save all predictions, metrics, error cases, and plots."""
    _ensure_dirs()

    ts = run_meta["timestamp"]

    # ---- Classification ----
    if clf_result.get("status") == "ok":
        preds_df: pd.DataFrame = clf_result.pop("predictions_df", pd.DataFrame())
        err_df: pd.DataFrame   = clf_result.pop("error_cases_df", pd.DataFrame())

        if not preds_df.empty:
            p = PREDS_DIR / f"classification_test_predictions_{ts}.csv"
            preds_df.to_csv(p, index=False)
            logger.info("Classification predictions saved: %s", p)

        if not err_df.empty:
            ep = ERROR_CASES_DIR / f"classification_error_cases_{ts}.csv"
            err_df.to_csv(ep, index=False)
            logger.info("Classification error cases saved: %s", ep)

        clf_metrics = {k: v for k, v in clf_result.items()
                       if not isinstance(v, pd.DataFrame)}
        _save_json(clf_metrics, METRICS_DIR / f"classification_metrics_{ts}.json")

        if "confusion_matrix" in clf_result and "label_order" in clf_result:
            _plot_confusion_matrix(
                clf_result["confusion_matrix"],
                clf_result["label_order"],
                PLOTS_DIR / f"confusion_matrix_{ts}.png",
            )
        if "per_class" in clf_result:
            _plot_per_class_f1(
                clf_result["per_class"],
                PLOTS_DIR / f"per_class_f1_{ts}.png",
            )
    else:
        _save_json(clf_result, METRICS_DIR / f"classification_metrics_{ts}.json")

    # ---- Clustering ----
    topic_df = clust_result.pop("topic_df", None)
    if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
        tp = PREDS_DIR / f"clustering_topic_assignments_{ts}.csv"
        topic_df.to_csv(tp, index=False)
        if "bertopic" in clust_result and isinstance(clust_result["bertopic"], dict):
            clust_result["bertopic"]["topic_df_path"] = str(tp)
        logger.info("Clustering topic assignments saved: %s", tp)

    _save_json(clust_result, METRICS_DIR / f"clustering_metrics_{ts}.json")

    # ---- RAG ----
    _save_json(rag_result, METRICS_DIR / f"rag_metrics_{ts}.json")
    _plot_rag_retrieval_summary(rag_result, PLOTS_DIR / f"rag_retrieval_{ts}.png")

    # ---- Run metadata ----
    _save_json(run_meta, PHASE6_OUT / f"run_meta_{ts}.json")
    logger.info("All artefacts saved under %s", PHASE6_OUT)


# --------------------------------------------------------------------------
# Metrics Summary Table (for notebook / display)
# --------------------------------------------------------------------------


def build_summary_table(
    clf_result: Dict[str, Any],
    clust_result: Dict[str, Any],
    rag_result: Dict[str, Any],
) -> pd.DataFrame:
    """
    Assemble a single-page metrics summary table across all three tasks.

    Returns a DataFrame with columns: Task, Metric, Value, Baseline, Delta,
    Notes.  Rows with NOT_AVAILABLE values are included so gaps are visible.
    """
    rows: List[Dict[str, Any]] = []

    def _add(task, metric, value, baseline, note=""):
        delta = (
            round(float(value) - float(baseline), 4)
            if isinstance(value, (int, float)) and isinstance(baseline, (int, float))
            else NOT_AVAILABLE
        )
        rows.append({
            "Task":     task,
            "Metric":   metric,
            "Value":    value if not isinstance(value, float) else round(value, 4),
            "Baseline": baseline,
            "Delta":    delta,
            "Notes":    note,
        })

    # Classification
    _add("Classification", "Macro-F1",
         clf_result.get("macro_f1", NOT_AVAILABLE),
         CLASSIFICATION_BASELINE_MACRO_F1,
         "TF-IDF+LR on leakage-safe test split")
    _add("Classification", "Weighted-F1",
         clf_result.get("weighted_f1", NOT_AVAILABLE),
         NOT_AVAILABLE, "")
    _add("Classification", "Accuracy",
         clf_result.get("accuracy", NOT_AVAILABLE),
         NOT_AVAILABLE, "")
    _add("Classification", "Error Cases",
         clf_result.get("n_error_cases", NOT_AVAILABLE),
         NOT_AVAILABLE, f"n={clf_result.get('n_test', '?')}")

    # Clustering
    dup = clust_result.get("duplicate_detection", {})
    tf_dup = dup.get("tfidf", {}) if isinstance(dup, dict) else {}
    _add("Clustering", "Duplicate F1 (TF-IDF)",
         tf_dup.get("f1", NOT_AVAILABLE),
         DUPLICATE_BASELINE_F1,
         f"threshold={tf_dup.get('threshold', 0.92)}")
    bt = clust_result.get("bertopic", {})
    _add("Clustering", "NMI vs class_label",
         bt.get("nmi", NOT_AVAILABLE) if isinstance(bt, dict) else NOT_AVAILABLE,
         CLUSTERING_BASELINE_NMI,
         "External validity; labels required")
    _add("Clustering", "Silhouette-2D",
         bt.get("silhouette_2d", NOT_AVAILABLE) if isinstance(bt, dict) else NOT_AVAILABLE,
         NOT_AVAILABLE,
         "Internal cohesion on 2D UMAP")
    _add("Clustering", "Outlier Rate",
         bt.get("outlier_rate", NOT_AVAILABLE) if isinstance(bt, dict) else NOT_AVAILABLE,
         NOT_AVAILABLE,
         "Fraction in BERTopic noise cluster -1")

    # RAG
    _add("RAG", f"Precision@{rag_result.get('k', 8)}",
         rag_result.get("mean_precision_at_k", NOT_AVAILABLE),
         RAG_BASELINE_PRECISION_AT_K,
         rag_result.get("caveat_proxy_labels", ""))
    _add("RAG", f"Recall@{rag_result.get('k', 8)}",
         rag_result.get("mean_recall_at_k", NOT_AVAILABLE),
         NOT_AVAILABLE, "")
    _add("RAG", "MRR",
         rag_result.get("mean_mrr", NOT_AVAILABLE),
         NOT_AVAILABLE, "")
    _add("RAG", "Mean Unsupported Claims",
         rag_result.get("mean_unsupported_count", NOT_AVAILABLE),
         NOT_AVAILABLE,
         rag_result.get("caveat_extractive_mode", ""))

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Documented limitations and research gaps
# --------------------------------------------------------------------------

DOCUMENTED_LIMITATIONS = {
    "failure_cases": [
        {
            "id": "F1",
            "title": "Short / ambiguous tweets misclassified across semantic neighbours",
            "description": (
                "TF-IDF+LR confuses short tweets (≤5 tokens) that overlap lexically "
                "across classes, e.g. 'people need help' triggers both "
                "'requests_or_urgent_needs' and 'rescue_volunteering_or_donation_effort'. "
                "DeBERTa reduces but does not eliminate this error mode."
            ),
            "evidence": "Phase 3 per-class F1; error_cases CSV, top confusion pairs.",
            "mitigation": "Requires >3 tokens filter or multi-label annotation.",
        },
        {
            "id": "F2",
            "title": "High cosine similarity ≠ identical incident",
            "description": (
                "Near-duplicate detection flags tweet pairs with cosine ≥ 0.92 as "
                "candidates for human review, not confirmed duplicates. Two tweets "
                "from different disaster events can share identical phrasing (e.g. "
                "'flooding has affected thousands of families'). The candidate flag "
                "must never be treated as ground truth without verification."
            ),
            "evidence": "DuplicateDetector docstring; Phase 4 README.",
            "mitigation": "Human review step mandatory before deduplication.",
        },
        {
            "id": "F3",
            "title": "Extractive RAG summaries lack cross-document reasoning",
            "description": (
                "Extractive fallback mode concatenates retrieved snippets without "
                "synthesising them. When retrieved messages contradict each other "
                "(e.g. conflicting death toll estimates) the summary does not resolve "
                "the conflict, leaving the reader to judge. EvalMetrics "
                "unsupported_count=0 in extractive mode does not signal quality."
            ),
            "evidence": "RAGResult.mode field; EvalMetrics docstring caveats.",
            "mitigation": "Use generative backend with explicit unknown-flagging prompt.",
        },
    ],
    "dataset_bias": [
        {
            "id": "B1",
            "title": "English-language bias",
            "description": (
                "HumAID contains primarily English tweets. Crises in non-Anglophone "
                "regions (e.g. Cyclone Idai in Mozambique) are represented mainly "
                "through international media coverage rather than local survivor "
                "voices. This inflates coverage of infrastructure damage and deflates "
                "first-person need requests for non-English speakers."
            ),
        },
        {
            "id": "B2",
            "title": "Imbalanced class support in the 2k sample",
            "description": (
                "The humaid_sample_2k.csv subset has only 91 test rows; "
                "'missing_or_found_people' has far fewer instances than "
                "'not_humanitarian', making per-class F1 estimates for minority "
                "classes unreliable. Bootstrap confidence intervals should be "
                "reported on minority classes."
            ),
        },
        {
            "id": "B3",
            "title": "Event distribution not representative of all disaster types",
            "description": (
                "Training events are dominated by North American hurricanes and "
                "California wildfires. South Asian flood events and African cyclones "
                "appear only in the test split, introducing event-type distribution "
                "shift. F1 generalisation to, e.g., drought or conflict events is "
                "unvalidated."
            ),
        },
    ],
    "resource_limits": [
        {
            "id": "R1",
            "title": "BGE-M3 / GPU not available in sandbox",
            "description": (
                "FlagEmbedding (BGE-M3) and FAISS-GPU require a CUDA device and "
                "~2 GB VRAM. This evaluation environment has no GPU, so BGE-M3 "
                "clustering and dense-retrieval RAG fall back to TF-IDF. All "
                "NOT_AVAILABLE entries for 'bge' duplicate detection and BERTopic "
                "metrics reflect this constraint, not model quality."
            ),
            "workaround": "Run full pipeline in Colab with T4 GPU (see COLAB_INSTRUCTIONS.md).",
        },
        {
            "id": "R2",
            "title": "Full HumAID JSONL not included in repository",
            "description": (
                "Raw HumAID JSONL files (~76 k rows) are not redistributed here. "
                "classification eval on the full dataset (macro-F1 ≈ 0.72 with "
                "TF-IDF+LR) requires the full processed CSV. The 2k sample has "
                "no class_label column and supports only limited evaluation."
            ),
            "workaround": "Download HumAID from asonam.cpsc.ucalgary.ca or contact authors.",
        },
        {
            "id": "R3",
            "title": "LLM API keys optional; generative RAG not evaluated by default",
            "description": (
                "Generative RAG requires either a HF model download (flan-t5-base "
                "~300 MB, Llama-3.2 ~2.4 GB) or an API key (ANTHROPIC_API_KEY / "
                "OPENAI_API_KEY). In the absence of these, the pipeline runs "
                "extractive mode. Comparative generative vs extractive metrics are "
                "therefore NOT_AVAILABLE in the default run."
            ),
            "workaround": "Set ANTHROPIC_API_KEY or OPENAI_API_KEY; see rag_pipeline.py header.",
        },
    ],
    "research_gaps": [
        {
            "id": "G1",
            "title": "Cross-lingual crisis classification remains an open problem",
            "evidence_base": (
                "Existing work (Alam et al. 2021, HumAID paper; Crisis-BERT, 2022) "
                "demonstrates strong English F1 (≥0.80 macro) but limited "
                "multilingual transfer. mBERT and XLM-R show 10–15 pp F1 drops on "
                "Spanish/French crisis tweets (Neppalli et al. 2018). "
                "CrisisLens currently processes English only."
            ),
            "gap": (
                "No publicly available labelled crisis dataset covers Arabic, Swahili, "
                "or Bengali at scale. Existing multilingual models have not been "
                "fine-tuned on domain-specific humanitarian vocabulary."
            ),
            "suggested_direction": (
                "Zero-shot cross-lingual transfer via XLM-R fine-tuned on HumAID "
                "English, evaluated on Arabic CrisisMMD subset (Alam et al. 2018). "
                "Alternatively, machine-translation augmentation of HumAID with "
                "back-translation consistency filtering."
            ),
        },
        {
            "id": "G2",
            "title": "Retrieval evaluation lacks scalable human annotation",
            "evidence_base": (
                "Corpus-derived EvalSamples (this module) use class-label proxies as "
                "relevance ground truth — a known limitation also found in early "
                "MS-MARCO construction (Nguyen et al. 2016). Precision@k and "
                "Recall@k computed against proxy labels conflate retrieval quality "
                "with label-taxonomy alignment."
            ),
            "gap": (
                "No human-annotated relevance judgements exist for crisis-tweet RAG. "
                "The NOTE_ON_EVAL docstring in rag_pipeline.py explicitly documents "
                "this gap: relevant_ids are intentionally empty and require human "
                "annotation before P/R metrics are meaningful."
            ),
            "suggested_direction": (
                "Crowdsourced annotation via crisis-experienced volunteers (e.g. "
                "Digital Humanitarian Network) using TREC-style pooling: run "
                "5 queries × top-20 retrieved messages per annotator, ~10 annotators, "
                "IAA via Fleiss κ. Estimated effort: 2 annotation sprints × 4 hours."
            ),
        },
        {
            "id": "G3",
            "title": "Temporal concept drift across disaster events not modelled",
            "evidence_base": (
                "The leakage-safe event split reveals that test events (Cyclone Idai "
                "2019, Pakistan Earthquake 2019) have different vocabulary distributions "
                "than training events (Harvey 2017, Kerala 2018). "
                "This distribution shift is documented in event_split_manifest.json. "
                "F1 on unseen event types is expected to degrade further for events "
                "not represented in the HumAID taxonomy (e.g. drought, conflict)."
            ),
            "gap": (
                "No continual-learning or domain-adaptation mechanism exists in the "
                "current pipeline. A model trained today and deployed on a 2025 "
                "disaster may encounter new terminology (e.g. social-platform slang) "
                "absent from 2015–2019 training data."
            ),
            "suggested_direction": (
                "Evaluate catastrophic forgetting under a temporal stream of HumAID "
                "events (earliest → latest). Explore EWC (Kirkpatrick et al. 2017) "
                "or LoRA adapter fine-tuning on new events without full retraining. "
                "Establish a rolling-window benchmark: re-evaluate every 12 months "
                "using newly annotated crisis data from IFRC / UN OCHA tweet archives."
            ),
        },
    ],
}


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------


def run_evaluation(
    processed_csv: Optional[Path] = None,
    model_path: Optional[Path] = None,
    dev_mode: bool = True,
    skip_clustering: bool = False,
    skip_rag: bool = False,
) -> Dict[str, Any]:
    """
    Orchestrate the full Phase 6 evaluation.

    Returns a dict with keys: classification, clustering, rag,
    summary_table, limitations, run_meta.
    """
    _ensure_dirs()
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_meta: Dict[str, Any] = {
        "timestamp":     ts,
        "dev_mode":      dev_mode,
        "processed_csv": str(processed_csv) if processed_csv else NOT_AVAILABLE,
        "model_path":    str(model_path) if model_path else NOT_AVAILABLE,
        "python_version": sys.version,
        "skip_clustering": skip_clustering,
        "skip_rag":        skip_rag,
    }
    logger.info("=== CrisisLens Phase 6 Evaluation — %s ===", ts)

    # ---- Load data ----
    df = _load_processed_csv(processed_csv, require_class_label=False)
    if df is None:
        logger.error("Cannot load any dataset; evaluation aborted.")
        return {"error": "dataset not found"}

    has_label = "class_label" in df.columns
    logger.info(
        "Dataset loaded: %d rows, class_label=%s",
        len(df), "present" if has_label else "ABSENT"
    )

    if "leakage_safe_split" not in df.columns:
        logger.warning(
            "leakage_safe_split column missing — cannot create proper splits. "
            "Treating all rows as test data for classification."
        )
        test_df  = df.copy()
        train_df = pd.DataFrame(columns=df.columns)
        val_df   = pd.DataFrame(columns=df.columns)
    else:
        train_df, val_df, test_df = _split_data(df)

    # ---- Plot label distribution ----
    if has_label:
        _plot_label_distribution(
            df,
            PLOTS_DIR / f"label_distribution_{ts}.png",
        )

    # ---- 1. Classification ----
    logger.info("--- Task 1: Classification ---")
    clf_result = evaluate_classification(test_df, model_path=model_path, dev_mode=dev_mode)

    # ---- 2. Clustering ----
    if not skip_clustering:
        logger.info("--- Task 2: Clustering ---")
        clust_result = evaluate_clustering(df, dev_mode=dev_mode)
    else:
        clust_result = {"mode": "clustering", "status": NOT_AVAILABLE, "reason": "skipped"}

    # ---- 3. RAG ----
    if not skip_rag:
        logger.info("--- Task 3: RAG ---")
        rag_result = evaluate_rag(df, dev_mode=dev_mode)
    else:
        rag_result = {"mode": "rag", "status": NOT_AVAILABLE, "reason": "skipped"}

    # ---- Summary table ----
    summary_table = build_summary_table(clf_result, clust_result, rag_result)
    summary_path  = METRICS_DIR / f"summary_table_{ts}.csv"
    summary_table.to_csv(summary_path, index=False)
    logger.info("Summary table saved: %s", summary_path)

    # ---- Limitations ----
    lim_path = PHASE6_OUT / f"documented_limitations_{ts}.json"
    _save_json(DOCUMENTED_LIMITATIONS, lim_path)

    # ---- Persist all artefacts ----
    _save_artefacts(clf_result, clust_result, rag_result, run_meta)

    logger.info("=== Phase 6 evaluation complete — artefacts under %s ===", PHASE6_OUT)

    return {
        "classification": clf_result,
        "clustering":     clust_result,
        "rag":            rag_result,
        "summary_table":  summary_table,
        "limitations":    DOCUMENTED_LIMITATIONS,
        "run_meta":       run_meta,
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CrisisLens Phase 6 Evaluation")
    p.add_argument(
        "--mode", choices=["dev", "full"], default="dev",
        help="dev = fast subset run; full = all available data"
    )
    p.add_argument(
        "--processed_csv", default=None,
        help="Path to processed CSV with class_label + leakage_safe_split"
    )
    p.add_argument(
        "--model_path", default=None,
        help="Path to saved BaselineClassifier .pkl (default: outputs/models/baseline_tfidf_lr.pkl)"
    )
    p.add_argument(
        "--skip_clustering", action="store_true",
        help="Skip clustering evaluation (useful when heavy deps unavailable)"
    )
    p.add_argument(
        "--skip_rag", action="store_true",
        help="Skip RAG evaluation"
    )
    p.add_argument(
        "--test", action="store_true",
        help="Run unit tests and exit"
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.test:
        # Delegate to the test suite defined below
        from tests.test_evaluation import run_tests
        run_tests()
        sys.exit(0)

    results = run_evaluation(
        processed_csv  = Path(args.processed_csv) if args.processed_csv else None,
        model_path     = Path(args.model_path)    if args.model_path    else None,
        dev_mode       = (args.mode == "dev"),
        skip_clustering= args.skip_clustering,
        skip_rag       = args.skip_rag,
    )

    # Print summary table to stdout
    print("\n=== Phase 6 Evaluation Summary ===")
    print(results["summary_table"].to_string(index=False))
    print(f"\nFull artefacts saved under: {PHASE6_OUT}")
