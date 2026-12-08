"""
src/plot_clustering.py
----------------------
CrisisLens Phase 4 — Clustering & Duplicate-Detection Visualisations

Functions
---------
plot_similarity_histogram       : BGE-M3 vs TF-IDF pairwise-similarity distributions
plot_pr_curve                   : Precision-Recall trade-off across thresholds
plot_threshold_sweep            : P / R / F1 vs threshold for both methods
plot_umap_topics                : 2-D UMAP scatter coloured by BERTopic cluster
plot_umap_labels                : 2-D UMAP scatter coloured by class_label
plot_topic_words                : horizontal bar charts of top-words per topic
plot_duplicate_comparison_bar   : precision / recall / F1: BGE-M3 vs TF-IDF

All functions accept an optional *save_path* and return a matplotlib Figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

FIGURE_DPI = 150
_PALETTE = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _save(fig: plt.Figure, path: Optional[str | Path]) -> plt.Figure:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# Similarity histogram
# ---------------------------------------------------------------------------

def plot_similarity_histogram(
    bge_sims: List[float],
    tfidf_sims: List[float],
    threshold: float = 0.92,
    title: str = "Pairwise Similarity Distribution",
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (10, 4),
) -> plt.Figure:
    """
    Side-by-side histograms of BGE-M3 and TF-IDF pairwise similarities.

    Shows distribution of ALL pair similarities (not just above threshold),
    with the detection threshold marked as a dashed vertical line.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=FIGURE_DPI, sharey=False)
    for ax, sims, name, colour in zip(
        axes,
        [bge_sims, tfidf_sims],
        ["BGE-M3", "TF-IDF"],
        ["#4472C4", "#ED7D31"],
    ):
        ax.hist(sims, bins=50, color=colour, alpha=0.8, edgecolor="none")
        ax.axvline(threshold, color="crimson", linestyle="--", linewidth=1.5,
                   label=f"threshold={threshold:.2f}")
        ax.set_xlabel("Cosine Similarity", fontsize=9)
        ax.set_ylabel("Pair Count", fontsize=9)
        ax.set_title(f"{name} ({len(sims):,} pairs)", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# Threshold sweep
# ---------------------------------------------------------------------------

def plot_threshold_sweep(
    results_table: List[Dict],
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (12, 5),
) -> plt.Figure:
    """
    Plot Precision, Recall, and F1 vs threshold for both BGE-M3 and TF-IDF.
    The F1-maximising threshold for each method is annotated.
    """
    thresholds = [r["threshold"] for r in results_table]
    fig, axes  = plt.subplots(1, 2, figsize=figsize, dpi=FIGURE_DPI, sharey=True)

    for ax, method, prefix in zip(axes, ["BGE-M3", "TF-IDF"], ["bge", "tfidf"]):
        ps = [r[f"{prefix}_precision"] for r in results_table]
        rs = [r[f"{prefix}_recall"]    for r in results_table]
        fs = [r[f"{prefix}_f1"]        for r in results_table]

        ax.plot(thresholds, ps, label="Precision", color="#4472C4", linewidth=1.8)
        ax.plot(thresholds, rs, label="Recall",    color="#ED7D31", linewidth=1.8)
        ax.plot(thresholds, fs, label="F1",        color="#70AD47", linewidth=2.0,
                linestyle="--")

        best_t = thresholds[int(np.argmax(fs))]
        best_f = max(fs)
        ax.axvline(best_t, color="crimson", linestyle=":", linewidth=1.2)
        ax.annotate(
            f"F1={best_f:.3f}\nt={best_t:.2f}",
            xy=(best_t, best_f),
            xytext=(best_t + 0.01, best_f - 0.08),
            fontsize=8, color="crimson",
        )

        ax.set_xlabel("Threshold", fontsize=9)
        ax.set_ylabel("Score", fontsize=9)
        ax.set_title(f"{method} — Threshold vs P/R/F1", fontsize=10, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Threshold Selection: Duplicate Detection", fontsize=11, fontweight="bold")
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# Precision-Recall curve
# ---------------------------------------------------------------------------

def plot_pr_curve(
    results_table: List[Dict],
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (6, 5),
) -> plt.Figure:
    """PR curve (Precision vs Recall at varying thresholds) for both methods."""
    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)

    for method, prefix, colour in [
        ("BGE-M3", "bge",   "#4472C4"),
        ("TF-IDF", "tfidf", "#ED7D31"),
    ]:
        ps = [r[f"{prefix}_precision"] for r in results_table]
        rs = [r[f"{prefix}_recall"]    for r in results_table]
        ax.plot(rs, ps, label=method, color=colour, linewidth=2.0)

    ax.set_xlabel("Recall", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_title("Precision-Recall Curve — Duplicate Detection", fontsize=11,
                 fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# UMAP scatter — BERTopic clusters
# ---------------------------------------------------------------------------

def plot_umap_topics(
    umap_2d: np.ndarray | List,
    topics: List[int],
    topic_labels: Optional[Dict[int, str]] = None,
    title: str = "BERTopic Clusters (2D UMAP)",
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (10, 7),
    alpha: float = 0.6,
    point_size: float = 6.0,
) -> plt.Figure:
    """
    2-D UMAP scatter plot coloured by BERTopic cluster assignment.
    Outlier points (topic == -1) are shown in grey.
    """
    umap_2d = np.array(umap_2d)
    topics  = np.array(topics)

    unique_topics = sorted(set(t for t in topics if t != -1))
    n_topics = len(unique_topics)
    cmap     = cm.get_cmap("tab20", max(n_topics, 1))

    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)

    # Outliers first (grey)
    mask_out = topics == -1
    if mask_out.any():
        ax.scatter(
            umap_2d[mask_out, 0], umap_2d[mask_out, 1],
            c="lightgrey", s=point_size, alpha=0.3, label="Outlier (-1)",
        )

    # Clusters
    for i, tid in enumerate(unique_topics):
        mask = topics == tid
        label = (topic_labels or {}).get(tid, f"Topic {tid}")
        ax.scatter(
            umap_2d[mask, 0], umap_2d[mask, 1],
            c=[cmap(i)], s=point_size, alpha=alpha,
            label=label[:35],  # truncate long topic labels
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("UMAP-1", fontsize=9)
    ax.set_ylabel("UMAP-2", fontsize=9)
    if n_topics <= 15:
        ax.legend(
            fontsize=7, markerscale=2, loc="best",
            bbox_to_anchor=(1.01, 1), borderaxespad=0,
        )
    else:
        ax.text(
            0.98, 0.02, f"{n_topics} topics",
            transform=ax.transAxes, fontsize=9, ha="right",
        )
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# UMAP scatter — class_label
# ---------------------------------------------------------------------------

def plot_umap_labels(
    umap_2d: np.ndarray | List,
    labels: List[str],
    title: str = "Class Labels (2D UMAP)",
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (10, 7),
    alpha: float = 0.6,
    point_size: float = 6.0,
) -> plt.Figure:
    """
    2-D UMAP scatter coloured by class_label.
    Useful to check alignment of topic clusters with humanitarian categories.
    """
    umap_2d       = np.array(umap_2d)
    unique_labels = sorted(set(labels))
    cmap          = cm.get_cmap("tab10", len(unique_labels))
    label_to_int  = {l: i for i, l in enumerate(unique_labels)}

    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)
    for i, lbl in enumerate(unique_labels):
        mask = np.array(labels) == lbl
        ax.scatter(
            umap_2d[mask, 0], umap_2d[mask, 1],
            c=[cmap(i)], s=point_size, alpha=alpha,
            label=lbl.replace("_", " ")[:30],
        )

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("UMAP-1", fontsize=9)
    ax.set_ylabel("UMAP-2", fontsize=9)
    ax.legend(
        fontsize=7, markerscale=2,
        bbox_to_anchor=(1.01, 1), borderaxespad=0, loc="upper left",
    )
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# Top-words per topic
# ---------------------------------------------------------------------------

def plot_topic_words(
    top_words: Dict[int, List[str]],
    n_cols: int = 3,
    save_path: Optional[str | Path] = None,
    max_topics: int = 12,
) -> plt.Figure:
    """
    Grid of horizontal bar charts showing top words per BERTopic cluster.

    Parameters
    ----------
    top_words  : {topic_id: [word1, word2, …]}
    n_cols     : number of subplot columns
    max_topics : cap to avoid huge figures
    """
    topics = sorted(top_words.keys())[:max_topics]
    n_rows = max(1, (len(topics) + n_cols - 1) // n_cols)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 4, n_rows * 2.5),
        dpi=FIGURE_DPI,
    )
    axes_flat = np.array(axes).flatten() if hasattr(axes, "__len__") else [axes]

    for ax, tid in zip(axes_flat, topics):
        words = top_words[tid][:10]
        scores = list(range(len(words), 0, -1))
        ax.barh(words, scores, color=_PALETTE[tid % len(_PALETTE)], alpha=0.8)
        ax.set_title(f"Topic {tid}", fontsize=9, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("Rank Score", fontsize=7)
        ax.invert_yaxis()

    for ax in axes_flat[len(topics):]:
        ax.axis("off")

    fig.suptitle("BERTopic — Top Words per Cluster", fontsize=11, fontweight="bold")
    plt.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# BGE-M3 vs TF-IDF comparison bar
# ---------------------------------------------------------------------------

def plot_duplicate_comparison_bar(
    bge_metrics: Dict,
    tfidf_metrics: Dict,
    title: str = "Duplicate Detection: BGE-M3 vs TF-IDF",
    save_path: Optional[str | Path] = None,
    figsize: Tuple = (8, 4),
) -> plt.Figure:
    """
    Side-by-side bar chart comparing Precision, Recall, F1 for both methods.
    """
    metric_names = ["Precision", "Recall", "F1"]
    bge_vals   = [bge_metrics["precision"],   bge_metrics["recall"],   bge_metrics["f1"]]
    tfidf_vals = [tfidf_metrics["precision"], tfidf_metrics["recall"], tfidf_metrics["f1"]]

    x = np.arange(len(metric_names))
    w = 0.35

    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)
    bars1 = ax.bar(x - w/2, bge_vals,   width=w, label="BGE-M3",  color="#4472C4", alpha=0.85)
    bars2 = ax.bar(x + w/2, tfidf_vals, width=w, label="TF-IDF",  color="#ED7D31", alpha=0.85)

    for bar in (*bars1, *bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2, h + 0.01,
            f"{h:.3f}", ha="center", va="bottom", fontsize=8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return _save(fig, save_path)
