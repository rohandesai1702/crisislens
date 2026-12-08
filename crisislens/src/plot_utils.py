"""
src/plot_utils.py
-----------------
CrisisLens Phase 3 — Visualisation Utilities

Functions
---------
plot_confusion_matrix   : normalised + raw count heatmap
plot_per_class_f1       : horizontal bar chart of per-class F1
plot_comparison_bar     : side-by-side comparison of baseline vs DeBERTa
plot_label_distribution : class counts per split (diagnostic)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for servers
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Compact label display
_LABEL_SHORT = {
    "caution_and_advice":                      "caution",
    "displaced_people_and_evacuations":         "displaced",
    "infrastructure_and_utility_damage":        "infra_damage",
    "injured_or_dead_people":                  "injured_dead",
    "missing_or_found_people":                 "missing",
    "not_humanitarian":                        "not_hum",
    "other_relevant_information":              "other_info",
    "requests_or_urgent_needs":               "requests",
    "rescue_volunteering_or_donation_effort":  "rescue_vol",
    "sympathy_and_support":                   "sympathy",
}

FIGURE_DPI = 150
CMAP = "Blues"


def _short(label: str) -> str:
    return _LABEL_SHORT.get(label, label.replace("_", "\n"))


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str | Path] = None,
    figsize: tuple = (12, 10),
) -> plt.Figure:
    """
    Plot a normalised confusion matrix with raw counts as annotations.

    Rows = true labels, Columns = predicted labels.
    Diagonal = correct predictions (darker = better).
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    short_labels = [_short(l) for l in labels]
    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=CMAP, vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (row-normalised)")

    n = len(labels)
    thresh = 0.5
    for i in range(n):
        for j in range(n):
            count = cm[i, j]
            val   = cm_norm[i, j]
            color = "white" if val > thresh else "black"
            if count > 0:
                ax.text(j, i, f"{count}", ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_labels, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=10)
    ax.set_ylabel("True Label", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=12)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# Per-class F1 bar chart
# ---------------------------------------------------------------------------

def plot_per_class_f1(
    metrics: Dict,
    title: str = "Per-class F1",
    save_path: Optional[str | Path] = None,
    figsize: tuple = (10, 6),
) -> plt.Figure:
    """Horizontal bar chart: per-class F1, sorted descending, with support."""
    per_class = metrics["per_class"]
    labels = sorted(per_class, key=lambda l: per_class[l]["f1"])
    f1s     = [per_class[l]["f1"] for l in labels]
    precs   = [per_class[l]["precision"] for l in labels]
    recs    = [per_class[l]["recall"] for l in labels]
    supps   = [per_class[l]["support"] for l in labels]

    macro_f1 = metrics["macro_f1"]

    y = np.arange(len(labels))
    bar_h = 0.55

    fig, ax = plt.subplots(figsize=figsize, dpi=FIGURE_DPI)
    bars = ax.barh(y, f1s, height=bar_h, color="#4472C4", alpha=0.85, label="F1")
    ax.barh(y, precs, height=bar_h * 0.3, color="#ED7D31", alpha=0.9, label="Precision",
            left=0, zorder=5)
    ax.barh(y, recs,  height=bar_h * 0.3, color="#70AD47", alpha=0.9, label="Recall",
            left=0, zorder=4)

    # Annotate support
    for i, (f1, supp) in enumerate(zip(f1s, supps)):
        ax.text(min(f1 + 0.01, 0.99), i, f"n={supp}", va="center", fontsize=7, color="dimgrey")

    # Macro F1 reference line
    ax.axvline(macro_f1, color="crimson", linestyle="--", linewidth=1.5,
               label=f"Macro F1 = {macro_f1:.3f}")

    ax.set_yticks(y)
    ax.set_yticklabels([_short(l) for l in labels], fontsize=8)
    ax.set_xlabel("Score", fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=FIGURE_DPI)
    return fig


# ---------------------------------------------------------------------------
# Model comparison bar
# ---------------------------------------------------------------------------

def plot_comparison_bar(
    baseline_metrics: Dict,
    deberta_metrics: Dict,
    save_path: Optional[str | Path] = None,
    figsize: tuple = (12, 6),
) -> plt.Figure:
    """
    Side-by-side comparison: Baseline vs DeBERTa per-class F1, plus summary panel.
    """
    all_labels = sorted(
        set(baseline_metrics["per_class"]) | set(deberta_metrics["per_class"])
    )

    baseline_f1s = [baseline_metrics["per_class"].get(l, {}).get("f1", 0.0) for l in all_labels]
    deberta_f1s  = [deberta_metrics["per_class"].get(l,  {}).get("f1", 0.0) for l in all_labels]
    short_labels = [_short(l) for l in all_labels]

    x = np.arange(len(all_labels))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=FIGURE_DPI,
                             gridspec_kw={"width_ratios": [3, 1]})

    # Left: per-class F1
    ax = axes[0]
    ax.bar(x - w/2, baseline_f1s, width=w, label="TF-IDF + LR", color="#4472C4", alpha=0.85)
    ax.bar(x + w/2, deberta_f1s,  width=w, label="DeBERTa-v3-small",  color="#ED7D31", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score", fontsize=10)
    ax.set_title("Per-class F1: Baseline vs DeBERTa (held-out test)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(baseline_metrics["macro_f1"],  color="#4472C4", linestyle="--", linewidth=1, alpha=0.6)
    ax.axhline(deberta_metrics["macro_f1"],   color="#ED7D31", linestyle="--", linewidth=1, alpha=0.6)

    # Right: summary stats
    ax2 = axes[1]
    ax2.axis("off")
    cols = ["Metric", "Baseline", "DeBERTa", "Δ"]
    rows = [
        ["Macro F1",    f"{baseline_metrics['macro_f1']:.3f}",      f"{deberta_metrics['macro_f1']:.3f}",      _delta(baseline_metrics['macro_f1'],      deberta_metrics['macro_f1'])],
        ["Precision",   f"{baseline_metrics['macro_precision']:.3f}", f"{deberta_metrics['macro_precision']:.3f}", _delta(baseline_metrics['macro_precision'], deberta_metrics['macro_precision'])],
        ["Recall",      f"{baseline_metrics['macro_recall']:.3f}",   f"{deberta_metrics['macro_recall']:.3f}",   _delta(baseline_metrics['macro_recall'],   deberta_metrics['macro_recall'])],
        ["Weighted F1", f"{baseline_metrics['weighted_f1']:.3f}",    f"{deberta_metrics['weighted_f1']:.3f}",    _delta(baseline_metrics['weighted_f1'],    deberta_metrics['weighted_f1'])],
        ["Accuracy",    f"{baseline_metrics['accuracy']:.3f}",       f"{deberta_metrics['accuracy']:.3f}",       _delta(baseline_metrics['accuracy'],       deberta_metrics['accuracy'])],
    ]
    tbl = ax2.table(
        cellText=rows, colLabels=cols,
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.6)
    ax2.set_title("Summary", fontsize=10, fontweight="bold", pad=8)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=FIGURE_DPI)
    return fig


def _delta(a: float, b: float) -> str:
    d = b - a
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.3f}"


# ---------------------------------------------------------------------------
# Label distribution (diagnostic)
# ---------------------------------------------------------------------------

def plot_label_distribution(
    train_df,
    val_df,
    test_df,
    save_path: Optional[str | Path] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """Plot class-count bar charts for each split (diagnostic)."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=FIGURE_DPI, sharey=False)
    for ax, (df, name) in zip(axes, [(train_df, "train"), (val_df, "val"), (test_df, "test")]):
        if "class_label" not in df.columns or len(df) == 0:
            ax.set_title(f"{name} (no labels)")
            continue
        counts = df["class_label"].value_counts()
        short  = [_short(l) for l in counts.index]
        ax.barh(short, counts.values, color="#4472C4", alpha=0.8)
        ax.set_title(f"{name} (n={len(df):,})", fontsize=9, fontweight="bold")
        ax.set_xlabel("Count", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Label Distribution by Split", fontsize=11, fontweight="bold")
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=FIGURE_DPI)
    return fig
