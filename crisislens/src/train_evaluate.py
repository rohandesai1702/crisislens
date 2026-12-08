"""
src/train_evaluate.py
---------------------
CrisisLens Phase 3 — Training & Evaluation Entry Point

Runs the full Phase 3 pipeline:
  1. Verify dataset schema and event split (REQUIRED before any training)
  2. Train TF-IDF + LR baseline
  3. (Optional) Fine-tune DeBERTa-v3-small
  4. Evaluate BOTH models on held-out test set (cyclone_idai + pakistan_earthquake)
  5. Generate plots: confusion matrix, per-class F1 bar, model comparison
  6. Save all artefacts: models, metrics JSON, predictions CSV, plots

Run modes
---------
  python src/train_evaluate.py --mode dev       # quick dev run (500 rows/split)
  python src/train_evaluate.py --mode full      # full dataset, baseline only
  python src/train_evaluate.py --mode full --deberta  # full + DeBERTa (needs GPU)

Required flags
--------------
  --data_dir      path to raw HumAID JSONL files   (default: data/raw)
  --processed_csv path to pre-built processed CSV  (alternative to --data_dir)

See COLAB_INSTRUCTIONS.md for the GPU fine-tuning workflow.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---- project root on path ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import (
    BaselineClassifier,
    DeBERTaClassifier,
    compute_metrics,
    load_split_data,
    save_predictions,
)
from src.plot_utils import (
    plot_comparison_bar,
    plot_confusion_matrix,
    plot_per_class_f1,
)
from src.schema_verify import verify_schema_and_splits

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUTS = PROJECT_ROOT / "outputs"
MODELS_DIR   = OUTPUTS / "models"
METRICS_DIR  = OUTPUTS / "metrics"
PLOTS_DIR    = OUTPUTS / "plots"
PREDS_DIR    = OUTPUTS / "predictions"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CrisisLens Phase 3 training & evaluation")
    p.add_argument("--mode", choices=["dev", "full"], default="dev",
                   help="dev = 500 rows/split; full = entire dataset")
    p.add_argument("--data_dir", default="data/raw",
                   help="Directory with train.jsonl / dev.jsonl / test.jsonl")
    p.add_argument("--processed_csv", default=None,
                   help="Pre-built processed CSV with class_label column")
    p.add_argument("--deberta", action="store_true",
                   help="Also fine-tune DeBERTa (requires GPU + transformers)")
    p.add_argument("--deberta_model", default="microsoft/deberta-v3-small",
                   help="HuggingFace model name for fine-tuning")
    p.add_argument("--skip_verify", action="store_true",
                   help="Skip schema/split verification (not recommended)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Step 0: Schema & split verification gate
# ---------------------------------------------------------------------------

def run_verification(data_dir: str, processed_csv: str | None) -> bool:
    logger.info("=" * 60)
    logger.info("STEP 0: Schema & Event-Split Verification")
    logger.info("=" * 60)
    ok = verify_schema_and_splits(
        data_dir=data_dir,
        processed_csv=processed_csv,
        manifest_path=str(PROJECT_ROOT / "data/processed/event_split_manifest.json"),
    )
    if not ok:
        logger.error(
            "Verification FAILED. Fix schema issues before proceeding to training.\n"
            "Common causes:\n"
            "  - humaid_sample_2k.csv is missing class_label (see README)\n"
            "  - Raw JSONL files not in data/raw/ (download from HumAID GitHub)\n"
            "  - event_split_manifest.json missing from data/processed/"
        )
    return ok


# ---------------------------------------------------------------------------
# Step 1: Baseline
# ---------------------------------------------------------------------------

def run_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dev_run: bool,
) -> dict:
    logger.info("=" * 60)
    logger.info("STEP 1: TF-IDF + Logistic Regression Baseline")
    logger.info("=" * 60)

    clf = BaselineClassifier(
        max_features=10_000 if dev_run else 50_000,
        ngram_range=(1, 2),
        C=5.0,
        max_iter=500 if dev_run else 1_000,
    )
    clf.fit(train_df["clean_text"], train_df["class_label"])

    logger.info("Evaluating on HELD-OUT test set …")
    y_pred_test = clf.predict(test_df["clean_text"])
    metrics = compute_metrics(
        list(test_df["class_label"]), y_pred_test,
        label_names=clf.classes_,
    )

    logger.info("Baseline — Macro F1 (test): %.4f", metrics["macro_f1"])
    print("\n" + metrics["classification_report"])

    # Validate (val)
    y_pred_val = clf.predict(val_df["clean_text"])
    val_metrics = compute_metrics(
        list(val_df["class_label"]), y_pred_val,
        label_names=clf.classes_,
    )
    logger.info("Baseline — Macro F1 (val): %.4f", val_metrics["macro_f1"])

    # Persist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    clf.save(MODELS_DIR / "baseline_tfidf_lr.pkl")
    save_predictions(test_df, y_pred_test, metrics, PREDS_DIR, model_name="baseline")
    _save_metrics(metrics, "baseline", dev_run=dev_run)

    return {"model": clf, "test_metrics": metrics, "val_metrics": val_metrics,
            "y_pred": y_pred_test}


# ---------------------------------------------------------------------------
# Step 2: DeBERTa (optional)
# ---------------------------------------------------------------------------

def run_deberta(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_name: str,
    dev_run: bool,
) -> dict | None:
    logger.info("=" * 60)
    logger.info("STEP 2: DeBERTa Fine-tuning")
    logger.info("=" * 60)

    try:
        import torch
        logger.info("CUDA available: %s | Device: %s",
                    torch.cuda.is_available(),
                    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        if not torch.cuda.is_available():
            logger.warning(
                "No GPU detected. DeBERTa fine-tuning on CPU is extremely slow "
                "and not recommended for the full dataset. "
                "Use Google Colab (see COLAB_INSTRUCTIONS.md) for GPU training."
            )
    except ImportError:
        logger.error(
            "torch not installed. DeBERTa requires:\n"
            "  pip install transformers>=4.40 datasets torch accelerate\n"
            "This environment has no network access. See COLAB_INSTRUCTIONS.md."
        )
        return None

    deberta_dir = MODELS_DIR / "deberta"
    clf = DeBERTaClassifier(
        model_name=model_name,
        max_length=128,
        batch_size=16 if dev_run else 32,
        num_epochs=2 if dev_run else 4,
        output_dir=deberta_dir,
        fp16=True,
    )

    try:
        clf.fit(train_df, val_df)
    except Exception as exc:
        logger.error("DeBERTa training failed: %s", exc)
        logger.info("Hint: Check GPU memory, transformers version, model name.")
        return None

    y_pred_test = clf.predict(list(test_df["clean_text"]))
    metrics = compute_metrics(
        list(test_df["class_label"]), y_pred_test,
        label_names=list(clf.id2label.values()),
    )

    logger.info("DeBERTa — Macro F1 (test): %.4f", metrics["macro_f1"])
    print("\n" + metrics["classification_report"])

    save_predictions(test_df, y_pred_test, metrics, PREDS_DIR, model_name="deberta")
    _save_metrics(metrics, "deberta", dev_run=dev_run)

    return {"model": clf, "test_metrics": metrics, "y_pred": y_pred_test}


# ---------------------------------------------------------------------------
# Step 3: Plots
# ---------------------------------------------------------------------------

def run_plots(
    test_df: pd.DataFrame,
    baseline_results: dict,
    deberta_results: dict | None,
) -> None:
    logger.info("=" * 60)
    logger.info("STEP 3: Generating Plots")
    logger.info("=" * 60)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    labels = baseline_results["test_metrics"]["label_order"]

    # Confusion matrix — baseline
    plot_confusion_matrix(
        y_true=list(test_df["class_label"]),
        y_pred=baseline_results["y_pred"],
        labels=labels,
        title="Baseline (TF-IDF + LR) — Confusion Matrix (test)",
        save_path=PLOTS_DIR / "baseline_confusion_matrix.png",
    )

    # Per-class F1 — baseline
    plot_per_class_f1(
        metrics=baseline_results["test_metrics"],
        title="Baseline — Per-class F1 (test)",
        save_path=PLOTS_DIR / "baseline_per_class_f1.png",
    )

    if deberta_results is not None:
        plot_confusion_matrix(
            y_true=list(test_df["class_label"]),
            y_pred=deberta_results["y_pred"],
            labels=deberta_results["test_metrics"]["label_order"],
            title="DeBERTa-v3-small — Confusion Matrix (test)",
            save_path=PLOTS_DIR / "deberta_confusion_matrix.png",
        )
        plot_per_class_f1(
            metrics=deberta_results["test_metrics"],
            title="DeBERTa — Per-class F1 (test)",
            save_path=PLOTS_DIR / "deberta_per_class_f1.png",
        )
        plot_comparison_bar(
            baseline_metrics=baseline_results["test_metrics"],
            deberta_metrics=deberta_results["test_metrics"],
            save_path=PLOTS_DIR / "model_comparison.png",
        )
        logger.info("Model comparison plot saved.")

    logger.info("Plots saved to %s", PLOTS_DIR)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_metrics(metrics: dict, model_name: str, dev_run: bool) -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_dev" if dev_run else "_full"
    path = METRICS_DIR / f"{model_name}_metrics{suffix}.json"
    out = {k: v for k, v in metrics.items() if k != "classification_report"}
    out["run_mode"] = "dev" if dev_run else "full"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    logger.info("Metrics saved to %s", path)


def print_summary(baseline: dict, deberta: dict | None) -> None:
    print("\n" + "=" * 60)
    print("PHASE 3 SUMMARY — HELD-OUT TEST SET")
    print("=" * 60)
    bm = baseline["test_metrics"]
    print(f"  Baseline (TF-IDF + LR):")
    print(f"    Macro F1:        {bm['macro_f1']:.4f}")
    print(f"    Macro Precision: {bm['macro_precision']:.4f}")
    print(f"    Macro Recall:    {bm['macro_recall']:.4f}")
    print(f"    Weighted F1:     {bm['weighted_f1']:.4f}")
    print(f"    Accuracy:        {bm['accuracy']:.4f}")
    if deberta is not None:
        dm = deberta["test_metrics"]
        delta = dm["macro_f1"] - bm["macro_f1"]
        print(f"\n  DeBERTa-v3-small (fine-tuned):")
        print(f"    Macro F1:        {dm['macro_f1']:.4f}  (Δ = {delta:+.4f} vs baseline)")
        print(f"    Macro Precision: {dm['macro_precision']:.4f}")
        print(f"    Macro Recall:    {dm['macro_recall']:.4f}")
        print(f"    Weighted F1:     {dm['weighted_f1']:.4f}")
        print(f"    Accuracy:        {dm['accuracy']:.4f}")
    print("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    dev_run = (args.mode == "dev")

    logger.info("CrisisLens Phase 3 | mode=%s | deberta=%s", args.mode, args.deberta)

    # Step 0 — Verify
    if not args.skip_verify:
        ok = run_verification(args.data_dir, args.processed_csv)
        if not ok:
            sys.exit(1)

    # Load data
    logger.info("Loading data (dev_run=%s) …", dev_run)
    train_df, val_df, test_df = load_split_data(
        data_dir=args.data_dir,
        processed_csv=args.processed_csv,
        dev_run=dev_run,
        dev_n=500,
    )

    logger.info(
        "Test events in this evaluation:\n%s",
        test_df["event_id"].value_counts().to_string() if "event_id" in test_df.columns
        else "(event_id not in df)",
    )

    # Step 1 — Baseline
    baseline_results = run_baseline(train_df, val_df, test_df, dev_run)

    # Step 2 — DeBERTa (optional)
    deberta_results = None
    if args.deberta:
        deberta_results = run_deberta(
            train_df, val_df, test_df,
            model_name=args.deberta_model,
            dev_run=dev_run,
        )

    # Step 3 — Plots
    run_plots(test_df, baseline_results, deberta_results)

    # Summary
    print_summary(baseline_results, deberta_results)


if __name__ == "__main__":
    main()
