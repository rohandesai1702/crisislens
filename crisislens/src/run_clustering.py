"""
src/run_clustering.py
---------------------
CrisisLens Phase 4 — Clustering & Duplicate Detection Entry Point

Run modes
---------
  python src/run_clustering.py --mode dev        # 200 rows, memory check
  python src/run_clustering.py --mode full       # full dataset (needs GPU for speed)
  python src/run_clustering.py --mode dup_only   # skip BERTopic, only duplicates
  python src/run_clustering.py --mode topics_only # skip duplicate detection

Required flags
--------------
  --processed_csv  path to Phase-2 processed CSV with clean_text + message_id
                   (must include class_label if NMI evaluation is desired)

Optional flags
--------------
  --output_dir     output directory (default: outputs/clustering)
  --embed_cache    path to cache/load BGE-M3 .npy embeddings
  --threshold      cosine similarity threshold for duplicate detection (default: 0.92)
  --no_threshold_search  skip the threshold sweep (saves time)
  --model          BGE model name (default: BAAI/bge-m3)

See COLAB_INSTRUCTIONS_PHASE4.md for step-by-step GPU setup.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import (
    CrisisEmbedder,
    CrisisClusterer,
    DuplicateDetector,
    run_phase4,
    save_clustering_results,
)
from src.plot_clustering import (
    plot_duplicate_comparison_bar,
    plot_pr_curve,
    plot_threshold_sweep,
    plot_topic_words,
    plot_umap_labels,
    plot_umap_topics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUTS_BASE  = PROJECT_ROOT / "outputs"
CLUSTER_DIR   = OUTPUTS_BASE / "clustering"
PLOTS_DIR     = OUTPUTS_BASE / "plots" / "phase4"
EMBED_CACHE   = OUTPUTS_BASE / "embeddings" / "bge_m3_vecs.npy"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CrisisLens Phase 4 — Clustering")
    p.add_argument(
        "--mode",
        choices=["dev", "full", "dup_only", "topics_only"],
        default="dev",
        help="dev=200 rows (memory check); full=all rows; dup_only / topics_only",
    )
    p.add_argument("--processed_csv", default=None,
                   help="Path to processed CSV (must have clean_text + message_id)")
    p.add_argument("--output_dir",    default=str(CLUSTER_DIR))
    p.add_argument("--embed_cache",   default=str(EMBED_CACHE))
    p.add_argument("--threshold",     type=float, default=0.92,
                   help="Cosine similarity threshold for duplicate detection")
    p.add_argument("--no_threshold_search", action="store_true")
    p.add_argument("--model",         default="BAAI/bge-m3")
    return p.parse_args()


def load_data(processed_csv: str | None) -> pd.DataFrame:
    """Load Phase-2 data from processed CSV."""
    if processed_csv is None:
        # Try default Phase-2 sample CSV (no class_label)
        default = PROJECT_ROOT / "data" / "processed" / "humaid_sample_2k.csv"
        if default.exists():
            logger.warning(
                "No --processed_csv given. Using default sample: %s\n"
                "NMI evaluation will be skipped (no class_label column).",
                default,
            )
            processed_csv = str(default)
        else:
            raise FileNotFoundError(
                "No processed CSV found. Provide --processed_csv path/to/processed.csv.\n"
                "The full processed CSV is built from raw HumAID JSONL via Phase-2 loader.\n"
                "See README_PHASE3.md for download instructions."
            )

    df = pd.read_csv(processed_csv)
    required = {"message_id", "clean_text"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"processed_csv is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )
    logger.info(
        "Loaded %d rows from %s (has class_label: %s)",
        len(df), processed_csv, "class_label" in df.columns,
    )
    return df


def run_plots(
    dup_results: dict,
    topic_df: pd.DataFrame,
    eval_metrics: dict,
    threshold_results: dict | None,
    df: pd.DataFrame,
) -> None:
    """Generate and save all Phase 4 plots."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Duplicate detection: method comparison ---
    if dup_results["bge_metrics"] and dup_results["tfidf_metrics"]:
        plot_duplicate_comparison_bar(
            bge_metrics=dup_results["bge_metrics"],
            tfidf_metrics=dup_results["tfidf_metrics"],
            save_path=PLOTS_DIR / "duplicate_comparison_bar.png",
        )
        logger.info("Saved duplicate_comparison_bar.png")

    # --- Threshold sweep ---
    if threshold_results and threshold_results.get("results_table"):
        plot_threshold_sweep(
            results_table=threshold_results["results_table"],
            save_path=PLOTS_DIR / "threshold_sweep.png",
        )
        plot_pr_curve(
            results_table=threshold_results["results_table"],
            save_path=PLOTS_DIR / "pr_curve.png",
        )
        logger.info("Saved threshold_sweep.png, pr_curve.png")

    # --- BERTopic plots ---
    if not topic_df.empty and "umap_2d" in eval_metrics:
        umap_2d = eval_metrics["umap_2d"]
        topics  = list(topic_df["topic_id"])

        plot_umap_topics(
            umap_2d=umap_2d,
            topics=topics,
            title="BERTopic Clusters — UMAP Projection",
            save_path=PLOTS_DIR / "umap_topics.png",
        )

        if "class_label" in df.columns and len(df) == len(topic_df):
            plot_umap_labels(
                umap_2d=umap_2d,
                labels=list(df["class_label"]),
                title="Class Labels — UMAP Projection",
                save_path=PLOTS_DIR / "umap_class_labels.png",
            )

        if eval_metrics.get("top_words_per_topic"):
            plot_topic_words(
                top_words=eval_metrics["top_words_per_topic"],
                save_path=PLOTS_DIR / "topic_words.png",
            )
        logger.info("Saved UMAP and topic-words plots to %s", PLOTS_DIR)


def print_summary(
    dup_results: dict,
    eval_metrics: dict,
    threshold_results: dict | None,
    mode: str,
) -> None:
    print("\n" + "=" * 65)
    print("PHASE 4 SUMMARY")
    print("=" * 65)

    bm = dup_results.get("bge_metrics", {})
    tm = dup_results.get("tfidf_metrics", {})
    t  = dup_results.get("threshold_used", "?")

    print(f"\n  Duplicate Detection  (threshold = {t})")
    print(f"  {'Method':<12}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}  {'# Pairs':>8}")
    print(f"  {'BGE-M3':<12}  {bm.get('precision',0):>9.4f}  {bm.get('recall',0):>9.4f}"
          f"  {bm.get('f1',0):>9.4f}  {bm.get('n_pairs',0):>8,}")
    print(f"  {'TF-IDF':<12}  {tm.get('precision',0):>9.4f}  {tm.get('recall',0):>9.4f}"
          f"  {tm.get('f1',0):>9.4f}  {tm.get('n_pairs',0):>8,}")

    if threshold_results:
        print(f"\n  Best threshold (BGE-M3):  {threshold_results.get('best_bge_threshold','?')}"
              f"  (F1 = {threshold_results.get('best_bge_f1','?'):.4f})")
        print(f"  Best threshold (TF-IDF):  {threshold_results.get('best_tfidf_threshold','?')}"
              f"  (F1 = {threshold_results.get('best_tfidf_f1','?'):.4f})")

    if eval_metrics:
        print(f"\n  BERTopic")
        print(f"    Topics:           {eval_metrics.get('n_topics', '?')}")
        print(f"    Outliers:         {eval_metrics.get('n_outliers', '?')} "
              f"({eval_metrics.get('outlier_rate', 0)*100:.1f}%)")
        if "nmi" in eval_metrics:
            print(f"    NMI (vs labels):  {eval_metrics['nmi']:.4f}")
        if "silhouette_2d" in eval_metrics and eval_metrics["silhouette_2d"] is not None:
            print(f"    Silhouette (2D):  {eval_metrics['silhouette_2d']:.4f}")

    print("=" * 65)
    print("\nNOTE: High similarity ≠ identical incident.")
    print("      All 'duplicate' pairs are candidates for human review.\n")


def main() -> None:
    args = parse_args()

    logger.info("CrisisLens Phase 4 | mode=%s | threshold=%.3f", args.mode, args.threshold)

    df = load_data(args.processed_csv)

    dev_run     = (args.mode == "dev")
    run_ber     = (args.mode not in ("dup_only",))
    run_dup     = (args.mode not in ("topics_only",))
    run_thresh  = not args.no_threshold_search

    if not run_dup:
        # topics_only: just run BERTopic
        embedder  = CrisisEmbedder(model_name=args.model)
        clusterer = CrisisClusterer(embedder=embedder)
        ref_labels = list(df["class_label"]) if "class_label" in df.columns else None
        topic_df, eval_metrics = clusterer.fit_transform(
            texts=list(df["clean_text"].fillna("")),
            message_ids=list(df["message_id"]),
            embed_cache_path=args.embed_cache,
            reference_labels=ref_labels,
        )
        save_clustering_results(
            topic_df=topic_df,
            eval_metrics=eval_metrics,
            annotated_df=pd.DataFrame(),
            comparison_df=pd.DataFrame(),
            threshold_results=None,
            output_dir=args.output_dir,
        )
        run_plots({}, topic_df, eval_metrics, None, df)
        return

    results = run_phase4(
        df=df,
        output_dir=args.output_dir,
        embed_cache_path=args.embed_cache,
        threshold=args.threshold,
        dev_run=dev_run,
        dev_n=200,
        run_bertopic=run_ber,
        run_threshold_search=run_thresh,
        text_col="clean_text",
        id_col="message_id",
        label_col="class_label",
    )

    run_plots(
        dup_results=results["duplicate_results"],
        topic_df=results["topic_df"],
        eval_metrics=results["eval_metrics"],
        threshold_results=results["threshold_results"],
        df=df,
    )

    print_summary(
        dup_results=results["duplicate_results"],
        eval_metrics=results["eval_metrics"],
        threshold_results=results["threshold_results"],
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
