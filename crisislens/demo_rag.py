"""
demo_rag.py
-----------
Runnable demo for CrisisLens Phase 5 RAG Pipeline.

Runs without a GPU on the included 2k-row sample CSV.
The demo uses extractive mode by default (no LLM download required).

Usage
-----
::

    # From the crisislens/ directory:
    python demo_rag.py

    # With Flan-T5 generative mode (downloads ~300 MB on first run):
    python demo_rag.py --llm flan-t5

    # With Anthropic API:
    ANTHROPIC_API_KEY=sk-ant-… python demo_rag.py --llm anthropic

    # Save outputs:
    python demo_rag.py --output_dir outputs/rag_demo
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

# Make sure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("demo_rag")


def main() -> None:
    parser = argparse.ArgumentParser(description="CrisisLens Phase 5 RAG Demo")
    parser.add_argument(
        "--csv",
        default="data/processed/humaid_sample_2k.csv",
        help="Path to the processed CSV (default: 2k sample)",
    )
    parser.add_argument(
        "--llm",
        default=None,
        choices=["flan-t5", "llama", "anthropic", "openai"],
        help="LLM backend to use for generative summaries (default: extractive fallback)",
    )
    parser.add_argument("--k", type=int, default=6, help="Messages to retrieve per query")
    parser.add_argument(
        "--hybrid_alpha",
        type=float,
        default=0.7,
        help="Dense score weight for hybrid retrieval (1.0 = dense only)",
    )
    parser.add_argument(
        "--embed_cache",
        default="outputs/embeddings/demo_vecs.npy",
        help="Path to cache embeddings (speeds up subsequent runs)",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Directory to save results as JSON (optional)",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        default=True,
        help="Use a 200-row dev subset for speed (default: True)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Use the full CSV (overrides --dev)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------ #
    # 1. Load data                                                          #
    # ------------------------------------------------------------------ #
    csv_path = Path(args.csv)
    if not csv_path.exists():
        logger.error("CSV not found: %s", csv_path)
        sys.exit(1)

    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows from %s", len(df), csv_path)

    if not args.full:
        df = df.head(200).reset_index(drop=True)
        logger.info("Dev mode: using first %d rows", len(df))

    # ------------------------------------------------------------------ #
    # 2. Build RAG pipeline                                                 #
    # ------------------------------------------------------------------ #
    from src.rag_pipeline import CrisisRAG, build_starter_eval_samples, evaluate_rag  # noqa: E402

    logger.info("Building CrisisRAG pipeline …")
    rag = CrisisRAG.from_dataframe(
        df=df,
        embed_cache_path=args.embed_cache if not args.full else None,
        preferred_llm=args.llm,
        k=args.k,
        hybrid_alpha=args.hybrid_alpha,
    )

    # ------------------------------------------------------------------ #
    # 3. Example queries                                                    #
    # ------------------------------------------------------------------ #
    queries = [
        "hurricane evacuation orders and shelter locations",
        "flood rescue teams missing people",
        "earthquake casualties injured dead",
        "wildfire smoke air quality",
        "donation volunteering relief effort",
    ]

    all_results = []
    for q in queries:
        print()
        result = rag.query(q)
        result.pretty_print()
        all_results.append(result.to_dict())

    # ------------------------------------------------------------------ #
    # 4. ID-based retrieval demo                                            #
    # ------------------------------------------------------------------ #
    sample_ids = df["message_id"].head(3).tolist()
    print("\n--- ID-based retrieval ---")
    id_result = rag.query_by_ids(
        message_ids=sample_ids,
        context_query="sample messages",
    )
    id_result.pretty_print()
    all_results.append(id_result.to_dict())

    # ------------------------------------------------------------------ #
    # 5. Starter evaluation (label-based, honest proxy)                    #
    # ------------------------------------------------------------------ #
    if "class_label" in df.columns:
        print("\n--- Starter evaluation (label-based proxy) ---")
        eval_samples = build_starter_eval_samples(df, n_per_label=2)
        if eval_samples:
            eval_report = evaluate_rag(rag, eval_samples[:3], k=args.k)
            agg = eval_report["aggregate"]
            print(f"Aggregate over {agg['n_samples']} samples (k={agg['k']}):")
            print(f"  Precision@k = {agg['mean_precision_at_k']}")
            print(f"  Recall@k    = {agg['mean_recall_at_k']}")
            print(f"  MRR         = {agg['mean_mrr']}")
            print(
                "\nNOTE: These metrics use class-label membership as a proxy for "
                "relevance and are suitable for sanity-checking only.\n"
                "Replace with human-annotated eval_samples for real evaluation."
            )
            all_results.append({"eval_report": eval_report})

    # ------------------------------------------------------------------ #
    # 6. Save outputs                                                       #
    # ------------------------------------------------------------------ #
    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        out_file = out / "rag_demo_results.json"
        with open(out_file, "w") as fh:
            json.dump(all_results, fh, indent=2, default=str)
        print(f"\nResults saved to {out_file}")


if __name__ == "__main__":
    main()
