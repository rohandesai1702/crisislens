"""
src/clustering.py
-----------------
CrisisLens Phase 4 — Semantic Clustering & Duplicate Detection

Implements four capabilities:
  1. Sentence embeddings via BAAI/bge-m3 (FlagEmbedding or sentence-transformers)
  2. Cosine-similarity index with FAISS (IndexFlatIP on L2-normalised vectors)
  3. Near-duplicate detection comparing BGE-M3 vs TF-IDF cosine similarity
  4. Topic clustering with BERTopic, evaluated with valid reference metrics

Design decisions & caveats
---------------------------
* IDs are NEVER modified — message_id values from Phase 2 loader are preserved
  exactly throughout; no surrogate IDs are generated here.
* High cosine similarity does NOT prove identical incidents.  Two tweets can use
  the same phrasing to describe different events.  All "duplicate" pairs are
  annotated as *candidates* and must be reviewed by a human analyst.
* Embeddings are cached to disk as .npy arrays so re-runs skip the GPU step.
* Memory: BGE-M3 produces 1024-dim float32 vectors.  2 000 rows ≈ 8 MB; full
  HumAID (~76 k rows) ≈ 300 MB.  Always test with dev_n ≤ 500 first.
* Threshold selection: the reported threshold is chosen to maximise F1 on the
  validation split using labelled duplicate pairs (exact text-match pairs from
  Phase 2 `flag_exact_dup`).  The precise value and the precision/recall
  trade-off are documented in threshold_search_results.json.

Usage (CPU-only, no GPU):
    from src.clustering import (
        CrisisEmbedder, FaissIndex, DuplicateDetector, CrisisClusterer
    )
    embedder = CrisisEmbedder()
    vecs = embedder.encode(texts, cache_path="outputs/embeddings/vecs.npy")
    index = FaissIndex.build(vecs)
    detector = DuplicateDetector(embedder)
    results = detector.run(df, threshold=0.92)
    clusterer = CrisisClusterer()
    topic_df  = clusterer.fit_transform(texts, message_ids)

Contributors: Kanish Shah
"""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_BGE_MODEL = "BAAI/bge-m3"
DEFAULT_EMBED_DIM = 1024          # BGE-M3 output dimension
DEFAULT_DUP_THRESHOLD = 0.92     # starting point; calibrated in threshold search
TFIDF_MAX_FEATURES = 50_000
MIN_CLUSTER_SIZE = 5             # BERTopic HDBSCAN min_cluster_size

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """Row-wise L2-normalise; returns float32 copy."""
    vecs = vecs.astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-10)
    return vecs / norms


# ---------------------------------------------------------------------------
# 1. Embedder — BAAI/bge-m3
# ---------------------------------------------------------------------------


class CrisisEmbedder:
    """
    Thin wrapper around BAAI/bge-m3 that supports two backends:

    * **FlagEmbedding** (preferred — installs as `pip install FlagEmbedding`).
    * **sentence-transformers** (fallback — `pip install sentence-transformers`).

    Both backends produce L2-normalised 1024-dim float32 vectors so that
    inner-product in FAISS equals cosine similarity.

    Parameters
    ----------
    model_name   : HuggingFace model ID (default BAAI/bge-m3)
    batch_size   : sentences per forward pass (32 works on T4 GPU / 16 GB RAM)
    use_fp16     : half-precision inference (GPU only; ignored on CPU)
    device       : 'cuda', 'cpu', or None (auto-detect)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_BGE_MODEL,
        batch_size: int = 32,
        use_fp16: bool = True,
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.use_fp16   = use_fp16
        self.device     = device or self._auto_device()
        self._model     = None

    # ------------------------------------------------------------------
    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ------------------------------------------------------------------
    def _load_model(self) -> None:
        """Lazy-load; tries FlagEmbedding first, then sentence-transformers."""
        if self._model is not None:
            return

        # --- try FlagEmbedding ---
        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore
            logger.info("Loading BGE-M3 via FlagEmbedding (backend=FlagEmbedding)")
            fp16 = self.use_fp16 and (self.device == "cuda")
            self._model = BGEM3FlagModel(
                self.model_name,
                use_fp16=fp16,
                device=self.device,
            )
            self._backend = "flag_embedding"
            return
        except ImportError:
            logger.warning(
                "FlagEmbedding not installed; falling back to sentence-transformers.\n"
                "  pip install FlagEmbedding   (preferred)\n"
                "  pip install sentence-transformers  (fallback)"
            )

        # --- fallback: sentence-transformers ---
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            logger.info("Loading BGE-M3 via sentence-transformers (backend=ST)")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._backend = "sentence_transformers"
            return
        except ImportError as exc:
            raise ImportError(
                "Neither FlagEmbedding nor sentence-transformers is installed.\n"
                "Install one of:\n"
                "  pip install FlagEmbedding\n"
                "  pip install sentence-transformers\n"
                "See COLAB_INSTRUCTIONS_PHASE4.md for the full setup."
            ) from exc

    # ------------------------------------------------------------------
    def encode(
        self,
        texts: List[str],
        cache_path: Optional[str | Path] = None,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts to L2-normalised float32 vectors.

        If *cache_path* is given and the .npy file already exists, it is
        loaded without running the model (fast re-runs).  The shape of the
        cached array is validated against len(texts).

        Parameters
        ----------
        texts        : input strings (clean_text preferred)
        cache_path   : optional .npy path for caching
        show_progress: log progress every 500 rows

        Returns
        -------
        np.ndarray  shape (n, 1024), float32, L2-normalised
        """
        if cache_path is not None:
            cache_path = Path(cache_path)
            if cache_path.exists():
                vecs = np.load(cache_path)
                if vecs.shape[0] == len(texts):
                    logger.info(
                        "Loaded cached embeddings from %s  shape=%s",
                        cache_path, vecs.shape,
                    )
                    return vecs.astype(np.float32)
                logger.warning(
                    "Cache shape mismatch (%d rows cached vs %d texts); re-encoding.",
                    vecs.shape[0], len(texts),
                )

        self._load_model()
        logger.info("Encoding %d texts with %s …", len(texts), self.model_name)

        vecs = self._encode_batched(texts, show_progress)
        vecs = _l2_normalize(vecs)

        if cache_path is not None:
            _ensure_dir(cache_path.parent)
            np.save(cache_path, vecs)
            logger.info("Embeddings cached to %s  shape=%s", cache_path, vecs.shape)

        return vecs

    # ------------------------------------------------------------------
    def _encode_batched(self, texts: List[str], show_progress: bool) -> np.ndarray:
        """Backend-aware batched encoding."""
        if self._backend == "flag_embedding":
            output = self._model.encode(
                texts,
                batch_size=self.batch_size,
                max_length=512,
                return_dense=True,
                return_sparse=False,
                return_colbert_vecs=False,
            )
            return np.array(output["dense_vecs"], dtype=np.float32)

        # sentence-transformers backend
        import torch
        all_vecs = []
        n = len(texts)
        for start in range(0, n, self.batch_size):
            batch = texts[start : start + self.batch_size]
            with torch.no_grad():
                vecs = self._model.encode(
                    batch,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                    show_progress_bar=False,
                )
            all_vecs.append(vecs)
            if show_progress and (start % 500 == 0):
                logger.info("  encoded %d / %d", min(start + self.batch_size, n), n)
        return np.vstack(all_vecs).astype(np.float32)

    # ------------------------------------------------------------------
    def memory_estimate_mb(self, n_texts: int, dim: int = DEFAULT_EMBED_DIM) -> float:
        """Estimate RAM usage for storing n float32 vectors (MB)."""
        return n_texts * dim * 4 / (1024 ** 2)

    @staticmethod
    def memory_warning(n_texts: int, threshold_mb: float = 512.0) -> None:
        """Warn if embedding array would exceed threshold_mb."""
        est = n_texts * DEFAULT_EMBED_DIM * 4 / (1024 ** 2)
        if est > threshold_mb:
            warnings.warn(
                f"Estimated embedding memory: {est:.0f} MB for {n_texts} texts. "
                "Consider batching or reducing n_texts.",
                ResourceWarning,
                stacklevel=2,
            )


# ---------------------------------------------------------------------------
# 2. FAISS index
# ---------------------------------------------------------------------------


class FaissIndex:
    """
    Cosine-similarity index backed by FAISS IndexFlatIP.

    Because vectors are L2-normalised before insertion, inner product equals
    cosine similarity.  IndexFlatIP performs exact nearest-neighbour search
    with no approximation error — appropriate for ≤ 200 k vectors on CPU.

    Parameters
    ----------
    dim       : embedding dimension (default 1024 for BGE-M3)
    use_gpu   : move index to GPU via faiss.StandardGpuResources (auto if False)
    """

    def __init__(self, dim: int = DEFAULT_EMBED_DIM, use_gpu: bool = False) -> None:
        self.dim     = dim
        self.use_gpu = use_gpu
        self._index  = None
        self._ids: List[str] = []   # message_id strings, position-aligned with vectors

    # ------------------------------------------------------------------
    @classmethod
    def build(
        cls,
        vecs: np.ndarray,
        message_ids: Optional[List[str]] = None,
        use_gpu: bool = False,
    ) -> "FaissIndex":
        """
        Build an index from a float32 matrix of L2-normalised vectors.

        Parameters
        ----------
        vecs        : (n, dim) float32, L2-normalised (from CrisisEmbedder.encode)
        message_ids : optional list of IDs aligned with vecs rows
        use_gpu     : whether to move the index to GPU

        Returns
        -------
        FaissIndex  ready for .search()
        """
        try:
            import faiss  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "faiss is required for FaissIndex.\n"
                "  CPU: pip install faiss-cpu\n"
                "  GPU: pip install faiss-gpu\n"
                "See COLAB_INSTRUCTIONS_PHASE4.md."
            ) from exc

        vecs = vecs.astype(np.float32)
        dim  = vecs.shape[1]
        obj  = cls(dim=dim, use_gpu=use_gpu)

        index = faiss.IndexFlatIP(dim)
        if use_gpu:
            res   = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)

        index.add(vecs)
        obj._index = index
        obj._ids   = list(message_ids) if message_ids is not None else list(range(len(vecs)))

        logger.info(
            "FaissIndex built: %d vectors, dim=%d, use_gpu=%s",
            index.ntotal, dim, use_gpu,
        )
        return obj

    # ------------------------------------------------------------------
    def search(
        self,
        query_vecs: np.ndarray,
        k: int = 10,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find the k nearest neighbours for each query vector.

        Parameters
        ----------
        query_vecs : (n_queries, dim) float32, L2-normalised
        k          : number of neighbours per query (including self at rank 0)

        Returns
        -------
        similarities : (n_queries, k) float32 — cosine similarities
        indices      : (n_queries, k) int64   — position indices into the index
        """
        if self._index is None:
            raise RuntimeError("Index not built. Call FaissIndex.build() first.")
        query_vecs = query_vecs.astype(np.float32)
        similarities, indices = self._index.search(query_vecs, k)
        return similarities, indices

    # ------------------------------------------------------------------
    def get_id(self, position: int) -> str:
        """Look up the message_id at a given index position."""
        return self._ids[position]

    # ------------------------------------------------------------------
    def all_pairs_above_threshold(
        self,
        vecs: np.ndarray,
        threshold: float,
        k: int = 50,
        exclude_self: bool = True,
    ) -> List[Tuple[str, str, float]]:
        """
        Return all (id_a, id_b, similarity) pairs with similarity ≥ threshold.

        Only the upper-triangle is returned (no duplicates of (a,b) vs (b,a)).
        Self-pairs (a == a) are always excluded.

        Parameters
        ----------
        vecs       : full embedding matrix (same order as when index was built)
        threshold  : cosine similarity cutoff
        k          : neighbourhood size for FAISS search (increase if recall matters)
        exclude_self : skip pairs where positional index is identical

        Returns
        -------
        List of (id_a, id_b, similarity) sorted by similarity descending
        """
        sims, idxs = self.search(vecs, k=min(k, self._index.ntotal))
        pairs = []
        seen = set()
        for i, (sim_row, idx_row) in enumerate(zip(sims, idxs)):
            id_a = self._ids[i]
            for sim, j in zip(sim_row, idx_row):
                if j < 0:          # padding from FAISS when k > n
                    continue
                j = int(j)
                if exclude_self and i == j:
                    continue
                if float(sim) < threshold:
                    continue
                id_b  = self._ids[j]
                key   = (min(id_a, id_b), max(id_a, id_b))
                if key in seen:
                    continue
                seen.add(key)
                pairs.append((id_a, id_b, float(sim)))

        pairs.sort(key=lambda x: x[2], reverse=True)
        logger.info(
            "Found %d candidate duplicate pairs at threshold=%.4f", len(pairs), threshold
        )
        return pairs


# ---------------------------------------------------------------------------
# 3. Duplicate Detector
# ---------------------------------------------------------------------------


class DuplicateDetector:
    """
    Near-duplicate detection comparing BAAI/bge-m3 vs TF-IDF cosine similarity.

    Methodology
    -----------
    1. Encode texts with BGE-M3 → L2-normalised vectors.
    2. Also vectorise with TF-IDF (unigrams+bigrams, sublinear_tf).
    3. For both representations, retrieve all pairs above threshold.
    4. Annotate pairs as positive (exact-duplicate by text) or negative.
    5. Sweep thresholds to find the F1-maximising cutoff.
    6. Report precision, recall, F1 at the chosen threshold for both methods.

    IMPORTANT: High similarity is evidence for, not proof of, identical incidents.
    The `is_candidate_duplicate` flag in output DataFrames means "flagged for
    human review", not "confirmed duplicate".

    Parameters
    ----------
    embedder      : fitted CrisisEmbedder (or None to create a default one)
    tfidf_kwargs  : extra kwargs forwarded to TfidfVectorizer
    """

    def __init__(
        self,
        embedder: Optional[CrisisEmbedder] = None,
        tfidf_kwargs: Optional[Dict] = None,
    ) -> None:
        self.embedder = embedder or CrisisEmbedder()
        self.tfidf_kwargs = tfidf_kwargs or {}
        self._tfidf: Optional[TfidfVectorizer] = None

    # ------------------------------------------------------------------
    def run(
        self,
        df: pd.DataFrame,
        threshold: float = DEFAULT_DUP_THRESHOLD,
        embed_cache_path: Optional[str | Path] = None,
        k_neighbours: int = 50,
        text_col: str = "clean_text",
        id_col: str = "message_id",
    ) -> Dict:
        """
        Full duplicate-detection pipeline on a DataFrame.

        Parameters
        ----------
        df               : must contain `id_col` and `text_col`
        threshold        : cosine similarity cutoff (see threshold_selection)
        embed_cache_path : optional path to cache/load BGE-M3 vectors (.npy)
        k_neighbours     : FAISS search breadth (higher = better recall, slower)
        text_col         : column with preprocessed tweet text
        id_col           : column with unique message IDs (never modified)

        Returns
        -------
        dict with keys:
          bge_pairs      : List[Tuple[id_a, id_b, similarity]]
          tfidf_pairs    : List[Tuple[id_a, id_b, similarity]]
          bge_metrics    : {precision, recall, f1, n_pairs, threshold}
          tfidf_metrics  : same structure
          threshold_used : float
          comparison_df  : pd.DataFrame summarising side-by-side pair counts
          annotated_df   : pairs with is_positive_dup annotation
        """
        _validate_df_cols(df, [id_col, text_col])
        texts       = list(df[text_col].fillna(""))
        message_ids = list(df[id_col])

        # --- BGE-M3 ---
        vecs = self.embedder.encode(texts, cache_path=embed_cache_path)
        index = FaissIndex.build(vecs, message_ids=message_ids)
        bge_pairs = index.all_pairs_above_threshold(
            vecs, threshold=threshold, k=k_neighbours
        )

        # --- TF-IDF ---
        tfidf_pairs = self._tfidf_pairs(texts, message_ids, threshold=threshold)

        # --- Annotation: exact-text duplicates are ground-truth positives ---
        gt_pos = _build_positive_set(df, text_col=text_col, id_col=id_col)
        logger.info(
            "Ground-truth positive pairs (exact text match): %d", len(gt_pos)
        )

        bge_metrics   = _eval_pairs(bge_pairs,   gt_pos, threshold, name="BGE-M3")
        tfidf_metrics = _eval_pairs(tfidf_pairs, gt_pos, threshold, name="TF-IDF")

        comparison_df = _make_comparison_df(bge_metrics, tfidf_metrics)

        # Build annotated pair DataFrame
        all_pair_rows = []
        for id_a, id_b, sim in bge_pairs:
            key = (min(id_a, id_b), max(id_a, id_b))
            all_pair_rows.append({
                "id_a": id_a,
                "id_b": id_b,
                "bge_similarity": round(sim, 6),
                "is_candidate_duplicate": True,
                # NOTE: True = exact text match; False = similar but not identical
                "is_positive_dup": key in gt_pos,
            })

        # Enrich with TF-IDF similarities
        tfidf_dict = {
            (min(a, b), max(a, b)): s for a, b, s in tfidf_pairs
        }
        for row in all_pair_rows:
            key = (min(row["id_a"], row["id_b"]), max(row["id_a"], row["id_b"]))
            row["tfidf_similarity"] = round(tfidf_dict.get(key, 0.0), 6)

        annotated_df = pd.DataFrame(all_pair_rows) if all_pair_rows else pd.DataFrame(
            columns=["id_a", "id_b", "bge_similarity", "tfidf_similarity",
                     "is_candidate_duplicate", "is_positive_dup"]
        )

        return {
            "bge_pairs":      bge_pairs,
            "tfidf_pairs":    tfidf_pairs,
            "bge_metrics":    bge_metrics,
            "tfidf_metrics":  tfidf_metrics,
            "threshold_used": threshold,
            "comparison_df":  comparison_df,
            "annotated_df":   annotated_df,
        }

    # ------------------------------------------------------------------
    def threshold_selection(
        self,
        df: pd.DataFrame,
        thresholds: Optional[List[float]] = None,
        embed_cache_path: Optional[str | Path] = None,
        text_col: str = "clean_text",
        id_col: str = "message_id",
    ) -> Dict:
        """
        Sweep similarity thresholds and report P/R/F1 at each value.

        Uses exact-text-match pairs as ground truth.  Returns the threshold
        that maximises F1, with a full results table.

        Parameters
        ----------
        df         : DataFrame with id_col and text_col
        thresholds : list of float thresholds to evaluate (default: 0.70..0.99 step 0.01)

        Returns
        -------
        dict with keys:
          best_threshold : float
          best_f1        : float
          results_table  : List[Dict] — one row per threshold
          method         : 'bge' or 'tfidf' (both are swept)
        """
        if thresholds is None:
            thresholds = [round(t, 2) for t in np.arange(0.70, 1.00, 0.01).tolist()]

        texts       = list(df[text_col].fillna(""))
        message_ids = list(df[id_col])
        gt_pos      = _build_positive_set(df, text_col=text_col, id_col=id_col)

        vecs  = self.embedder.encode(texts, cache_path=embed_cache_path)
        index = FaissIndex.build(vecs, message_ids=message_ids)
        # pre-compute all pairs at lowest threshold for efficiency
        min_t = min(thresholds)
        all_bge   = index.all_pairs_above_threshold(vecs, threshold=min_t, k=50)
        all_tfidf = self._tfidf_pairs(texts, message_ids, threshold=min_t)

        rows = []
        best_bge_f1, best_bge_t = -1.0, thresholds[-1]
        best_tf_f1,  best_tf_t  = -1.0, thresholds[-1]

        for t in thresholds:
            bge_filt   = [(a, b, s) for a, b, s in all_bge   if s >= t]
            tfidf_filt = [(a, b, s) for a, b, s in all_tfidf if s >= t]
            bm = _eval_pairs(bge_filt,   gt_pos, t, name="BGE-M3")
            tm = _eval_pairs(tfidf_filt, gt_pos, t, name="TF-IDF")
            rows.append({
                "threshold": t,
                "bge_precision":    bm["precision"],
                "bge_recall":       bm["recall"],
                "bge_f1":           bm["f1"],
                "bge_n_pairs":      bm["n_pairs"],
                "tfidf_precision":  tm["precision"],
                "tfidf_recall":     tm["recall"],
                "tfidf_f1":         tm["f1"],
                "tfidf_n_pairs":    tm["n_pairs"],
            })
            if bm["f1"] > best_bge_f1:
                best_bge_f1, best_bge_t = bm["f1"], t
            if tm["f1"] > best_tf_f1:
                best_tf_f1, best_tf_t = tm["f1"], t

        logger.info(
            "Threshold search: best BGE F1=%.4f at t=%.2f | best TF-IDF F1=%.4f at t=%.2f",
            best_bge_f1, best_bge_t, best_tf_f1, best_tf_t,
        )
        return {
            "best_bge_threshold":   best_bge_t,
            "best_bge_f1":          best_bge_f1,
            "best_tfidf_threshold": best_tf_t,
            "best_tfidf_f1":        best_tf_f1,
            "results_table":        rows,
            "gt_n_positives":       len(gt_pos),
        }

    # ------------------------------------------------------------------
    def _tfidf_pairs(
        self,
        texts: List[str],
        message_ids: List[str],
        threshold: float,
    ) -> List[Tuple[str, str, float]]:
        """Compute TF-IDF cosine similarity pairs above threshold."""
        kwargs = {
            "max_features": TFIDF_MAX_FEATURES,
            "ngram_range": (1, 2),
            "sublinear_tf": True,
            "strip_accents": "unicode",
            "min_df": 2,
            **self.tfidf_kwargs,
        }
        tfidf = TfidfVectorizer(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mat = tfidf.fit_transform(texts)
        self._tfidf = tfidf

        # Compute cosine similarity in chunks to avoid memory blowout
        n = mat.shape[0]
        pairs = []
        seen  = set()
        chunk = 500  # process 500 rows at a time

        for start in range(0, n, chunk):
            end   = min(start + chunk, n)
            # sk_cosine returns ndarray when both inputs are dense,
            # or a matrix-like when sparse; always coerce to ndarray.
            raw   = sk_cosine(mat[start:end], mat)
            block = raw.toarray() if hasattr(raw, "toarray") else np.asarray(raw)
            for i_local, i_global in enumerate(range(start, end)):
                for j in range(i_global + 1, n):
                    sim = float(block[i_local, j])
                    if sim < threshold:
                        continue
                    id_a = message_ids[i_global]
                    id_b = message_ids[j]
                    key  = (min(id_a, id_b), max(id_a, id_b))
                    if key not in seen:
                        seen.add(key)
                        pairs.append((id_a, id_b, round(sim, 6)))

        pairs.sort(key=lambda x: x[2], reverse=True)
        logger.info(
            "TF-IDF pairs above threshold=%.4f: %d", threshold, len(pairs)
        )
        return pairs


# ---------------------------------------------------------------------------
# 4. BERTopic Clusterer
# ---------------------------------------------------------------------------


class CrisisClusterer:
    """
    Topic modelling with BERTopic using BGE-M3 embeddings.

    BERTopic pipeline:
      1. Embeddings from CrisisEmbedder (cached if provided)
      2. UMAP dimensionality reduction (n_components=5 for topic representation;
         2D projection separately for visualisation)
      3. HDBSCAN density clustering (min_cluster_size=5 by default)
      4. c-TF-IDF topic representation

    Evaluation
    ----------
    * External validity — Normalised Mutual Information (NMI) between predicted
      clusters and `class_label`, when labels are available.  This measures
      alignment with the humanitarian label taxonomy, not cluster purity per se.
    * Silhouette coefficient — internal measure of cluster cohesion/separation
      computed on the 2D UMAP projection (avoid computing on 1024-dim space).

    Parameters
    ----------
    embedder          : CrisisEmbedder instance (or None for default)
    min_cluster_size  : HDBSCAN min_cluster_size (default 5)
    n_gram_range      : c-TF-IDF n-gram range (default (1,2))
    top_n_words       : words per topic in BERTopic output
    """

    def __init__(
        self,
        embedder: Optional[CrisisEmbedder] = None,
        min_cluster_size: int = MIN_CLUSTER_SIZE,
        n_gram_range: Tuple[int, int] = (1, 2),
        top_n_words: int = 10,
    ) -> None:
        self.embedder         = embedder or CrisisEmbedder()
        self.min_cluster_size = min_cluster_size
        self.n_gram_range     = n_gram_range
        self.top_n_words      = top_n_words
        self._topic_model     = None

    # ------------------------------------------------------------------
    def _check_imports(self) -> None:
        missing = []
        try:
            import bertopic  # noqa: F401
        except ImportError:
            missing.append("bertopic")
        try:
            import umap  # noqa: F401
        except ImportError:
            missing.append("umap-learn")
        try:
            import hdbscan  # noqa: F401
        except ImportError:
            missing.append("hdbscan")
        if missing:
            raise ImportError(
                f"Missing packages for CrisisClusterer: {missing}\n"
                "Install with:\n"
                "  pip install bertopic umap-learn hdbscan\n"
                "See COLAB_INSTRUCTIONS_PHASE4.md."
            )

    # ------------------------------------------------------------------
    def fit_transform(
        self,
        texts: List[str],
        message_ids: Optional[List[str]] = None,
        embed_cache_path: Optional[str | Path] = None,
        reference_labels: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Cluster texts; return per-document topic assignments + evaluation metrics.

        Parameters
        ----------
        texts           : list of clean_text strings
        message_ids     : original Phase-2 IDs (preserved without modification)
        embed_cache_path: path to cache/load BGE-M3 embeddings (.npy)
        reference_labels: optional list of class_label strings for NMI evaluation

        Returns
        -------
        (topic_df, eval_metrics)

        topic_df columns:
            message_id, topic_id, topic_label, probability, is_outlier

        eval_metrics keys:
            n_topics, n_outliers, outlier_rate,
            nmi (if reference_labels given),
            silhouette_2d (internal; computed on 2D UMAP embedding),
            top_words_per_topic
        """
        self._check_imports()
        from bertopic import BERTopic
        from bertopic.vectorizers import ClassTfidfTransformer
        from hdbscan import HDBSCAN
        from umap import UMAP

        if message_ids is None:
            message_ids = [str(i) for i in range(len(texts))]

        vecs = self.embedder.encode(texts, cache_path=embed_cache_path)

        # UMAP for BERTopic (5-dim, preserves structure)
        umap_model = UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.0,
            metric="cosine",
            random_state=42,
            low_memory=True,
        )

        hdbscan_model = HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=1,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )

        ctfidf_model = ClassTfidfTransformer(
            reduce_frequent_words=True,
        )

        self._topic_model = BERTopic(
            embedding_model=None,          # we supply pre-computed embeddings
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            ctfidf_model=ctfidf_model,
            vectorizer_model=TfidfVectorizer(
                ngram_range=self.n_gram_range,
                stop_words="english",
            ),
            top_n_words=self.top_n_words,
            verbose=True,
        )

        logger.info("Fitting BERTopic on %d texts …", len(texts))
        topics, probs = self._topic_model.fit_transform(texts, embeddings=vecs)

        # Build output DataFrame — IDs preserved exactly
        topic_info = self._topic_model.get_topic_info()
        id_to_label = {
            row["Topic"]: row["Name"]
            for _, row in topic_info.iterrows()
        }

        topic_df = pd.DataFrame({
            "message_id":  message_ids,
            "topic_id":    topics,
            "topic_label": [id_to_label.get(t, f"topic_{t}") for t in topics],
            "probability": list(probs) if probs is not None else [None] * len(topics),
            "is_outlier":  [t == -1 for t in topics],
        })

        # --- Evaluation metrics ---
        eval_metrics = self._compute_eval(
            vecs=vecs,
            topics=topics,
            texts=texts,
            reference_labels=reference_labels,
        )
        eval_metrics["top_words_per_topic"] = self._top_words_per_topic()

        logger.info(
            "BERTopic done: %d topics, %d outliers (%.1f%%)",
            eval_metrics["n_topics"],
            eval_metrics["n_outliers"],
            eval_metrics["outlier_rate"] * 100,
        )

        return topic_df, eval_metrics

    # ------------------------------------------------------------------
    def _compute_eval(
        self,
        vecs: np.ndarray,
        topics: List[int],
        texts: List[str],
        reference_labels: Optional[List[str]],
    ) -> Dict:
        """Compute internal and external clustering metrics."""
        from sklearn.metrics import normalized_mutual_info_score, silhouette_score

        n_topics   = len(set(t for t in topics if t != -1))
        n_outliers = sum(1 for t in topics if t == -1)
        n          = len(topics)
        metrics    = {
            "n_topics":     n_topics,
            "n_outliers":   n_outliers,
            "outlier_rate": round(n_outliers / n, 4) if n > 0 else 0.0,
        }

        # NMI: alignment of BERTopic clusters with class_label
        if reference_labels is not None and n_topics > 1:
            # exclude outliers from NMI
            mask = np.array(topics) != -1
            if mask.sum() > 1:
                nmi = normalized_mutual_info_score(
                    np.array(reference_labels)[mask],
                    np.array(topics)[mask],
                    average_method="arithmetic",
                )
                metrics["nmi"] = round(float(nmi), 4)
                logger.info("Clustering NMI (vs class_label): %.4f", nmi)
            else:
                metrics["nmi"] = None

        # Silhouette on 2D UMAP embedding (cheaper and more interpretable than 1024-dim)
        if n_topics > 1:
            try:
                from umap import UMAP
                umap_2d = UMAP(
                    n_components=2, metric="cosine",
                    random_state=42, low_memory=True,
                )
                emb_2d = umap_2d.fit_transform(vecs)
                mask   = np.array(topics) != -1
                if mask.sum() > 2 and len(set(np.array(topics)[mask])) > 1:
                    sil = silhouette_score(emb_2d[mask], np.array(topics)[mask])
                    metrics["silhouette_2d"] = round(float(sil), 4)
                    logger.info("Silhouette (2D UMAP): %.4f", sil)
                else:
                    metrics["silhouette_2d"] = None
                metrics["umap_2d"] = emb_2d.tolist()
            except Exception as exc:
                logger.warning("Silhouette computation failed: %s", exc)
                metrics["silhouette_2d"] = None

        return metrics

    # ------------------------------------------------------------------
    def _top_words_per_topic(self) -> Dict[int, List[str]]:
        """Return top-N words for each topic (excludes outlier topic -1)."""
        if self._topic_model is None:
            return {}
        result = {}
        for topic_id in self._topic_model.get_topics():
            if topic_id == -1:
                continue
            words = [w for w, _ in self._topic_model.get_topic(topic_id)]
            result[topic_id] = words
        return result

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Save fitted BERTopic model to disk."""
        if self._topic_model is None:
            raise RuntimeError("Call fit_transform() before save().")
        path = Path(path)
        _ensure_dir(path)
        self._topic_model.save(str(path), serialization="pickle")
        logger.info("BERTopic model saved to %s", path)

    @staticmethod
    def load(path: str | Path) -> "CrisisClusterer":
        """Reload a saved CrisisClusterer."""
        try:
            from bertopic import BERTopic
        except ImportError as exc:
            raise ImportError("pip install bertopic") from exc
        obj = CrisisClusterer()
        obj._topic_model = BERTopic.load(str(path))
        logger.info("BERTopic model loaded from %s", path)
        return obj


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _validate_df_cols(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def _build_positive_set(
    df: pd.DataFrame,
    text_col: str = "clean_text",
    id_col: str = "message_id",
) -> set:
    """
    Build ground-truth positive duplicate pairs from exact text matches.

    Two messages are positive duplicates if they share identical clean_text.
    Pairs are stored as (min_id, max_id) tuples to avoid double-counting.
    IDs are never modified — they are used as-is from the DataFrame.
    """
    text_to_ids: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        t   = row[text_col]
        mid = row[id_col]
        if not isinstance(t, str) or not t.strip():
            continue
        text_to_ids.setdefault(t, []).append(mid)

    positives = set()
    for ids in text_to_ids.values():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                key = (min(ids[i], ids[j]), max(ids[i], ids[j]))
                positives.add(key)

    return positives


def _eval_pairs(
    pairs: List[Tuple[str, str, float]],
    gt_positives: set,
    threshold: float,
    name: str = "",
) -> Dict:
    """
    Compute precision, recall, F1 for a set of predicted duplicate pairs.

    Parameters
    ----------
    pairs        : predicted duplicate pairs (id_a, id_b, similarity)
    gt_positives : set of (min_id, max_id) ground-truth positive pairs
    threshold    : threshold used to produce `pairs` (for logging)
    name         : label for logging

    Notes on evaluation
    -------------------
    If gt_positives is empty (no exact-text duplicates in the data),
    precision, recall, and F1 are all 0 / undefined.  The threshold
    calibration step should only be run on splits containing duplicates.
    """
    n_pred = len(pairs)
    if n_pred == 0 or len(gt_positives) == 0:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "n_pairs": n_pred, "n_positives": len(gt_positives),
            "threshold": threshold, "method": name,
        }

    pred_keys = {(min(a, b), max(a, b)) for a, b, _ in pairs}
    tp = len(pred_keys & gt_positives)
    fp = len(pred_keys) - tp
    fn = len(gt_positives) - tp

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

    logger.info(
        "%s @ threshold=%.4f: P=%.4f  R=%.4f  F1=%.4f  "
        "n_pred=%d  tp=%d  fp=%d  fn=%d  gt=%d",
        name, threshold, prec, rec, f1, n_pred, tp, fp, fn, len(gt_positives),
    )
    return {
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "n_pairs":   n_pred,
        "n_positives": len(gt_positives),
        "tp": tp, "fp": fp, "fn": fn,
        "threshold": threshold,
        "method": name,
    }


def _make_comparison_df(bge_metrics: Dict, tfidf_metrics: Dict) -> pd.DataFrame:
    """Build a side-by-side comparison DataFrame for BGE-M3 vs TF-IDF."""
    rows = [
        {"metric": "Precision",  "BGE-M3": bge_metrics["precision"],
         "TF-IDF": tfidf_metrics["precision"]},
        {"metric": "Recall",     "BGE-M3": bge_metrics["recall"],
         "TF-IDF": tfidf_metrics["recall"]},
        {"metric": "F1",         "BGE-M3": bge_metrics["f1"],
         "TF-IDF": tfidf_metrics["f1"]},
        {"metric": "# Pairs",    "BGE-M3": bge_metrics["n_pairs"],
         "TF-IDF": tfidf_metrics["n_pairs"]},
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def save_clustering_results(
    topic_df: pd.DataFrame,
    eval_metrics: Dict,
    annotated_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    threshold_results: Optional[Dict],
    output_dir: str | Path = "outputs/clustering",
) -> None:
    """
    Persist all Phase 4 artefacts to output_dir.

    Files created
    -------------
    topic_assignments.csv           — message_id, topic_id, topic_label, …
    annotated_duplicate_pairs.csv   — id_a, id_b, similarities, is_positive_dup
    similarity_comparison.csv       — P/R/F1 comparison: BGE-M3 vs TF-IDF
    clustering_eval_metrics.json    — NMI, silhouette, outlier_rate, …
    threshold_search_results.json   — threshold sweep P/R/F1 (if run)
    """
    out = _ensure_dir(output_dir)

    topic_df.to_csv(out / "topic_assignments.csv", index=False)
    annotated_df.to_csv(out / "annotated_duplicate_pairs.csv", index=False)
    comparison_df.to_csv(out / "similarity_comparison.csv", index=False)

    # Serialise eval_metrics; drop the umap_2d array (saved separately)
    metrics_out = {
        k: v for k, v in eval_metrics.items()
        if k not in ("umap_2d", "top_words_per_topic")
    }
    metrics_out["top_words_per_topic"] = {
        str(k): v for k, v in eval_metrics.get("top_words_per_topic", {}).items()
    }
    with open(out / "clustering_eval_metrics.json", "w") as fh:
        json.dump(metrics_out, fh, indent=2)

    if threshold_results is not None:
        with open(out / "threshold_search_results.json", "w") as fh:
            json.dump(threshold_results, fh, indent=2)

    logger.info("Phase 4 artefacts saved to %s", out)


# ---------------------------------------------------------------------------
# CLI entry point (run directly or imported)
# ---------------------------------------------------------------------------


def run_phase4(
    df: pd.DataFrame,
    output_dir: str | Path = "outputs/clustering",
    embed_cache_path: Optional[str | Path] = None,
    threshold: float = DEFAULT_DUP_THRESHOLD,
    dev_run: bool = False,
    dev_n: int = 200,
    run_bertopic: bool = True,
    run_threshold_search: bool = True,
    text_col: str = "clean_text",
    id_col: str = "message_id",
    label_col: str = "class_label",
) -> Dict:
    """
    End-to-end Phase 4 pipeline.

    Parameters
    ----------
    df                   : processed DataFrame (from Phase 2 loader)
    output_dir           : where to write all artefacts
    embed_cache_path     : .npy path for embedding cache
    threshold            : duplicate detection threshold
    dev_run              : if True, subsample to dev_n rows
    dev_n                : rows to use in dev_run mode
    run_bertopic         : whether to run BERTopic (requires bertopic package)
    run_threshold_search : whether to sweep thresholds on validation data
    text_col             : text column name
    id_col               : ID column name (never modified)
    label_col            : optional label column for NMI evaluation

    Returns
    -------
    dict with all results
    """
    _validate_df_cols(df, [id_col, text_col])

    if dev_run:
        logger.info("DEV RUN: sampling %d rows (memory check mode)", dev_n)
        df = df.sample(n=min(dev_n, len(df)), random_state=42).reset_index(drop=True)
        CrisisEmbedder.memory_warning(len(df), threshold_mb=256.0)

    logger.info(
        "Phase 4 | n=%d | threshold=%.3f | bertopic=%s",
        len(df), threshold, run_bertopic,
    )

    # --- Embedder ---
    embedder = CrisisEmbedder()

    # --- Duplicate detection ---
    detector = DuplicateDetector(embedder=embedder)
    dup_results = detector.run(
        df,
        threshold=threshold,
        embed_cache_path=embed_cache_path,
        text_col=text_col,
        id_col=id_col,
    )

    # --- Threshold search (on validation split or full df if no split col) ---
    threshold_results = None
    if run_threshold_search:
        if "leakage_safe_split" in df.columns:
            val_df = df[df["leakage_safe_split"] == "val"].reset_index(drop=True)
            if len(val_df) < 20:
                logger.warning("Val split too small (%d rows); using full df for threshold search", len(val_df))
                val_df = df
        else:
            val_df = df
        threshold_results = detector.threshold_selection(
            val_df, embed_cache_path=embed_cache_path,
            text_col=text_col, id_col=id_col,
        )

    # --- BERTopic ---
    topic_df, eval_metrics = pd.DataFrame(), {}
    if run_bertopic:
        reference_labels = list(df[label_col]) if label_col in df.columns else None
        clusterer = CrisisClusterer(embedder=embedder)
        topic_df, eval_metrics = clusterer.fit_transform(
            texts=list(df[text_col].fillna("")),
            message_ids=list(df[id_col]),
            embed_cache_path=embed_cache_path,
            reference_labels=reference_labels,
        )
    else:
        topic_df = pd.DataFrame({
            "message_id": list(df[id_col]),
            "topic_id": [-1] * len(df),
        })

    # --- Save ---
    save_clustering_results(
        topic_df=topic_df,
        eval_metrics=eval_metrics,
        annotated_df=dup_results["annotated_df"],
        comparison_df=dup_results["comparison_df"],
        threshold_results=threshold_results,
        output_dir=output_dir,
    )

    return {
        "duplicate_results":   dup_results,
        "topic_df":            topic_df,
        "eval_metrics":        eval_metrics,
        "threshold_results":   threshold_results,
    }
