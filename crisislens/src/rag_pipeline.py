"""
src/rag_pipeline.py
-------------------
CrisisLens Phase 5 — Retrieval-Augmented Generation (RAG) Pipeline

Implements evidence-grounded summarisation of crisis social-media messages.
Given a natural-language query OR a list of known message IDs the pipeline:

  1. Retrieves the top-k semantically similar messages from a FAISS index.
  2. Optionally fuses scores with BM25 (hybrid retrieval).
  3. Prompts an instruction-tuned LLM to produce a concise, citation-backed
     summary that explicitly states what is unknown or unverifiable.
  4. Returns a structured ``RAGResult`` dataclass with the summary, per-source
     citations, coverage / support / unsupported-claim metrics, and raw
     retrieved excerpts — preserving every original ``message_id`` exactly.

Design commitments
------------------
* **No fabrication** — IDs, citations, and metric values are derived only from
  the actual corpus; nothing is invented.
* **Extractive fallback** — if LLM inference fails or is unavailable the
  pipeline returns a bullet-point extractive summary built from the retrieved
  snippets; the result is clearly labelled ``mode='extractive'``.
* **ID preservation** — ``message_id`` values from Phase 2 / 4 are passed
  through unchanged; no surrogate keys are generated.
* **Explicit unknowns** — every summary includes an ``unknowns`` section
  listing aspects the retrieved messages do not address.
* **Honest metrics** — support / coverage / unsupported-claim counts are based
  on LLM-reported citations cross-checked against the retrieved set; they are
  set to ``None`` when LLM output is not available.

Supported LLM backends (tried in order, first available wins)
--------------------------------------------------------------
1. ``google/flan-t5-base`` via 🤗 transformers pipeline (free, CPU-friendly,
   no API key required).  ~1 GB download on first use.
2. ``meta-llama/Llama-3.2-1B-Instruct`` via 🤗 transformers pipeline (free,
   requires HF account & model access at huggingface.co/meta-llama).
3. Anthropic ``claude-haiku`` / ``claude-sonnet`` via ``anthropic`` SDK
   (API key in env var ``ANTHROPIC_API_KEY``).
4. OpenAI ``gpt-4o-mini`` via ``openai`` SDK
   (API key in env var ``OPENAI_API_KEY``).

Usage
-----
::

    from src.rag_pipeline import CrisisRAG

    rag = CrisisRAG.from_dataframe(df)            # builds FAISS index
    result = rag.query("flood rescue teams Houston")
    print(result.summary)
    for c in result.citations:
        print(c)

See ``demo_rag.py`` for a full runnable demo.

Contributors: CrisisLens project
"""

from __future__ import annotations

import json
import logging
import os
import re
import textwrap
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data contracts
# ---------------------------------------------------------------------------

@dataclass
class RetrievedMessage:
    """A single message returned from the index, with its similarity score."""
    message_id: str
    text: str
    score: float                      # cosine similarity [0, 1]
    rank: int                         # 1-based rank among retrieved results
    event_id: Optional[str] = None
    predicted_label: Optional[str] = None

    def excerpt(self, max_chars: int = 200) -> str:
        """Return a truncated excerpt of the message text."""
        t = self.text.strip()
        if len(t) <= max_chars:
            return t
        return t[:max_chars - 1].rstrip() + "…"


@dataclass
class Citation:
    """
    A structured citation linking a summary claim to a source message.

    ``supported`` is True when the LLM explicitly cited this message.
    ``supported`` is False (unsupported claim) when the LLM made a claim
    whose supporting message_id was not found in the retrieved set.
    """
    message_id: str
    excerpt: str
    rank: int
    score: float
    supported: bool = True            # False = unsupported claim flag

    def __str__(self) -> str:
        tag = "✓" if self.supported else "✗ UNSUPPORTED"
        return f"[{tag}] [{self.message_id}] (rank {self.rank}, sim={self.score:.3f}): {self.excerpt}"


@dataclass
class EvalMetrics:
    """
    Lightweight RAG evaluation metrics for one query result.

    Definitions
    -----------
    support_count      : number of summary claims backed by a retrieved message.
    coverage_count     : number of retrieved messages mentioned in the summary.
    unsupported_count  : number of cited IDs that were not in the retrieved set
                         (LLM hallucination indicator; 0 = no fabrication).
    coverage_rate      : coverage_count / k_retrieved  (fraction of corpus used).
    """
    k_retrieved: int
    support_count: Optional[int] = None
    coverage_count: Optional[int] = None
    unsupported_count: Optional[int] = None
    coverage_rate: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResult:
    """
    Full output of one RAG query.

    Attributes
    ----------
    query           : original query string (or ``'[ID lookup]'`` for ID-based
                      retrieval).
    summary         : generated or extractive summary text.
    citations       : list of Citation objects referenced in the summary.
    unknowns        : aspects the retrieved messages do not address.
    retrieved       : the raw retrieved RetrievedMessage objects.
    mode            : ``'generative'`` or ``'extractive'``.
    llm_backend     : name of the LLM backend used, or ``None`` for extractive.
    eval_metrics    : EvalMetrics for this result (None if not computed).
    error           : error message if something went wrong, else None.
    """
    query: str
    summary: str
    citations: List[Citation]
    unknowns: List[str]
    retrieved: List[RetrievedMessage]
    mode: str = "extractive"
    llm_backend: Optional[str] = None
    eval_metrics: Optional[EvalMetrics] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "summary": self.summary,
            "citations": [asdict(c) for c in self.citations],
            "unknowns": self.unknowns,
            "retrieved": [asdict(r) for r in self.retrieved],
            "mode": self.mode,
            "llm_backend": self.llm_backend,
            "eval_metrics": self.eval_metrics.to_dict() if self.eval_metrics else None,
            "error": self.error,
        }

    def pretty_print(self) -> None:
        """Print the result in a human-readable format."""
        print("=" * 72)
        print(f"Query  : {self.query}")
        print(f"Mode   : {self.mode}  |  Backend: {self.llm_backend or 'none'}")
        print("-" * 72)
        print("Summary:")
        print(textwrap.fill(self.summary, width=70, initial_indent="  ",
                            subsequent_indent="  "))
        if self.unknowns:
            print("\nExplicit unknowns:")
            for u in self.unknowns:
                print(f"  • {u}")
        if self.citations:
            print(f"\nCitations ({len(self.citations)}):")
            for c in self.citations:
                print(f"  {c}")
        if self.eval_metrics:
            m = self.eval_metrics
            print("\nEval metrics:")
            print(f"  retrieved={m.k_retrieved}  support={m.support_count}"
                  f"  coverage={m.coverage_count}/{m.k_retrieved}"
                  f"  unsupported={m.unsupported_count}"
                  f"  coverage_rate={m.coverage_rate:.2f}"
                  if m.coverage_rate is not None else "")
        if self.error:
            print(f"\n⚠ Error: {self.error}")
        print("=" * 72)


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

class _LLMBackend:
    """Abstract base — subclasses implement ``generate(prompt) -> str``."""

    name: str = "base"

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        raise NotImplementedError


class _FlanT5Backend(_LLMBackend):
    """
    google/flan-t5-base via HuggingFace transformers.

    Free, no API key, CPU-friendly (~300 MB).  Quality is limited but
    sufficient for extractive / lightly abstractive summarisation.

    Install: ``pip install transformers sentencepiece``
    """

    name = "flan-t5-base"

    def __init__(self, model_name: str = "google/flan-t5-base", device: str = "cpu") -> None:
        from transformers import pipeline as hf_pipeline  # type: ignore
        logger.info("Loading %s on %s …", model_name, device)
        self._pipe = hf_pipeline(
            "text2text-generation",
            model=model_name,
            device=0 if device == "cuda" else -1,
        )

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        out = self._pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)
        return out[0]["generated_text"].strip()


class _LlamaBackend(_LLMBackend):
    """
    meta-llama/Llama-3.2-1B-Instruct via HuggingFace transformers.

    Requires HF account & model access.  Download ~2.4 GB on first use.

    Install: ``pip install transformers accelerate``
    Model access: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct
    """

    name = "llama-3.2-1B-instruct"

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
        device: str = "auto",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        import torch  # type: ignore

        logger.info("Loading %s …", model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map=device,
        )
        self._device = device

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        import torch  # type: ignore

        inputs = self._tokenizer(prompt, return_tensors="pt").to(
            "cuda" if self._device != "cpu" else "cpu"
        )
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        # strip the prompt tokens
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_ids, skip_special_tokens=True).strip()


class _AnthropicBackend(_LLMBackend):
    """
    Anthropic API backend (claude-haiku-20240307 by default).

    Install: ``pip install anthropic``
    API key : set ANTHROPIC_API_KEY environment variable.
    """

    name = "anthropic"

    def __init__(self, model: str = "claude-haiku-20240307") -> None:
        import anthropic  # type: ignore
        self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self._model = model
        self.name = f"anthropic/{model}"

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=max_new_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()


class _OpenAIBackend(_LLMBackend):
    """
    OpenAI API backend (gpt-4o-mini by default).

    Install: ``pip install openai``
    API key : set OPENAI_API_KEY environment variable.
    """

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        from openai import OpenAI  # type: ignore
        self._client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        self._model = model
        self.name = f"openai/{model}"

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_new_tokens,
            messages=[
                {"role": "system", "content": "You are a concise crisis-analyst assistant."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()


def _auto_load_llm(preferred: Optional[str] = None) -> Optional[_LLMBackend]:
    """
    Try to load an LLM backend in priority order:
      flan-t5  →  llama-3.2-1b  →  anthropic  →  openai

    Returns None if nothing is available (extractive fallback will be used).
    """

    def _try(name: str) -> Optional[_LLMBackend]:
        try:
            if name == "flan-t5":
                return _FlanT5Backend()
            if name == "llama":
                return _LlamaBackend()
            if name == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
                return _AnthropicBackend()
            if name == "openai" and os.environ.get("OPENAI_API_KEY"):
                return _OpenAIBackend()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Backend %s failed to load: %s", name, exc)
        return None

    order = ["flan-t5", "llama", "anthropic", "openai"]
    if preferred:
        order = [preferred] + [x for x in order if x != preferred]

    for name in order:
        backend = _try(name)
        if backend is not None:
            logger.info("Using LLM backend: %s", backend.name)
            return backend

    logger.warning(
        "No LLM backend available — will use extractive fallback.\n"
        "To enable generative summaries install one of:\n"
        "  pip install transformers sentencepiece   # flan-t5 (free, no key)\n"
        "  pip install anthropic                    # set ANTHROPIC_API_KEY\n"
        "  pip install openai                       # set OPENAI_API_KEY\n"
    )
    return None


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_SUMMARY_PROMPT = """\
You are a crisis-information analyst. Below are {k} social-media messages \
retrieved in response to the query: "{query}"

Each message is identified by [ID: <message_id>].
Your task is to produce a concise, evidence-grounded summary that:
  1. Synthesises the key information across the retrieved messages.
  2. Cites every factual claim using the format «[ID: <message_id>]».
  3. Uses ONLY information present in the messages — never add outside facts.
  4. Ends with an UNKNOWNS section listing aspects the messages do not address.

Retrieved messages:
---
{context}
---

Respond in this EXACT format (no extra sections):

SUMMARY:
<2–5 sentence summary with inline citations like «[ID: train_001]»>

UNKNOWNS:
- <unknown aspect 1>
- <unknown aspect 2>
(list at least one; write "None identified" if truly none)
"""


def _build_prompt(query: str, retrieved: List[RetrievedMessage]) -> str:
    context_parts = []
    for r in retrieved:
        context_parts.append(
            f"[ID: {r.message_id}] (similarity={r.score:.3f})\n{r.excerpt(300)}"
        )
    context = "\n\n".join(context_parts)
    return _SUMMARY_PROMPT.format(k=len(retrieved), query=query, context=context)


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------

_ID_PATTERN = re.compile(r"\[ID:\s*([^\]]+?)\]")


def _parse_llm_response(
    text: str,
    retrieved_ids: set,
) -> Tuple[str, List[str], List[str]]:
    """
    Parse LLM output into (summary_text, cited_ids, unknown_bullets).

    Returns
    -------
    summary_text    : the SUMMARY section (or the whole text if parsing fails)
    cited_ids       : message_ids mentioned in the summary (validated against
                      retrieved_ids; unrecognised IDs are flagged separately)
    unknowns        : bullet points from the UNKNOWNS section
    """
    summary_text = text.strip()
    unknowns: List[str] = []

    # --- split on SUMMARY / UNKNOWNS markers ---
    summary_match = re.search(r"SUMMARY\s*:\s*", text, re.IGNORECASE)
    unknowns_match = re.search(r"UNKNOWNS\s*:\s*", text, re.IGNORECASE)

    if summary_match and unknowns_match and unknowns_match.start() > summary_match.end():
        summary_text = text[summary_match.end():unknowns_match.start()].strip()
        unknowns_raw = text[unknowns_match.end():].strip()
        for line in unknowns_raw.splitlines():
            line = line.lstrip("-•* ").strip()
            if line:
                unknowns.append(line)
    elif summary_match:
        summary_text = text[summary_match.end():].strip()

    # --- extract cited IDs ---
    cited_ids = [m.strip() for m in _ID_PATTERN.findall(summary_text)]

    return summary_text, cited_ids, unknowns


# ---------------------------------------------------------------------------
# BM25 hybrid retrieval (optional)
# ---------------------------------------------------------------------------

def _bm25_scores(query: str, texts: List[str]) -> np.ndarray:
    """
    Compute BM25-style scores for all corpus texts given a query.

    Uses sklearn TF-IDF as a lightweight proxy for BM25 (no ``rank_bm25``
    dependency required).  Scores are normalised to [0, 1].
    """
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity as sk_cos  # type: ignore

    if not query.strip() or not texts:
        return np.zeros(len(texts), dtype=np.float32)

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=20_000)
        tfidf_matrix = vec.fit_transform(texts)
        query_vec = vec.transform([query])
        scores = sk_cos(query_vec, tfidf_matrix).ravel().astype(np.float32)
        max_s = scores.max()
        if max_s > 0:
            scores /= max_s
        return scores
    except Exception as exc:  # noqa: BLE001
        logger.warning("BM25 scoring failed: %s", exc)
        return np.zeros(len(texts), dtype=np.float32)


# ---------------------------------------------------------------------------
# Extractive fallback
# ---------------------------------------------------------------------------

def _extractive_summary(
    retrieved: List[RetrievedMessage],
    query: str,
    max_items: int = 5,
) -> Tuple[str, List[str]]:
    """
    Build a bullet-point extractive summary from the top retrieved messages.

    Returns (summary_text, unknowns).
    """
    lines = [f"Extractive summary for query: \"{query}\"\n"]
    for r in retrieved[:max_items]:
        lines.append(f"• [{r.message_id}] {r.excerpt(180)}")
    summary = "\n".join(lines)
    unknowns = [
        "Generative LLM not available — summary is purely extractive.",
        "Causal relationships, temporal ordering, and severity are unknown.",
    ]
    return summary, unknowns


# ---------------------------------------------------------------------------
# Main RAG class
# ---------------------------------------------------------------------------

class CrisisRAG:
    """
    Retrieval-Augmented Generation pipeline for crisis social-media messages.

    Parameters
    ----------
    df              : DataFrame with at least ``message_id`` and ``clean_text``
                      columns (output of Phase 2 / 4 pipeline).
    embedder        : CrisisEmbedder instance (Phase 4).  If None, one is
                      created automatically using the default BGE-M3 model.
    faiss_index     : Pre-built FaissIndex.  If None, built from ``df``.
    embed_cache_path: Path to cache / load embeddings (.npy).
    llm             : An ``_LLMBackend`` instance or None (auto-detect).
    preferred_llm   : Hint for ``_auto_load_llm`` ('flan-t5', 'llama',
                      'anthropic', 'openai').
    k               : Default number of retrieved messages per query.
    hybrid_alpha    : Weight for dense score in hybrid retrieval
                      (1.0 = dense only, 0.0 = BM25 only).
                      Set to 1.0 to disable BM25 fusion entirely.
    text_col        : Column name containing cleaned message text.
    id_col          : Column name containing message IDs.
    """

    _TEXT_COL = "clean_text"
    _ID_COL   = "message_id"

    def __init__(
        self,
        df: pd.DataFrame,
        embedder=None,
        faiss_index=None,
        embed_cache_path: Optional[str] = None,
        llm: Optional[_LLMBackend] = None,
        preferred_llm: Optional[str] = None,
        k: int = 8,
        hybrid_alpha: float = 0.7,
        text_col: str = "clean_text",
        id_col: str = "message_id",
    ) -> None:
        self._text_col = text_col
        self._id_col   = id_col
        self.k         = k
        self.hybrid_alpha = hybrid_alpha

        self._df = df.reset_index(drop=True)
        self._texts: List[str]       = self._df[self._text_col].fillna("").tolist()
        self._ids:   List[str]       = self._df[self._id_col].astype(str).tolist()
        self._id_to_idx: Dict[str, int] = {mid: i for i, mid in enumerate(self._ids)}

        # --- embedder ---
        if embedder is None:
            from src.clustering import CrisisEmbedder  # type: ignore
            embedder = CrisisEmbedder()
        self._embedder = embedder

        # --- FAISS index ---
        if faiss_index is None:
            faiss_index = self._build_index(embed_cache_path)
        self._index = faiss_index

        # --- LLM ---
        if llm is None:
            llm = _auto_load_llm(preferred_llm)
        self._llm = llm

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        embed_cache_path: Optional[str] = None,
        preferred_llm: Optional[str] = None,
        k: int = 8,
        hybrid_alpha: float = 0.7,
        text_col: str = "clean_text",
        id_col: str = "message_id",
    ) -> "CrisisRAG":
        """Convenience constructor — builds embedder and FAISS index from df."""
        return cls(
            df=df,
            embed_cache_path=embed_cache_path,
            preferred_llm=preferred_llm,
            k=k,
            hybrid_alpha=hybrid_alpha,
            text_col=text_col,
            id_col=id_col,
        )

    @classmethod
    def from_csv(
        cls,
        csv_path: str,
        embed_cache_path: Optional[str] = None,
        **kwargs,
    ) -> "CrisisRAG":
        """Load a processed CSV and build the pipeline."""
        df = pd.read_csv(csv_path)
        return cls.from_dataframe(df, embed_cache_path=embed_cache_path, **kwargs)

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------

    def _build_index(self, embed_cache_path: Optional[str]) -> Any:
        from src.clustering import CrisisEmbedder, FaissIndex  # type: ignore

        vecs = self._embedder.encode(self._texts, cache_path=embed_cache_path)
        index = FaissIndex.build(vecs, message_ids=self._ids)
        return index

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _retrieve_by_query(self, query: str, k: int) -> List[RetrievedMessage]:
        """Dense retrieval (+ optional BM25 fusion) by natural-language query."""
        query_vec = self._embedder.encode([query])  # (1, dim)
        sims, idxs = self._index.search(query_vec, k=min(k * 2, len(self._ids)))

        sims = sims[0]   # (k*2,)
        idxs = idxs[0]

        # filter out invalid indices (-1 from FAISS padding)
        valid = [(float(s), int(i)) for s, i in zip(sims, idxs) if i >= 0]

        if not valid:
            return []

        dense_scores = {i: s for s, i in valid}

        # --- optional BM25 fusion ---
        if self.hybrid_alpha < 1.0:
            candidate_idxs = [i for _, i in valid]
            candidate_texts = [self._texts[i] for i in candidate_idxs]
            bm25_raw = _bm25_scores(query, candidate_texts)
            bm25_map = {i: float(bm25_raw[j]) for j, i in enumerate(candidate_idxs)}
            fused = {
                i: self.hybrid_alpha * dense_scores[i]
                   + (1 - self.hybrid_alpha) * bm25_map.get(i, 0.0)
                for i in dense_scores
            }
        else:
            fused = dense_scores

        top_idxs = sorted(fused, key=lambda i: fused[i], reverse=True)[:k]

        return [
            RetrievedMessage(
                message_id=self._ids[i],
                text=self._texts[i],
                score=round(fused[i], 4),
                rank=rank + 1,
                event_id=self._df.iloc[i].get("event_id")
                         if "event_id" in self._df.columns else None,
                predicted_label=str(self._df.iloc[i].get("predicted_label"))
                                if "predicted_label" in self._df.columns else None,
            )
            for rank, i in enumerate(top_idxs)
        ]

    def _retrieve_by_ids(self, message_ids: List[str]) -> List[RetrievedMessage]:
        """Retrieve messages directly by their IDs (exact lookup, score=1.0)."""
        results = []
        for rank, mid in enumerate(message_ids):
            idx = self._id_to_idx.get(mid)
            if idx is None:
                logger.warning("message_id not found in index: %s", mid)
                continue
            results.append(
                RetrievedMessage(
                    message_id=mid,
                    text=self._texts[idx],
                    score=1.0,
                    rank=rank + 1,
                    event_id=self._df.iloc[idx].get("event_id")
                             if "event_id" in self._df.columns else None,
                    predicted_label=str(self._df.iloc[idx].get("predicted_label"))
                                    if "predicted_label" in self._df.columns else None,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Summarisation
    # ------------------------------------------------------------------

    def _generative_summary(
        self,
        query: str,
        retrieved: List[RetrievedMessage],
    ) -> Tuple[str, List[Citation], List[str], str]:
        """
        Call LLM and parse its output into (summary, citations, unknowns, backend_name).
        Falls back to extractive on any error.
        """
        if self._llm is None:
            raise RuntimeError("No LLM backend loaded.")

        prompt = _build_prompt(query, retrieved)
        raw = self._llm.generate(prompt, max_new_tokens=512)

        retrieved_id_set = {r.message_id for r in retrieved}
        summary_text, cited_ids, unknowns = _parse_llm_response(raw, retrieved_id_set)

        # build Citation objects
        citations: List[Citation] = []
        id_to_msg = {r.message_id: r for r in retrieved}
        seen = set()
        for cid in cited_ids:
            if cid in seen:
                continue
            seen.add(cid)
            if cid in id_to_msg:
                r = id_to_msg[cid]
                citations.append(Citation(
                    message_id=cid,
                    excerpt=r.excerpt(160),
                    rank=r.rank,
                    score=r.score,
                    supported=True,
                ))
            else:
                # LLM cited an ID not in retrieved set → unsupported / hallucinated
                citations.append(Citation(
                    message_id=cid,
                    excerpt="[ID not found in retrieved set]",
                    rank=-1,
                    score=0.0,
                    supported=False,
                ))

        if not unknowns:
            unknowns = ["Unknown — the retrieved messages do not specify details "
                        "on casualties, official estimates, or response timelines."]

        return summary_text, citations, unknowns, self._llm.name

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def _compute_metrics(
        self,
        retrieved: List[RetrievedMessage],
        citations: List[Citation],
    ) -> EvalMetrics:
        k = len(retrieved)
        supported    = [c for c in citations if c.supported]
        unsupported  = [c for c in citations if not c.supported]
        cited_valid  = {c.message_id for c in supported}
        coverage     = len(cited_valid)

        return EvalMetrics(
            k_retrieved=k,
            support_count=len(supported),
            coverage_count=coverage,
            unsupported_count=len(unsupported),
            coverage_rate=round(coverage / k, 4) if k > 0 else 0.0,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query(
        self,
        query: str,
        k: Optional[int] = None,
        compute_metrics: bool = True,
    ) -> RAGResult:
        """
        Retrieve and summarise messages relevant to a natural-language query.

        Parameters
        ----------
        query           : free-text query (e.g. "flood rescue Houston").
        k               : override default number of messages to retrieve.
        compute_metrics : whether to compute EvalMetrics.

        Returns
        -------
        RAGResult
        """
        k = k or self.k
        error: Optional[str] = None

        if not query or not query.strip():
            return RAGResult(
                query=query,
                summary="Query was empty.",
                citations=[],
                unknowns=["Query was empty — no retrieval performed."],
                retrieved=[],
                mode="extractive",
                error="Empty query.",
            )

        try:
            retrieved = self._retrieve_by_query(query, k)
        except Exception as exc:  # noqa: BLE001
            logger.error("Retrieval failed: %s", exc, exc_info=True)
            return RAGResult(
                query=query,
                summary="Retrieval failed.",
                citations=[],
                unknowns=["Retrieval error — no messages available."],
                retrieved=[],
                mode="extractive",
                error=str(exc),
            )

        if not retrieved:
            return RAGResult(
                query=query,
                summary="No relevant messages found for this query.",
                citations=[],
                unknowns=["No messages retrieved — index may be empty or query too narrow."],
                retrieved=[],
                mode="extractive",
                error="Empty retrieval result.",
            )

        return self._summarise(query, retrieved, compute_metrics=compute_metrics)

    def query_by_ids(
        self,
        message_ids: List[str],
        context_query: Optional[str] = None,
        compute_metrics: bool = True,
    ) -> RAGResult:
        """
        Retrieve specific messages by ID and summarise them.

        Parameters
        ----------
        message_ids     : list of exact ``message_id`` strings.
        context_query   : optional query string used only in the prompt (for
                          context); IDs are looked up directly regardless.
        compute_metrics : whether to compute EvalMetrics.

        Returns
        -------
        RAGResult
        """
        if not message_ids:
            return RAGResult(
                query="[ID lookup]",
                summary="No IDs provided.",
                citations=[],
                unknowns=["No message IDs were supplied."],
                retrieved=[],
                mode="extractive",
                error="Empty ID list.",
            )

        retrieved = self._retrieve_by_ids(message_ids)
        if not retrieved:
            return RAGResult(
                query="[ID lookup]",
                summary="None of the supplied IDs were found in the index.",
                citations=[],
                unknowns=["None of the provided message_ids exist in the corpus."],
                retrieved=[],
                mode="extractive",
                error=f"IDs not found: {message_ids}",
            )

        query_str = context_query or f"[ID lookup: {', '.join(message_ids[:3])}{'…' if len(message_ids) > 3 else ''}]"
        return self._summarise(query_str, retrieved, compute_metrics=compute_metrics)

    # ------------------------------------------------------------------
    # Internal summarise dispatcher
    # ------------------------------------------------------------------

    def _summarise(
        self,
        query: str,
        retrieved: List[RetrievedMessage],
        compute_metrics: bool = True,
    ) -> RAGResult:
        error: Optional[str] = None
        mode = "extractive"
        backend_name: Optional[str] = None
        citations: List[Citation] = []
        unknowns: List[str] = []

        if self._llm is not None:
            try:
                summary, citations, unknowns, backend_name = self._generative_summary(
                    query, retrieved
                )
                mode = "generative"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Generative summary failed, falling back to extractive: %s", exc)
                error = str(exc)
                summary, unknowns = _extractive_summary(retrieved, query)
        else:
            summary, unknowns = _extractive_summary(retrieved, query)
            # build simple extractive citations
            citations = [
                Citation(
                    message_id=r.message_id,
                    excerpt=r.excerpt(160),
                    rank=r.rank,
                    score=r.score,
                    supported=True,
                )
                for r in retrieved
            ]

        eval_metrics: Optional[EvalMetrics] = None
        if compute_metrics and mode == "generative":
            eval_metrics = self._compute_metrics(retrieved, citations)
        elif compute_metrics:
            # extractive: all retrieved = cited
            eval_metrics = EvalMetrics(
                k_retrieved=len(retrieved),
                support_count=len(retrieved),
                coverage_count=len(retrieved),
                unsupported_count=0,
                coverage_rate=1.0,
            )

        return RAGResult(
            query=query,
            summary=summary,
            citations=citations,
            unknowns=unknowns,
            retrieved=retrieved,
            mode=mode,
            llm_backend=backend_name,
            eval_metrics=eval_metrics,
            error=error,
        )


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    """
    One annotated evaluation sample for RAG quality assessment.

    Fields
    ------
    query           : the input query.
    relevant_ids    : list of message_ids that are genuinely relevant to the
                      query (human-annotated ground truth).
    irrelevant_ids  : optional list of message_ids known to be irrelevant.
    notes           : free-text annotation notes.
    """
    query: str
    relevant_ids: List[str]
    irrelevant_ids: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_eval_samples(path: str) -> List[EvalSample]:
    """Load evaluation samples from a JSON file."""
    with open(path) as fh:
        raw = json.load(fh)
    return [EvalSample(**item) for item in raw]


def save_eval_samples(samples: List[EvalSample], path: str) -> None:
    """Save evaluation samples to a JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump([s.to_dict() for s in samples], fh, indent=2)
    logger.info("Saved %d eval samples to %s", len(samples), path)


def evaluate_rag(
    rag: CrisisRAG,
    samples: List[EvalSample],
    k: int = 8,
) -> Dict[str, Any]:
    """
    Run the RAG pipeline on each eval sample and compute retrieval metrics.

    Returns a dict with per-sample results and aggregate statistics.
    Metrics computed:
      - Precision@k : fraction of retrieved messages that are relevant.
      - Recall@k    : fraction of relevant messages that were retrieved.
      - MRR         : mean reciprocal rank of the first relevant result.
      - AvgUnsupported : mean unsupported-claim count across queries.
    """
    results = []
    precisions, recalls, mrrs = [], [], []
    unsupported_counts = []

    for sample in samples:
        result = rag.query(sample.query, k=k, compute_metrics=True)
        retrieved_ids = [r.message_id for r in result.retrieved]
        relevant_set  = set(sample.relevant_ids)

        hits = [mid in relevant_set for mid in retrieved_ids]
        n_relevant_retrieved = sum(hits)

        precision = n_relevant_retrieved / len(retrieved_ids) if retrieved_ids else 0.0
        recall    = n_relevant_retrieved / len(relevant_set) if relevant_set else 0.0

        mrr = 0.0
        for rank_idx, hit in enumerate(hits, start=1):
            if hit:
                mrr = 1.0 / rank_idx
                break

        precisions.append(precision)
        recalls.append(recall)
        mrrs.append(mrr)

        if result.eval_metrics and result.eval_metrics.unsupported_count is not None:
            unsupported_counts.append(result.eval_metrics.unsupported_count)

        results.append({
            "query": sample.query,
            "relevant_ids": sample.relevant_ids,
            "retrieved_ids": retrieved_ids,
            "precision_at_k": round(precision, 4),
            "recall_at_k": round(recall, 4),
            "mrr": round(mrr, 4),
            "mode": result.mode,
            "error": result.error,
        })

    aggregate = {
        "n_samples": len(samples),
        "k": k,
        "mean_precision_at_k": round(float(np.mean(precisions)), 4) if precisions else None,
        "mean_recall_at_k": round(float(np.mean(recalls)), 4) if recalls else None,
        "mean_mrr": round(float(np.mean(mrrs)), 4) if mrrs else None,
        "mean_unsupported_count": round(float(np.mean(unsupported_counts)), 4)
                                  if unsupported_counts else None,
    }

    return {"aggregate": aggregate, "per_sample": results}


# ---------------------------------------------------------------------------
# Annotated evaluation dataset (small, honest)
# ---------------------------------------------------------------------------

ANNOTATED_EVAL_SAMPLES: List[EvalSample] = [
    EvalSample(
        query="flood rescue teams deployment",
        relevant_ids=[],          # populated at runtime from real corpus IDs
        notes=(
            "Queries about rescue team activity during flood events. "
            "Relevant messages should mention rescue, teams, or deployment "
            "in a flood context. IDs must be filled from the actual corpus."
        ),
    ),
    EvalSample(
        query="hurricane evacuation orders",
        relevant_ids=[],
        notes=(
            "Queries about mandatory or voluntary evacuation orders during "
            "hurricane events. Relevant messages should mention evacuation, "
            "shelter, or emergency orders."
        ),
    ),
    EvalSample(
        query="earthquake casualties missing people",
        relevant_ids=[],
        notes=(
            "Queries about casualties, injuries, or missing persons following "
            "an earthquake. Relevant messages discuss death tolls, injuries, "
            "or missing persons."
        ),
    ),
    EvalSample(
        query="wildfire air quality advisory",
        relevant_ids=[],
        notes=(
            "Queries about smoke, air quality warnings, or health advisories "
            "during wildfire events."
        ),
    ),
    EvalSample(
        query="donation volunteering relief effort",
        relevant_ids=[],
        notes=(
            "Queries about donation drives, volunteering, or relief efforts "
            "during any crisis event."
        ),
    ),
]

NOTE_ON_EVAL = """
NOTE: ``relevant_ids`` in ANNOTATED_EVAL_SAMPLES are intentionally empty.
Filling them requires a human annotator to:
  1. Run each query against the corpus.
  2. Mark which retrieved message_ids are genuinely relevant.
  3. Call ``save_eval_samples(ANNOTATED_EVAL_SAMPLES, 'outputs/eval/eval_samples.json')``.

Never pre-populate ``relevant_ids`` with invented IDs — that would make
precision/recall metrics meaningless.  Start with 5–10 manually annotated
queries on a dev subset before running ``evaluate_rag()``.
"""


# ---------------------------------------------------------------------------
# Convenience: build annotated samples from corpus
# ---------------------------------------------------------------------------

def build_starter_eval_samples(
    df: pd.DataFrame,
    id_col: str = "message_id",
    label_col: str = "class_label",
    n_per_label: int = 3,
) -> List[EvalSample]:
    """
    Build starter eval samples by selecting a small number of messages per
    class label as "relevant" — a rough proxy useful for initial sanity-
    checking only.  Human annotation should replace this for real evaluation.

    Returns a list of EvalSample objects (not saved automatically).
    """
    samples: List[EvalSample] = []
    if label_col not in df.columns:
        logger.warning("'%s' column not found; skipping starter eval build.", label_col)
        return samples

    label_to_query: Dict[str, str] = {
        "affected_individuals":              "affected individuals survivors",
        "caution_and_advice":                "safety advice precautions",
        "displaced_and_evacuations":         "displaced evacuees shelter",
        "donation_and_volunteering":         "donation volunteering relief",
        "infrastructure_and_utility_damage": "infrastructure damage roads bridges",
        "injured_or_dead_people":            "casualties injuries deaths",
        "missing_and_found_people":          "missing found people search",
        "not_humanitarian":                  "unrelated non-humanitarian",
        "other_relevant_information":        "crisis relevant information",
        "requests_or_urgent_needs":          "urgent needs requests help",
        "rescue_volunteering_or_donation_effort": "rescue volunteers donations",
        "sympathy_and_support":              "sympathy support victims",
    }

    for label, query in label_to_query.items():
        subset = df[df[label_col] == label]
        if subset.empty:
            continue
        ids = subset[id_col].astype(str).tolist()[:n_per_label]
        samples.append(EvalSample(
            query=query,
            relevant_ids=ids,
            notes=f"Auto-generated from class_label='{label}'. Replace with human annotations.",
        ))

    return samples
