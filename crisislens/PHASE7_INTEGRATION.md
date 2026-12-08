# CrisisLens Phase 7 — Integration Plan & Launch Guide

## Step 1 — Inspection findings (read-only; no modules modified)

### `src/classification.py`
| Item | Detail |
|---|---|
| Public interfaces | `BaselineClassifier.{fit,predict,predict_proba,evaluate,save,load}`, `DeBERTaClassifier.{fit,predict,evaluate,save,load}`, `load_split_data()`, `compute_metrics()`, `save_predictions()` |
| Saved artefact | `outputs/models/baseline_tfidf_lr.pkl` — sklearn `Pipeline` (TfidfVectorizer + LogisticRegression), loadable with `pickle.load` |
| Schema | `clean_text` + `class_label` + `leakage_safe_split` required; `message_id` optional but preserved |
| Dependencies (CPU) | `scikit-learn`, `numpy`, `pandas` — all present |
| Dependencies (GPU) | `transformers>=4.40`, `datasets`, `torch`, `accelerate` — **not in sandbox**; DeBERTa path is Colab-only |
| Limitation | `humaid_sample_2k.csv` has no `class_label` column → ground-truth eval impossible on sample; dev metrics (outputs/metrics/baseline_metrics_dev.json) were generated on synthetic balanced data |

### `src/clustering.py`
| Item | Detail |
|---|---|
| Public interfaces | `CrisisEmbedder.encode()`, `FaissIndex.{build,search}`, `DuplicateDetector.run()`, `CrisisClusterer.fit_transform()` |
| Artefact paths | `outputs/embeddings/*.npy` (absent — never generated in sandbox), `outputs/clustering/` (empty) |
| Dependencies (GPU) | `FlagEmbedding`, `faiss-gpu`, `sentence-transformers`, `bertopic`, `umap-learn`, `hdbscan` — **none present** |
| Missing files | All `.npy` embedding caches absent; no clustering results persisted |
| Dashboard approach | All clustering metrics surfaced as `NOT_AVAILABLE` with explanatory note; no mock numbers |

### `src/rag_pipeline.py`
| Item | Detail |
|---|---|
| Public interfaces | `CrisisRAG.{from_dataframe,query,query_by_ids}`, dataclasses `RAGResult`, `Citation`, `EvalMetrics`, `RetrievedMessage` |
| Backends (in priority order) | flan-t5-base → Llama-3.2 → Anthropic API → OpenAI API → **extractive fallback** |
| Available in sandbox | Extractive fallback only (TF-IDF cosine over corpus, no LLM) |
| Schema | `RAGResult.mode` = `'extractive'` when no LLM; `unsupported_count=0` in extractive mode does **not** indicate quality |
| Dashboard approach | `app.py` reimplements the extractive fallback inline (identical logic: TF-IDF + cosine, `mode='extractive'`, explicit `unknowns` field) to avoid the heavy optional import chain in `rag_pipeline.py` |

### `src/evaluation.py`
| Item | Detail |
|---|---|
| Public interfaces | `run_classification_eval()`, `run_clustering_eval()`, `run_rag_eval()`, `produce_summary_table()`, `document_limitations()` |
| Artefact outputs | `outputs/phase6/metrics/*.json`, `outputs/phase6/metrics/summary_table_*.csv`, `outputs/phase6/documented_limitations_*.json`, `outputs/phase6/run_meta_*.json` |
| All phase6 metrics status | `NOT_AVAILABLE` — classification needs full HumAID JSONL; clustering/RAG need GPU |
| Sentinel | `NOT_AVAILABLE` string is used consistently; `app.py` surfaces it verbatim rather than substituting zero or a placeholder |

---

## Step 2 — Minimal integration plan

```
Phase 6 artefacts (read-only)          Phase 7 app.py (new)
────────────────────────────           ────────────────────────────────────────
outputs/models/baseline_tfidf_lr.pkl ──► live inference (predict + predict_proba)
outputs/predictions/baseline_dev_*   ──► confusion matrix + per-class F1 charts
outputs/phase6/metrics/summary_*     ──► Evaluation tab table
outputs/phase6/documented_limits_*   ──► Limitations section (all 4 categories)
outputs/phase6/run_meta_*            ──► Run metadata display
data/processed/humaid_sample_2k.csv  ──► corpus stats, Incident Explorer
data/processed/event_split_manifest  ──► event heatmap, split pie
                                         (all other tabs auto-generate on startup)
```

**Nothing in `src/` is imported for write operations.** `BaselineClassifier` is
loaded via `pickle.load`; only `.predict` and `.predict_proba` are called.
`app.py` generates `outputs/predictions/sample_2k_predictions.csv` on first run
(2,000-row inference takes < 2 s on CPU).

---

## Launch instructions

### Prerequisites

```bash
# From the crisislens/ directory:
pip install dash dash-bootstrap-components plotly scikit-learn pandas numpy
# (all other deps — transformers, torch, faiss — are optional and gracefully absent)
```

### Run

```bash
cd crisislens
python app.py
# → http://127.0.0.1:8050
```

Startup log confirms what loaded:
```
[INFO] crisislens.app — Corpus   : 2000 rows loaded
[INFO] crisislens.app — Predictions: 2000 rows
[INFO] crisislens.app — Model    : loaded
[INFO] Dash is running on http://0.0.0.0:8050/
```

### Missing-artefact behaviour

| Missing file | Dashboard behaviour |
|---|---|
| `baseline_tfidf_lr.pkl` | Classification tab shows red NOT_AVAILABLE banner; all other tabs unaffected |
| `humaid_sample_2k.csv` | Overview KPIs show `—`; Incident Explorer shows banner; RAG returns error |
| `sample_2k_predictions.csv` | Auto-regenerated on startup if model + sample CSV are present |
| `phase6/` artefacts | Evaluation tab shows NOT_AVAILABLE table rows; limitations section hidden with banner |

### Run full Phase 6 evaluation (requires full HumAID JSONL)

```bash
# Download HumAID processed CSV (see README_PHASE3.md for URL)
python src/evaluation.py --mode full --processed_csv data/processed/full.csv
# Re-launch dashboard — new timestamped artefacts are picked up automatically
python app.py
```

### Enable generative RAG

```bash
export ANTHROPIC_API_KEY=sk-ant-...   # or OPENAI_API_KEY
# The Evidence Summaries tab will continue using the inline extractive fallback.
# To use the full rag_pipeline.py generative backend, call:
#   from src.rag_pipeline import CrisisRAG
#   rag = CrisisRAG.from_dataframe(sample_df)
#   result = rag.query("your query here")
# and wire the result into the Dash callback.
```

---

## Files changed in Phase 7

| File | Status | Notes |
|---|---|---|
| `app.py` | **NEW** | Entire Phase 7 dashboard |
| `outputs/predictions/sample_2k_predictions.csv` | **NEW** | Generated on first `app.py` run |
| `PHASE7_INTEGRATION.md` | **NEW** | This file |
| `src/classification.py` | unchanged | |
| `src/clustering.py` | unchanged | |
| `src/rag_pipeline.py` | unchanged | |
| `src/evaluation.py` | unchanged | |
| All other `src/`, `tests/`, `data/`, `outputs/` | unchanged | |
