# CrisisLens Phase 4 — Google Colab Setup Guide

**BGE-M3 Embeddings + FAISS + BERTopic**  
Estimated time: **30–90 min on a free T4 GPU**

---

## Step 1: Open a GPU Colab Notebook

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Runtime → Change runtime type → **T4 GPU**
3. Click **Connect**

---

## Step 2: Upload the CrisisLens Archive

```python
from google.colab import files
uploaded = files.upload()   # upload crisislens_phase4_all.zip
```

Or mount Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Step 3: Extract and Set Up

```bash
%%bash
unzip -q crisislens_phase4_all.zip -d /content/
ls /content/crisislens/
```

```python
import sys
sys.path.insert(0, '/content/crisislens')
```

---

## Step 4: Install Dependencies

```bash
%%bash
# Core (baseline, already installed on Colab)
pip install -q scikit-learn pandas numpy matplotlib scipy

# Phase 4: BGE-M3 embeddings
pip install -q FlagEmbedding        # preferred BGE-M3 backend
pip install -q sentence-transformers  # fallback if FlagEmbedding fails

# Phase 4: FAISS
pip install -q faiss-gpu            # GPU build (T4 compatible)
# or:  pip install faiss-cpu         # CPU fallback (slower)

# Phase 4: BERTopic + dependencies
pip install -q bertopic umap-learn hdbscan

# Verify GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

---

## Step 5: Load Processed Data

```python
import pandas as pd

# Option A — full processed CSV (with class_label)
df = pd.read_csv('/content/crisislens/data/processed/humaid_full.csv')

# Option B — Phase 2 sample (no class_label; NMI evaluation skipped)
df = pd.read_csv('/content/crisislens/data/processed/humaid_sample_2k.csv')

print(df.shape)
print(df.columns.tolist())
print("Has class_label:", 'class_label' in df.columns)
```

---

## Step 6A: Memory Check — Dev Run (200 rows, ~2 min)

**Always run this first** to verify memory usage before full dataset.

```python
from src.clustering import run_phase4, CrisisEmbedder

# Estimate memory for full run
CrisisEmbedder.memory_warning(n_texts=len(df), threshold_mb=512)

# Dev run: 200 rows, skips BERTopic, no threshold sweep
results = run_phase4(
    df=df,
    output_dir='/content/crisislens/outputs/clustering',
    embed_cache_path='/content/crisislens/outputs/embeddings/dev_vecs.npy',
    threshold=0.92,
    dev_run=True,
    dev_n=200,
    run_bertopic=False,
    run_threshold_search=False,
)

print("Dev run complete:")
print("  BGE-M3 pairs found:", len(results['duplicate_results']['bge_pairs']))
print("  TF-IDF pairs found:", len(results['duplicate_results']['tfidf_pairs']))
```

---

## Step 6B: Threshold Selection (run on val split)

```python
from src.clustering import CrisisEmbedder, DuplicateDetector
import numpy as np

# Use val split for calibration
val_df = df[df['leakage_safe_split'] == 'val'].reset_index(drop=True)
print(f"Val split: {len(val_df)} rows, {(val_df['clean_text'].duplicated()).sum()} exact text dups")

embedder = CrisisEmbedder()
detector = DuplicateDetector(embedder=embedder)

threshold_results = detector.threshold_selection(
    val_df,
    thresholds=[round(t, 2) for t in np.arange(0.70, 1.00, 0.01)],
    embed_cache_path='/content/crisislens/outputs/embeddings/val_vecs.npy',
)

print(f"\nBest BGE-M3 threshold: {threshold_results['best_bge_threshold']:.2f}"
      f"  (F1 = {threshold_results['best_bge_f1']:.4f})")
print(f"Best TF-IDF threshold: {threshold_results['best_tfidf_threshold']:.2f}"
      f"  (F1 = {threshold_results['best_tfidf_f1']:.4f})")

# Inspect sweep table
import pandas as pd
sweep_df = pd.DataFrame(threshold_results['results_table'])
print(sweep_df[['threshold','bge_precision','bge_recall','bge_f1']].to_string(index=False))
```

---

## Step 6C: Full Pipeline

```python
# Use best threshold from Step 6B
best_threshold = threshold_results['best_bge_threshold']

results = run_phase4(
    df=df,
    output_dir='/content/crisislens/outputs/clustering',
    embed_cache_path='/content/crisislens/outputs/embeddings/bge_m3_vecs.npy',
    threshold=best_threshold,
    dev_run=False,
    run_bertopic=True,
    run_threshold_search=False,   # already done above
)

dup  = results['duplicate_results']
eval = results['eval_metrics']

print(f"BGE-M3: P={dup['bge_metrics']['precision']:.4f}  "
      f"R={dup['bge_metrics']['recall']:.4f}  "
      f"F1={dup['bge_metrics']['f1']:.4f}")
print(f"TF-IDF: P={dup['tfidf_metrics']['precision']:.4f}  "
      f"R={dup['tfidf_metrics']['recall']:.4f}  "
      f"F1={dup['tfidf_metrics']['f1']:.4f}")
if eval:
    print(f"\nBERTopic topics:  {eval['n_topics']}")
    print(f"Outlier rate:     {eval['outlier_rate']*100:.1f}%")
    if 'nmi' in eval:
        print(f"NMI vs labels:    {eval['nmi']:.4f}")
    if eval.get('silhouette_2d'):
        print(f"Silhouette (2D):  {eval['silhouette_2d']:.4f}")
```

---

## Step 7: Generate Visualisations

```python
from src.plot_clustering import (
    plot_threshold_sweep, plot_pr_curve,
    plot_umap_topics, plot_umap_labels,
    plot_topic_words, plot_duplicate_comparison_bar,
)
import numpy as np

out = '/content/crisislens/outputs/plots/phase4'

# Threshold sweep (if run)
if threshold_results.get('results_table'):
    plot_threshold_sweep(threshold_results['results_table'],
                         save_path=f'{out}/threshold_sweep.png')
    plot_pr_curve(threshold_results['results_table'],
                  save_path=f'{out}/pr_curve.png')

# Duplicate comparison bar
plot_duplicate_comparison_bar(
    bge_metrics=dup['bge_metrics'],
    tfidf_metrics=dup['tfidf_metrics'],
    save_path=f'{out}/duplicate_comparison_bar.png',
)

# UMAP plots (if BERTopic ran)
if eval and 'umap_2d' in eval:
    umap_2d = np.array(eval['umap_2d'])
    topics  = list(results['topic_df']['topic_id'])

    plot_umap_topics(umap_2d, topics,
                     save_path=f'{out}/umap_topics.png')

    if 'class_label' in df.columns:
        plot_umap_labels(umap_2d, list(df['class_label']),
                         save_path=f'{out}/umap_class_labels.png')

    if eval.get('top_words_per_topic'):
        plot_topic_words(eval['top_words_per_topic'],
                         save_path=f'{out}/topic_words.png')

# Display
from IPython.display import Image, display
for fname in ['duplicate_comparison_bar.png', 'umap_topics.png',
              'threshold_sweep.png', 'topic_words.png']:
    try:
        display(Image(f'{out}/{fname}'))
    except FileNotFoundError:
        pass
```

---

## Step 8: Run Tests

```python
%%bash
cd /content/crisislens
python tests/run_tests_v4.py --verbose
```

---

## Step 9: Download All Outputs

```python
import shutil
from google.colab import files

shutil.make_archive('/content/crisislens_phase4_outputs', 'zip',
                    '/content/crisislens/outputs')
files.download('/content/crisislens_phase4_outputs.zip')
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `faiss-gpu` install fails | Use `pip install faiss-cpu` instead |
| CUDA OOM during encoding | Reduce `CrisisEmbedder(batch_size=8)` |
| BERTopic finds 0 topics | Reduce `min_cluster_size` to 3 |
| UMAP hangs on full dataset | Set `low_memory=True` (already default) |
| `FlagEmbedding` not found | Use `pip install sentence-transformers` fallback |
| NMI is None | Need `class_label` column in CSV; use full processed CSV |

---

## Expected Runtimes (T4 GPU, full ~76k dataset)

| Step | Duration |
|------|----------|
| BGE-M3 encoding (~76k texts) | ~8–15 min |
| FAISS index build | < 1 min |
| Duplicate detection (k=50) | ~2–5 min |
| Threshold sweep (30 values) | ~5–10 min |
| BERTopic fit (UMAP + HDBSCAN) | ~5–15 min |
| Plot generation | < 1 min |
| **Total** | **~25–45 min** |

---

## Memory Usage Reference

| Item | RAM |
|------|-----|
| BGE-M3 model weights | ~2.2 GB VRAM |
| Embeddings (76k × 1024 float32) | ~300 MB RAM |
| FAISS index (exact, 1024-dim) | ~300 MB RAM |
| UMAP 2D projection | ~15 MB |
| T4 GPU available | 15 GB VRAM |

---

## Output Files

After a full run, these files are created:

```
outputs/
├── embeddings/
│   └── bge_m3_vecs.npy              # 1024-dim L2-normalised float32 vectors
├── clustering/
│   ├── topic_assignments.csv        # message_id, topic_id, topic_label, …
│   ├── annotated_duplicate_pairs.csv # id_a, id_b, bge_sim, tfidf_sim, …
│   ├── similarity_comparison.csv    # P/R/F1 BGE-M3 vs TF-IDF
│   ├── clustering_eval_metrics.json  # NMI, silhouette, outlier_rate, top_words
│   └── threshold_search_results.json # per-threshold P/R/F1 table
└── plots/phase4/
    ├── duplicate_comparison_bar.png
    ├── threshold_sweep.png
    ├── pr_curve.png
    ├── umap_topics.png
    ├── umap_class_labels.png
    └── topic_words.png
```

---

## Key Design Decisions

**Why BGE-M3?**
BGE-M3 produces 1024-dim multilingual embeddings that outperform older models on
disaster-domain similarity tasks.  It supports up to 8192 token input (useful for
longer reports) via FlagEmbedding's multi-vector retrieval.

**Why FAISS IndexFlatIP?**
IndexFlatIP with L2-normalised vectors computes exact cosine similarities with no
approximation error.  For ≤200k vectors on CPU/GPU it is fast enough; approximate
indices (IVF, HNSW) would be needed for millions of vectors.

**Why BERTopic over K-Means?**
BERTopic uses density-based clustering (HDBSCAN) which does not require specifying
k, handles outliers natively, and produces interpretable topic labels via c-TF-IDF.

**Threshold Selection**
The detection threshold is calibrated on the validation split using exact text-match
pairs as a cheap proxy for true duplicates.  Real duplicate annotation by domain
experts would give more reliable calibration for production use.

**Similarity ≠ Identical Incident**
A cosine similarity ≥ 0.92 means the tweets are semantically very similar — but
tweets can share phrasing across different events, retweet chains, or news wires.
All flagged pairs are **candidates for human review**, not confirmed duplicates.
