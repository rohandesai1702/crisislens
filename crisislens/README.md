# 🚨 CrisisLens

**Humanitarian Tweet Classification, Clustering & RAG Dashboard**

CrisisLens is an end-to-end NLP system for analysing social-media messages during
disaster events. It classifies tweets into 10 humanitarian categories, clusters
them semantically, retrieves evidence via a Graph-RAG pipeline, and surfaces
everything through an interactive Dash dashboard.

---

## Project Overview

| Component | Description |
|---|---|
| **Classification** | TF-IDF + Logistic Regression baseline; DeBERTa-v3-small fine-tune (Colab/GPU) |
| **Clustering** | FAISS semantic index, UMAP + HDBSCAN, duplicate detection |
| **RAG Pipeline** | TF-IDF extractive fallback → flan-t5-base → Llama-3.2 → Anthropic / OpenAI |
| **Dashboard** | Dash + Plotly — Overview, Classification, Clustering, Evidence Summaries, Evaluation |

**Dataset:** [HumAID](https://crisisnlp.qcri.org/humaid_dataset) (Alam et al., 2021) — 10-class humanitarian tweet classification.

---

## Quickstart

```bash
# 1. Clone / unzip the project
cd crisislens

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install CPU dependencies
pip install -r requirements.txt

# 4. (Optional) Copy and configure environment variables
cp .env.example .env
# Edit .env to add API keys if you want generative RAG

# 5. Launch the dashboard
python app.py
# → http://127.0.0.1:8050
```

The dashboard runs fully on CPU with the extractive fallback. No API key or GPU is
required for the baseline classification and overview tabs.

---

## Folder Structure

```
crisislens/
│
├── crisiscore/                   # Shared schema, data loader, preprocessor
│   ├── schema.py
│   └── data/
│       ├── loader.py
│       └── preprocessor.py
│
├── src/                          # Core NLP modules
│   ├── classification.py         # BaselineClassifier + DeBERTaClassifier
│   ├── clustering.py             # CrisisEmbedder, FaissIndex, CrisisClusterer
│   ├── rag_pipeline.py           # CrisisRAG with multi-backend support
│   ├── evaluation.py             # Phase 6 metrics & limitation documentation
│   ├── plot_utils.py             # Reusable plotting helpers
│   ├── run_clustering.py         # CLI entry point for clustering
│   ├── train_evaluate.py         # CLI entry point for classification
│   └── schema_verify.py         # Data schema validation gate
│
├── tests/                        # Pytest-compatible test suite
│
├── data/
│   ├── raw/                      # HumAID JSONL files (not distributed — see below)
│   └── processed/
│       ├── humaid_sample_2k.csv  # 2 000-row sample (no class labels)
│       ├── event_split_manifest.json
│       └── data_dictionary.csv
│
├── outputs/
│   ├── models/                   # Saved sklearn pipeline (.pkl)
│   ├── predictions/              # Inference CSVs
│   ├── metrics/                  # Baseline metric JSONs
│   ├── plots/                    # Classification & clustering visualisations
│   ├── embeddings/               # Embedding caches (.npy, GPU-generated)
│   ├── clustering/               # Clustering result artefacts
│   └── phase6/                   # Full evaluation artefacts
│
├── app.py                        # Phase 7 Dash dashboard (main entry point)
├── demo_rag.py                   # Standalone RAG demo script
├── generate_clustering_viz.py    # Re-generate clustering plots
├── generate_distilbert_viz.py    # Re-generate DistilBERT training plots
├── phase6_evaluation.ipynb       # Phase 6 evaluation notebook
│
├── .env.example                  # Environment variable template
├── .gitignore
├── requirements.txt
├── LICENSE
│
├── README.md                     ← this file
├── README_PHASE3.md              # Phase 3 classification deep-dive
├── COLAB_INSTRUCTIONS.md         # GPU fine-tuning on Google Colab
├── COLAB_INSTRUCTIONS_PHASE4.md  # Phase 4 clustering on Colab
└── PHASE7_INTEGRATION.md         # Phase 7 integration plan & artefact map
```

---

## Getting the Data

The shipped `humaid_sample_2k.csv` is a **2 000-row sample without class labels**.
For full training and evaluation, download the raw HumAID JSONL files:

1. Visit the [HumAID dataset page](https://crisisnlp.qcri.org/humaid_dataset).
2. Download `train.jsonl`, `dev.jsonl`, `test.jsonl`.
3. Place them in `data/raw/`.
4. The loader in `crisiscore/data/loader.py` handles preprocessing and event-based splitting.

---

## Phases

| Phase | Description | Status |
|---|---|---|
| Phase 1–2 | Data ingestion, preprocessing, event-based splitting | ✅ Complete |
| Phase 3 | Baseline TF-IDF + LR classification | ✅ Complete |
| Phase 4 | Semantic clustering (FAISS, UMAP, HDBSCAN) | ✅ Complete |
| Phase 5 | DeBERTa-v3-small fine-tuning | ✅ Complete (Colab) |
| Phase 6 | Evaluation & limitation documentation | ✅ Complete |
| Phase 7 | Dash dashboard integration | ✅ Complete |

---

## GPU / Colab

DeBERTa fine-tuning and dense embedding generation require a GPU.
See [`COLAB_INSTRUCTIONS.md`](COLAB_INSTRUCTIONS.md) and
[`COLAB_INSTRUCTIONS_PHASE4.md`](COLAB_INSTRUCTIONS_PHASE4.md) for step-by-step Colab
notebooks.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Dashboard | Dash + Dash Bootstrap Components + Plotly |
| Classification | scikit-learn (baseline), Hugging Face Transformers (DeBERTa) |
| Clustering | FAISS, UMAP, HDBSCAN, sentence-transformers |
| RAG | TF-IDF extractive fallback; flan-t5 / Llama / Anthropic / OpenAI |
| Data | Pandas, NumPy, SciPy |
| Testing | Pytest |

---

## License

MIT — free for academic and research use.
