# CrisisLens Phase 3 — Humanitarian Tweet Classification

**Contributors:** Kanish Shah  
**Dataset:** HumAID (Alam et al., 2021) — 10-class humanitarian tweet classification  
**Evaluation:** Macro-F1, Precision, Recall, Confusion Matrix, Per-class metrics

---

## Overview

Phase 3 implements two classification models and evaluates both on a **completely
held-out disaster event** (zero-leakage event-based split from Phase 2):

| Model | Description | GPU Required |
|-------|-------------|--------------|
| **TF-IDF + LR** | TF-IDF (50k unigrams+bigrams) + Logistic Regression | No |
| **DeBERTa-v3-small** | Fine-tuned `microsoft/deberta-v3-small` | Yes (Colab T4 ~2 h) |

**Held-out test set** (never seen during training or validation):
- `2019_cyclone_idai` — 3,695 rows
- `2019_pakistan_earthquake` — 948 rows  
- Total: **4,643 test rows**

---

## Getting the Data

The processed CSV shipped in Phase 2 (`humaid_sample_2k.csv`) is a **2,000-row sample
that intentionally omits `class_label`** to avoid distributing labels separately from
the raw HumAID dataset.

### Option A — Raw HumAID JSONL (recommended)

1. Download from the [HumAID repository](https://crisisnlp.qcri.org/humaid_dataset):
   ```
   train.jsonl   (~76,000 rows)
   dev.jsonl     (~11,000 rows)
   test.jsonl    (~11,000 rows)
   ```
2. Place in `data/raw/`
3. The loader in `crisiscore/data/loader.py` handles preprocessing and event-based splitting.

### Option B — Pre-built processed CSV

If you have the full processed CSV (built from raw JSONL via Phase 2), it must contain:

| Column | Type | Notes |
|--------|------|-------|
| `tweet_text` | str | Raw tweet text |
| `class_label` | str | One of 10 humanitarian labels |
| `clean_text` | str | Phase-2 preprocessed text |
| `event_id` | str | Inferred disaster event |
| `leakage_safe_split` | str | `train` / `val` / `test` |

Pass it with `--processed_csv path/to/processed.csv`.

---

## Project Structure

```
crisislens/
├── crisiscore/                   # Phase 2 modules (unchanged)
│   ├── schema.py
│   └── data/
│       ├── loader.py
│       └── preprocessor.py
├── src/                          # Phase 3 modules
│   ├── classification.py         # ← MAIN: BaselineClassifier + DeBERTaClassifier
│   ├── train_evaluate.py         # CLI entry point
│   ├── schema_verify.py          # Verification gate (runs before training)
│   └── plot_utils.py             # Confusion matrix, per-class F1, comparison
├── tests/
│   ├── run_tests_v3.py           # Phase 3 test runner (no pytest required)
│   ├── test_classification.py    # pytest-style tests (needs pytest)
│   └── test_schema_verify.py     # schema verification tests
├── data/
│   ├── raw/                      # HumAID JSONL files go here
│   └── processed/
│       ├── humaid_sample_2k.csv  # Phase 2 sample (no labels)
│       ├── event_split_manifest.json
│       └── data_dictionary.csv
├── outputs/
│   ├── models/                   # Saved model artefacts
│   ├── metrics/                  # JSON metric files
│   ├── predictions/              # Predictions CSVs
│   └── plots/                    # PNG visualisations
├── requirements.txt
├── COLAB_INSTRUCTIONS.md
└── README_PHASE3.md
```

---

## Quick Start

### 1. Install dependencies (baseline only)
```bash
pip install numpy pandas scikit-learn matplotlib scipy
```

### 2. Verify schema & splits (REQUIRED before training)
```bash
python src/schema_verify.py --data_dir data/raw
# or with processed CSV:
python src/schema_verify.py --processed_csv /path/to/processed.csv
```

### 3. Development run (500 rows/split, ~30 seconds)
```bash
python src/train_evaluate.py --mode dev --data_dir data/raw
```

### 4. Full run — baseline only (~5 minutes, CPU)
```bash
python src/train_evaluate.py --mode full --data_dir data/raw
```

### 5. Full run — baseline + DeBERTa (~2 hours, GPU)
```bash
# See COLAB_INSTRUCTIONS.md for the GPU notebook
python src/train_evaluate.py --mode full --data_dir data/raw --deberta
```

### 6. Run tests
```bash
python tests/run_tests_v3.py       # no external dependencies
# or, with pytest installed:
python -m pytest tests/ -v
```

---

## API Usage

```python
from src.classification import BaselineClassifier, load_split_data, compute_metrics

# Load data (JSONL or processed CSV)
train_df, val_df, test_df = load_split_data(data_dir="data/raw")

# Fit baseline
clf = BaselineClassifier()
clf.fit(train_df["clean_text"], train_df["class_label"])

# Evaluate on held-out test
metrics = clf.evaluate(test_df["clean_text"], test_df["class_label"])
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print(metrics["classification_report"])

# Save
clf.save("outputs/models/baseline.pkl")

# Reload and predict
clf2 = BaselineClassifier.load("outputs/models/baseline.pkl")
predictions = clf2.predict(["Rescue teams deployed to flood zone"])
```

### DeBERTa inference (after fine-tuning in Colab):
```python
from src.classification import DeBERTaClassifier

clf = DeBERTaClassifier.load("outputs/models/deberta")
preds = clf.predict(["Bridge collapsed in earthquake zone"])
```

---

## Expected Metrics (Real HumAID Data)

These are literature-reported / empirically expected ranges for this task.
**Do not treat the synthetic dev-run output as real metrics.**

| Metric | TF-IDF + LR | DeBERTa-v3-small |
|--------|------------|-----------------|
| Macro F1 | ~0.65–0.72 | ~0.76–0.83 |
| Macro Precision | ~0.67–0.74 | ~0.78–0.85 |
| Macro Recall | ~0.64–0.71 | ~0.75–0.82 |
| Accuracy | ~0.72–0.78 | ~0.82–0.87 |

*References: Alam et al. (2021), Nguyen et al. (2022), Zad et al. (2021)*

**Why these ranges, not exact numbers:** The held-out test events
(cyclone_idai + pakistan_earthquake) differ from HumAID's original random split
evaluation. Event-based splits are harder because the model must generalise to
different geographic/cultural contexts. Metrics on cyclone_idai (East Africa) will
differ from pakistan_earthquake (South Asia) — report both in per-event breakdowns.

**Class difficulty:** `sympathy_and_support`, `not_humanitarian`, and
`other_relevant_information` are consistently the hardest classes due to their
catch-all nature and overlap with other categories.

---

## Outputs

After a full run, the following files are created:

```
outputs/
├── models/
│   ├── baseline_tfidf_lr.pkl             # Fitted sklearn Pipeline (pickle)
│   └── deberta/
│       ├── final_model/                  # HuggingFace model + tokenizer
│       │   ├── config.json
│       │   ├── model.safetensors
│       │   └── tokenizer_config.json
│       └── label_map.json                # label2id / id2label mapping
├── metrics/
│   ├── baseline_metrics_full.json        # All metrics (no report string)
│   └── deberta_metrics_full.json
├── predictions/
│   ├── baseline_predictions.csv          # message_id, true, predicted, correct
│   └── deberta_predictions.csv
└── plots/
    ├── baseline_confusion_matrix.png
    ├── baseline_per_class_f1.png
    ├── deberta_confusion_matrix.png
    ├── deberta_per_class_f1.png
    └── model_comparison.png
```

---

## Known Limitations & Compute Notes

### This Environment (claude.ai sandbox)
- **No network access** → cannot download transformers, datasets, or torch
- **No GPU** → DeBERTa fine-tuning is not runnable here
- **Baseline runs fully**: sklearn is available; dev-run completes in <1 second

### DeBERTa Compute Requirements
| Environment | Runtime | Notes |
|-------------|---------|-------|
| Google Colab (T4 GPU, free) | ~2–3 hours full dataset | Recommended |
| Kaggle Notebook (P100) | ~1.5 hours | Requires HumAID data upload |
| Local CUDA (RTX 3080+) | ~45–60 min | Best for iteration |
| CPU only | >48 hours | Not recommended |

### Smaller Alternatives to DeBERTa

If DeBERTa is too resource-intensive, consider:

| Model | Size | Expected Macro F1 | Notes |
|-------|------|-------------------|-------|
| `distilbert-base-uncased` | 66M params | ~0.73–0.79 | 2× faster than BERT |
| `bert-base-uncased` | 110M params | ~0.74–0.80 | Colab-friendly |
| `distilroberta-base` | 82M params | ~0.75–0.80 | Good speed/accuracy tradeoff |
| `microsoft/deberta-v3-small` | 142M params | ~0.76–0.83 | **Recommended** |
| `twitter-roberta-base-sentiment` | 124M params | ~0.73–0.79 | Domain-adapted to tweets |

All can be substituted by changing `--deberta_model` in `train_evaluate.py`.

### class_label Missing from Sample CSV
The `humaid_sample_2k.csv` in `data/processed/` is an intentional distribution
decision — labels are kept in the raw JSONL to comply with HumAID's licence terms.
The `schema_verify.py` gate will catch this with a clear error and instructions.

---

## Phase Integration

Phase 3 feeds into downstream CrisisLens phases:
- **Phase 4** (Clustering): `CrisisMessage.predicted_label` enables cluster-aware analysis
- **Phase 5** (RAG): Classified messages route to domain-specific retrieval chains
- The `CrisisMessage.predicted_label` field in `crisiscore/schema.py` is the handoff

---

## Citation

```bibtex
@inproceedings{alam2021humaid,
  title     = {HumAID: Human-Annotated Disaster Incidents Data from Twitter
               with Deep Learning Benchmarks},
  author    = {Alam, Firoj and Sajjad, Hassan and Imran, Muhammad and Ofli, Ferda},
  booktitle = {Proceedings of the International AAAI Conference on Web
               and Social Media},
  year      = {2021}
}
```
