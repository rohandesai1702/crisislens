# CrisisLens Phase 3 — Google Colab DeBERTa Fine-tuning Guide

Estimated time: **2–3 hours on a free T4 GPU**

---

## Step 1: Open a GPU Colab Notebook

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Runtime → Change runtime type → **T4 GPU**
3. Click **Connect**

---

## Step 2: Upload the CrisisLens Archive

```python
from google.colab import files
uploaded = files.upload()   # upload crisislens_phase2_all_tar.gz
```

Or mount your Google Drive:
```python
from google.colab import drive
drive.mount('/content/drive')
```

---

## Step 3: Install Dependencies

```bash
%%bash
pip install -q transformers>=4.40 datasets accelerate sentencepiece protobuf
pip install -q scikit-learn pandas numpy matplotlib

# Verify GPU
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
```

---

## Step 4: Extract and Set Up

```bash
%%bash
tar -xzf crisislens_phase2_all_tar.gz
ls crisislens/
```

```python
import sys
sys.path.insert(0, '/content/crisislens')
```

---

## Step 5: Download HumAID Data

```bash
%%bash
# Option A: from GitHub (if available)
git clone https://github.com/firojalam/crisis_datasets_benchmarks.git
# or: use wget with the direct JSONL links from crisisnlp.qcri.org

# Copy to expected location
mkdir -p /content/crisislens/data/raw
cp crisis_datasets_benchmarks/data/humaid/humaid_all_en_train.jsonl \
   /content/crisislens/data/raw/train.jsonl
cp crisis_datasets_benchmarks/data/humaid/humaid_all_en_dev.jsonl \
   /content/crisislens/data/raw/dev.jsonl
cp crisis_datasets_benchmarks/data/humaid/humaid_all_en_test.jsonl \
   /content/crisislens/data/raw/test.jsonl
```

---

## Step 6: Verify Schema (REQUIRED)

```python
import logging
logging.basicConfig(level=logging.INFO)

from src.schema_verify import verify_schema_and_splits
ok = verify_schema_and_splits(data_dir='/content/crisislens/data/raw')
assert ok, "Schema verification failed — fix issues before training"
print("✓ Ready to train")
```

---

## Step 7A: Baseline Only (fast, ~3 min)

```python
from src.classification import BaselineClassifier, load_split_data, compute_metrics

train_df, val_df, test_df = load_split_data(data_dir='/content/crisislens/data/raw')
clf = BaselineClassifier()
clf.fit(train_df["clean_text"], train_df["class_label"])
metrics = clf.evaluate(test_df["clean_text"], test_df["class_label"])

print(f"Macro F1: {metrics['macro_f1']:.4f}")
print(metrics["classification_report"])
clf.save('/content/crisislens/outputs/models/baseline_tfidf_lr.pkl')
```

---

## Step 7B: Full DeBERTa Fine-tuning (~2–3 hours)

```python
from src.classification import DeBERTaClassifier, load_split_data, save_predictions

train_df, val_df, test_df = load_split_data(data_dir='/content/crisislens/data/raw')

# Fine-tune
clf = DeBERTaClassifier(
    model_name="microsoft/deberta-v3-small",
    max_length=128,
    batch_size=32,        # reduce to 16 if OOM
    num_epochs=4,
    lr=2e-5,
    output_dir='/content/crisislens/outputs/models/deberta',
    fp16=True,            # mixed precision for T4
)
clf.fit(train_df, val_df)

# Evaluate on held-out test
y_pred = clf.predict(list(test_df["clean_text"]))
metrics = clf.evaluate(test_df)

print(f"DeBERTa Macro F1: {metrics['macro_f1']:.4f}")
print(metrics["classification_report"])

save_predictions(test_df, y_pred, metrics,
                 '/content/crisislens/outputs/predictions',
                 model_name="deberta")
```

---

## Step 7C: Dev Run (fast test, ~5 min)

```python
# Quick smoke test with 500 rows per split
train_df, val_df, test_df = load_split_data(
    data_dir='/content/crisislens/data/raw',
    dev_run=True,
    dev_n=500,
)
clf = DeBERTaClassifier(
    model_name="microsoft/deberta-v3-small",
    num_epochs=1,
    batch_size=32,
    output_dir='/content/crisislens/outputs/models/deberta_dev',
)
clf.fit(train_df, val_df)
metrics = clf.evaluate(test_df)
print(f"Dev run Macro F1: {metrics['macro_f1']:.4f}  (small data — not representative)")
```

---

## Step 8: Generate Comparison Plots

```python
import json
from src.plot_utils import plot_confusion_matrix, plot_per_class_f1, plot_comparison_bar

# Load saved metrics
with open('/content/crisislens/outputs/metrics/baseline_metrics_full.json') as f:
    baseline_metrics = json.load(f)
with open('/content/crisislens/outputs/metrics/deberta_metrics_full.json') as f:
    deberta_metrics = json.load(f)

# Plots
plot_comparison_bar(
    baseline_metrics=baseline_metrics,
    deberta_metrics=deberta_metrics,
    save_path='/content/crisislens/outputs/plots/model_comparison.png',
)

from IPython.display import Image
Image('/content/crisislens/outputs/plots/model_comparison.png')
```

---

## Step 9: Download All Outputs

```python
import shutil
shutil.make_archive('/content/crisislens_phase3_outputs', 'zip',
                    '/content/crisislens/outputs')
files.download('/content/crisislens_phase3_outputs.zip')
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| OOM (CUDA out of memory) | Reduce `batch_size` to 16 or 8 |
| `sentencepiece` not found | `pip install sentencepiece protobuf` |
| Tokenizer slow / hangs | Set `os.environ["TOKENIZERS_PARALLELISM"] = "false"` |
| Training very slow | Check Runtime → T4 GPU is selected |
| Loss not decreasing | Try `lr=3e-5` or `lr=1e-5`; check class balance |
| `transformers` version issues | `pip install transformers==4.40.0 --force-reinstall` |

---

## Expected Colab Runtime

| Step | Duration |
|------|----------|
| Install deps | ~2 min |
| Load + preprocess data | ~3 min |
| Schema verification | <1 min |
| Baseline fit + eval | ~3 min |
| DeBERTa fine-tuning (4 epochs, full data) | ~2–3 hours |
| DeBERTa inference on test | ~5 min |
| Plot generation | <1 min |

---

## Memory Usage

| Item | RAM / VRAM |
|------|-----------|
| Full dataset loaded | ~500 MB RAM |
| DeBERTa-v3-small model | ~570 MB VRAM |
| Batch size 32, maxlen 128 | ~3 GB VRAM total |
| T4 GPU available | 15 GB VRAM (plenty) |
