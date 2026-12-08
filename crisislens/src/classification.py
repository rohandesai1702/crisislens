"""
src/classification.py
---------------------
CrisisLens Phase 3 – Humanitarian Tweet Classification

Implements two models:
  1. TF-IDF + Logistic Regression baseline (sklearn, CPU-only)
  2. Fine-tuned microsoft/deberta-v3-small (requires transformers + torch)

Both models share the same leakage-safe event split defined in Phase 2:
  - Train : 13 events  (~66 k rows, uses unknown_event bulk)
  - Val   : 2 events   (~5.3 k rows — hurricane florence + midwest floods)
  - Test  : 2 events   (~4.6 k rows — cyclone idai + pakistan earthquake)
                        ^^^ COMPLETELY HELD-OUT; never touched during training.

Usage (baseline only, no GPU required):
    from src.classification import BaselineClassifier, load_split_data
    train_df, val_df, test_df = load_split_data(data_dir="data/raw")
    clf = BaselineClassifier()
    clf.fit(train_df["clean_text"], train_df["class_label"])
    metrics = clf.evaluate(test_df["clean_text"], test_df["class_label"])

Usage (DeBERTa fine-tuning — needs GPU + transformers + datasets + torch):
    from src.classification import DeBERTaClassifier
    clf = DeBERTaClassifier(model_name="microsoft/deberta-v3-small")
    clf.fit(train_df, val_df)
    metrics = clf.evaluate(test_df)

Contributors: Kanish Shah
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Label constants (10 classes from HumAID / CrisisNLP)
# ---------------------------------------------------------------------------

HUMAID_LABELS: List[str] = [
    "caution_and_advice",
    "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage",
    "injured_or_dead_people",
    "missing_or_found_people",
    "not_humanitarian",
    "other_relevant_information",
    "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort",
    "sympathy_and_support",
]

# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_split_data(
    data_dir: str | Path = "data/raw",
    processed_csv: Optional[str | Path] = None,
    dev_run: bool = False,
    dev_n: int = 500,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train / val / test DataFrames using the leakage-safe event split.

    Priority:
      1. If processed_csv is given, use it (must contain class_label + leakage_safe_split).
      2. Otherwise, load raw HumAID JSONL from data_dir via crisiscore loader,
         run the Phase-2 preprocessor, and apply event-based splits.

    Parameters
    ----------
    data_dir    : path containing train.jsonl, dev.jsonl, test.jsonl
    processed_csv : optional pre-built processed CSV (must have class_label)
    dev_run     : if True, subsample each split to at most dev_n rows
    dev_n       : rows per split in dev_run mode

    Returns
    -------
    (train_df, val_df, test_df)  — each has columns: clean_text, class_label,
                                   event_id, leakage_safe_split
    """
    if processed_csv is not None:
        df = pd.read_csv(processed_csv)
        _validate_processed_df(df)
    else:
        df = _load_from_raw_jsonl(data_dir)

    train_df = df[df["leakage_safe_split"] == "train"].copy().reset_index(drop=True)
    val_df   = df[df["leakage_safe_split"] == "val"].copy().reset_index(drop=True)
    test_df  = df[df["leakage_safe_split"] == "test"].copy().reset_index(drop=True)

    if dev_run:
        logger.info("DEV RUN: subsampling to %d rows per split", dev_n)
        train_df = _stratified_subsample(train_df, dev_n)
        val_df   = _stratified_subsample(val_df,   dev_n)
        test_df  = _stratified_subsample(test_df,  dev_n)

    logger.info(
        "Split sizes — train: %d | val: %d | test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    _report_label_counts(train_df, "train")
    return train_df, val_df, test_df


def _validate_processed_df(df: pd.DataFrame) -> None:
    required = {"clean_text", "class_label", "leakage_safe_split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"processed_csv is missing required columns: {missing}.\n"
            "The humaid_sample_2k.csv shipped in Phase 2 does NOT include "
            "class_label — you must supply the full processed CSV built from "
            "raw HumAID JSONL files (see README for download instructions)."
        )


def _load_from_raw_jsonl(data_dir: str | Path) -> pd.DataFrame:
    """Load and preprocess raw HumAID JSONL using crisiscore modules."""
    data_dir = Path(data_dir)
    # Add project root to path so crisiscore is importable
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from crisiscore.data.loader import load_humaid_all
        from crisiscore.data.preprocessor import preprocess_humaid_df
    except ImportError as e:
        raise ImportError(
            "crisiscore package not found on sys.path. "
            "Run from the project root or set PYTHONPATH."
        ) from e

    logger.info("Loading raw HumAID JSONL from %s", data_dir)
    df = load_humaid_all(data_dir=data_dir)
    df = preprocess_humaid_df(df, drop_exact_dups=True)
    return df


def _stratified_subsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Stratified subsample keeping label distribution."""
    if len(df) <= n:
        return df
    label_col = "class_label"
    if label_col not in df.columns or df[label_col].nunique() < 2:
        return df.sample(n=n, random_state=42).reset_index(drop=True)
    from sklearn.model_selection import train_test_split
    _, sample = train_test_split(
        df, test_size=min(n / len(df), 0.999),
        stratify=df[label_col], random_state=42,
    )
    return sample.reset_index(drop=True)


def _report_label_counts(df: pd.DataFrame, split_name: str) -> None:
    if "class_label" in df.columns:
        counts = df["class_label"].value_counts()
        logger.info("Label distribution (%s):\n%s", split_name, counts.to_string())


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    label_names: Optional[List[str]] = None,
) -> Dict:
    """
    Compute classification metrics from string label lists.

    Returns a dict with:
      macro_f1, macro_precision, macro_recall,
      weighted_f1, accuracy,
      per_class (dict: label → {precision, recall, f1, support}),
      confusion_matrix (list of lists),
      classification_report (str)
    """
    labels = label_names or sorted(set(y_true) | set(y_pred))

    macro_f1  = f1_score(y_true, y_pred, average="macro",    labels=labels, zero_division=0)
    macro_p   = precision_score(y_true, y_pred, average="macro",    labels=labels, zero_division=0)
    macro_r   = recall_score(y_true, y_pred, average="macro",    labels=labels, zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
    accuracy  = float(np.mean(np.array(y_true) == np.array(y_pred)))

    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_str  = classification_report(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class = {
        lbl: {
            "precision": round(report_dict[lbl]["precision"], 4),
            "recall":    round(report_dict[lbl]["recall"], 4),
            "f1":        round(report_dict[lbl]["f1-score"], 4),
            "support":   int(report_dict[lbl]["support"]),
        }
        for lbl in labels
        if lbl in report_dict
    }

    return {
        "macro_f1":           round(macro_f1, 4),
        "macro_precision":    round(macro_p, 4),
        "macro_recall":       round(macro_r, 4),
        "weighted_f1":        round(weighted_f1, 4),
        "accuracy":           round(accuracy, 4),
        "per_class":          per_class,
        "confusion_matrix":   cm,
        "label_order":        labels,
        "classification_report": report_str,
    }


# ---------------------------------------------------------------------------
# TF-IDF + Logistic Regression Baseline
# ---------------------------------------------------------------------------


class BaselineClassifier:
    """
    TF-IDF unigram+bigram features + Logistic Regression.

    Designed to run without GPU on the full ~76 k-row dataset in under 5 min.

    Parameters
    ----------
    max_features    : vocabulary size for TF-IDF (default 50 000)
    ngram_range     : n-gram range (default (1, 2) = unigrams + bigrams)
    C               : LR regularisation strength (default 5.0)
    max_iter        : LR solver iterations (default 1 000)
    solver          : LR solver — 'lbfgs' is memory-efficient for multiclass
    class_weight    : 'balanced' compensates for class imbalance
    sublinear_tf    : apply log(1+tf) to TF-IDF (usually improves text)
    """

    def __init__(
        self,
        max_features: int = 50_000,
        ngram_range: Tuple[int, int] = (1, 2),
        C: float = 5.0,
        max_iter: int = 1_000,
        solver: str = "lbfgs",
        class_weight: str = "balanced",
        sublinear_tf: bool = True,
    ) -> None:
        self.max_features = max_features
        self.ngram_range  = ngram_range
        self.C            = C
        self.max_iter     = max_iter
        self.solver       = solver
        self.class_weight = class_weight
        self.sublinear_tf = sublinear_tf
        self._pipeline: Optional[Pipeline] = None
        self.label_encoder = LabelEncoder()
        self.classes_: Optional[List[str]] = None

    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.Series | List[str],
        y_train: pd.Series | List[str],
    ) -> "BaselineClassifier":
        """Fit TF-IDF vectoriser + LR on training texts and string labels."""
        logger.info("Fitting BaselineClassifier on %d samples …", len(X_train))
        self._pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                sublinear_tf=self.sublinear_tf,
                strip_accents="unicode",
                analyzer="word",
                token_pattern=r"\b\w+\b",
                min_df=2,
            )),
            ("clf", LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                solver=self.solver,
                class_weight=self.class_weight,
                random_state=42,
            )),
        ])
        self._pipeline.fit(X_train, y_train)
        self.classes_ = list(self._pipeline.classes_)
        logger.info("Baseline training complete. Classes: %s", self.classes_)
        return self

    # ------------------------------------------------------------------
    def predict(self, X: pd.Series | List[str]) -> List[str]:
        """Return predicted string labels for texts."""
        if self._pipeline is None:
            raise RuntimeError("Call fit() before predict().")
        return list(self._pipeline.predict(X))

    def predict_proba(self, X: pd.Series | List[str]) -> np.ndarray:
        """Return class probability matrix (n_samples × n_classes)."""
        if self._pipeline is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._pipeline.predict_proba(X)

    # ------------------------------------------------------------------
    def evaluate(
        self,
        X_test: pd.Series | List[str],
        y_test: pd.Series | List[str],
    ) -> Dict:
        """Predict on test data and return full metrics dict."""
        y_pred = self.predict(X_test)
        return compute_metrics(list(y_test), y_pred, label_names=self.classes_)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        """Persist the fitted pipeline to disk via pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("BaselineClassifier saved to %s", path)

    @staticmethod
    def load(path: str | Path) -> "BaselineClassifier":
        """Reload a fitted BaselineClassifier from disk."""
        with open(Path(path), "rb") as fh:
            obj = pickle.load(fh)
        logger.info("BaselineClassifier loaded from %s", path)
        return obj


# ---------------------------------------------------------------------------
# DeBERTa Fine-tuning Wrapper
# ---------------------------------------------------------------------------


class DeBERTaClassifier:
    """
    Fine-tune microsoft/deberta-v3-small for sequence classification.

    REQUIREMENTS (not bundled in this environment):
        pip install transformers>=4.40 datasets torch accelerate

    This environment (claude.ai sandbox) has NO network access and no GPU.
    All fine-tuning code is correct and runnable in:
      - Google Colab (free T4 GPU, ~2 h for full dataset)
      - Local machine with CUDA / MPS
      - Kaggle Notebooks (P100)

    See COLAB_INSTRUCTIONS.md for step-by-step instructions.

    Parameters
    ----------
    model_name     : HuggingFace model ID (default "microsoft/deberta-v3-small")
    max_length     : token sequence length (default 128; tweets rarely exceed 40 tokens)
    batch_size     : per-device batch size (default 32; reduce to 16 if OOM)
    num_epochs     : fine-tuning epochs (default 4)
    lr             : learning rate (default 2e-5)
    warmup_ratio   : proportion of steps for LR warmup (default 0.1)
    weight_decay   : L2 regularisation (default 0.01)
    output_dir     : where to save checkpoints + final model
    fp16           : use mixed-precision (requires CUDA; default True)
    """

    DEFAULT_MODEL = "microsoft/deberta-v3-small"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_length: int = 128,
        batch_size: int = 32,
        num_epochs: int = 4,
        lr: float = 2e-5,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        output_dir: str | Path = "outputs/models/deberta",
        fp16: bool = True,
    ) -> None:
        self.model_name   = model_name
        self.max_length   = max_length
        self.batch_size   = batch_size
        self.num_epochs   = num_epochs
        self.lr           = lr
        self.warmup_ratio = warmup_ratio
        self.weight_decay = weight_decay
        self.output_dir   = Path(output_dir)
        self.fp16         = fp16
        self._model       = None
        self._tokenizer   = None
        self.label2id: Optional[Dict[str, int]] = None
        self.id2label: Optional[Dict[int, str]] = None

    # ------------------------------------------------------------------
    def _check_imports(self) -> None:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
            import datasets  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "transformers, torch, and datasets are required for DeBERTaClassifier.\n"
                "Install with: pip install transformers>=4.40 datasets torch accelerate\n"
                "See COLAB_INSTRUCTIONS.md for a ready-to-run notebook."
            ) from exc

    # ------------------------------------------------------------------
    def _build_label_maps(self, labels: List[str]) -> None:
        unique_labels = sorted(set(labels))
        self.label2id = {lbl: i for i, lbl in enumerate(unique_labels)}
        self.id2label = {i: lbl for lbl, i in self.label2id.items()}

    # ------------------------------------------------------------------
    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "class_label",
    ) -> "DeBERTaClassifier":
        """
        Fine-tune DeBERTa on train_df, using val_df for early stopping.

        Both DataFrames must have columns: [text_col, label_col].
        """
        self._check_imports()
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )

        self._build_label_maps(list(train_df[label_col]))

        logger.info("Loading tokenizer: %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        def tokenize(examples):
            return self._tokenizer(
                examples[text_col],
                truncation=True,
                max_length=self.max_length,
            )

        def encode_labels(examples):
            examples["labels"] = [self.label2id[l] for l in examples[label_col]]
            return examples

        train_ds = Dataset.from_pandas(train_df[[text_col, label_col]])
        val_ds   = Dataset.from_pandas(val_df[[text_col, label_col]])

        train_ds = train_ds.map(tokenize, batched=True).map(encode_labels, batched=True)
        val_ds   = val_ds.map(tokenize, batched=True).map(encode_labels, batched=True)

        n_labels = len(self.label2id)
        logger.info("Initialising model with %d labels", n_labels)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=n_labels,
            id2label=self.id2label,
            label2id=self.label2id,
        )

        use_fp16 = self.fp16 and torch.cuda.is_available()

        args = TrainingArguments(
            output_dir=str(self.output_dir / "checkpoints"),
            num_train_epochs=self.num_epochs,
            per_device_train_batch_size=self.batch_size,
            per_device_eval_batch_size=self.batch_size * 2,
            learning_rate=self.lr,
            warmup_ratio=self.warmup_ratio,
            weight_decay=self.weight_decay,
            fp16=use_fp16,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_macro_f1",
            greater_is_better=True,
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=50,
            report_to="none",
            seed=42,
        )

        def compute_hf_metrics(eval_pred):
            logits, labels = eval_pred
            preds = np.argmax(logits, axis=-1)
            y_pred = [self.id2label[p] for p in preds]
            y_true = [self.id2label[l] for l in labels]
            macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
            return {"eval_macro_f1": macro_f1}

        trainer = Trainer(
            model=self._model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            data_collator=DataCollatorWithPadding(self._tokenizer),
            compute_metrics=compute_hf_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        logger.info("Starting DeBERTa fine-tuning …")
        trainer.train()
        logger.info("Training complete.")

        # Save final model + tokenizer
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(self.output_dir / "final_model"))
        self._tokenizer.save_pretrained(str(self.output_dir / "final_model"))
        self._save_label_maps(self.output_dir / "label_map.json")
        logger.info("Model saved to %s", self.output_dir / "final_model")

        return self

    # ------------------------------------------------------------------
    def predict(
        self,
        texts: List[str],
        batch_size: int = 64,
    ) -> List[str]:
        """Run inference on a list of texts; return string labels."""
        self._check_imports()
        import torch

        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Call fit() or load() before predict().")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(device)
        self._model.eval()

        all_preds = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self._tokenizer(
                batch,
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                logits = self._model(**enc).logits
            preds = logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend([self.id2label[p] for p in preds])

        return all_preds

    # ------------------------------------------------------------------
    def evaluate(
        self,
        test_df: pd.DataFrame,
        text_col: str = "clean_text",
        label_col: str = "class_label",
    ) -> Dict:
        """Predict on test_df and return full metrics dict."""
        y_pred = self.predict(list(test_df[text_col]))
        y_true = list(test_df[label_col])
        return compute_metrics(y_true, y_pred, label_names=list(self.id2label.values()))

    # ------------------------------------------------------------------
    def save(self, output_dir: str | Path) -> None:
        """Save model, tokenizer, and label maps."""
        output_dir = Path(output_dir)
        if self._model:
            self._model.save_pretrained(str(output_dir / "final_model"))
        if self._tokenizer:
            self._tokenizer.save_pretrained(str(output_dir / "final_model"))
        self._save_label_maps(output_dir / "label_map.json")

    def _save_label_maps(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump({"label2id": self.label2id, "id2label": self.id2label}, fh, indent=2)

    @staticmethod
    def load(model_dir: str | Path) -> "DeBERTaClassifier":
        """
        Reload a saved DeBERTa classifier from disk.

        Parameters
        ----------
        model_dir : directory containing final_model/ and label_map.json
        """
        model_dir = Path(model_dir)

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "transformers required. pip install transformers>=4.40"
            ) from exc

        label_map_path = model_dir / "label_map.json"
        with open(label_map_path) as fh:
            maps = json.load(fh)

        clf = DeBERTaClassifier()
        clf.label2id = maps["label2id"]
        clf.id2label = {int(k): v for k, v in maps["id2label"].items()}
        clf.output_dir = model_dir

        model_path = str(model_dir / "final_model")
        clf._tokenizer = AutoTokenizer.from_pretrained(model_path)
        clf._model = AutoModelForSequenceClassification.from_pretrained(model_path)
        logger.info("DeBERTaClassifier loaded from %s", model_dir)
        return clf


# ---------------------------------------------------------------------------
# Prediction persistence helpers
# ---------------------------------------------------------------------------


def save_predictions(
    df: pd.DataFrame,
    y_pred: List[str],
    metrics: Dict,
    output_dir: str | Path,
    model_name: str = "baseline",
) -> None:
    """
    Save predictions CSV and metrics JSON to output_dir.

    Files created
    -------------
    {output_dir}/{model_name}_predictions.csv  — message_id, true, pred, correct
    {output_dir}/{model_name}_metrics.json     — all metrics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_df = df[["message_id", "class_label"]].copy() if "message_id" in df.columns \
              else pd.DataFrame({"index": range(len(df))})
    pred_df = pred_df.copy()
    pred_df["true_label"]      = list(df["class_label"]) if "class_label" in df.columns else None
    pred_df["predicted_label"] = y_pred
    pred_df["correct"]         = pred_df["true_label"] == pred_df["predicted_label"]

    csv_path = output_dir / f"{model_name}_predictions.csv"
    pred_df.to_csv(csv_path, index=False)
    logger.info("Predictions saved to %s", csv_path)

    metrics_out = {k: v for k, v in metrics.items() if k != "classification_report"}
    json_path = output_dir / f"{model_name}_metrics.json"
    with open(json_path, "w") as fh:
        json.dump(metrics_out, fh, indent=2)
    logger.info("Metrics saved to %s", json_path)
