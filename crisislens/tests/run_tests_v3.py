"""
Standalone test runner — no pytest required.
Runs all Phase 3 tests using only the stdlib unittest framework.
"""
import sys
import json
import tempfile
import unittest
import numpy as np
import pandas as pd
from pathlib import Path

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import (
    BaselineClassifier, HUMAID_LABELS, compute_metrics, save_predictions
)
from src.schema_verify import (
    EXPECTED_TEST_EVENTS, HUMAID_LABELS as SV_HUMAID_LABELS,
    REQUIRED_COLUMNS, verify_schema_and_splits
)

LABELS = [
    "caution_and_advice", "injured_or_dead_people",
    "rescue_volunteering_or_donation_effort", "sympathy_and_support", "not_humanitarian"
]
TEST_EVENTS  = {"2019_cyclone_idai", "2019_pakistan_earthquake"}
TRAIN_EVENTS = {"2017_hurricane_harvey", "2018_kerala_floods", "2016_ecuador_earthquake"}

def _make_df(n_per_label=12, split="train", events=None):
    events = list(events or TRAIN_EVENTS)
    texts = ["People need rescue after flooding", "Roads blocked by earthquake debris",
             "Volunteers distributing food water", "Thoughts and prayers for victims",
             "Celebrity posts unrelated disaster", "Missing persons reported area",
             "Hospital overwhelmed with injured", "Donate now hurricane relief",
             "Government warning avoid coastal", "Infrastructure damage power outage",
             "Many dead confirmed by officials", "Emergency shelter opened school"]
    rows = []
    for label in LABELS:
        for i in range(n_per_label):
            rows.append({
                "message_id": f"{split}_{label[:5]}_{i:04d}",
                "tweet_text": f"{texts[i%len(texts)]} #{label} event{i}",
                "clean_text": f"{texts[i%len(texts)]} {label} event{i}",
                "class_label": label,
                "event_id": events[i % len(events)],
                "leakage_safe_split": split,
            })
    return pd.DataFrame(rows)

def _make_valid_full_df():
    all_labels = sorted(SV_HUMAID_LABELS)
    rows = []
    for i in range(40):
        rows.append({"message_id": f"train_{i:04d}", "tweet_text": f"Tweet {i}",
                     "clean_text": f"tweet {i}", "class_label": all_labels[i%len(all_labels)],
                     "event_id": "2017_hurricane_harvey" if i<20 else "2016_ecuador_earthquake",
                     "leakage_safe_split": "train"})
    for i in range(4):
        rows.append({"message_id": f"val_{i:04d}", "tweet_text": f"Val {i}",
                     "clean_text": f"val {i}", "class_label": all_labels[i%len(all_labels)],
                     "event_id": "2018_hurricane_florence", "leakage_safe_split": "val"})
    for event in EXPECTED_TEST_EVENTS:
        for i in range(5):
            rows.append({"message_id": f"test_{event}_{i}", "tweet_text": f"Test {event} {i}",
                         "clean_text": f"test {event} {i}",
                         "class_label": all_labels[i%len(all_labels)],
                         "event_id": event, "leakage_safe_split": "test"})
    return pd.DataFrame(rows)


class TestBaselineClassifier(unittest.TestCase):

    def setUp(self):
        self.train = _make_df(n_per_label=20, split="train", events=TRAIN_EVENTS)
        self.test  = _make_df(n_per_label=10, split="test",  events=TEST_EVENTS)
        self.clf = BaselineClassifier(max_features=500, max_iter=100)
        self.clf.fit(self.train["clean_text"], self.train["class_label"])

    def test_fit_sets_classes(self):
        self.assertEqual(set(self.clf.classes_), set(LABELS))

    def test_predict_length(self):
        preds = self.clf.predict(self.test["clean_text"])
        self.assertEqual(len(preds), len(self.test))

    def test_predict_valid_labels(self):
        preds = self.clf.predict(self.test["clean_text"])
        for p in preds:
            self.assertIn(p, LABELS)

    def test_predict_proba_shape(self):
        proba = self.clf.predict_proba(self.test["clean_text"])
        self.assertEqual(proba.shape, (len(self.test), len(LABELS)))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            BaselineClassifier().predict(["text"])

    def test_evaluate_returns_macro_f1(self):
        m = self.clf.evaluate(self.test["clean_text"], self.test["class_label"])
        self.assertIn("macro_f1", m)
        self.assertGreaterEqual(m["macro_f1"], 0.0)
        self.assertLessEqual(m["macro_f1"], 1.0)

    def test_evaluate_all_keys(self):
        m = self.clf.evaluate(self.test["clean_text"], self.test["class_label"])
        for k in ["macro_f1","macro_precision","macro_recall","weighted_f1",
                  "accuracy","per_class","confusion_matrix","label_order"]:
            self.assertIn(k, m)

    def test_per_class_keys(self):
        m = self.clf.evaluate(self.test["clean_text"], self.test["class_label"])
        for label in LABELS:
            self.assertIn(label, m["per_class"])
            for sk in ["precision","recall","f1","support"]:
                self.assertIn(sk, m["per_class"][label])

    def test_confusion_matrix_shape(self):
        m = self.clf.evaluate(self.test["clean_text"], self.test["class_label"])
        n = len(LABELS)
        self.assertEqual(len(m["confusion_matrix"]), n)
        for row in m["confusion_matrix"]:
            self.assertEqual(len(row), n)

    def test_save_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clf.pkl"
            self.clf.save(path)
            self.assertTrue(path.exists())
            loaded = BaselineClassifier.load(path)
            p1 = self.clf.predict(self.test["clean_text"])
            p2 = loaded.predict(self.test["clean_text"])
            self.assertEqual(p1, p2)


class TestComputeMetrics(unittest.TestCase):

    def test_perfect_predictions(self):
        y = ["a","b","c","a","b"]
        m = compute_metrics(y, y, label_names=["a","b","c"])
        self.assertAlmostEqual(m["macro_f1"], 1.0, places=4)
        self.assertAlmostEqual(m["accuracy"], 1.0, places=4)

    def test_all_wrong(self):
        m = compute_metrics(["a","a","b","b"], ["b","b","a","a"], label_names=["a","b"])
        self.assertAlmostEqual(m["accuracy"], 0.0, places=4)

    def test_range(self):
        m = compute_metrics(["a","b","c","a","b","c"], ["a","b","a","c","b","c"])
        self.assertGreaterEqual(m["macro_f1"], 0.0)
        self.assertLessEqual(m["macro_f1"], 1.0)

    def test_missing_pred_label(self):
        m = compute_metrics(["a","b","c"], ["a","a","a"], label_names=["a","b","c"])
        self.assertEqual(m["per_class"]["b"]["f1"], 0.0)

    def test_report_present(self):
        y = ["a","b"]
        m = compute_metrics(y, y)
        self.assertIn("classification_report", m)
        self.assertIn("precision", m["classification_report"])

    def test_cm_sum(self):
        y_true = ["a","b","a","b","b"]
        y_pred = ["a","b","b","a","b"]
        m = compute_metrics(y_true, y_pred, label_names=["a","b"])
        self.assertEqual(sum(sum(row) for row in m["confusion_matrix"]), len(y_true))


class TestSavePredictions(unittest.TestCase):

    def setUp(self):
        self.df = _make_df(n_per_label=5, split="test", events=TEST_EVENTS)

    def test_creates_files(self):
        y_pred = list(self.df["class_label"])
        m = compute_metrics(y_pred, y_pred)
        with tempfile.TemporaryDirectory() as tmp:
            save_predictions(self.df, y_pred, m, tmp, model_name="t")
            self.assertTrue((Path(tmp)/"t_predictions.csv").exists())
            self.assertTrue((Path(tmp)/"t_metrics.json").exists())

    def test_predictions_cols(self):
        y_pred = list(self.df["class_label"])
        m = compute_metrics(y_pred, y_pred)
        with tempfile.TemporaryDirectory() as tmp:
            save_predictions(self.df, y_pred, m, tmp, model_name="t")
            out = pd.read_csv(Path(tmp)/"t_predictions.csv")
            for col in ["true_label","predicted_label","correct"]:
                self.assertIn(col, out.columns)

    def test_metrics_json_valid(self):
        y_pred = list(self.df["class_label"])
        m = compute_metrics(y_pred, y_pred)
        with tempfile.TemporaryDirectory() as tmp:
            save_predictions(self.df, y_pred, m, tmp, model_name="t")
            with open(Path(tmp)/"t_metrics.json") as fh:
                loaded = json.load(fh)
        self.assertIn("macro_f1", loaded)


class TestSchemaVerify(unittest.TestCase):

    def _write_csv(self, df, tmpdir):
        p = Path(tmpdir) / "data.csv"
        df.to_csv(p, index=False)
        return str(p)

    def _write_manifest(self, tmpdir):
        events = [
            ("2017_hurricane_harvey","train"),("2016_ecuador_earthquake","train"),
            ("2018_hurricane_florence","val"),
            ("2019_cyclone_idai","test"),("2019_pakistan_earthquake","test"),
        ]
        manifest = [{"event_id":e,"n_rows":10,"leakage_safe_split":s,"label_counts":{}}
                    for e,s in events]
        p = Path(tmpdir) / "manifest.json"
        p.write_text(json.dumps(manifest))
        return str(p)

    def test_valid_df_passes(self):
        df = _make_valid_full_df()
        with tempfile.TemporaryDirectory() as tmp:
            csv = self._write_csv(df, tmp)
            manifest = self._write_manifest(tmp)
            result = verify_schema_and_splits(processed_csv=csv, manifest_path=manifest)
        self.assertTrue(result)

    def test_missing_class_label_fails(self):
        df = _make_valid_full_df().drop(columns=["class_label"])
        with tempfile.TemporaryDirectory() as tmp:
            result = verify_schema_and_splits(processed_csv=self._write_csv(df, tmp))
        self.assertFalse(result)

    def test_leakage_fails(self):
        df = _make_valid_full_df()
        df.loc[df["leakage_safe_split"]=="test","event_id"] = "2017_hurricane_harvey"
        with tempfile.TemporaryDirectory() as tmp:
            result = verify_schema_and_splits(processed_csv=self._write_csv(df, tmp))
        self.assertFalse(result)

    def test_text_overlap_fails(self):
        df = _make_valid_full_df()
        train_text = df[df["leakage_safe_split"]=="train"]["tweet_text"].iloc[0]
        test_idx = df[df["leakage_safe_split"]=="test"].index[0]
        df.at[test_idx, "tweet_text"] = train_text
        with tempfile.TemporaryDirectory() as tmp:
            result = verify_schema_and_splits(processed_csv=self._write_csv(df, tmp))
        self.assertFalse(result)

    def test_null_label_fails(self):
        df = _make_valid_full_df()
        df.at[0, "class_label"] = None
        with tempfile.TemporaryDirectory() as tmp:
            result = verify_schema_and_splits(processed_csv=self._write_csv(df, tmp))
        self.assertFalse(result)

    def test_nonexistent_csv_fails(self):
        result = verify_schema_and_splits(processed_csv="/no/such/file.csv")
        self.assertFalse(result)

    def test_raise_on_failure(self):
        df = _make_valid_full_df().drop(columns=["class_label"])
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                verify_schema_and_splits(
                    processed_csv=self._write_csv(df, tmp),
                    raise_on_failure=True
                )


class TestLeakageGuard(unittest.TestCase):
    def test_train_test_events_disjoint(self):
        train = _make_df(split="train", events=TRAIN_EVENTS)
        test  = _make_df(split="test",  events=TEST_EVENTS)
        self.assertTrue(set(train["event_id"]).isdisjoint(set(test["event_id"])))

    def test_test_events_match_expected(self):
        test = _make_df(split="test", events=TEST_EVENTS)
        self.assertEqual(set(test["event_id"]), TEST_EVENTS)


class TestHumaidLabels(unittest.TestCase):
    def test_ten_labels(self):
        self.assertEqual(len(HUMAID_LABELS), 10)
    def test_no_duplicates(self):
        self.assertEqual(len(HUMAID_LABELS), len(set(HUMAID_LABELS)))
    def test_known_labels_present(self):
        required = {"rescue_volunteering_or_donation_effort","injured_or_dead_people",
                    "caution_and_advice","not_humanitarian"}
        self.assertTrue(required.issubset(set(HUMAID_LABELS)))


class TestIntegrationSmoke(unittest.TestCase):
    def test_full_pipeline(self):
        train = _make_df(n_per_label=20, split="train", events=TRAIN_EVENTS)
        test  = _make_df(n_per_label=10, split="test",  events=TEST_EVENTS)
        clf = BaselineClassifier(max_features=300, max_iter=100)
        clf.fit(train["clean_text"], train["class_label"])
        y_pred = clf.predict(test["clean_text"])
        m = compute_metrics(list(test["class_label"]), y_pred, label_names=clf.classes_)
        self.assertGreaterEqual(m["macro_f1"], 0.0)
        self.assertLessEqual(m["macro_f1"], 1.0)
        self.assertEqual(len(y_pred), len(test))
        with tempfile.TemporaryDirectory() as tmp:
            clf.save(Path(tmp)/"clf.pkl")
            clf2 = BaselineClassifier.load(Path(tmp)/"clf.pkl")
            self.assertEqual(y_pred, clf2.predict(test["clean_text"]))


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [TestBaselineClassifier, TestComputeMetrics, TestSavePredictions,
                TestSchemaVerify, TestLeakageGuard, TestHumaidLabels, TestIntegrationSmoke]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
