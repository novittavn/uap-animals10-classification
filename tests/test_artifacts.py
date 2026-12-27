"""Verify the exported checkpoints and their actual held-out evaluation."""
from pathlib import Path
import json
import sys
import unittest
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
sys.path.insert(0, str(ROOT))
from data_utils import CLASSES

class ArtifactTest(unittest.TestCase):
    def test_exports_consistent(self):
        summary = json.loads((ART / "dataset_summary.json").read_text())
        self.assertEqual(summary["class_names"], CLASSES)
        manifest = pd.read_csv(ART / "split_manifest.csv")
        self.assertEqual(manifest.split.value_counts().to_dict(), summary["split_counts"])
        self.assertTrue(manifest.sha256.is_unique)
        test = manifest.loc[manifest.split == "test", ["path", "label"]].set_index("path")["label"]
        comp = pd.read_csv(ART / "comparison.csv").set_index("key")
        for key in ("cnn", "mobilenetv2"):
            with self.subTest(model=key):
                with zipfile.ZipFile(ART / f"{key}.keras") as model:
                    self.assertIsNone(model.testzip())
                    config = json.loads(model.read("config.json"))
                    self.assertEqual(config["config"]["output_layers"][0], "probabilities")
                preds = pd.read_csv(ART / f"{key}_predictions.csv").set_index("path")
                self.assertEqual(set(preds.index), set(test.index))
                self.assertTrue(preds.index.is_unique)
                self.assertEqual(preds.actual.to_dict(), test.to_dict())
                y, yhat = preds.actual, preds.predicted
                vals = {
                    "accuracy": accuracy_score(y, yhat),
                    "precision_macro": precision_score(y, yhat, labels=CLASSES, average="macro"),
                    "recall_macro": recall_score(y, yhat, labels=CLASSES, average="macro"),
                    "f1_macro": f1_score(y, yhat, labels=CLASSES, average="macro"),
                    "f1_weighted": f1_score(y, yhat, labels=CLASSES, average="weighted"),
                }
                metrics = json.loads((ART / f"{key}_metrics.json").read_text())
                for metric, value in vals.items():
                    self.assertAlmostEqual(value, comp.loc[key, metric], places=10)
                    self.assertAlmostEqual(value, metrics[metric], places=10)
                cm = pd.read_csv(ART / f"{key}_confusion.csv", index_col=0)
                np.testing.assert_array_equal(cm.loc[CLASSES, CLASSES], confusion_matrix(y, yhat, labels=CLASSES))
                h = pd.read_csv(ART / f"{key}_history.csv")
                self.assertEqual(len(h), comp.loc[key, "epochs_run"])
                self.assertEqual(h.loc[h.val_loss.idxmin(), "epoch"], comp.loc[key, "best_epoch"])

if __name__ == "__main__":
    unittest.main()
