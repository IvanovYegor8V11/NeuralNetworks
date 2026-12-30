"""Evaluate saved OMG regressors as binary and Russell quadrant classifiers."""
import csv
from pathlib import Path

import numpy as np
import yaml


def omg_coordinates(target, split):
    """Map cached AFEW-VA labels (both axes in [-1, 1]) to the OMG training scale."""
    if split in ("valid", "omg_test"):
        return target
    if split != "test":
        raise ValueError("Expected valid, omg_test or test")
    aligned = target.astype(float, copy=True)
    aligned[:, 1] = (aligned[:, 1] + 1) / 2
    return aligned


def classification_metrics(target, pred, split):
    if target.shape != pred.shape:
        raise ValueError("Expected matching target and prediction shapes")
    # The network always predicts in the training dataset's coordinate system.
    actual = omg_coordinates(target, split) >= [0, .5]
    predicted = pred >= [0, .5]
    result = {}
    for name, weights in (("v", [1, 0]), ("a", [0, 1]), ("quadrant", [2, 1])):
        y, p = actual @ weights, predicted @ weights
        n = sum(weights) + 1
        cm = np.bincount(n*y + p, minlength=n*n).reshape(n, n)
        support = cm.sum(axis=1)
        present = support > 0
        result[f"accuracy_{name}"] = np.mean(y == p)
        # Use the same reference classes for every model, even if never predicted.
        result[f"macro_f1_{name}"] = np.mean(
            2*cm.diagonal()[present] / (support + cm.sum(axis=0))[present])
    return result


def rebuild(root):
    from pytorch.VEmotionNet.experiments import averages, evaluation_metrics, save_csv

    with (root / "metrics.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        with np.load(root / f"{row['run']}_{row['split']}.npz") as data:
            y, p = data["target"], data["pred"]
            if row["level"] == "clip":
                y, p = averages(y, data["clips"]), averages(p, data["clips"])
            holdout = (root / "split.json").exists() or (root.parent / "split.json").exists()
            scale = "omg_test" if holdout and row["split"] == "test" else row["split"]
            row.update(evaluation_metrics(y, p, scale))
    save_csv(root / "metrics.csv", rows)


if __name__ == "__main__":
    cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text(encoding="utf-8"))
    root = Path(cfg["lab4"]["output"])
    rebuild(root)
    if (root / "ccc" / "metrics.csv").exists():
        rebuild(root / "ccc")
