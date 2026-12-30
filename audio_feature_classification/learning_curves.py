"""Run with py38/python.exe audio_feature_classification/learning_curves.py."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SOURCE = Path(__file__).resolve().parent / "lab3"
OUT = SOURCE.parents[1] / "results/lab3/learning_curves"
SEEDS = (42, 123, 2026)
DATASETS = ("Ryerson", "OMGEmotionChallenge")


def load(dataset, split):
    with np.load(SOURCE / "cache" / f"{dataset}_{split}_IS10_paraling.npz") as f:
        return f["x"], f["y"], f["paths"]


def subsets(y, seed):
    # Randomize once per class so larger training sets include the smaller ones.
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(y == label)) for label in np.unique(y)]
    for step in range(1, 11):
        idx = np.sort(np.concatenate([g[:round(len(g)*step/10)] for g in groups]))
        yield step * 10, idx


def run(task):
    dataset, seed, pct, idx, data = task
    x, y, v, target = data
    scaler = StandardScaler().fit(x[idx])
    train, valid = scaler.transform(x[idx]), scaler.transform(v)
    models = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        "SVM": SVC(kernel="rbf"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    rows = []
    for name, clf in models.items():
        clf.fit(train, y[idx])
        row = dict(dataset=dataset, model=name, percent=pct, n=len(idx), seed=seed)
        for key, features, labels in (("train", train, y[idx]), ("heldout", valid, target)):
            pred = clf.predict(features)
            row[key] = f1_score(labels, pred, average="macro", zero_division=0)
        rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for ds in DATASETS:
        x, y, paths = load(ds, "train")
        v, target, other = load(ds, "valid")
        assert not np.intersect1d(paths, other).size
        assert x.shape[1] == v.shape[1] == 1582
        tasks = [(ds, seed, pct, idx, (x, y, v, target))
                 for seed in SEEDS for pct, idx in subsets(y, seed)]
        with threadpool_limits(limits=1), ThreadPoolExecutor(6) as pool:
            for rows in pool.map(run, tasks):
                records.extend(rows)
        print(ds, len(records), flush=True)
    with (OUT / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()

