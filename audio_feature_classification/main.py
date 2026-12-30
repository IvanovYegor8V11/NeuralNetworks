"""Run Lab 3 from the repository root with py38/python.exe audio_feature_classification/main.py."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_feature_classification.accuracy import Accuracy
from audio_feature_classification.extract import CONFIGS, DATASETS, OUTPUT, extract, read_features
from audio_feature_classification.voice_feature_extraction import OpenSMILE
from audio_feature_classification.projection import SEEDS, interpolate, prepare_maps

MODELS = ("RandomForest", "SVM", "KNN")
METRICS = ("accuracy", "precision", "recall", "macro_f1", "weighted_f1")


def calc_features(data, opensmile_root_dir, opensmile_config_path):
    """Keep the original single-thread API for partial datasets."""
    return read_features(data, OpenSMILE(opensmile_root_dir, opensmile_config_path))


def projections(train, valid):
    """Reuse one training SVD for the three nested PCA subspaces."""
    yield "original", train, valid
    pca = PCA(n_components=0.95, svd_solver="full").fit(train)
    x, v = pca.transform(train), pca.transform(valid)
    n90 = np.searchsorted(pca.explained_variance_ratio_.cumsum(), 0.90) + 1
    for name, n in (("PCA95", x.shape[1]), ("PCA90", n90), ("PCA2", 2)):
        yield name, x[:, :n], v[:, :n]


def classification(x, v, y, target, model, seed):
    clf = {
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=4),
        "SVM": SVC(kernel="rbf"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }[model]
    prediction = clf.fit(x, y).predict(v)
    return dict(Accuracy.evaluate(target, prediction), prediction=prediction.tolist())


def experiment(dataset, config):
    folder = OUTPUT / dataset / config
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(OUTPUT / "cache" / f"{dataset}_train_{config}.npz") as a, np.load(
        OUTPUT / "cache" / f"{dataset}_valid_{config}.npz"
    ) as b:
        y, target = a["y"], b["y"]
        scale = StandardScaler().fit(a["x"])
        train, valid = scale.transform(a["x"]), scale.transform(b["x"])
        if np.intersect1d(a["paths"], b["paths"]).size:
            raise ValueError("Overlapping train and validation paths")
    runs = []
    maps = dict(train_labels=y, valid_labels=target)

    def evaluate(method, x, v, seeds):
        for model in MODELS:
            for seed in seeds if model == "RandomForest" or method == "t-SNE" else (None,):
                result = classification(x, v, y, target, model, seed)
                row = dict(dataset=dataset, config=config, method=method, model=model,
                           seed=seed, dimensions=x.shape[1], **result)
                runs.append(row)
        print(dataset, config, method, x.shape, len(runs), flush=True)

    for method, x, v in projections(train, valid):
        evaluate(method, x, v, SEEDS)
        if method == "PCA2":
            maps.update(PCA2=x, PCA2_valid=v)
    with np.load(prepare_maps(dataset, config)) as points:
        for seed in SEEDS:
            x = points[str(seed)]
            v = interpolate(train, valid, x)
            maps[f"tsne_{seed}"] = x
            maps[f"tsne_{seed}_valid"] = v
            maps[f"loss_{seed}"] = points[f"loss_{seed}"]
            evaluate("t-SNE", x, v, (seed,))
    np.savez(folder / "maps.npz", **maps)
    (folder / "runs.json").write_text(json.dumps(runs, indent=2, allow_nan=False))
    return runs


def summarize(rows):
    groups = {}
    keys = ("dataset", "config", "method", "model", "dimensions")
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summary = []
    for key, group in groups.items():
        item = dict(zip(keys, key), runs=len(group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            item[metric] = np.mean(values)
            item[metric + "_std"] = np.std(values)
        summary.append(item)
    return summary


def save_results(rows):
    summary = summarize(rows)
    for name, data, fields in (
        ("metrics", rows, ["dataset", "config", "method", "model", "seed", "dimensions", *METRICS]),
        ("summary", summary, list(summary[0])),
    ):
        with (OUTPUT / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)
    from audio_feature_classification.plots import plot_results
    plot_results(summary, rows)


if __name__ == "__main__":
    torch.set_num_threads(4)
    extract()
    with threadpool_limits(limits=4):
        rows = []
        for dataset in DATASETS:
            for config in CONFIGS:
                rows.extend(experiment(dataset, config))
        save_results(rows)
