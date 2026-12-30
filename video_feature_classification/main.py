"""Run Lab 2 from the repository root with py38/python.exe video_feature_classification/main.py."""
import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_feature_classification.accuracy import Accuracy
from video_feature_classification.features import prepare
from video_feature_classification.plots import plot_results

OUTPUT = Path(__file__).resolve().parent / "lab2"
DATASETS = ("Ryerson", "OMGEmotionChallenge")
FEATURES = {"geometry": (slice(0, 17), 10), "brightness": (slice(17, None), 100),
            "combined": (slice(None), 100)}
MODELS = {"RandomForest": RandomForestClassifier, "ExtraTrees": ExtraTreesClassifier}
SEEDS = (42, 123, 2026)
METRICS = ("frames_accuracy", "frames_macro_f1", "clips_accuracy", "clips_macro_f1")


def batches(x):
    for start in range(0, len(x), 4096):
        yield x[start:start + 4096]


def project(train, valid, dim):
    """PCA by eigendecomposition of the standardized training scatter matrix."""
    scaler = StandardScaler()
    for block in batches(train):
        scaler.partial_fit(block)
    scatter = np.zeros((train.shape[1], train.shape[1]))
    for block in batches(train):
        z = scaler.transform(block)
        scatter += z.T @ z
    values, vectors = np.linalg.eigh(scatter)
    # eigh returns the retained eigenvectors in ascending variance order.
    components = vectors[:, -dim:].astype(np.float32)

    def transform(x):
        return np.vstack([scaler.transform(b) @ components for b in batches(x)])

    return transform(train), transform(valid), float(values[-dim:].sum() / values.sum())


def classification(train, valid, y, accuracy, model, seed, jobs, class_weight=None):
    # Bound per-tree work on OMG while sampling from the entire training split.
    clf = MODELS[model](n_estimators=64, max_features=min(16, int(np.sqrt(train.shape[1]))),
                        bootstrap=True, max_samples=min(16384, len(y)), n_jobs=jobs,
                        random_state=seed, class_weight=class_weight)
    pred = clf.fit(train, y).predict(valid)
    result = {}
    for unit, evaluate in (("frames", accuracy.by_frames), ("clips", accuracy.by_clips)):
        scores, matrix = evaluate(pred, plot=False)
        result[unit + "_accuracy"] = scores["accuracy"]
        result[unit + "_macro_f1"] = scores["macro avg"]["f1-score"]
        result[unit + "_matrix"] = matrix.tolist()
        result[unit + "_report"] = scores
    return result


def run(dataset, output, jobs, weights=(None,)):
    train, y, lengths, _ = prepare(dataset, "train", output / "cache")
    valid, targets, sizes, labels = prepare(dataset, "valid", output / "cache")
    accuracy = Accuracy.from_arrays(targets, sizes, labels)
    rows = []
    for name, (columns, dim) in FEATURES.items():
        for pca in (0, dim):
            x, v = train[:, columns], valid[:, columns]
            variance = None
            for weight, model in product(weights, MODELS):
                folder = output / dataset if weight is None else output / "balance" / dataset / weight
                folder.mkdir(parents=True, exist_ok=True)
                for seed in SEEDS:
                    path = folder / f"{name}_{pca}_{model}_{seed}.json"
                    if not path.exists():
                        if name == "geometry" and not x.flags.c_contiguous:
                            # Keep the 17 columns together for random access during tree fitting.
                            x, v = np.ascontiguousarray(x), np.ascontiguousarray(v)
                        if pca and variance is None:
                            x, v, variance = project(x, v, pca)
                        result = classification(x, v, y, accuracy, model, seed, jobs, weight)
                        result["class_weight"] = weight
                        result.update(dataset=dataset, features=name, pca=pca, model=model,
                                      seed=seed, retained_variance=variance,
                                      train_frames=len(y), train_clips=len(lengths),
                                      valid_frames=len(targets), valid_clips=len(labels),
                                      classes=np.unique(targets).tolist())
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(result, indent=2))
                        tmp.replace(path)
                    row = json.loads(path.read_text())
                    if row.get("class_weight") != weight:
                        raise ValueError(f"Unexpected class weights in {path}")
                    rows.append(row)
                    print(dataset, len(rows), weight, path.stem, [round(row[k], 4) for k in METRICS], flush=True)
    return rows


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, output):
    keys = ["dataset", "features", "pca", "model"]
    write_csv(output / "metrics.csv", rows, keys + ["seed", "retained_variance", *METRICS])
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    summary = []
    for key, group in groups.items():
        item = dict(zip(keys, key))
        for metric in METRICS:
            values = [r[metric] for r in group]
            item[metric] = np.mean(values)
            item[metric + "_std"] = np.std(values)
        summary.append(item)
    write_csv(output / "summary.csv", summary, list(summary[0]))
    plot_results(summary, groups, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="Reuse descriptors and completed runs here. Choose a new directory "
                             "after changing the data, features or hyperparameters.")
    args = parser.parse_args()
    with threadpool_limits(limits=6, user_api="blas"):
        all_rows = []
        for dataset in ([args.dataset] if args.dataset else DATASETS):
            all_rows.extend(run(dataset, args.output, args.jobs))
        summarize(all_rows, args.output / args.dataset if args.dataset else args.output)
