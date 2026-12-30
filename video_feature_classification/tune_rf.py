"""Run from repo root: py38/python.exe video_feature_classification/tune_rf.py"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch.common.paths import dataset_paths
from video_feature_classification.main import Accuracy, OUTPUT, SEEDS, METRICS, prepare

DEST = OUTPUT / "rf_tuning"
TREES = (64, 128, 256)


def split_groups(dataset, lengths, labels):
    # Recover original clip order and verify correspondence to the cached descriptors.
    clips, counts = [], []
    with dataset_paths(dataset, "train")[1].open(encoding="utf-8-sig") as file:
        for line in file:
            fields = line.split(None, 4)
            if not fields or (dataset == "Ryerson" and fields[3] == "1"):
                continue
            clip = fields[0].replace("\\", "/").rsplit("/", 1)[0]
            if not clips or clips[-1] != clip:
                clips.append(clip)
                counts.append(0)
            counts[-1] += 1
    assert np.array_equal(counts, lengths)
    groups = np.array([s.split("/")[0].split("_")[0] if dataset != "Ryerson"
                       else s.split("/")[0] for s in clips])
    # Choose the closest match to the training class mix without any model scores.
    candidates = GroupShuffleSplit(n_splits=256, test_size=0.2, random_state=42)
    def distance(pair):
        hold = pair[1]
        return abs(len(hold) / len(labels) - 0.2) + sum(
            abs(np.mean(labels[hold] == c) - np.mean(labels == c)) for c in np.unique(labels)
        )
    tr, va = min(candidates.split(labels, labels, groups), key=distance)
    assert not set(groups[tr]) & set(groups[va])
    assert set(labels[tr]) == set(labels[va]) == set(labels)
    mask = np.isin(np.arange(len(labels)), va)
    with (DEST / (dataset + "_split.csv")).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip", "group", "subset"])
        writer.writerows(zip(clips, groups, np.where(mask, "validation", "fit")))
    print(dataset, "groups", len(set(groups[tr])), len(set(groups[va])),
          "clips", len(tr), len(va), "frames", sum(lengths[tr]), sum(lengths[va]), flush=True)
    return mask


def evaluate(dataset, phase, limit, seed, sizes, x, y, valid, accuracy):
    path = DEST / f"{dataset}_{phase}_{limit}_{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    samples = len(y) if limit == "all" else int(limit)
    clf = RandomForestClassifier(max_features=16, max_samples=samples, bootstrap=True,
                                 warm_start=True, n_jobs=14, random_state=seed)
    rows = []
    elapsed = 0
    for trees in sizes:
        start = time.perf_counter()
        clf.set_params(n_estimators=trees).fit(x, y)
        elapsed += time.perf_counter() - start
        pred = clf.predict(valid)
        row = dict(dataset=dataset, phase=phase, limit=limit, samples=samples,
                   trees=trees, seed=seed, fit_seconds=round(elapsed, 3))
        for unit, score in (("frames", accuracy.by_frames), ("clips", accuracy.by_clips)):
            report, _ = score(pred, plot=False)
            row[unit + "_accuracy"] = report["accuracy"]
            row[unit + "_macro_f1"] = report["macro avg"]["f1-score"]
        rows.append(row)
        print(dataset, phase, samples, seed, trees, round(elapsed, 1),
              *(round(row[m]*100, 2) for m in METRICS), flush=True)
    path.with_suffix(".tmp").write_text(json.dumps(rows, indent=2))
    path.with_suffix(".tmp").replace(path)
    return rows


def save(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ("dataset", "phase", "limit", "samples", "trees"))
        groups.setdefault(key, []).append(r)
    summary = []
    for key, group in groups.items():
        assert sorted(r["seed"] for r in group) == sorted(SEEDS)
        item = dict(zip(("dataset", "phase", "limit", "samples", "trees"), key))
        for metric in (*METRICS, "fit_seconds"):
            values = [r[metric] for r in group]
            item[metric] = np.mean(values)
            item[metric + "_std"] = np.std(values)
        summary.append(item)
    for name, records in (("runs", rows), ("summary", summary)):
        with (DEST / (name + ".csv")).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return summary


def run(dataset, rows):
    x, y, lengths, labels = prepare(dataset, "train", OUTPUT / "cache")
    mask = split_groups(dataset, lengths, labels)
    hold = np.repeat(mask, lengths)
    train, target, valid = x[~hold], y[~hold], x[hold]
    acc = Accuracy.from_arrays(y[hold], lengths[mask], labels[mask])
    limits = ("16384", "8192", "all") if dataset == "Ryerson" else ("16384", "32768", "65536")
    for limit in limits:
        for seed in SEEDS:
            rows.extend(evaluate(dataset, "inner", limit, seed, TREES, train, target, valid, acc))
        summary = save(rows)
    del train, target, valid
    grid = [r for r in summary if r["dataset"] == dataset and r["phase"] == "inner"]
    best = max(grid, key=lambda r: (r["clips_macro_f1"], r["clips_accuracy"], -r["trees"]))
    print("Selected", best, flush=True)
    valid, targets, lengths, labels = prepare(dataset, "valid", OUTPUT / "cache")
    acc = Accuracy.from_arrays(targets, lengths, labels)
    configs = {("16384", 64), (best["limit"], best["trees"])}
    for limit in sorted(set(k for k, n in configs)):
        sizes = sorted(n for k, n in configs if k == limit)
        for seed in SEEDS:
            rows.extend(evaluate(dataset, "final", limit, seed, sizes, x, y, valid, acc))
    save(rows)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    results = []
    for name in ("Ryerson", "OMGEmotionChallenge"):
        run(name, results)

