"""Run py38/python.exe audio_feature_classification/rf_depth.py from repo root."""
import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from learning_curves import DATASETS, SEEDS, SOURCE, load

OUT = SOURCE.parents[1] / "results/lab3/rf_depth"
DEPTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32, 40, None)


def fit(task):
    ds, depth, seed, data = task
    x, y, v, z = data
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, max_depth=depth,
                                oob_score=True, n_jobs=1).fit(x, y)
    row = dict(dataset=ds, max_depth=str(depth), seed=seed,
               actual_depth=np.mean([t.get_depth() for t in rf.estimators_]),
               deepest=max(t.get_depth() for t in rf.estimators_))
    assert np.all(rf.oob_decision_function_.sum(1) > 0)
    for name, labels, pred in (("train", y, rf.predict(x)),
                               ("oob", y, rf.classes_[rf.oob_decision_function_.argmax(1)]),
                               ("heldout", z, rf.predict(v))):
        row[name+"_f1"] = f1_score(labels, pred, average="macro", zero_division=0)*100
        row[name+"_accuracy"] = np.mean(labels == pred)*100
    return row


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    with (SOURCE / "metrics.csv").open() as f:
        baseline = {(r["dataset"], int(r["seed"])): float(r["macro_f1"])*100
                    for r in csv.DictReader(f) if r["config"]=="IS10_paraling"
                    and r["method"]=="original" and r["model"]=="RandomForest"}
    with (OUT/"runs.csv").open("w", newline="") as f, ThreadPoolExecutor(7) as pool:
        writer = None
        for ds in DATASETS:
            x, y, paths = load(ds, "train")
            v, z, others = load(ds, "valid")
            assert not np.intersect1d(paths, others).size
            scaler = StandardScaler().fit(x)
            data = scaler.transform(x), y, scaler.transform(v), z
            tasks = [(ds, depth, seed, data) for depth in DEPTHS for seed in SEEDS]
            for row in pool.map(fit, tasks):
                if row["max_depth"] == "None":
                    assert abs(baseline[ds,row["seed"]] - row["heldout_f1"]) < 1e-8
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            print(ds, "verified", flush=True)


if __name__ == "__main__":
    main()

