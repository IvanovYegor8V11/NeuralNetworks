"""Two-dimensional frame classification. Run after main.py, using its descriptor cache."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_feature_classification.bars import plot, plot_maps
from video_feature_classification.main import (
    DATASETS,
    FEATURES,
    METRICS,
    MODELS,
    OUTPUT,
    SEEDS,
    Accuracy,
    batches,
    classification,
    prepare,
    write_csv,
)

DEST = OUTPUT / "projection2d"


def neighbor_weights(x, anchors, k=5):
    """Inverse-distance interpolation. Exact matches take all the weight."""
    norms = (anchors**2).sum(1)
    dist = x @ anchors.T
    dist *= -2
    dist += norms
    dist += (x**2).sum(1)[:, None]
    ix = np.argpartition(dist, k - 1, axis=1)[:, :k].copy()
    # Recompute short distances to avoid cancellation for coincident rows.
    d = np.column_stack([np.linalg.norm(x - anchors[col], axis=1) for col in ix.T])
    weights = 1 / np.maximum(d, 1e-8)
    exact = d == 0
    hits = exact.any(axis=1)
    weights[hits] = exact[hits]
    return ix, weights / weights.sum(1, keepdims=True)


def projections(train, valid, lengths, name, folder):
    centers = np.cumsum(lengths) - lengths + lengths // 2
    scale = StandardScaler().fit(train[centers])
    anchors = scale.transform(train[centers])
    pca = PCA(n_components=2, svd_solver="randomized", random_state=42).fit(anchors)
    maps = {}
    for seed in SEEDS:
        model = TSNE(
            n_components=2,
            perplexity=30,
            n_iter=500,
            init="random",
            learning_rate=200,
            random_state=seed,
            n_jobs=4,
        )
        maps[seed] = model.fit_transform(anchors)
        print(name, seed, "KL", model.kl_divergence_, flush=True)
    np.savez(
        folder / (name + "_anchors.npz"),
        indices=centers,
        **{str(s): points for s, points in maps.items()},
    )
    result = {"PCA": [], **{s: [] for s in SEEDS}}
    for raw in (train, valid):
        parts = {key: [] for key in result}
        for block in batches(raw):
            x = scale.transform(block)
            parts["PCA"].append(pca.transform(x))
            ix, weights = neighbor_weights(x, anchors)
            for seed, points in maps.items():
                parts[seed].append(np.einsum("ij,ijk->ik", weights, points[ix]))
        for key in parts:
            result[key].append(np.vstack(parts[key]))
    return result


def run():
    rows, summary = [], []
    for dataset in DATASETS:
        folder = DEST / dataset
        folder.mkdir(parents=True, exist_ok=True)
        train, y, lengths, _ = prepare(dataset, "train", OUTPUT / "cache")
        valid, targets, sizes, labels = prepare(dataset, "valid", OUTPUT / "cache")
        accuracy = Accuracy.from_arrays(targets, sizes, labels)
        for name, (cols, _) in FEATURES.items():
            maps = None
            for method in ("t-SNE", "PCA"):
                for model in MODELS:
                    group = []
                    for seed in SEEDS:
                        path = folder / f"{name}_{method}_{model}_{seed}.json"
                        if not path.exists():
                            if maps is None:
                                maps = projections(
                                    train[:, cols], valid[:, cols], lengths, name, folder
                                )
                            x, v = maps[seed if method == "t-SNE" else "PCA"]
                            row = classification(x, v, y, accuracy, model, seed, 8)
                            row.update(
                                dataset=dataset,
                                features=name,
                                method=method,
                                model=model,
                                seed=seed,
                                anchors=len(lengths),
                                classes=np.unique(targets).tolist(),
                            )
                            tmp = path.with_suffix(".tmp")
                            tmp.write_text(json.dumps(row, indent=2))
                            tmp.replace(path)
                        row = json.loads(path.read_text())
                        rows.append(row)
                        group.append(row)
                        print(
                            len(rows),
                            dataset,
                            path.stem,
                            row["clips_macro_f1"],
                            flush=True,
                        )
                    item = dict(
                        dataset=dataset, features=name, method=method, model=model
                    )
                    for key in METRICS:
                        vals = [r[key] for r in group]
                        item[key] = np.mean(vals)
                        item[key + "_std"] = np.std(vals)
                    summary.append(item)
                    write_csv(
                        DEST / "metrics.csv",
                        rows,
                        ["dataset", "features", "method", "model", "seed", *METRICS],
                    )
                    write_csv(DEST / "summary.csv", summary, list(item))


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()
    plot(OUTPUT)
    plot(DEST, reduced=True)
    plot_maps()
