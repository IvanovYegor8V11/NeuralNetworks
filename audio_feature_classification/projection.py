"""Lab 1 exact t-SNE on training recordings, Lab 2 interpolation for new clips."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import squareform
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audio_feature_classification.extract import OUTPUT, CONFIGS, DATASETS
from data_visualization.t_sne.tsne import TSNE
from data_visualization.t_sne.wrapper import Wrapper
from video_feature_classification.projection2d import neighbor_weights

SEEDS = (42, 123, 2026)


def embeddings(train, seeds=SEEDS, epochs=500):
    distances = euclidean_distances(train, squared=True)
    p = squareform(_joint_probabilities(distances, 30, False)).astype(np.float32)
    for seed in seeds:
        model = TSNE(len(train), seed=seed)
        points, history = Wrapper(model, epochs=epochs).fit(p)
        yield seed, points, history


def interpolate(train, valid, points):
    indices, weights = neighbor_weights(valid, train, k=5)
    return np.einsum("ij,ijk->ik", weights, points[indices])


def prepare_maps(dataset, config):
    cache = OUTPUT / "cache"
    source = cache / f"{dataset}_train_{config}.npz"
    dest = cache / f"{dataset}_{config}_maps.npz"
    if not dest.exists() or dest.stat().st_mtime < source.stat().st_mtime:
        with np.load(source) as data:
            train = StandardScaler().fit_transform(data["x"])
        arrays = {}
        for seed, points, history in embeddings(train):
            print(dataset, config, seed, "KL", history[0], history[-1], flush=True)
            arrays[str(seed)] = points
            arrays[f"loss_{seed}"] = history
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(dest)
    return dest
