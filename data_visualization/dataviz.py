"""Compare three landmark representations on the same RAVDESS training clips."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold._t_sne import _joint_probabilities
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_visualization.t_sne.tsne import TSNE
from data_visualization.t_sne.wrapper import Wrapper
from pytorch.common.face_geometry import frame_geometry
from pytorch.common.paths import dataset_paths
from pytorch.common.datasets_parsers.av_parser import AVDBParser

OUTPUT = Path(__file__).resolve().parent / "lab1"
SEEDS = (42, 123, 2026)


def clip_features(points):
    mid = points[len(points) // 2]
    # Exclude the constant distance from the tip of the nose to itself.
    baseline = np.delete(np.linalg.norm(mid - mid[30], axis=1), 30)
    geometry = frame_geometry(points)
    stats = np.concatenate([f(geometry, axis=0) for f in (np.mean, np.std, np.min, np.max)])
    return baseline, geometry[len(points) // 2], stats


def calc_features(clips):
    rows = []
    for clip in clips:
        frames = sorted(clip.data_samples, key=lambda s: int(Path(s.img_rel_path).stem))
        rows.append(clip_features(np.asarray([s.landmarks for s in frames])))
    return dict(zip(("nose", "geometry", "statistics"), map(np.stack, zip(*rows))))


def agreement(x, labels, k=10):
    # With X omitted, sklearn excludes the query object itself.
    neighbors = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(return_distance=False)
    return np.mean(labels[neighbors] == labels[:, None])


def run(output, epochs):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    parser = AVDBParser(*dataset_paths("Ryerson", "train"))
    clips = parser.get_data()
    labels = np.array([c.labels for c in clips])
    print(len(clips), parser.get_dataset_size(), np.unique(labels, return_counts=True))
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "clips.npz", labels=labels,
             clips=[Path(c.data_samples[0].img_rel_path).parent.name for c in clips])
    features = calc_features(clips)
    del clips, parser
    with (output / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["features", "dimensions", "method", "seed", "agreement10", "final_kl"])
        for name, raw in features.items():
            x = StandardScaler().fit_transform(raw)
            pca = PCA(n_components=2, svd_solver="full").fit_transform(x)
            np.savez(output / (name + ".npz"), features=raw, pca=pca)
            for method, points in [("original", x), ("PCA", pca)]:
                writer.writerow([name, x.shape[1], method, "", agreement(points, labels), ""])
            p = squareform(_joint_probabilities(euclidean_distances(x, squared=True), 30, False))
            for seed in SEEDS:
                model = TSNE(len(labels), seed=seed)
                points, history = Wrapper(model, epochs=epochs).fit(p)
                score = agreement(points, labels)
                print(name, seed, score, history[0], history[-1], flush=True)
                np.savez(output / f"{name}_{seed}.npz", points=points, kl=history)
                writer.writerow([name, x.shape[1], "t-SNE", seed, score, history[-1]])
                file.flush()


def plot_results(output):
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    labels = np.load(output / "clips.npz")["labels"]
    names = {"nose": "От носа до точек лица", "geometry": "Геометрия лица",
             "statistics": "Статистики клипа"}
    emotions = ["Спокойствие", "Радость", "Грусть", "Гнев", "Страх", "Отвращение", "Удивление"]
    colors = ["#467997", "#eaa025", "#5140a5", "#d93641", "#c65da3", "#14866f", "#63371e"]
    with (output / "metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    for offset, method, color in zip((-1, 0, 1), ("original", "PCA", "t-SNE"),
                                     ("#a7b5c5", "#345481", "#008474")):
        scores = [np.array([float(r["agreement10"]) for r in rows
                            if r["features"] == key and r["method"] == method]) for key in names]
        bars = ax.bar(np.arange(3) + offset * .25, [s.mean() for s in scores], width=.23,
                      yerr=[s.std() for s in scores], capsize=3, color=color,
                      label="До проекции" if offset == -1 else method)
        ax.bar_label(bars, labels=[f"{s.mean():.1%}" for s in scores], padding=8)
    ax.set_xticks(range(3), list(names.values()))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.24)
    ax.legend(ncol=3, frameon=False, loc="upper left")
    ax.set_title("Доля совпадений эмоций среди 10 соседей   ·   t-SNE: среднее ± σ по 3 запускам")
    fig.savefig(output / "comparison.png", dpi=160)

    for seed in SEEDS:
        fig = Figure(figsize=(12, 8), layout="constrained")
        axes = fig.subplots(2, 3)
        for col, (key, title) in enumerate(names.items()):
            pca = np.load(output / f"{key}.npz")["pca"]
            points = np.load(output / f"{key}_{seed}.npz")["points"]
            for ax, xy, method in zip(axes[:, col], (pca, points), ("PCA", "t-SNE")):
                ax.set_title(f"{title}\n{method}   ·   {agreement(xy, labels):.2%}")
                for label, (emotion, color) in enumerate(zip(emotions, colors), 2):
                    ax.scatter(*xy[labels == label].T, s=9, alpha=.72, c=color, label=emotion)
                ax.set_aspect("equal", adjustable="datalim")
                ax.set_axis_off()
        fig.suptitle(f"RAVDESS   /   {len(labels)} клипов   /   seed {seed}   /   совпадение эмоций среди 10 соседей",
                     fontsize=15)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
                   ncol=7, frameon=False, markerscale=2)
        fig.get_layout_engine().set(rect=(0, .06, 1, .94))
        fig.savefig(output / f"projections_{seed}.png", dpi=150)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--epochs", type=int, default=500)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    if args.epochs < 1:
        cli.error("--epochs must be positive")
    run(args.output, args.epochs)
    plot_results(args.output)
