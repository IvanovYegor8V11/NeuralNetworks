"""Comparison charts, projections and confusion matrices for Lab 3."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from audio_feature_classification.extract import CONFIGS, DATASETS, OUTPUT
from pytorch.common.datasets_parsers.av_parser import RYERSON_LABELS, OMG_LABELS

METHODS = ("original", "PCA95", "PCA90", "PCA2", "t-SNE")
COLORS = ("#24558b", "#c05b20", "#147a67")
MODELS = ("RandomForest", "SVM", "KNN")


def bars(folder, title, summary):
    fig = Figure(figsize=(13, 7), constrained_layout=True)
    axes = fig.subplots(2, 2, sharey=True)
    peak = max(r["macro_f1"] for r in summary)
    for ax, config in zip(axes.flat, CONFIGS):
        values = {(r["method"], r["model"]): r["macro_f1"]
                  for r in summary if r["config"] == config}
        for j, (model, color) in enumerate(zip(MODELS, COLORS)):
            scores = [values[m, model] for m in METHODS]
            rects = ax.bar(np.arange(5) + (j-1)*0.3, scores, width=0.28,
                           color=color, label=model)
            ax.bar_label(rects, labels=[f"{s*100:.1f}" for s in scores],
                         fontsize=8, padding=2, color=color)
        ax.set_title(config)
        ax.set_xticks(range(5), ["Исходные", "PCA 95%", "PCA 90%", "PCA 2D", "t-SNE"])
        ax.set_ylim(0, peak*1.19)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(ncol=3, fontsize=8, loc="upper center")
    fig.suptitle(f"{title} · Средний Macro-F1 по аудиозаписям", fontsize=15)
    fig.savefig(folder / "comparison.png", dpi=160)


def projections(folder, title, names):
    fig = Figure(figsize=(12, 6))
    fig.subplots_adjust(left=0.035, right=0.99, bottom=0.09, top=0.87,
                        hspace=0.06, wspace=0.06)
    axes = fig.subplots(2, 4)
    for j, config in enumerate(CONFIGS):
        with np.load(folder / config / "maps.npz") as data:
            y = data["train_labels"]
            for ax, key in zip(axes[:, j], ("PCA2", "tsne_42")):
                for label, name in zip(np.unique(y), names):
                    ax.scatter(*data[key][y == label].T, s=6, alpha=0.65, label=name)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[0, j].set_title(config)
    axes[0, 0].set_ylabel("PCA")
    axes[1, 0].set_ylabel("t-SNE · seed 42")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, markerscale=2, frameon=False)
    fig.suptitle(f"{title} · Обучающая выборка", fontsize=15)
    fig.savefig(folder / "projections.png", dpi=160)


def confusion(folder, title, names, best, runs):
    selected = [r for r in runs if all(r[k] == best[k] for k in
                                       ("config", "method", "model"))]
    cm = np.sum([r["confusion"] for r in selected], axis=0)
    fig = Figure(figsize=(11, 5.4), constrained_layout=True)
    for ax, norm in zip(fig.subplots(1, 2), (False, True)):
        values = cm / cm.sum(axis=1, keepdims=True) if norm else cm
        ax.imshow(values, cmap="Blues", vmin=0)
        for (i, j), val in np.ndenumerate(values):
            ax.text(j, i, f"{val:.0%}" if norm else str(val), ha="center",
                    va="center", color="white" if val > values.max()*0.55 else "#123")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Предсказанная эмоция")
        ax.set_ylabel("Истинная эмоция")
        ax.set_title("Доля внутри класса" if norm else f"Сумма по запускам ({len(selected)})")
    fig.suptitle(f"{title} · {best['config']} · {best['method']} · {best['model']}")
    fig.savefig(folder / "confusion.png", dpi=160)


def plot_results(summary, rows):
    for dataset in DATASETS:
        folder = OUTPUT / dataset
        title = "RAVDESS" if dataset == "Ryerson" else dataset
        names = RYERSON_LABELS[1:] if dataset == "Ryerson" else OMG_LABELS
        subset = [r for r in summary if r["dataset"] == dataset]
        best = max(subset, key=lambda r: r["macro_f1"])
        bars(folder, title, subset)
        projections(folder, title, names)
        confusion(folder, title, names, best, [r for r in rows if r["dataset"] == dataset])
