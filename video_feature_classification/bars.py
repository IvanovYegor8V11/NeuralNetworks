"""Paired Macro-F1 bars for Lab 2, generated from the saved three-run means."""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent / "lab2"


def plot(folder, reduced=False):
    with (folder / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    for dataset in ("Ryerson", "OMGEmotionChallenge"):
        data = [r for r in rows if r["dataset"] == dataset]
        if len(data) != 12:
            continue
        fig = Figure(figsize=(8.6, 3.35))
        ax = fig.subplots()
        fig.subplots_adjust(left=0.063, right=0.995, bottom=0.185, top=0.84)
        labels, pairs = [], []
        for feature, name in (
            ("geometry", "Геометрия"),
            ("brightness", "Яркость"),
            ("combined", "Вместе"),
        ):
            for mode in ("PCA", "t-SNE") if reduced else ("без PCA", "с PCA"):
                labels.append(name + "\n" + mode)
                group = [
                    r
                    for r in data
                    if r["features"] == feature
                    and (
                        r["method"] == mode
                        if reduced
                        else (int(r["pca"]) > 0) == (mode == "с PCA")
                    )
                ]
                pairs.append({r["model"]: float(r["clips_macro_f1"]) for r in group})
        x = np.arange(len(labels))
        for model, legend, offset, color in (
            ("RandomForest", "Random Forest", -0.216, "#24558b"),
            ("ExtraTrees", "Extra Trees", 0.216, "#c05b20"),
        ):
            vals = [pair[model] for pair in pairs]
            bars = ax.bar(x + offset, vals, width=0.405, color=color, label=legend)
            ax.bar_label(
                bars,
                labels=[f"{v*100:.1f}".replace(".", ",") for v in vals],
                fontsize=11,
                padding=3,
                color=color,
                fontweight="bold",
            )
        ax.set_xticks(x, labels, fontsize=11)
        ax.set_xlim(-0.52, 5.52)
        upper = max(max(pair.values()) for pair in pairs)
        step = 0.1 if upper > 0.30 else 0.05
        ax.set_yticks(np.arange(0, upper * 1.14, step))
        ax.set_ylim(0, upper * 1.18)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dde3ea")
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            frameon=False,
            fontsize=12,
        )
        fig.savefig(folder / (dataset + "_bars.png"), dpi=220)


def plot_maps(root=ROOT):
    folder = root / "projection2d"
    fig = Figure(figsize=(9, 3.8))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.89, bottom=0.2, wspace=0.02)
    colors = [
        "#ae3721",
        "#176c65",
        "#7c4cba",
        "#d8900e",
        "#235ca5",
        "#ac467d",
        "#3d9e30",
        "#63696d",
    ]
    handles = {}
    for ax, name, title, ids in zip(
        axes,
        ["Ryerson", "OMGEmotionChallenge"],
        ["RAVDESS", "OMGEmotionChallenge"],
        [[7, 3, 5, 0, 2, 1, 6], [0, 1, 2, 3, 4, 5, 6]],
    ):
        a = np.load(folder / name / "geometry_anchors.npz")
        x = a["42"]
        y = np.load(root / "cache" / (name + "_train.npz"))["targets"][a["indices"]]
        for label, i in zip(np.unique(y), ids):
            handles[i] = ax.scatter(
                *x[y == label].T, s=7, c=colors[i], alpha=0.8, linewidths=0
            )
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.legend(
        [handles[i] for i in range(8)],
        [
            "Злость",
            "Отвращение",
            "Страх",
            "Радость",
            "Нейтральное",
            "Грусть",
            "Удивление",
            "Спокойствие",
        ],
        ncol=4,
        loc="lower center",
        markerscale=2.7,
        frameon=False,
        fontsize=11,
        handletextpad=0.1,
        columnspacing=1.1,
    )
    fig.savefig(folder / "maps.png", dpi=210)


if __name__ == "__main__":
    plot(ROOT)
    plot(ROOT / "projection2d", reduced=True)
    plot_maps()
