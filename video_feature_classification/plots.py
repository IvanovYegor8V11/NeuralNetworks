"""Comparison of three-seed means and row-normalized confusion matrices."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

EMOTIONS = {
    "Ryerson": ["Спокойствие", "Радость", "Грусть", "Злость", "Страх", "Отвращение", "Удивление"],
    "OMGEmotionChallenge": ["Злость", "Отвращение", "Страх", "Радость", "Нейтрально", "Грусть", "Удивление"],
}
NAMES = {"geometry": "Геометрия", "brightness": "Яркость", "combined": "Вместе"}


def caption(row):
    name = NAMES[row["features"]]
    if row["pca"]:
        name += f' · PCA {row["pca"]}'
    return f'{name}   /   {row["model"]}'


def plot_results(summary, groups, output):
    for dataset, emotions in EMOTIONS.items():
        rows = [r for r in summary if r["dataset"] == dataset]
        if not rows:
            continue
        name = "RAVDESS" if dataset == "Ryerson" else dataset
        fig = Figure(figsize=(12, 6), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        y = np.arange(len(rows))
        for ax, metric, title in zip(axes, ["accuracy", "macro_f1"], ["Accuracy", "Macro-F1"]):
            for unit, dy, color, label in [("frames", -.18, "#4372a5", "Кадры"),
                                           ("clips", .18, "#008374", "Клипы")]:
                key = unit + "_" + metric
                ax.barh(y + dy, [r[key] for r in rows], height=.34, color=color,
                        xerr=[r[key + "_std"] for r in rows], capsize=2, label=label)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_title(title)
            ax.set_yticks(y, [caption(r) for r in rows])
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.2)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[0].invert_yaxis()
        axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, frameon=False)
        fig.suptitle(f"{name}   /   Среднее ± σ по трём запускам", x=.01, ha="left")
        fig.savefig(output / f"{dataset}_comparison.png", dpi=150)

        best = max(rows, key=lambda r: r["clips_macro_f1"])
        runs = groups[dataset, best["features"], best["pca"], best["model"]]
        fig = Figure(figsize=(13, 6), layout="constrained")
        for ax, unit, title in zip(fig.subplots(1, 2), ["frames", "clips"], ["Кадры", "Клипы"]):
            matrix = np.sum([r[unit + "_matrix"] for r in runs], axis=0)
            rates = matrix / matrix.sum(axis=1, keepdims=True)
            ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
            for (i, j), rate in np.ndenumerate(rates):
                ax.text(j, i, f"{rate:.1%}", ha="center", va="center", fontsize=9,
                        color="white" if rate > .52 else "#122a42")
            ax.set_xticks(range(len(emotions)), emotions, rotation=35, ha="right")
            ax.set_yticks(range(len(emotions)), emotions)
            ax.set(xlabel="Предсказание", ylabel="Истинная эмоция", title=title)
        fig.suptitle(f"{name}   /   {caption(best)}   /   Матрицы ошибок по трём запускам")
        fig.savefig(output / f"{dataset}_confusion.png", dpi=150)
