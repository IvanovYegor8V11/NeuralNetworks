"""Compare class weighting on OMGEmotionChallenge with the original Lab 2 splits."""

import argparse
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_feature_classification.main import METRICS, OUTPUT, SEEDS, run, write_csv
from video_feature_classification.plots import EMOTIONS, NAMES

DATASET = "OMGEmotionChallenge"
WEIGHTS = (None, "balanced", "balanced_subsample")
LABELS = ("Без весов", "balanced", "balanced_subsample")
COLORS = ("#40628d", "#16816d", "#bd561b")
KEYS = ("features", "pca", "model", "class_weight")


def aggregate(rows, folder):
    rows = [dict(r, class_weight=r.get("class_weight") or "none") for r in rows]
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in KEYS), []).append(row)
    summary, classes, matrices = [], [], {}
    for key, group in groups.items():
        if sorted(r["seed"] for r in group) != sorted(SEEDS):
            raise ValueError(f"Incomplete or duplicated seed group: {key}")
        config = dict(zip(KEYS, key))
        item = config.copy()
        for metric in METRICS:
            scores = [row[metric] for row in group]
            item[metric] = np.mean(scores)
            item[metric + "_std"] = np.std(scores)
        for unit in ("frames", "clips"):
            cm = np.sum([row[unit + "_matrix"] for row in group], axis=0)
            matrices[key, unit] = cm
            actual, pred = cm.sum(1), cm.sum(0)
            item[unit + "_happy_neutral_share"] = pred[3:5].sum() / cm.sum()
            for i, emotion in enumerate(EMOTIONS[DATASET]):
                reports = [r[unit + "_report"][str(i)] for r in group]
                classes.append(
                    dict(
                        config,
                        unit=unit,
                        emotion=emotion,
                        label=i,
                        actual_total=actual[i],
                        predicted_total=pred[i],
                        correct_total=cm[i, i],
                        recall=cm[i, i] / actual[i],
                        precision=np.mean([r["precision"] for r in reports]),
                        f1=np.mean([r["f1-score"] for r in reports]),
                    )
                )
        summary.append(item)
    baseline = {
        tuple(r[k] for k in KEYS[:3]): r for r in summary if r["class_weight"] == "none"
    }
    for row in summary:
        ref = baseline[tuple(row[k] for k in KEYS[:3])]
        for metric in METRICS:
            row[metric + "_delta_pp"] = 100 * (row[metric] - ref[metric])
    write_csv(folder / "runs.csv", rows, [*KEYS, "seed", *METRICS])
    write_csv(folder / "summary.csv", summary, list(summary[0]))
    write_csv(folder / "per_class.csv", classes, list(classes[0]))
    overall = []
    for weight in ("none", *WEIGHTS[1:]):
        subset = [r for r in summary if r["class_weight"] == weight]
        item = {"class_weight": weight, "configurations": len(subset)}
        for field in (*METRICS, "frames_happy_neutral_share", "clips_happy_neutral_share"):
            item[field] = np.mean([r[field] for r in subset])
        item["configs_improved_macro_f1"] = sum(r["clips_macro_f1_delta_pp"] > 0 for r in subset)
        overall.append(item)
    write_csv(folder / "overall.csv", overall, list(overall[0]))
    return summary, matrices


def compare(summary, matrices, folder):
    configs = {}
    for row in summary:
        configs.setdefault(tuple(row[k] for k in KEYS[:3]), {})[row["class_weight"]] = row
    weights = ["none", *WEIGHTS[1:]]
    fig = Figure(figsize=(13, 7.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    y = np.arange(len(configs))
    for ax, metric, title in zip(
        axes, ["clips_macro_f1", "clips_accuracy"], ["Macro-F1", "Accuracy"]
    ):
        for j, weight in enumerate(weights):
            vals = [group[weight][metric] for group in configs.values()]
            bars = ax.barh(
                y + (j - 1) * 0.26, vals, height=0.245, color=COLORS[j], label=LABELS[j]
            )
            ax.bar_label(
                bars,
                labels=[f"{v*100:.2f}".replace(".", ",") for v in vals],
                fontsize=8,
                padding=3,
            )
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
        ax.set_title(title + ", %")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(
        y, [f"{NAMES[f]}{f' + PCA {p}' if p else ''} / {m}" for f, p, m in configs]
    )
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.05), ncol=3, frameon=False)
    fig.suptitle(
        "OMGEmotionChallenge. Средние результаты по клипам за три запуска",
        x=0.01,
        ha="left",
    )
    fig.savefig(folder / "comparison.png", dpi=170)

    # Keep the original best pipeline fixed to isolate the effect of weighting.
    fixed = ("combined", 0, "RandomForest")
    emotions = EMOTIONS[DATASET]
    for unit, name in (("clips", "Клипы"), ("frames", "Кадры")):
        fig = Figure(figsize=(16, 5.2), layout="constrained")
        for ax, weight, title in zip(fig.subplots(1, 3), weights, LABELS):
            cm = matrices[fixed + (weight,), unit]
            frac = cm / cm.sum(1, keepdims=True)
            ax.imshow(frac, vmin=0, vmax=1, cmap="Blues")
            for (i, j), v in np.ndenumerate(frac):
                ax.text(
                    j,
                    i,
                    f"{100*v:.1f}".replace(".", ","),
                    ha="center",
                    va="center",
                    color="white" if v > 0.52 else "#122a42",
                    fontsize=9,
                )
            ax.set_xticks(range(7), emotions, rotation=40, ha="right")
            ax.set_yticks(range(7), emotions)
            ax.set_title(title)
        fig.suptitle(
            f"{name}. Random Forest, все признаки без PCA. Строки — истинные эмоции, столбцы — предсказания, %"
        )
        fig.savefig(folder / f"{unit}_confusion.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    with threadpool_limits(limits=6, user_api="blas"):
        results = run(DATASET, OUTPUT, args.jobs, WEIGHTS)
    destination = OUTPUT / "balance" / DATASET
    stats, matrices = aggregate(results, destination)
    compare(stats, matrices, destination)
