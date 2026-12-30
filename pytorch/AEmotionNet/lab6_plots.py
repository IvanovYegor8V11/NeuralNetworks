"""Figures for the saved validation metrics, without changing the course document."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results/lab6")


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    data = rows("metrics.csv")
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), layout="constrained")
    for row, ax in zip(data, axes.flat):
        run = row["run"]
        hist = rows(f"run{run}.csv")
        epochs = np.arange(1, len(hist)+1)
        ax.plot(epochs, [float(h["mean_ccc"]) for h in hist], "o-", color="#176b75")
        ax.scatter(int(row["epoch"]), float(row["mean_ccc"]), s=70, color="#e78b27", zorder=4)
        name = row["arch"] + (" · ImageNet" if row["pretrained"] == "True" else "")
        pool = "μ + σ²" if row["pooling"] == "mean_var" else "μ"
        ax.set_title(f"№{run}  {name}  ·  {row['objective']}  ·  {pool}", fontsize=10)
        ax.set_xticks(epochs)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Средний CCC на валидации по эпохам   /   оранжевым отмечена лучшая эпоха")
    fig.savefig(ROOT / "epochs.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, (a, b) in zip(axes, ((1, 6), (3, 7), (5, 8))):
        x = np.arange(3)
        for j, (idx, name, color) in enumerate(((a, "Среднее и дисперсия", "#166274"),
                                                 (b, "Среднее", "#d78033"))):
            values = [float(data[idx][k]) for k in ("ccc_v", "ccc_a", "mean_ccc")]
            bars = ax.bar(x+(j-.5)*.4, values, width=.39, label=name, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_xticks(x, ["Valence", "Arousal", "Средний CCC"])
        ax.set_ylim(-.04, .52)
        ax.axhline(0, color="gray", linewidth=.7)
        ax.set_title(["STPNet", "ResNet-18", "ResNet-18 · ImageNet"][a//2])
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Влияние статистического пулинга при обучении с CCC Loss")
    fig.savefig(ROOT / "pooling.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
