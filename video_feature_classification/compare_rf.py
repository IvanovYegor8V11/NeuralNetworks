"""Validate RF grid and compare final baselines with the original Lab 2 runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent / "lab2"
OUT = ROOT / "rf_tuning"
METRICS = ("frames_accuracy", "frames_macro_f1", "clips_accuracy", "clips_macro_f1")


def read(name):
    with (OUT / (name + ".csv")).open() as file:
        return list(csv.DictReader(file))


def check(dataset):
    split = read(dataset + "_split")
    sets = [{r["group"] for r in split if r["subset"] == subset}
            for subset in ("fit", "validation")]
    assert all(sets) and sets[0].isdisjoint(sets[1])
    runs = [r for r in read("runs") if r["dataset"] == dataset]
    rows = [r for r in read("summary") if r["dataset"] == dataset]
    for r in rows:
        group = [s for s in runs if all(s[k] == r[k] for k in ("phase", "trees", "limit"))]
        assert sorted(int(s["seed"]) for s in group) == [42, 123, 2026]
        for m in METRICS:
            values = [float(s[m]) for s in group]
            assert np.isclose(float(r[m]), np.mean(values))
            assert np.isclose(float(r[m + "_std"]), np.std(values))
        if (r["phase"], r["trees"], r["limit"]) == ("final", "64", "16384"):
            for s in group:
                name = "combined_0_RandomForest_" + s["seed"] + ".json"
                old = json.loads((ROOT / dataset / name).read_text())
                for m in METRICS:
                    assert np.isclose(old[m], float(s[m])), (dataset, s["seed"], m)
    grid = [r for r in rows if r["phase"] == "inner"]
    assert len(grid) == 9
    best = max(grid, key=lambda r: (float(r["clips_macro_f1"]), float(r["clips_accuracy"]),
                                    -int(r["trees"])))
    final = [r for r in rows if r["phase"] == "final"]
    assert {(r["trees"], r["limit"]) for r in final} == {
        ("64", "16384"), (best["trees"], best["limit"])}
    print(dataset, "OK")
    for r in sorted(grid + final, key=lambda x: (x["phase"], int(x["samples"]), int(x["trees"]))):
        print(r["phase"], r["samples"], r["trees"],
              *(round(float(r[m]) * 100, 3) for m in METRICS),
              round(float(r["clips_macro_f1_std"]) * 100, 2), round(float(r["fit_seconds"]), 1))
    return grid


def plot():
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    fig.subplots_adjust(left=.18, right=.97, top=.79, bottom=.15, wspace=.44, hspace=.65)
    fig.text(.05, .93, "Random Forest · Подбор параметров", fontsize=18, weight="bold")
    fig.text(.05, .865, "Среднее по трём запускам на внутренней проверке, % по клипам",
             fontsize=12)
    for i, (dataset, title) in enumerate([("Ryerson", "RAVDESS"), ("OMGEmotionChallenge", "OMG")]):
        grid = check(dataset)
        sizes = sorted({int(r["samples"]) for r in grid})
        for ax, metric, name in zip(axes[i], METRICS[2:], ["Accuracy", "Macro-F1"]):
            values = np.array([[next(float(r[metric]) * 100 for r in grid
                                     if int(r["samples"]) == n and int(r["trees"]) == t)
                                for t in (64, 128, 256)] for n in sizes])
            ax.imshow(values, cmap="Blues", aspect="auto", vmin=values.min() - np.ptp(values)*.12)
            for (y, x), v in np.ndenumerate(values):
                ax.text(x, y, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                        weight="bold" if v == values.max() else "normal",
                        color="white" if v > values.min() + .52*np.ptp(values) else "#0a2545")
            ax.set_xticks(range(3), ["64", "128", "256"])
            ax.set_yticks(range(3), [f"{n:,}".replace(",", " ") for n in sizes])
            ax.set_title(title + "  ·  " + name, loc="left", weight="bold")
            ax.tick_params(length=0, pad=6)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.text(.05, .043, "Строки — выборы кадров на дерево. Столбцы — число деревьев. Цветовая шкала своя для каждой таблицы.", fontsize=10)
    fig.savefig(OUT / "grid.png", dpi=150)


if __name__ == "__main__":
    plot()

