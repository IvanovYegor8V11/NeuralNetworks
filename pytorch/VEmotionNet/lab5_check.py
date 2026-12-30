"""Replay best checkpoints and compare Lab 4 on exactly the same validation frames."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from pytorch.VEmotionNet.lab5 import ROOT, network, save_csv, SIZE
from pytorch.VEmotionNet.frames import load
import yaml


def concordance(y, p):
    # Independent calculation using E[XY] and raw second moments.
    y, p = y.astype(float), p.astype(float)
    cross = y.mean(0) * p.mean(0)
    return 2 * ((y * p).mean(0) - cross) / ((y * y + p * p).mean(0) - 2 * cross)


@torch.no_grad()
def replay(images, d):
    run = int(d["run"])
    state = torch.load(ROOT / f"run{run}.pth", map_location="cpu", weights_only=True)
    net = network(run)
    net.load_state_dict(state["model"])
    net.to("cuda", memory_format=torch.channels_last_3d).eval()
    outputs = []
    for ids in torch.from_numpy(d["indices"]).split(state["batch"]):
        x = images[ids].cuda().float() / 255
        x = (x - x.new_tensor([0.43216, 0.394666, 0.37645])) / x.new_tensor(
            [0.22803, 0.22145, 0.216989]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs.append(net(x.permute(0, 4, 1, 2, 3)).float().cpu())
    np.testing.assert_allclose(torch.cat(outputs).numpy(), d["pred"], atol=0.005)


def main():
    cfg = yaml.safe_load(
        Path(__file__).with_name("config.yml").read_text(encoding="utf-8")
    )
    cfg["lab4"].update(output=str(ROOT.parent), epochs=None)
    cfg["preproc"]["data_frame"]["width"] = SIZE
    images, va, groups, names = load(cfg, "valid")
    images = torch.from_numpy(images)
    torch.set_num_threads(4)
    baseline = {}
    for run in (1, 3, 5):
        with np.load(f"results/lab4_cnn/ccc/{run}_valid.npz") as old:
            np.testing.assert_array_equal(old["names"], names)
            baseline[run] = old["pred"]
    with (ROOT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    paired = []
    for run in range(1, 10):
        with np.load(ROOT / f"run{run}.npz") as d:
            y, p, idx = d["target"], d["pred"], d["indices"]
            np.testing.assert_array_equal(
                groups[idx], np.broadcast_to(np.arange(len(y))[:, None], idx.shape)
            )
            np.testing.assert_allclose(
                va[idx], np.broadcast_to(y[:, None], va[idx].shape)
            )
            replay(images, d)
            for row in rows:
                if int(row["run"]) != run:
                    continue
                mask = d["lengths"] >= (121 if row["subset"] == "long" else 1)
                ccc = concordance(y[mask], p[mask])
                np.testing.assert_allclose(
                    ccc, [float(row["ccc_v"]), float(row["ccc_a"])]
                )
                result = dict(run=run, subset=row["subset"], video=ccc.mean())
                for number, pred in baseline.items():
                    result[f"lab4_run{number}"] = concordance(
                        y[mask], pred[idx[mask]].mean(1)
                    ).mean()
                paired.append(result)
            print("verified", run, flush=True)
    save_csv(ROOT / "paired.csv", paired)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    all_rows = [r for r in rows if r["subset"] == "all"]
    winner = max(all_rows[:4], key=lambda r: float(r["mean_ccc"]))
    step = winner["step"]
    for ax, ids, labels, title in zip(
        axes,
        [[1, 2, 3, 4], [5, 6, 2, 7], [int(winner["run"]), 8, 9]],
        [
            ["1", "2", "4", "8"],
            ["4", "8", "16", "32"],
            ["3D-CNN", "R3D-18", "R3D-18\nKinetics"],
        ],
        [
            "Шаг между кадрами · 16 кадров",
            "Длина последовательности · шаг 2",
            f"Архитектура · 16 кадров, шаг {step}",
        ],
    ):
        for subset, color, label in [
            ("all", "#176391", "Все клипы"),
            ("long", "#d36433", "От 121 кадра"),
        ]:
            values = [
                next(
                    r["video"] for r in paired if r["run"] == i and r["subset"] == subset
                )
                for i in ids
            ]
            ax.plot(labels, values, "o-", color=color, label=label)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(r["video"] for r in paired) * 1.25)
    axes[0].set_ylabel("Средний CCC")
    axes[0].legend(frameon=False)
    fig.savefig(ROOT / "comparison.png", dpi=170)


if __name__ == "__main__":
    main()
