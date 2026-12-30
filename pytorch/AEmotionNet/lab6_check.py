"""Replay all nine checkpoints and align the Lab 4/5/6 validation predictions."""
import csv
from pathlib import Path

import numpy as np
import torch

from pytorch.AEmotionNet.lab6 import ROOT, Speech, evaluate, network, predict, save_csv, settings


def read_rows(path):
    with path.open(encoding="utf8") as file:
        return list(csv.DictReader(file))


def quadrants(y):
    return (y >= [0, .5]) @ [2, 1]


def verify(valid, row, output=ROOT):
    run = int(row["run"])
    prefix = output / f"run{run}"
    state = torch.load(prefix.with_suffix(".pth"), map_location="cpu", weights_only=True)
    cfg = settings(run)
    for key, value in cfg.items():
        if state[key] != value:
            raise ValueError(f"{run}: inconsistent {key}")
    history = read_rows(prefix.with_suffix(".csv"))
    best = max(history, key=lambda epoch: float(epoch["mean_ccc"]))
    if int(best["epoch"]) != state["epoch"] or state["epoch"] != int(row["epoch"]):
        raise ValueError(f"Incorrect checkpoint for {run}")
    net = network(cfg, initialize=False)
    net.load_state_dict(state["model"])
    net.to("cuda", memory_format=torch.channels_last)
    np.testing.assert_allclose(valid.norm, state["norm"])
    replay = predict(net, valid)
    with np.load(prefix.with_suffix(".npz")) as saved:
        np.testing.assert_array_equal(saved["names"], valid.names)
        np.testing.assert_array_equal(saved["lengths"], valid.lengths)
        np.testing.assert_array_equal(saved["target"], valid.y)
        p = saved["pred"]
        np.testing.assert_allclose(replay, p, atol=1e-4)
    y = valid.y
    scores = evaluate(y, p)
    for key, value in scores.items():
        np.testing.assert_allclose(value, float(row[key]))
    y64, p64 = y.astype(float), p.astype(float)
    cross = y64.mean(0) * p64.mean(0)
    ccc = 2 * ((y64*p64).mean(0)-cross) / ((y64**2+p64**2).mean(0)-2*cross)
    np.testing.assert_allclose(ccc, [scores["ccc_v"], scores["ccc_a"]])
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (quadrants(y), quadrants(p)), 1)
    np.testing.assert_allclose(cm.trace()/cm.sum(), scores["accuracy_quadrant"])
    np.testing.assert_allclose((2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean(),
                               scores["macro_f1_quadrant"])
    np.savetxt(output / f"confusion{run}.csv", cm, delimiter=",", fmt="%d")
    print(f"Verified run {run}, epoch {state['epoch']}, CCC {ccc.mean():.4f}", flush=True)
    return dict(lab=6, run=run, **scores)


def compare(valid):
    rows = []
    video = Path("results/lab5/video")
    for run in (7, 8, 9):
        with np.load(video / f"run{run}.npz") as v:
            np.testing.assert_array_equal([str(Path(p).parent.as_posix()) for p in v["names"]],
                                          valid.names)
            np.testing.assert_allclose(v["target"], valid.y)
            rows.append(dict(lab=5, run=run, **evaluate(valid.y, v["pred"])))
            idx = v["indices"]
    # Reuse the exact frames from the 16-frame, stride-8 experiment (Lab 5, run 9).
    for run in (1, 3, 5):
        with np.load(f"results/lab4_cnn/ccc/{run}_valid.npz") as v:
            np.testing.assert_array_equal(v["clips"][idx],
                                          np.broadcast_to(np.arange(len(valid.y))[:, None], idx.shape))
            names = [Path(name).parent.as_posix() for name in v["names"][idx[:, 0]]]
            np.testing.assert_array_equal(names, valid.names)
            np.testing.assert_allclose(v["target"][idx],
                                       np.broadcast_to(valid.y[:, None], (*idx.shape, 2)))
            rows.append(dict(lab=4, run=run, **evaluate(valid.y, v["pred"][idx].mean(1))))
    return rows


def verify_stp20():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    output = ROOT / "stp20"
    rows = read_rows(output / "metrics.csv")
    assert [int(r["run"]) for r in rows] == [1, 2, 7]
    state = torch.load(output / "run1.pth", map_location="cpu", weights_only=True)
    valid = Speech("valid", state["norm"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.16), layout="constrained")
    summary = []
    for number, row in enumerate(rows, 1):
        run = int(row["run"])
        verify(valid, row, output)
        history = np.genfromtxt(output / f"run{run}.csv", names=True, delimiter=",")
        np.testing.assert_array_equal(history["epoch"], np.arange(1, 21))
        summary.append(dict(experiment=number, epoch=int(row["epoch"]),
                            best10=history["mean_ccc"][:10].max(),
                            best20=history["mean_ccc"].max(), final_ccc=history["mean_ccc"][-1]))
        if row["pooling"] != "mean_var":
            continue
        ax = axes[number-1]
        for field, label, color in (("train_loss","Обучение","#246ba0"),
                                    ("valid_loss","Проверка","#c34a1c")):
            ax.plot(history["epoch"], history[field], ".-", color=color, label=label)
        ax.axvline(int(row["epoch"]), ls=":", color=".3", label="Лучшая эпоха")
        loss = "MSE" if number == 1 else "CCC Loss"
        ax.set(title=f"Опыт № {number}. {loss}", xlabel="Эпоха", ylabel=loss,
               xticks=[1, 4, 8, 12, 16, 20])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(output / "epochs.png", dpi=180)
    plt.close(fig)
    save_csv(output / "summary.csv", summary)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stp20", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    if args.stp20:
        return verify_stp20()
    rows = read_rows(ROOT / "metrics.csv")
    if [int(r["run"]) for r in rows] != list(range(1, 10)):
        raise ValueError("Expected nine completed runs")
    state = torch.load(ROOT / "run1.pth", map_location="cpu", weights_only=True)
    valid = Speech("valid", state["norm"])
    results = [verify(valid, row) for row in rows]
    save_csv(ROOT / "comparison.csv", sorted(compare(valid), key=lambda r: r["lab"]) + results)


if __name__ == "__main__":
    main()
