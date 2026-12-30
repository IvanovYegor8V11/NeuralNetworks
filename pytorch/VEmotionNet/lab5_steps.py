"""Fixed 16-frame 3D-CNN sweep. Keep the 10- and 20-epoch results separate."""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from pytorch.VEmotionNet import lab5


ROOT = Path("results/lab5/steps16")
EPOCHS = 10
ORIGINAL = (1, 2, 4, 8)
EXTRA = (6, 10, 12, 16)
STEPS = sorted(ORIGINAL + EXTRA)


def prefix(step):
    if EPOCHS == 20:
        return ROOT / f"run{STEPS.index(step)+1}"
    if step in ORIGINAL:
        return ROOT.parent / "video10" / f"run{ORIGINAL.index(step)+1}"
    return ROOT / f"run{EXTRA.index(step)+1}"


def run():
    lab5.ROOT = ROOT
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text(encoding="utf-8"))
    cfg["lab4"].update(output=str(ROOT.parent), epochs=None)
    cfg["preproc"]["data_frame"]["width"] = lab5.SIZE
    torch.set_num_threads(6)
    data = {s: lab5.dataset(cfg, s) for s in ("train", "valid")}
    for i, step in enumerate(STEPS if EPOCHS == 20 else EXTRA, 1):
        marker = prefix(step).with_suffix(".done")
        if not marker.exists():
            lab5.train(i, 16, step, data, early_stop=False, epochs=EPOCHS, custom=True)
            marker.touch()


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from pytorch.VEmotionNet.experiments import evaluation_metrics

    comma = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    rows, histories = [], []
    for number, step in enumerate(STEPS, 1):
        path = prefix(step)
        history = np.genfromtxt(path.with_suffix(".csv"), delimiter=",", names=True)
        histories.append(history)
        with np.load(path.with_suffix(".npz")) as z:
            target, pred, lengths = z["target"], z["pred"], z["lengths"]
            if number == 1:
                names, truth, sizes = z["names"], target, lengths
            np.testing.assert_array_equal(z["names"], names)
            np.testing.assert_array_equal(lengths, sizes)
            np.testing.assert_array_equal(target, truth)
            assert z["depth"] == 16 and z["step"] == step and z["seed"] == 42
            assert z["arch"] == "3D-CNN" and z["batch"] == 32 and z["lr"] == .001
            assert len(history) == EPOCHS and z["epoch"] == 1 + np.argmax(history["mean_ccc"])
            assert z["indices"].shape == (len(names), 16)
            scores = evaluation_metrics(target, pred, "valid")
            np.testing.assert_allclose(scores["mean_ccc"], history["mean_ccc"].max())
            np.testing.assert_array_equal(history["epoch"], np.arange(1, EPOCHS + 1))
            rows.append(dict(experiment=number, step=step, epoch=int(z["epoch"]),
                             subset="all", clips=len(target), best10=history["mean_ccc"][:10].max(),
                             final_ccc=history["mean_ccc"][-1], **scores))
    lab5.save_csv(ROOT / "metrics.csv", rows)
    for start in (0, 4):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.46), sharex=True, sharey=True)
        for i, ax in enumerate(axes.flat, start):
            h = histories[i]
            epoch = rows[i]["epoch"]
            ax.plot(h["epoch"], h["train_ccc_loss"], ".-", color="#246ba0", label="Обучение")
            ax.plot(h["epoch"], h["valid_ccc_loss"], "s-", ms=4, color="#c34a1c", label="Проверка")
            ax.scatter(epoch, h["valid_ccc_loss"][epoch-1], s=120, facecolor="none",
                       edgecolor="black", label="Лучшая эпоха", zorder=5)
            ax.set(title=f"Опыт № {i+1}, шаг {STEPS[i]}",
                   xticks=range(1,11) if EPOCHS == 10 else [1, *range(2,21,2)])
            lo = min(hh[k].min() for hh in histories for k in ("train_ccc_loss","valid_ccc_loss"))
            hi = max(hh[k].max() for hh in histories for k in ("train_ccc_loss","valid_ccc_loss"))
            ax.set_ylim(np.floor(lo*10)/10-.02, np.ceil(hi*10)/10+.02)
            ax.yaxis.set_major_formatter(comma)
            ax.grid(alpha=.22)
            ax.spines[["top","right"]].set_visible(False)
        fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
        fig.supxlabel("Эпоха")
        fig.supylabel("CCC Loss")
        fig.tight_layout(rect=(0,0,1,.94))
        fig.savefig(ROOT / f"loss{start//4+1}.png", dpi=180)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.5, 4.1), layout="constrained")
    for key, label, style, color in [("mean_ccc",f"Лучшая из {EPOCHS} эпох","o-","#246ba0"),
                                     ("best10","Лучшая из первых 10 эпох","s--","#c34a1c")]:
        if key == "best10" and EPOCHS == 10:
            continue
        values = [r[key] for r in rows]
        ax.plot(STEPS, values, style, color=color, label=label, lw=2)
    ax.set(xticks=STEPS, xlabel="Заданный шаг между кадрами", ylabel="Средний CCC")
    ax.yaxis.set_major_formatter(comma)
    ax.grid(alpha=.22)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5,1), frameon=False, ncol=2)
    fig.savefig(ROOT / "steps.png", dpi=180)
    plt.close(fig)

    winner = max(rows, key=lambda r: r["mean_ccc"])
    with np.load(prefix(winner["step"]).with_suffix(".npz")) as z:
        idx = z["indices"]
    paired = []
    cnn_dir = "omg_holdout20" if EPOCHS == 20 else "omg_holdout"
    for n, run in enumerate(("1","2","ccc/1","ccc/2"), 1):
        with np.load(f"results/lab4_cnn/{cnn_dir}/{run}_valid.npz") as v:
            np.testing.assert_array_equal(v["clips"][idx], np.broadcast_to(np.arange(len(truth))[:,None],idx.shape))
            np.testing.assert_allclose(v["target"][idx], np.broadcast_to(truth[:,None], idx.shape+(2,)))
            paired.append(dict(experiment=n, step=winner["step"],
                               **evaluation_metrics(truth, v["pred"][idx].mean(1), "valid")))
    lab5.save_csv(ROOT / "paired.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", action="store_true", help="Only rebuild summary tables and figures")
    parser.add_argument("--epochs", type=int, choices=(10,20), default=10)
    args = parser.parse_args()
    EPOCHS = args.epochs
    if EPOCHS == 20:
        ROOT = ROOT.with_name("steps16_epoch20")
    if not args.summarize:
        run()
    summarize()
