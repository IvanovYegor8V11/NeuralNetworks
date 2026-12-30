"""Reproduce the four Lab 4 runs with --omg-holdout --runs 1 2 and --loss MSE or CCC."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np


def source(path):
    return path.replace("\\", "/").split("/")[0].split("_")[0]


def prepare(config, root):
    cfg = deepcopy(config)
    train, valid = (cfg["dataset"][s] for s in ("train", "valid"))

    def clips(dataset):
        with open(dataset["file_list"], encoding="utf-8-sig") as file:
            return {line.split()[0].replace("\\", "/").rsplit("/", 1)[0]
                    for line in file if line.strip()}

    original, validation = clips(train), clips(valid)
    groups = set(map(source, original))
    eligible = sorted(groups - set(map(source, validation)))
    # Freeze the split before training, without consulting any emotion labels.
    order = np.random.default_rng(42).permutation(eligible).tolist()
    held = set(order[:15])
    if len(held) != 15 or len(groups) <= 15:
        raise ValueError("Insufficient independent video groups")
    root.mkdir(exist_ok=True, parents=True)
    split = dict(train=sorted(c for c in original if source(c) not in held),
                 valid=sorted(validation), test=sorted(c for c in original if source(c) in held))
    manifest = root / "split.json"
    if manifest.exists() and json.loads(manifest.read_text()) != split:
        raise ValueError("OMG split differs from the frozen manifest")
    if not manifest.exists():
        manifest.write_text(json.dumps(split, indent=2))
    cfg["lab4"]["omg_test_sources"] = sorted(held)
    cfg["test"]["dataset"] = dict(data_root=train["data_root"], test_file_list=train["file_list"])
    print("OMG clips:", {s: len(c) for s, c in split.items()}, flush=True)
    return cfg


def summarize(root, video, fixed20=False):
    """Validate the saved runs and plot the actual loss histories for the report."""
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pytorch.VEmotionNet.experiments import evaluation_metrics, save_csv

    split = json.loads((root / "split.json").read_text())
    assert not (set(map(source, split["test"])) & set(map(source, split["train"] + split["valid"])))
    with np.load(video) as ref:
        indices = ref["indices"]
        truth = ref["target"]
        if fixed20:
            assert ref["step"] == 16 and ref["depth"] == 16
    assert indices.shape == (len(split["valid"]), 16)
    summary, paired = [], []
    for objective, folder in (("MSE", root), ("CCC", root / "ccc")):
        with (folder / "metrics.csv").open() as f:
            scores = {(int(r["run"]), r["split"]): r for r in csv.DictReader(f)
                      if r["level"] == "frame"}
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.98), layout="constrained")
        for run, ax in enumerate(axes, 1):
            number = run + (2 if objective == "CCC" else 0)
            info = json.loads((folder / f"run{run}.json").read_text())
            h = np.genfromtxt(folder / f"run{run}.csv", delimiter=",", names=True)
            epoch = info["best_epoch"]
            if fixed20:
                np.testing.assert_array_equal(h["epoch"], np.arange(1,21))
            assert epoch == h["mean_ccc"].argmax() + 1 and len(h) == info["epochs"]
            assert info["objective"] == objective and info["augmented"] == (run == 2)
            for part in ("valid", "test"):
                with np.load(folder / f"{run}_{part}.npz") as z:
                    y, p, names = z["target"], z["pred"], z["names"]
                    if part == "valid":
                        z_clips = z["clips"][indices]
                assert sorted({s.rsplit("/", 1)[0] for s in names}) == split[part]
                # Both subsets use the original OMG coordinates.
                values = evaluation_metrics(y, p, "omg_test" if part == "test" else "valid")
                for k, value in values.items():
                    np.testing.assert_allclose(value, float(scores[run, part][k]), atol=1e-8)
                summary.append(dict(experiment=number, split=part, epoch=epoch, frames=len(y), **values))
                if part == "valid":
                    np.testing.assert_array_equal(z_clips, np.broadcast_to(np.arange(len(truth))[:, None], indices.shape))
                    np.testing.assert_allclose(values["mean_ccc"], h["mean_ccc"][epoch-1], atol=1e-5)
                    np.testing.assert_allclose(y[indices], np.broadcast_to(truth[:, None], indices.shape+(2,)))
                    paired.append(dict(experiment=number, **evaluation_metrics(truth, p[indices].mean(1), "valid")))
            for key, label, color in (("train_loss","Обучение","#2874ad"), ("valid_loss","Проверка","#ce531e")):
                ax.plot(h["epoch"], h[key], ".-", color=color, label=label)
            ax.axvline(epoch, color=".3", ls=":", label="Лучшая эпоха")
            ax.set_title(f"№ {number}. " + ("С аугментацией" if run == 2 else "Без аугментации"))
            ax.set(xlabel="Эпоха", ylabel="MSE" if objective == "MSE" else "CCC Loss")
            ax.set_xticks([1, *range(2, len(h)+1, 2)] if len(h)>14 else np.arange(1, len(h)+1))
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(alpha=.2)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
        fig.savefig(root / f"{objective}.png", dpi=180)
        plt.close(fig)
    save_csv(root / "summary.csv", summary)
    save_csv(root / "validation_16.csv", paired)


if __name__ == "__main__":
    import argparse
    import yaml
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed20", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text(encoding="utf-8"))
    if args.fixed20:
        summarize(Path(cfg["lab4"]["output"]) / "omg_holdout20",
                  Path("results/lab5/steps16_epoch20/run8.npz"), fixed20=True)
    else:
        summarize(Path(cfg["lab4"]["output"]) / "omg_holdout", Path("results/lab5/video/run4.npz"))
