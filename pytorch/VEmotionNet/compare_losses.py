"""Pair the two Lab 4 series and compare predictions on identical frames."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from pytorch.VEmotionNet.experiments import averages, evaluation_metrics, save_csv


NAMES = ["CNN", "CNN + A", "ResNet-18", "ResNet-18 + A",
         "ResNet-18 ImageNet", "ResNet-18 ImageNet + A"]
FIELDS = {"mean_ccc": "Средний CCC", "loss": "MSE",
          "accuracy_quadrant": "Accuracy, %", "macro_f1_quadrant": "Macro-F1, %"}


def read_series(root):
    with (root / "metrics.csv").open() as f:
        return {(int(r["run"]), r["split"], r["level"]): r for r in csv.DictReader(f)}


def compare(root):
    folders = [root, root / "ccc"]
    tables = [read_series(folder) for folder in folders]
    rows = []
    for run, name in enumerate(NAMES, 1):
        info = [json.loads((d / f"run{run}.json").read_text()) for d in folders]
        for key in ("arch", "augmented", "pretrained", "lr", "parameters"):
            if info[0][key] != info[1][key]:
                raise ValueError(f"Run {run}: inconsistent {key}")
        for folder, meta, table in zip(folders, info, tables):
            curve = np.genfromtxt(folder / f"run{run}.csv", delimiter=",", names=True)
            best = np.argmax(curve["mean_ccc"])
            if best + 1 != meta["best_epoch"] or len(curve) != meta["epochs"]:
                raise ValueError(f"Run {run}: inconsistent checkpoint")
            np.testing.assert_allclose(curve["mean_ccc"][best],
                                       float(table[run,"valid","frame"]["mean_ccc"]), atol=1e-5)
        for split in ("valid", "test"):
            path = f"{run}_{split}.npz"
            with np.load(folders[0]/path) as m, np.load(folders[1]/path) as c:
                for key in ("names", "target", "clips"):
                    np.testing.assert_array_equal(m[key], c[key])
                truth, clips, predictions = m["target"], m["clips"], [m["pred"], c["pred"]]
            for level in ("frame", "clip"):
                row = dict(run=run, model=name, split=split, level=level,
                           epoch_mse=info[0]["best_epoch"], epoch_ccc=info[1]["best_epoch"])
                for suffix, pred, table in zip(("mse", "ccc"), predictions, tables):
                    a,b = ((truth,pred) if level=="frame" else
                           (averages(truth,clips), averages(pred,clips)))
                    values = evaluation_metrics(a,b,split)
                    for k,v in values.items():
                        np.testing.assert_allclose(v, float(table[run,split,level][k]), atol=1e-7)
                        field = "mse" if k=="loss" else k
                        row[f"{field}_{suffix}"] = v
                        if suffix == "ccc":
                            row[f"{field}_delta"] = v - row[f"{field}_mse"]
                rows.append(row)
    save_csv(root/"ccc"/"comparison.csv", rows)
    return rows


def plot(rows, split, title, path):
    data = [r for r in rows if r["split"]==split and r["level"]=="frame"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained")
    for ax, (field, label) in zip(axes.flat, FIELDS.items()):
        key = "mse" if field=="loss" else field
        scale = 100 if "%" in label else 1
        x,y = [[r[f"{key}_{s}"]*scale for r in data] for s in ("mse","ccc")]
        idx = np.arange(6)
        ax.hlines(idx, x, y, color="#bcc8cf", linewidth=3)
        ax.scatter(x, idx, label="MSE Loss", color="#285d91", s=65, zorder=3)
        ax.scatter(y, idx, label="CCC Loss", color="#bf521c", marker="D", s=45, zorder=3)
        ax.set_yticks(idx, [f"{i}. {name}" for i,name in enumerate(NAMES,1)])
        ax.invert_yaxis()
        ax.set_title(label, loc="left")
        ax.grid(axis="x", alpha=.2)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.margins(x=.08,y=.12)
    fig.suptitle(f"{title}   •   Оценка по кадрам", fontsize=16)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center",
               ncol=2, frameon=False, bbox_to_anchor=(.5, -.055))
    fig.text(.01,-.032,"Аугментация обозначена + A", fontsize=9)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text(encoding="utf-8"))
    root = Path(cfg["lab4"]["output"])
    rows = compare(root)
    for split, title in (("valid","OMGEmotionChallenge"), ("test","AFEW-VA")):
        plot(rows, split, title, root/"ccc"/f"{split}_comparison.png")
