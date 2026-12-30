"""Rebuild Lab 4 figures from predictions without retraining."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from pytorch.VEmotionNet.classification import omg_coordinates
from pytorch.VEmotionNet.experiments import processor
from pytorch.common.image_processor import TorchImageProcessor

cfg = yaml.safe_load(Path(__file__).with_name("config.yml").read_text(encoding="utf-8"))
root = Path(cfg["lab4"]["output"])
out = root / "plots"
out.mkdir(exist_ok=True)
labels = ["Среднее", "CNN", "CNN + A", "ResNet", "ResNet + A", "ImageNet", "ImageNet + A"]
colors = ["#19877a", "#ce552b"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .18, "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / (name+".png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def curves(objective="MSE"):
    for key in ("loss","ccc"):
        fig, axes = plt.subplots(2,3,figsize=(13,7))
        for run, ax in enumerate(axes.flat, 1):
            h = np.genfromtxt(root/f"run{run}.csv", delimiter=",", names=True)
            best = json.loads((root/f"run{run}.json").read_text())["best_epoch"]
            val_field = "valid_loss" if objective == "CCC" else "loss"
            fields = (("train_loss","Обучение"), (val_field,"Валидация")) if key=="loss" else (
                ("ccc_v","Valence"), ("ccc_a","Arousal"))
            for color,(field,title) in zip(colors,fields):
                ax.plot(h["epoch"],h[field],".-",color=color,label=title)
            ax.axvline(best,ls=":",color=".35")
            ax.set(title=f"{run}. {labels[run]}",xlabel="Эпоха",
                   ylabel=f"{objective} Loss" if key=="loss" else "CCC")
            ax.legend(fontsize=8)
        save(fig,key)


def compare():
    with (root/"metrics.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig,axes = plt.subplots(1,2,figsize=(13,5),sharey=True)
    for split,ax in zip(("valid","test"),axes):
        subset = [r for r in rows if r["split"]==split and r["level"]=="frame"]
        for i,k in enumerate(("ccc_v","ccc_a")):
            ax.barh(np.arange(7)+.36*(i-.5),[float(r[k]) for r in subset],height=.35,
                    color=colors[i],label=("Valence","Arousal")[i])
        ax.set(yticks=range(7),yticklabels=labels,xlabel="CCC",title="OMGEmotionChallenge" if split=="valid" else "AFEW-VA")
        ax.legend()
    axes[0].invert_yaxis()
    save(fig,"comparison")
    return max((r for r in rows if r["split"]=="valid" and r["level"]=="frame" and r["run"]!="0"),
               key=lambda r:float(r["mean_ccc"]))["run"]


def examples(run,split):
    d = np.load(root/f"{run}_{split}.npz")
    y,p = omg_coordinates(d["target"], split),d["pred"]
    folder = Path((cfg["dataset"]["valid"] if split=="valid" else cfg["test"]["dataset"])["data_root"])
    fig,axes = plt.subplots(1,3,figsize=(14,5))
    for j,axis in enumerate(("Valence","Arousal")):
        ax = axes[j]
        ax.scatter(y[:,j],p[:,j],s=4,alpha=.12,c=colors[j])
        ax.axline((0,0),slope=1,c=".4",ls="--")
        ax.set(xlabel="Разметка",ylabel="Прогноз",title=axis)
    for points,label,c in zip((y,p),("Разметка","Прогноз"),colors):
        axes[2].scatter(*points.T,s=6,alpha=.25,label=label,c=c)
    axes[2].set(xlabel="Valence",ylabel="Arousal",title="Модель Рассела")
    axes[2].legend()
    for ax in axes:
        ax.set_aspect("equal",adjustable="box")
    save(fig,split+"_scatter")
    fig,axes = plt.subplots(2,4,figsize=(12,7))
    order = np.argsort(((p-y)**2).mean(1))
    clips,names = d["clips"],d["names"]
    for row,indices in enumerate((order,order[::-1])):
        used = set()
        for i in indices:
            if clips[i] in used:
                continue
            ax = axes[row,len(used)]
            ax.imshow(TorchImageProcessor.read_rgb(folder/names[i],(224,224)))
            ax.axis("off")
            ax.set_title("Разметка  %.2f / %.2f\nПрогноз  %.2f / %.2f" % (*y[i],*p[i]),fontsize=10)
            used.add(clips[i])
            if len(used)==4:
                break
    save(fig,split+"_examples")


def augmentations():
    torch.manual_seed(42)
    d = np.load(root/"0_valid.npz")
    fig,axes = plt.subplots(3,5,figsize=(11,7))
    for row,name in zip(axes,d["names"][::len(d["names"])//3]):
        rgb = TorchImageProcessor.read_rgb(Path(cfg["dataset"]["valid"]["data_root"])/name,(128,128))
        row[0].imshow(rgb)
        prep = processor(128,True)
        x = prep.batch(torch.from_numpy(np.stack([rgb]*4))).permute(0,2,3,1).numpy()
        for ax,image in zip(row[1:],x):
            ax.imshow(np.clip(image*[.229,.224,.225]+[.485,.456,.406],0,1))
        for ax in row:
            ax.axis("off")
    axes[0,0].set_title("Исходный кадр")
    save(fig,"augmentations")


def architectures():
    fig,axes = plt.subplots(1,2,figsize=(10,7))
    for ax,title,blocks in zip(axes,("CNN","ResNet-18"),(
        ["Conv 3×3 · 32 → BN → ReLU → MaxPool", "Conv 3×3 · 64 → BN → ReLU → MaxPool",
         "Conv 3×3 · 128 → BN → ReLU → MaxPool", "Conv 3×3 · 256 → BN → ReLU → MaxPool",
         "Global Average Pooling → Dropout 0,3", "Linear 256 → 2"],
        ["Conv 7×7 · 64 → BN → ReLU → MaxPool", "2 блока с пропуском · 64 канала",
         "2 блока с пропуском · 128 каналов", "2 блока с пропуском · 256 каналов",
         "2 блока с пропуском · 512 каналов", "Global Average Pooling → Linear 512 → 2"])):
        ax.axis("off")
        ax.set_title(title, fontsize=15)
        for i,text in enumerate(["RGB · 128 × 128"] + blocks + ["Valence и Arousal"]):
            y = .94 - i*.125
            ax.text(.5,y,text,ha="center",va="center",fontsize=11,
                    bbox=dict(boxstyle="round,pad=.55",fc="#e6f4f1",ec=colors[0]))
            if i:
                ax.annotate("",(.5,y+.035),(.5,y+.09),arrowprops=dict(arrowstyle="->"))
    save(fig,"architectures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", type=str.upper, choices=("MSE", "CCC"), default="MSE")
    args = parser.parse_args()
    if args.loss == "CCC":
        root = root / "ccc"
        out = root / "plots"
        out.mkdir(exist_ok=True, parents=True)
    architectures()
    curves(args.loss)
    best = compare()
    for dataset in ("valid","test"):
        examples(best,dataset)
    augmentations()
