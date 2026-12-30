"""Plot and verify the IS10 curves after learning_curves.py."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from learning_curves import OUT, SOURCE, DATASETS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def fmt(v):
    return f"{v:.2f}".replace(".", ",")


def main():
    rows = read(OUT / "runs.csv")
    assert len(rows) == 180
    reference = {(r["dataset"], r["model"]): float(r["macro_f1"]) for r in
                 read(SOURCE / "summary.csv") if r["config"] == "IS10_paraling"
                 and r["method"] == "original"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#142b42",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#cbd5df",
                         "xtick.color": "#45596b", "ytick.color": "#45596b"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.subplots_adjust(left=.06, right=.985, bottom=.15, top=.79, wspace=.16, hspace=.52)
    fig.text(.035,.94,"Кривые обучения классификаторов",fontsize=21,weight="bold")
    fig.text(.035,.895,"IS10  /  1 582 признака без PCA     •     Macro-F1 по семи эмоциям, %",fontsize=12)
    summary = []
    x = np.arange(10,101,10)
    for i, ds in enumerate(DATASETS):
        title = ("RAVDESS    ·    1 120 обучающих и 224 тестовые записи",
                 "OMGEmotionChallenge    ·    1 954 обучающие и 226 проверочных записей")[i]
        fig.text(.035, [.835,.448][i],title,weight="bold",fontsize=12)
        for j, model in enumerate(("RandomForest","SVM","KNN")):
            ax = axes[i,j]
            ax.set_title(("Random Forest","SVM (RBF)","KNN (k = 5)")[j],fontsize=11,pad=6)
            values = []
            for pct in x:
                group = [r for r in rows if r["dataset"] == ds and r["model"] == model
                         and int(r["percent"]) == pct]
                assert len(group) == 3 and len(set(r["seed"] for r in group)) == 3
                scores = np.array([[float(r[key]) for key in ("train","heldout")] for r in group])*100
                mean, std = scores.mean(0), scores.std(0)
                values.append([*mean, *std])
                summary.append([ds,model,pct,group[0]["n"],*np.round(values[-1],5)])
            assert abs(values[-1][1]/100-reference[ds,model]) < 1e-8
            print(ds,model, np.round(np.array(values)[:,1],2), "train",values[-1][0])
            ax.set(xlim=(7,125),ylim=(0,106),xticks=[10,30,50,70,90,100],yticks=range(0,101,20))
            ax.tick_params(length=0,pad=5,labelsize=9)
            ax.grid(axis="y",color="#dce4ec",lw=.8)
            for k,(color,label) in enumerate([("#2565AC","Обучение"),("#B74619","Проверка")]):
                y = np.array(values)[:,k]
                sd = np.array(values)[:,k+2]
                ax.fill_between(x,y-sd,y+sd,color=color,alpha=.14,lw=0)
                ax.plot(x,y,color=color,lw=2,marker="o" if k else "s",ms=4,label=label)
                ax.text(103,y[-1],fmt(y[-1]),color=color,va="center",weight="bold",fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.97),
               frameon=False,ncol=2,fontsize=12)
    fig.text(.5,.083,"Доля обучающей выборки, %",ha="center",fontsize=12)
    fig.text(.035,.026,"Точки показывают среднее за три запуска. Затенённая область — ±1 стандартное отклонение. Справа указаны значения при 100 % данных.",fontsize=10)
    for ext, dpi in [("png",180),("pdf",160),("preview.png",90)]:
        fig.savefig(OUT / ("IS10."+ext),dpi=dpi)
    with (OUT / "summary.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["dataset","model","percent","n","train_f1_pct","heldout_f1_pct","train_sd_pp","heldout_sd_pp"])
        w.writerows(summary)


if __name__ == "__main__":
    main()

