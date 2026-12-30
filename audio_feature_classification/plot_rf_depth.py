"""Plot rf_depth.py results. All scores are percentages."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rf_depth import OUT, DEPTHS, DATASETS, SEEDS


def fmt(v):
    return f"{v:.2f}".replace(".", ",")


def main():
    with (OUT/"runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len(DEPTHS)*len(DATASETS)*len(SEEDS)
    summary = []
    colors = ["#205CA5", "#008476", "#BB4319"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "text.color":"#162D43",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.edgecolor":"#ccd6df",
                         "xtick.color":"#435667", "ytick.color":"#435667"})
    fig, grid = plt.subplots(2, 2, figsize=(14,8))
    fig.subplots_adjust(left=.055, right=.97, top=.79, bottom=.16, wspace=.14, hspace=.40)
    fig.text(.028,.934,"Глубина деревьев и качество Random Forest",fontsize=21,weight="bold")
    fig.text(.029,.887,"Macro-F1, %     /     IS10 без PCA     /     100 деревьев     /     среднее за три запуска",fontsize=12)
    pos = np.arange(len(DEPTHS))
    for j, ds in enumerate(DATASETS):
        title = ["RAVDESS", "OMGEmotionChallenge"][j]
        part = []
        for depth in DEPTHS:
            sample = [r for r in rows if r["dataset"]==ds and r["max_depth"]==str(depth)]
            assert sorted(int(r["seed"]) for r in sample)==sorted(SEEDS)
            line = dict(dataset=ds,max_depth=str(depth))
            for key in list(sample[0])[3:]:
                v = np.array([float(r[key]) for r in sample])
                line[key] = v.mean()
                line[key+"_sd"] = v.std()
            part.append(line)
            summary.append(line)
        ax, zoom = grid[:,j]
        ax.set_title(title, fontsize=15, weight="bold",pad=12)
        for a in (ax,zoom):
            a.set_xlim(-.4,len(pos)-.35)
            a.set_xticks(pos)
            a.set_xticklabels([str(d) if d else "∞" for d in DEPTHS])
            a.tick_params(length=0,pad=5,labelsize=9.5)
            a.grid(axis="y",color="#dfe6ec",lw=.8)
            a.axvline(pos[-1]-.5,color="#9baab8",ls=":",lw=1)
        ax.set_ylim(0,104)
        for k,(key,name) in enumerate(zip(("train_f1","oob_f1","heldout_f1"),("Обучение","OOB","Проверка"))):
            y = np.array([r[key] for r in part])
            sd = np.array([r[key+"_sd"] for r in part])
            ax.plot(pos,y,color=colors[k],lw=2,marker=["s","^","o"][k],ms=4,label=name)
        best = int(y.argmax())
        print(ds, "best", DEPTHS[best], "baseline",fmt(y[-1]))
        for r in part:
            print(r["max_depth"],*(fmt(r[m]) for m in ["train_f1","oob_f1","heldout_f1","heldout_f1_sd","heldout_accuracy","actual_depth"]))
        zoom.set_title("Проверка  ·  увеличенный масштаб",fontsize=11,pad=9)
        zoom.fill_between(pos,y-sd,y+sd,color=colors[2],alpha=.15,lw=0)
        zoom.axhline(y[-1],ls="--",lw=1.1,color="#65778A")
        zoom.plot(pos,y,marker="o",ms=4,color=colors[2],lw=2)
        zoom.scatter(best,y[best],s=85,facecolor="white",edgecolor=colors[2],lw=2,zorder=4)
        zoom.set_ylim(max(0,(y-sd).min()-1), (y+sd).max()+max(1,np.ptp(y)*.28))
        zoom.annotate(fmt(y[best])+" %",(best,y[best]),xytext=(0,12),textcoords="offset points",
                      ha="center",weight="bold",color=colors[2],fontsize=11)
    fig.legend(*grid[0,0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.98,.97),
               frameon=False,ncol=3,fontsize=11)
    fig.text(.5,.093,"Максимальная глубина дерева (max_depth)     ·     ∞ — без ограничения",ha="center",fontsize=12)
    fig.text(.03,.033,"Внизу пунктиром показан результат леса без ограничения глубины. Полоса — ±1 стандартное отклонение за три запуска.",fontsize=10)
    for ext,dpi in [("png",180),("pdf",160),("preview.png",90)]:
        fig.savefig(OUT / ("depth."+ext),dpi=dpi)
    with (OUT/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()

