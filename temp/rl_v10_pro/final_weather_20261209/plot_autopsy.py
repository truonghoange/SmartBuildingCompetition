"""Static diagnostic figure; separate the 30-day and 10-day audit horizons."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_weather import HERE


def main():
    result=json.loads((HERE/"audit_both.json").read_text())
    with (HERE/"paired_scores.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    fig,axes=plt.subplots(2,2,figsize=(15,10),gridspec_kw={"width_ratios":[1.55,1]})
    colors=["#C34C3C","#2878A5","#9FC1D0"]
    for index,split in enumerate(("holdout","stress")):
        data=sorted((r for r in rows if r["split"]==split),key=lambda r:float(r["score"]),reverse=True)
        labels=[r["scenario"].replace("building_train_","B").replace("building_","B").replace("/"," / ") for r in data]
        y=np.arange(len(data));left=np.zeros(len(data))
        for key,label,color in zip(("comfort","occupied_ec","unoccupied_ec"),
                                   ("Comfort","Occupied energy + carbon","Empty energy + carbon"),colors):
            values=np.array([float(r[key]) for r in data])
            axes[index,0].barh(y,values,left=left,label=label,color=color,height=.72)
            left+=values
        weather=result[split]["weather"]
        axes[index,0].set_title(f"{split.title()}: {weather['n']} x {weather['steps']:,} steps | mean {weather['mean_score']:.7f}",loc="left",fontweight="bold")
        axes[index,0].set_yticks(y,labels,fontsize=9)
        axes[index,0].invert_yaxis();axes[index,0].set_xlabel("Mean loss per step (lower is better)")
        if index==0:axes[index,0].legend(loc="lower right",fontsize=8)
        delta=[float(r["delta_pct"]) for r in data]
        axes[index,1].barh(y,delta,color=["#237855" if value<0 else "#B56F28" for value in delta],height=.72)
        axes[index,1].axvline(0,color="#555555",linewidth=.8)
        axes[index,1].set_yticks(y,labels,fontsize=9);axes[index,1].invert_yaxis()
        axes[index,1].set_title("Weather ON vs same ES weights, weather OFF",loc="left",fontweight="bold",fontsize=10)
        axes[index,1].set_xlabel("Change in loss (%) | negative = improvement")
        for ax in axes[index]:
            ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Submission 59570854 (public 0.00916): frozen checkpoint audit",fontsize=16,fontweight="bold")
    fig.text(.5,.01,"Stress is a 2,880-step proxy; its absolute score is not comparable to the 8,640-step Holdout or public leaderboard.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.025,1,.96))
    fig.savefig(HERE/"loss_autopsy.png",dpi=180)
    plt.close(fig)
    print(str(HERE/"loss_autopsy.png"))


if __name__=="__main__":main()
