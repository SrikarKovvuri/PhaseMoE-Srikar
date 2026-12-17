"""Plot one point per group and clock, with no pooling across GPU models."""
from pathlib import Path
import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).parent
ARMS = [("Cm","Group only · stock tile"), ("D","Standalone builder"), ("E","Original implicit"),
        ("stripe_sg","8-wide · SGLang alignment"), ("stripe","8-wide · implicit"),
        ("singleton","8-wide · singleton shortcut")]
DEVICES = [("h100","H100 · 80 blocks"), ("h100_repeat","H100 · 100 blocks"), ("l40s_frozen","L40S · 80 blocks")]


def read(name):
    with (HERE/"results"/(name+"_summary.csv")).open() as f:
        return list(csv.DictReader(f))


def draw():
    fig, axes = plt.subplots(1,3, figsize=(13.2,5.6), sharey=True)
    fig.patch.set_facecolor("white")
    for ax,(name,title) in zip(axes, DEVICES):
        rows = read(name)
        ax.axvline(1, color="#495c72",lw=1)
        ax.axvline(1.05,color="#758497",lw=1,ls="--")
        for j,(arm,_) in enumerate(ARMS):
            groups = [r for r in rows if r["scope"].startswith("group") and r["arm"]==arm]
            for field, offset, color in (("A_event",.105,"#007971"),("A_wall",-.105,"#ba4b27")):
                vals = [float(r[field]) for r in groups]
                y = len(ARMS)-j+offset
                ax.hlines(y, min(vals), max(vals), lw=1.6, color=color)
                ax.scatter(vals, [y]*len(vals),color=color,s=30,edgecolors="white",linewidth=.6,zorder=3)
        ax.set_title(title, loc="left", fontsize=12, weight="bold",color="#142b42",pad=14)
        ax.set_yticks(range(1,len(ARMS)+1),labels=[v for k,v in ARMS[::-1]])
        ax.set_ylim(.45,len(ARMS)+.6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:.2f}×"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.tick_params(length=0,labelsize=9,labelcolor="#34495d",pad=7)
        ax.grid(axis="y",color="#edf0f4",lw=.7)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(left=.19,right=.98,bottom=.19,top=.75,wspace=.24)
    fig.text(.025,.916,"Eight live Qwen decode tokens   /   Speedup over automatic vLLM",
             fontsize=17,weight="bold",color="#142b42")
    fig.text(.025,.85,"GPU events",color="#007971",weight="bold")
    fig.text(.115,.85,"Synchronized wall time",color="#ba4b27",weight="bold")
    fig.text(.292,.85,"Each dot is one request group. Faster is to the right. The dashed line marks 1.05×.",color="#34495d")
    fig.text(.025,.064,"Stock uses FlashInfer CuTeDSL on H100 and Triton on L40S. Separate scales. Each group covers five layers and four decode steps.",
             fontsize=10,color="#34495d")
    fig.savefig(HERE/"results"/"comparison.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    draw()

