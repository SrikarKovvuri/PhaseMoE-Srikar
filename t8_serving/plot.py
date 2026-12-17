"""Show paired effect sizes without treating repeated prompts as independent samples."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator


def plot(folder):
    with (folder/"pairs.csv").open() as fp:
        rows = [r for r in csv.DictReader(fp) if r["label"]=="A_X"]
    if len(rows)!=15:
        raise ValueError("Expected 15 pairs")
    fig, axes = plt.subplots(1,3,figsize=(12,4.8),sharey=True)
    for i,(ax,metric,title) in enumerate(zip(axes, ("tok_s","itl_p95_ms","ttft_p95_ms"),
                                    ("Output throughput","P95 inter-token latency","P95 time to first token"))):
        ax.axvline(0,color="#94a3b8",lw=1)
        ax.set_title(title,fontsize=11,fontweight="bold",pad=16,color="#203347")
        edge=0
        for c in (6,7,8):
            values=[float(r[metric]) for r in rows if int(r["c"])==c]
            # Positive values mean improvement, not a reciprocal latency speedup.
            points = [100*(v-1 if i==0 else 1-1/v) for v in values]
            edge=max(edge,max(map(abs,points)))
            center=median(points)
            color="#0a746c" if center>0 else "#b3522f"
            ax.hlines(c,min(points),max(points),color=color,linewidth=1)
            ax.scatter(points,[c]*len(points),s=28,facecolors="white",edgecolors=color,zorder=3)
            ax.scatter([center],[c],s=66,color=color,marker="D",zorder=4)
            ax.annotate(f"{center:+.1f}%",(center,c),xytext=(0,12),textcoords="offset points",
                        ha="center",color=color,fontsize=10,weight="bold")
        lim=max(1,edge)*1.28
        ax.set_xlim(-lim,lim)
        ax.set_ylim(5.55,8.75)
        ax.set_yticks([6,7,8],["6 requests","7 requests","8 requests"])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"{x:g}%"))
        ax.xaxis.set_major_locator(MaxNLocator(4,symmetric=True))
        ax.tick_params(length=0,labelsize=9,pad=7,labelcolor="#455465")
        ax.grid(axis="y",color="#e0e6eb",linewidth=.6)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.subplots_adjust(left=.102,right=.97,wspace=.245,top=.66,bottom=.22)
    fig.text(.035,.9,"Qwen3.5-35B-A3B    /    Serving on one H100",color="#203347",weight="bold",fontsize=17)
    fig.text(.035,.817,"Each dot is a paired round. Diamonds mark medians. Positive values favor the new kernel. Each panel uses its own scale.",color="#455465")
    fig.text(.035,.058,"Change from automatic vLLM. Higher throughput and lower latency are better. One warm deployment per implementation.",fontsize=10,color="#455465")
    fig.savefig(folder/"serving.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=Path(__file__).parent/"results/paired")
    plot(p.parse_args().folder)

