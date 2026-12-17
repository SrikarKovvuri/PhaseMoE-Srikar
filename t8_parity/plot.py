"""Plot all block cases, deployment-level throughput rounds and latency tradeoffs."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
INK, QUIET, LINE, BLUE, GREEN, GOLD = "#122D3E","#496277","#D7E2EB","#3265B5","#007D69","#AA5C1A"
plt.rcParams.update({"font.size":10, "text.color":INK, "axes.labelcolor":QUIET, "axes.edgecolor":LINE,
                     "xtick.color":QUIET, "ytick.color":QUIET,"axes.titleweight":"bold"})


def rows(name):
    with (OUT/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def style(ax, title):
    ax.set_title(title,loc="left",pad=14,fontsize=12)
    ax.axvline(0,color=QUIET,lw=1)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x",color=LINE,lw=.75,zorder=-1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos: f"{x:g}%"))


def plot():
    fig = plt.figure(figsize=(13.0,7.9),facecolor="white")
    fig.text(.062,.935,"Where the eight-row kernel saves time",fontsize=21,weight="bold")
    fig.text(.063,.89,"Qwen3.5-35B-A3B   /   H100 80 GB   /   BF16   /   vLLM automatic FlashInfer CuTeDSL baseline",
             fontsize=11,color=QUIET)
    ax = fig.add_axes([.113,.204,.315,.57])
    style(ax,"Complete MoE blocks")
    block = rows("blocks.csv")
    keys = sorted({(r["split"],r["group"]) for r in block})
    for i,k in enumerate(keys):
        group = [r for r in block if (r["split"],r["group"])==k]
        for offset,arm,color in ((-.13,"X",GOLD),(.13,"Y",GREEN)):
            values = [100*(float(r["A_event"])/float(r[arm+"_event"])-1) for r in group]
            ax.scatter(values,[i+offset]*len(group),s=19,alpha=.46,edgecolor="none",color=color)
    ax.set_yticks(range(len(keys)), [f"{s} {int(g)+1}" for s,g in keys],fontsize=9)
    ax.invert_yaxis()
    ax.axvline(5,color=BLUE,lw=1,ls="--")
    ax.set_xlim(-.2,14)
    ax.set_xlabel("GPU speedup over stock per case",labelpad=12)
    ax.legend([Line2D([0],[0],marker="o",color=c,ls="") for c in (GOLD,GREEN)],
              ["Earlier kernel","Fused kernel"],loc="upper left",bbox_to_anchor=(-.16,-.14),
              frameon=False,ncol=2,handletextpad=.3)
    panels = [(fig.add_axes([.625,.585,.32,.19]),"Throughput across five paired rounds"),
              (fig.add_axes([.625,.204,.32,.22]),"Tail latency at concurrency eight")]
    data = [(name,rows(name+"_pairs.csv")) for name in ("serve","repeat")]
    for pos,(ax,title) in enumerate(panels):
        style(ax,title)
        labels = []
        for i,(stage,observations) in enumerate(data):
            color = (BLUE,GREEN)[i]
            order = ("Stock first","Fused first")[i]
            subset = [r for r in observations if r["label"]=="A_Y"]
            tests = [(c,"tok_s",f"{order} · C{c}") for c in (8,7,6)] if pos==0 else [
                (8,"itl_p95_ms",order+" · token gap"),(8,"ttft_p95_ms",order+" · first token")]
            for c,field,label in tests:
                g = [r for r in subset if int(r["c"])==c]
                values = [100*(float(r[field])-1 if pos==0 else 1/float(r[field])-1) for r in g]
                y = len(labels)
                labels.append(label)
                ax.plot([min(values),max(values)],[y,y],lw=1.2,color=color,alpha=.45)
                ax.scatter(values,[y]*5,s=24,color=color,alpha=.58,edgecolor="white",lw=.3)
                ax.scatter(sorted(values)[2],y,marker="D",color=INK,s=32,edgecolor="white",lw=.5,zorder=5)
        ax.set_yticks(range(len(labels)),labels,fontsize=9)
        ax.set_ylim(len(labels)-.45,-.55)
        ax.set_xlabel(("More tokens/s to the right" if pos==0 else "Lower P95 latency to the left"),labelpad=8)
    fig.text(.515,.073,"Diamonds show median paired changes. One deployment per arm per panel order.",
             color=QUIET,fontsize=9)
    fig.text(.515,.048,"Order, prompt cohort and trace support change together between allocations.",
             color=QUIET,fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=158)
    plt.close(fig)


if __name__=="__main__":
    plot()
