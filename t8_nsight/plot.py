"""Render raw representative launches and matched, uninstrumented deltas."""
import csv
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent/"results"
COLORS = {"fc1":"#1F679F","fc2":"#13806E","map":"#B66319","combine":"#8050A3","other":"#A9B7C5"}
NAMES = {"fc1":"Gate + up + SwiGLU","fc2":"Down","map":"Route map","combine":"Weighted sum","other":"Other block work"}


def rows(file):
    with (OUT/file).open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def measurements(source=None):
    source = source or ( "nsys" if (OUT/"nsys_windows.csv").exists() else "cupti")
    windows=rows(source+"_windows.csv")
    kernels=rows(source+"_kernels.csv")
    times={(r["mode"],int(r["active"]),r["arm"]):float(r["median_us"])
           for r in rows("latency.csv") if r["clock"]=="event"}
    panels={}
    for r in windows:
        key=(r["mode"],int(r["active"]),r["arm"])
        panels.setdefault(key,[]).append(dict(rep=int(r["rep"]),span=float(r["span_us"]),nodes=[]))
    lookup={(key[0],key[1],key[2],w["rep"]):w for key,ww in panels.items() for w in ww}
    for r in kernels:
        sample=lookup[r["mode"],int(r["active"]),r["arm"],int(r["rep"])]
        sample["nodes"].append(dict(stage=r["stage"],start=float(r["start_us"]),duration=float(r["duration_us"]),
            stream=int(r["stream"]),name=r["symbol"],grid=[int(r[k]) for k in ("gx","gy","gz")],
            block=[int(r[k]) for k in ("bx","by","bz")]))
    for p in panels.values():
        m=median(s["span"] for s in p)
        p.sort(key=lambda s:(abs(s["span"]-m),s["rep"]))
    return ("Nsight Systems" if source=="nsys" else "CUPTI"),times,panels


def figure(source,times,panels):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Patch
    ink,gray,line="#142D43","#496276","#D8E4ED"
    plt.rcParams.update({"text.color":ink,"xtick.color":gray,"ytick.color":gray,
                         "axes.labelcolor":gray,"font.size":10,"axes.titleweight":"bold"})
    fig=plt.figure(figsize=(12.6,8.0),facecolor="white")
    fig.text(.06,.93,"Where PhaseMoE saved 15.0 µs",size=23,weight="bold")
    fig.text(.06,.882,"H100   /   Qwen3.5-35B-A3B   /   Layer 0   /   8 tokens  ×  8 routes   /   62 distinct experts",color=gray,size=12)
    fig.text(.06,.808,"Routed expert timeline",weight="bold",size=14)
    ax=fig.add_axes([.195,.51,.735,.255])
    tracks={"map":0,"fc1":1,"fc2":2,"combine":3}
    maxima=[]
    for i,arm in enumerate(("A","Y")):
        w=panels["routed",62,arm][0]
        maxima.append(w["span"])
        for n in w["nodes"]:
            cat=n["stage"]
            y=i*5+tracks[cat]
            ax.barh(y,n["duration"],left=n["start"],height=.87,color=COLORS[cat])
            if n["duration"]>=28:
                ax.text(n["start"]+n["duration"]/2,y,NAMES[cat]+f'   {n["duration"]:.1f} µs',
                        ha="center",va="center",weight="bold",color="white",size=9)
            elif n["duration"]>9:
                ax.text(n["start"]+n["duration"]/2,y,f'{n["duration"]:.1f}',ha="center",va="center",color="white",size=9)
        ax.vlines(w["span"],i*5-.5,i*5+3.55,colors=ink,linestyles=":",lw=1)
        ax.text(w["span"]+1.5,5*i+1.2,f'{w["span"]:.1f} µs',weight="bold",size=10)
    ax.set_yticks([1.5,6.5],["FlashInfer CuTeDSL","PhaseMoE"],weight="bold",color=ink)
    ax.set_ylim(8.85,-.77)
    ax.set_xlim(0,max(maxima)*1.11)
    ax.grid(axis="x",color=line,lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)
    ax.spines[:].set_visible(False)
    ax.axhline(4,color=line,lw=1)
    ax.legend(handles=[Patch(color=COLORS[c],label=NAMES[c]) for c in ("map","fc1","fc2","combine")],
              loc="lower right",bbox_to_anchor=(1,1.0),frameon=False,ncol=4,fontsize=9,handlelength=1)
    fig.text(.06,.43,source+"   /   One median-span replay per implementation. Axis in µs. Overlapping lifetimes can include waits.",size=10,color=gray)
    fig.text(.06,.352,"Full block savings",weight="bold",size=14)
    fig.text(.55,.352,"Value of grouping inside PhaseMoE",weight="bold",size=14)
    for i,(a,b,label) in enumerate([("A","M","Reuse stock route map"),("M","B","Change weighted sum"),("B","Y","Change projection path")]):
        y=.289-i*.06
        value=times["full",62,a]-times["full",62,b]
        fig.text(.06,y,label,va="center")
        fig.patches.append(plt.Rectangle((.24,y-.011),.167*value/10,.022,transform=fig.transFigure,
                                         facecolor=[COLORS["map"],COLORS["combine"],COLORS["fc1"]][i]))
        fig.text(.464,y,f"{value:.2f} µs",ha="right",va="center",weight="bold")
    for i,count in enumerate((19,54,62)):
        y=.289-i*.06
        value=times["full",count,"D"]-times["full",count,"Y"]
        fig.text(.55,y,f"{count} experts",va="center")
        fig.patches.append(plt.Rectangle((.67,y-.011),.187*value/53,.022,transform=fig.transFigure,
                                         facecolor=COLORS["fc2"] if value>0 else COLORS["map"]))
        fig.text(.94,y,f"{value:+.2f} µs",ha="right",va="center",weight="bold")
    fig.text(.06,.091,"Sequential controls, fixed routes. The last change includes all",size=9,color=gray)
    fig.text(.06,.067,"remaining projection and layout differences.",size=9,color=gray)
    fig.text(.55,.091,"Direct minus grouped, matched arithmetic. Positive favors",size=9,color=gray)
    fig.text(.55,.067,"grouping. Both lower panels use 71 unprofiled rounds.",size=9,color=gray)
    fig.savefig(OUT/"profile.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    source,times,panels=measurements()
    figure(source,times,panels)
