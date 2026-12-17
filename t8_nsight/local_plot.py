"""Render the matched 4060 comparisons from the three verified captures."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from t8_nsight.local_results import ROOT, summarize


def render():
    rows = summarize()[2]
    ink,gray,blue,green,line = "#132D43","#405F75","#366996","#087D68","#D8E3EA"
    plt.rcParams.update({"text.color":ink,"font.size":10})
    fig=plt.figure(figsize=(11.8,5),facecolor="white")
    fig.text(.05,.90,"How much does grouping save on the RTX 4060?",size=20,weight="bold")
    fig.text(.05,.835,"8 tokens × 8 routes   /   Qwen3.5 layer 0 routing IDs   /   Generated BF16 weights and activations",size=11,color=gray)
    x=[.05,.238,.583,.811]
    for pos,label in zip(x,["Distinct experts","DRAM reads, MB","Instructions","GPU speedup"]):
        fig.text(pos,.72,label,weight="bold",size=12)
    for pos,label in zip(x,["Out of 64 slots"," ","Change vs direct","Direct time / grouped time"]):
        fig.text(pos,.673,label,color=gray,size=9)
    fig.text(x[1],.673,"Direct",color=blue,size=9)
    fig.text(x[1]+.048,.673,"Grouped",color=green,size=9)
    for i,r in enumerate(rows):
        y=.55-i*.175
        fig.add_artist(plt.Line2D([.05,.955],[y+.084]*2,transform=fig.transFigure,color=line))
        fig.text(x[0],y,str(r["active"]),size=17,weight="bold",va="center")
        fig.text(x[0]+.05,y,f"{64-r['active']} repeats",size=10,color=gray,va="center")
        for arm,dy,color in [("D",.027,blue),("Y",-.027,green)]:
            v=r[arm+"_read_MB"]
            width=.228*v/400
            fig.add_artist(plt.Rectangle((x[1],y+dy-.017),width,.034,transform=fig.transFigure,color=color))
            fig.text(x[1]+width+.008,y+dy,f"{v:.1f}",size=10,color=color,weight="bold",va="center")
        change=r["inst_change_pct_median"]
        speed=r["event_speedup_median"]
        fig.text(x[2],y,f"{change:+.1f}%",color=green if change<0 else "#A45514",size=16,weight="bold",va="center")
        fig.text(x[3],y,f"{speed:.3f}×",size=16,weight="bold",va="center")
    fig.text(.05,.055,"Nsight Compute counters cover both projections. Separate CUDA Graph timings include the weighted sum. Medians of 3 trials.",color=gray,size=9.5)
    fig.savefig(ROOT/"ada.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    render()
