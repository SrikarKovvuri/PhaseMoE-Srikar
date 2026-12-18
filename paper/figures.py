"""Generate all vector illustrations and data figures offline, from the checkout."""
import csv
import gzip
import json
import os
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "build" / "paper" / "mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
import numpy as np

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6, "axes.titlesize": 8.3,
    "axes.linewidth": .55, "lines.linewidth": 1.4, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
})
ink, blue, orange, gray = "#152F46", "#1467A0", "#B5480B", "#586978"
pale, peach, mist, line = "#DCEEF9", "#FCE4CD", "#EDF1F4", "#C3CFD8"
W, FULL = 250, 516
PARITY = "t8_parity/results/"
ROUTES = "qwen35_validation/results/comparison/"


def rows(name, **where):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if all(r[k] == str(v) for k, v in where.items())]


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None,
                "ModDate": None, "Title": name})
    plt.close(fig)


def canvas(w, h):
    fig = plt.figure(figsize=(w / 72, h / 72))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    a.axis("off")
    return fig, a


def label(a, x, y, s, size=7.6, color=ink, bold=False, ha="center", mono=False):
    a.text(x, y, s, size=size, ha=ha, va="center", color=color,
           weight="bold" if bold else "normal", linespacing=1.25,
           family="DejaVu Sans Mono" if mono else "DejaVu Sans")


def box(a, x, y, w, h, s="", fill=mist, color=ink, bold=False, size=7.6):
    a.add_patch(Rectangle((x, y), w, h, fc=fill, ec="white", lw=.65))
    if s != "":
        label(a, x+w/2, y+h/2, s, size, color, bold)


def arrow(a, x, y, u, v, c=gray):
    a.add_patch(FancyArrowPatch((x, y), (u, v), arrowstyle="-|>", mutation_scale=7,
                               shrinkA=.1, shrinkB=.1, lw=.9, color=c))


def axes(w, h, region):
    f = plt.figure(figsize=(w/72, h/72))
    a = f.add_axes(region)
    a.grid(axis="y", linewidth=.45, color=line)
    a.set_axisbelow(True)
    return f, a


def architecture():
    f,a = canvas(FULL, 93)
    for x,w,title,desc,c in [
        (1,55,"Input","T × H",mist),(69,62,"Router","scores",mist),
        (144,67,"Top K","IDs, weights",mist),(224,94,"Schedule","slot → row",pale),
        (331,87,"Experts","FC1  →  gated\nactivation  →  FC2",pale),
        (431,84,"Combine","weighted sum\nper token",peach)]:
        box(a,x,20,w,41,fill=c)
        label(a,x+w/2,30,title,8.5,ink,True)
        label(a,x+w/2,47,desc,7.4)
        if x>1:
            arrow(a,x-12,40,x-1,40)
    a.plot([177,177,473],[20,7,7],color=orange,lw=.8)
    arrow(a,473,7,473,19,orange)
    a.add_patch(Rectangle((233,0),183,14,fc="white",ec="none",zorder=2.1))
    label(a,325,7,"Routing probabilities in slot order",7.6,orange)
    a.plot([28,28,375],[61,73,73],color=blue,lw=.8)
    arrow(a,375,73,375,62,blue)
    a.add_patch(Rectangle((121,66),148,15,fc="white",ec="none",zorder=2.1))
    label(a,195,73,"Input rows selected by slot",7.6,blue)
    label(a,371,87,"Implicit execution moves membership discovery into both projections.",7.6,blue)
    save(f,"01-architecture")


def profile():
    data = rows("vllm_main_integration/profiling/kernel_stages.csv",t=8,arm="A",mode="graph")
    stages = sorted({r["stage"] for r in data})
    assert len(data) == 5*len(stages)
    t = {k:median(float(r["duration_us"]) for r in data if r["stage"]==k) for k in stages}
    total = sum(t.values())
    parts = [t["FC1"], t["FC2"], total-t["FC1"]-t["FC2"]]
    f,a = canvas(W,60)
    x = 1
    for i,(k,d,c) in enumerate(zip(["FC1","FC2","Other"],parts,[blue,orange,gray])):
        w = (W-2)*d/total
        box(a,x,19,w,23,fill=c)
        if i < 2:
            label(a,x+w/2,30.5,f"{k}   {d:,.1f} µs",8.2,"white",True)
        else:
            label(a,248,8,f"Other   {d:.1f} µs",7.6,gray,True,"right")
            a.plot([x+w/2]*2,[14,18],lw=.75,color=gray)
        x += w
    label(a,1,8,"Sum of stage medians",7.7,ink,True,"left")
    label(a,1,52,"0",7.5,gray,ha="left")
    label(a,248,52,f"{total:,.1f} µs",7.5,gray,ha="right")
    print("Profile (microseconds)", t, "projection share",sum(parts[:2])/total)
    save(f,"02-profile")


def reuse():
    f,a = axes(W,157,[.155,.185,.815,.70])
    T = np.arange(1,17)
    for i,(E,c,ls) in enumerate(zip([64,128,256,512],[ink,gray,blue,"#6894B0"],["-","--","-","-."])):
        R = 100*(1-E*(1-(1-8/E)**T)/(8*T))
        m = E//32
        a.plot(T,R,color=c,ls=ls,label=f"E = {E}",lw=1.55 if E==256 else 1.05)
        a.scatter([m],[R[m-1]],s=21,facecolor="white",edgecolor=c,clip_on=False,zorder=3)
    data = rows(ROUTES+"routing_phase.csv",split="heldout",phase="decode")[0]
    obs = 100*float(data["repeat_fraction"])
    a.scatter(8,obs,marker="D",s=22,c=orange,zorder=5)
    a.annotate(f"Qwen  {obs:.2f}%", (8,obs), (8.7,32),arrowprops=dict(
        arrowstyle="-",lw=.75,color=orange),color=orange,fontsize=7.3)
    a.set(xlim=(1,16),ylim=(0,62),xticks=[1,2,4,6,8,10,12,14,16],
          xlabel="Executed rows T",ylabel="Repeated assignments")
    a.yaxis.set_major_formatter(PercentFormatter(100,0))
    a.legend(frameon=False,ncol=4,loc="lower center",bbox_to_anchor=(.49,1.01),
             fontsize=6.9,columnspacing=.8,handlelength=1.5,handletextpad=.3)
    save(f,"03-reuse")


def strategies():
    f,a = canvas(FULL,114)
    headers = [(0,102,"Execution"),(102,131,"Same input slots"),(233,156,"How rows are found"),(389,127,"E0 per column tile")]
    for x,w,t in headers:
        box(a,x,0,w,18,t,ink,"white",True,8)
    for i,(title,how,output) in enumerate([
        ("Direct","Slot s gives row ⌊s / 2⌋","3 programs   A | B | D"),
        ("General grouping","Counts → offsets → padded IDs","1 program   A B D"),
        ("Bounded builder","Membership → scans → padded IDs","1 program   A B D"),
        ("Implicit grouping","Compare slots inside projection","Owner 0   A B D")]):
        y = 18 + 24*i
        box(a,0,y,102,24,title,peach if i==3 else mist,orange if i==3 else ink,True)
        for j,e in enumerate([0,2,0,1,2,4,0,4]):
            fill = peach if j==0 and i==3 else pale if e==0 else mist
            box(a,103+16.2*j,y+2,16.2,20,str(e),fill,ink,e==0)
        box(a,233,y,156,24,how,"#F6F8FA",ink)
        box(a,389,y,127,24,output,peach if i==3 else pale,ink,True)
    save(f,"04-strategies")


def membership():
    f,a = canvas(W,136)
    tokens = [(0,2),(0,1),(2,4),(0,4)]
    M = np.array([[int(e in t) for e in range(6)] for t in tokens])
    active = (M.sum(0)>0).astype(int)
    g = active.cumsum()-active
    grid = [["Token"]+[f"E{i}" for i in range(6)]]
    grid += [[t]+list(row) for t,row in zip("ABCD",M)]
    grid += [["Count"]+list(M.sum(0)),["Active"]+list(active),["Tile"]+
             [k if on else "–" for k,on in zip(g,active)]]
    for i,row in enumerate(grid):
        for j,val in enumerate(row):
            x,w = (0,44) if not j else (44+27*(j-1),27)
            focus = (i,j) in ((4,5),(7,5))
            marked = (1<=i<=4 and j and val==1) or (i==6 and j in [1,2,3])
            fill = ink if i==0 else peach if focus else pale if marked else mist if j==0 or i%2==0 else "#F9FAFB"
            box(a,x,i*14,w,14,str(val),fill,"white" if not i else ink,
                bool(not i or not j or focus or marked))
    arrow(a,46,82,149,82,blue)
    arrow(a,173,15,173,54,orange)
    label(a,229,25,"Earlier",7,orange)
    label(a,229,35,"rows",7,orange)
    label(a,229,60,"r = 1",8,orange,True)
    label(a,229,105,"g = 3",8,orange,True)
    label(a,104,125,"3 earlier active experts  →  tile 3",8,blue,True)
    save(f,"05-membership")


def owner():
    f,a = canvas(W,125)
    ids = [0,2,0,1,2,4,0,4]
    for i,(title,r) in enumerate([("Slot",range(8)),("Token","AABBCCDD"),
                                 ("Expert",ids),("Owner",[ids.index(x) for x in ids])]):
        box(a,0,15*i,46,15,title,ink,"white",True)
        for j,val in enumerate(r):
            fill = peach if j==0 else pale if ids[j]==0 else mist
            box(a,46+j*25.5,15*i,25.5,15,str(val),fill,ink,ids[j]==0)
    for j in [0,2,6]:
        x=58.75+25.5*j
        arrow(a,x,61,x,72,orange if j==0 else blue)
        label(a,x,78,"run" if j==0 else "exit",8,orange if j==0 else blue,True)
    box(a,3,92,70,28,"Owner 0\nA, B, D",peach,orange,True)
    arrow(a,74,106,87,106)
    box(a,88,92,72,28,"Multiply by\none E0 tile",pale,ink,True)
    arrow(a,161,106,174,106)
    box(a,175,92,73,28,"Store slots\n0, 2, 6",pale,ink,True)
    save(f,"06-owner")


def ballot():
    f,a = canvas(W,106)
    matches = [0,18,42]
    for z in range(2):
        y=41*z
        mask=sum(1<<(s%32) for s in matches if s//32==z)
        label(a,1,y+6,f"Slots {32*z}–{32*z+31}",7.8,ink,True,"left")
        label(a,249,y+6,f"0x{mask:08X}",7.8,gray,True,"right",True)
        for i in range(4):
            tok=4*z+i
            s=8*tok
            bits=f"{(mask>>(8*i))&255:08b}"
            left=62.5*i
            box(a,left,y+13,62.5,15,fill=peach if not s else pale if "1" in bits else mist)
            for k,v in enumerate(bits):
                label(a,left+8+6.6*k,y+20.5,v,8.7,gray if v=="0" else orange if not s else blue,v=="1",mono=True)
            label(a,left+31.25,y+33,f"{'ABCDEFGH'[tok]}   {s+7}…{s}",7,ink)
    label(a,125,94,"First match  0     ·     peers  18, 42     ·     rows  A, C, F",7.6,orange,True)
    save(f,"07-ballot")


def geometry():
    f,a = canvas(W,115)
    label(a,57,7,"Original   16 × 64",8.0,ink,True)
    label(a,189,7,"Transposed   64 × 8",8.0,ink,True)
    for i in range(16):
        box(a,5,17+i*4.6,105,4.6,fill=blue if i<8 else mist)
    for i in range(8):
        box(a,148+i*10.3,17,10.3,73.6,fill=blue)
        label(a,153+i*10.3,54,"ABCDEFGH"[i],7.2,"white",True)
    for y, text, bg, color in [(35, "8 live rows", blue, "white"),
                               (72, "8 inactive rows", mist, ink)]:
        a.add_patch(Rectangle((19,y-7),76,14,fc=bg,ec="none"))
        label(a,57,y,text,7.7,color,True)
    arrow(a,115,53,141,53,orange)
    label(a,57,103,"X tile × weight tile",7.5,gray)
    label(a,189,103,"Weight tile × Xᵀ tile",7.5,gray)
    save(f,"08-tiles")

def overlap():
    with gzip.open(ROOT/"implicit_grouping/results/raw/matched.json.gz","rt") as fp:
        records = json.load(fp)["rows"]
    f,a = axes(W,155,[.154,.20,.826,.74])
    x = np.arange(9)
    a.axhline(1, color=gray, ls=":", lw=1.1, label="Direct")
    for arm,desc,c,mark,size in [("tuned_grouped","Native grouped",gray,"s",5.2),
            ("tuned_builder","Builder",blue,"o",6.0),("tuned_owner","Implicit",orange,"x",3.8)]:
        ys = []
        for j in x:
            obs = [r["timing"]["samples_us"] for r in records if r["kind"]==f"overlap_{j}"]
            assert len(obs)==5
            pairs = []
            for t in obs:
                base = t["tuned_direct/graph"]["event"]
                curr = t[arm+"/graph"]["event"]
                assert len(base)==len(curr)==50
                pairs.append(median(u/v for u,v in zip(base,curr)))
            ys.append(median(pairs))
        print(arm, np.round(ys,5))
        a.plot(x,ys,marker=mark,ms=size,mfc="none",mew=.95,color=c,lw=1,label=desc)
    a.set(xlim=(-.22,8.22), xticks=x, ylim=(.955,1.58),
          xlabel="Experts shared by both tokens", ylabel="Speedup over direct (×)")
    a.legend(loc="upper left",frameon=False,fontsize=7.1,borderpad=.1)
    save(f,"09-overlap")


def distribution():
    data = rows(PARITY+"blocks.csv")
    assert len(data)==180 and all(r["Y_exact"]=="True" for r in data)
    f,a = axes(W,140,[.18,.216,.79,.73])
    for metric,title,c in [("event","GPU event",blue),("wall","Wall time",orange)]:
        x,y = [[float(r[arm+"_"+metric]) for r in data] for arm in ("A","Y")]
        ratios = np.sort(np.array(x)/np.array(y))
        print(title, "means",mean(x),mean(y),"ratio",mean(x)/mean(y),
              "minimum",min(ratios),"median",median(ratios))
        assert min(ratios)>1.05
        a.plot(np.arange(1,181),ratios,label=title,c=c,lw=1.15)
    a.axhline(1.05,c=gray,ls=":",lw=.95)
    a.set(xlim=(1,180),ylim=(1.043,1.14),xticks=[1,45,90,135,180],
          yticks=[1.05,1.07,1.09,1.11,1.13],
          xlabel="Case rank within each clock",ylabel="Stock / PhaseMoE (×)")
    a.legend(frameon=False,loc="upper left",borderpad=.05,fontsize=7.1)
    save(f,"10-distribution")


def serving():
    f = plt.figure(figsize=(FULL/72,133/72))
    metrics = [("tok_s","Generated tokens/s"), ("itl_p95_ms","P95 gap between tokens (ms)"),
               ("e2e_p95_ms","P95 request duration (ms)")]
    for i,(key,title) in enumerate(metrics):
        a = f.add_axes([.078+.33*i,.188,.24,.63])
        a.set_title(title,pad=5,weight="bold",size=7.7,color=ink)
        a.grid(axis="y",lw=.45,c=line)
        a.set_axisbelow(True)
        for batch,stage in enumerate(["serve","repeat"]):
            data = rows(PARITY+stage+"_pairs.csv",c=8,label="A_Y")
            assert len(data)==5 and len({r["rep"] for r in data})==5
            pairs = np.array([[float(r[p+key]) for p in ("left_","right_")] for r in data])
            print(stage,key,"paired delta %",100*(median(pairs[:,1]/pairs[:,0])-1))
            center = 5.9*batch
            for j,(l,r) in enumerate(pairs):
                x = center+j
                a.plot([x,x],[l,r],color="#98A8B5",lw=1,zorder=2)
                a.plot(x,l,"o",ms=4.1,c=gray,zorder=4)
                a.plot(x,r,"D",ms=3.7,c=orange,zorder=4)
        a.set(xlim=(-.65,10.55),xticks=[2,7.9],xticklabels=["Stock first","PhaseMoE first"])
        a.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=4))
        a.tick_params(labelsize=7.2)
    f.legend(handles=[mpl.lines.Line2D([],[],ls="",marker=m,color=c,ms=4,label=n)
             for m,c,n in [("o",gray,"Stock vLLM"),("D",orange,"PhaseMoE")]],
             loc="lower center", ncol=2, bbox_to_anchor=(.5,-.02), frameon=False,
             handletextpad=.1,columnspacing=1.1,fontsize=7.5,borderpad=0)
    save(f,"11-serving")


if __name__ == "__main__":
    for draw in (architecture,profile,reuse,strategies,membership,owner,
                 ballot,geometry,overlap,distribution,serving):
        draw()
