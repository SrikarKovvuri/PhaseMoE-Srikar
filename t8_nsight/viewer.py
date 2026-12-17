"""Make a standalone viewer with no external scripts or network access."""
import json
from plot import measurements, COLORS, NAMES, OUT


def dataset():
    captures, symbols = {}, {}
    for key in ("cupti","east"):
        _,times,panels = measurements(key)
        for (mode,count,arm),group in panels.items():
            for w in group:
                for n in w["nodes"]:
                    n["name"] = symbols.setdefault(n["name"], len(symbols))
            captures[f"{key}/{mode}/{count}/{arm}"] = group
    return dict(nodes=captures,symbols=list(symbols),colors=COLORS,names=NAMES,
                times={"/".join(map(str,k)):t for k,t in times.items()})


HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>PhaseMoE · GPU replay explorer</title>
<style>
*{box-sizing:border-box}body{background:#f1f5f8;color:#132e44;font:15px/1.45 system-ui;margin:0}
main{max-width:1150px;margin:auto;padding:28px 4%}header{font-weight:700;letter-spacing:.1em;font-size:12px;color:#116c6c}
h1{font-size:clamp(24px,4vw,36px);letter-spacing:-.04em;margin:.3em 0}p{margin:6px 0;color:#435e70}
nav{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;font-weight:600;flex-grow:1}
select{background:white;padding:10px;border-radius:6px;border:1px solid #b5cad6;color:#122b44;font:14px system-ui}
article{border:1px solid #d5e1e9;border-radius:12px;background:white;margin:14px 0;padding:20px}
section{display:flex;flex-wrap:wrap;gap:12px;margin:8px 0}section>div{flex:1;min-width:140px}
b{display:block;font-size:24px;letter-spacing:-.04em;font-variant-numeric:tabular-nums}
h2{font-size:17px;margin:0 0 4px}h3{margin:16px 0 6px;font-size:15px}
small{color:#536d7c;font-size:13px}h3 span{float:right;font-weight:500}
.row{display:grid;grid-template-columns:145px 1fr 75px;align-items:center;gap:10px;font-size:13px;cursor:pointer}
.row:hover,.row:focus{background:#edf5fc;outline:1px solid #336799}.rail{height:23px;position:relative;background:linear-gradient(to right,#e8eff3 1px,transparent 1px) 0 0/20%}
.bar{position:absolute;top:3px;height:17px;min-width:2px;border-radius:2px}
.num{text-align:right;font-variant-numeric:tabular-nums}.axis{display:flex;justify-content:space-between;font-size:11px;color:#577183;margin:0 85px 0 155px}
aside{margin:18px 0 0;background:#f1f6fa;border-radius:6px;padding:12px;color:#294156}
code{font:12px/1.4 monospace;overflow-wrap:anywhere;display:block;margin-top:4px;max-height:70px;overflow:auto}
@media(max-width:640px){article{padding:12px}.row{grid-template-columns:90px 1fr 55px;font-size:11px}
.axis{margin:0 65px 0 100px}h3 span{display:block;float:none}select{font-size:13px}}
</style><main>
<header>PHASEMOE &nbsp; / &nbsp; H100 &nbsp; / &nbsp; QWEN3.5-35B-A3B</header>
<h1>Where the GPU time went</h1>
<p>Layer 0 · 8 decode tokens · 64 assignments · BF16. Compare two executions of the same input.</p>
<nav>
<label>Distinct experts<select id="count"><option>62</option><option>54</option><option>19</option></select></label>
<label>Scope<select id="mode"><option value="routed">Routed experts</option><option value="full">Complete MoE block</option></select></label>
<label>Compare PhaseMoE against<select id="base">
<option value="A">FlashInfer · original tactic</option><option value="G">FlashInfer · fresh tuning</option>
<option value="D">PhaseMoE · grouping off</option><option value="M">Stock · free map</option>
<option value="C">Stock · new reduction</option><option value="B">Stock · both changes</option>
<option value="A2">FlashInfer · repeat</option></select></label>
</nav>
<article><h2>Latency without profilers</h2><small>CUDA event medians from 71 shuffled rounds. Positive savings favor PhaseMoE.</small>
<section><div>Comparison<b id="ref"></b></div><div>PhaseMoE<b id="y"></b></div><div>Saved<b id="diff"></b></div><div>Speedup<b id="speed"></b></div></section>
<p id="note"></p></article>
<article><h2>Recorded GPU launches</h2>
<p>Every row is a CUPTI kernel. Inspect a row for its start, end and launch dimensions. Overlapping lifetimes can include waiting.</p>
<nav><label>Profiler capture<select id="cap"><option value="cupti">First · CUPTI</option><option value="east">Second · CUPTI with Nsight NVTX tags</option></select></label>
<label>Replay<select id="rep"><option value="-1">Median span for each path</option></select></label></nav>
<div id="chart"></div><aside id="details" aria-live="polite">Select a row to see its kernel.</aside>
</article><p>Each graph starts at zero on a shared µs scale. Labels on the right give individual kernel durations. The span runs from first start to last finish. Timing under instrumentation can differ from the 71-round benchmark.</p>
</main><script>
const data=__VALUES__;
const el=id=>document.getElementById(id), val=id=>el(id).value, us=n=>n.toFixed(3)+' µs';
for(let i=0;i<9;i++)el('rep').add(new Option('Replay '+(i+1),i));
const notes={A:'FlashInfer grouped experts with its original SM90 tactic.',A2:'Second graph of the same stock implementation.',G:'Same stock backend with a freshly tuned tactic.',D:'Same projection tile and reduction. Every assignment runs independently, even when multiple tokens chose the same expert.',M:'Stock reuses a precomputed map for the unchanged routes. This is a diagnostic control.',C:'Stock projections with the PhaseMoE weighted sum.',B:'Stock projections with a free route map and the PhaseMoE weighted sum.'};
function add(tag,parent,text='',cls=''){const x=document.createElement(tag);x.className=cls;x.textContent=text;parent.append(x);return x}
function draw(){
 const prefix=val('mode')+'/'+val('count')+'/',arm=val('base'),a=data.times[prefix+arm],b=data.times[prefix+'Y'];
 el('ref').textContent=us(a);el('y').textContent=us(b);el('speed').textContent=(a/b).toFixed(3)+'×';
 el('diff').textContent=(a>b?'+':'')+us(a-b);el('diff').style.color=a>b?'#107362':'#a94d0c';
 el('note').textContent=notes[arm]+' '+(64-Number(val('count')))+' of the 64 assignments repeat an expert.';
 const chart=el('chart');chart.replaceChildren();el('details').textContent='Select a row to see its kernel.';
 const panels=[arm,'Y'].map(k=>{const list=data.nodes[val('cap')+'/'+prefix+k];return val('rep')==='-1'?list[0]:list.find(w=>w.rep===Number(val('rep')))});
 const max=10*Math.ceil(Math.max(...panels.map(w=>w.span))/10);
 panels.forEach((w,i)=>{
  const head=add('h3',chart,i?'PhaseMoE':el('base').selectedOptions[0].text);
  add('span',head,'Replay '+(w.rep+1)+' · span '+us(w.span));
  const axis=add('div',chart,'','axis');
  for(let j=0;j<=5;j++)add('span',axis,String(max*j/5));
  for(const n of w.nodes){
   const row=add('div',chart,'','row');row.tabIndex=0;
   add('div',row,data.names[n.stage]);
   const bar=add('div',add('div',row,'','rail'),'','bar');
   bar.style.left=100*n.start/max+'%';bar.style.width=100*n.duration/max+'%';bar.style.background=data.colors[n.stage];
   add('div',row,n.duration.toFixed(3),'num');
   row.onclick=row.onfocus=row.onmouseenter=()=>{
    const out=el('details');out.textContent=us(n.start)+' to '+us(n.start+n.duration)+' · stream '+n.stream+' · grid '+n.grid.join('×')+' · block '+n.block.join('×');
    add('code',out,data.symbols[n.name]);
   };
  }
 });
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw();
</script></html>"""


if __name__ == "__main__":
    packed = json.dumps(dataset(),separators=(",",":")).replace("<",r"\u003c")
    (OUT/"explore.html").write_text(HTML.replace("__VALUES__",packed),encoding="utf-8")
