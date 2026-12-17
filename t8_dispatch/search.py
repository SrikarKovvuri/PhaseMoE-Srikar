"""Local BF16 T8 search and frozen evaluation. From the repository root."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import median

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"execution_study"))
import bench as b
import ops
from kernel import linear

# Use a common search budget including the best previous tiles and smaller N tiles.
TILES=[(64,64,4,3),(64,128,4,3),(128,64,8,3),(128,128,4,3),
       (64,64,2,3),(64,128,2,3),(32,128,2,3),(128,64,4,4)]
METHODS=("direct","native","builder","sg","implicit","ballot","stripe_direct","stripe_sg","stripe","singleton")


def tile(i):
    n,k,w,s=TILES[i]
    return dict(BLOCK_SIZE_M=16,BLOCK_SIZE_N=n,BLOCK_SIZE_K=k,GROUP_SIZE_M=1,num_warps=w,num_stages=s)


def graph(bank,key,i):
    c=tile(i)
    alt=key.startswith("stripe") or key=="singleton"
    prep={"stripe_sg":"sg","stripe":"direct","singleton":"direct","stripe_direct":"direct"}.get(key,key)
    def run():
        # Retain the ordinary scalar fill in all direct paths, including the challengers.
        desc=b.prepare(prep,bank.ids,c,bank.e)
        def fc(x,w,y,down):
            if alt:linear(key,x,w,y,bank.w,desc,down,c)
            else:
                fn=ops.owner(8) if key=="implicit" else ops.ballot() if key=="ballot" else ops.ops().invoke_fused_moe_triton_kernel
                ops.invoke(fn,x,w,y,bank.w,desc,down,1 if down else 8,c)
        fc(bank.x,bank.w1,bank.up,False)
        b._act[(64*bank.i//256,)](bank.up,bank.mid,bank.i)
        fc(bank.mid,bank.w2,bank.down,True)
        torch.sum(bank.down,dim=1,out=bank.y)
        return desc
    return b.captured(run)


def cases(smoke):
    yield "development",b.synth(256,8,1,999137)
    yield "unique",b.synth(256,8,0,91265)
    yield "same",b.synth(256,8,8,931387)
    if smoke:return
    # Early, mid, and late routes. Four request groups, no tuning on these.
    for row in map(json.loads,b.BANK.read_text().splitlines()):
        if row["split"]=="unseen" and row["step"] in (1,64,128) and row["layer"] in (9,29):
            yield f'g{row["group"]}_l{row["layer"]}_s{row["step"]}',row["ids"]


def run(out,smoke):
    rng=random.Random(8192)
    b.native()
    bank=b.Bank(256,2048,512)
    bank.buffers(8)
    def save(**kw):
        out.write(json.dumps(kw,allow_nan=False)+"\n")
        out.flush()
    save(kind="start",device=torch.cuda.get_device_name(),torch=str(torch.__version__),tiles=TILES,
         bank=hashlib.sha256(b.BANK.read_bytes()).hexdigest(),smoke=smoke)
    for index,(name,ids) in enumerate(cases(smoke)):
        bank.load(ids,800700+index)
        ref=bank.reference()
        if index==0:
            graphs={f"{key}/{i}":graph(bank,key,i) for key in METHODS for i in range(1 if smoke else len(TILES))}
        errors={}
        exact={}
        for tag,g in graphs.items():
            errors[tag]=bank.validate(g,ref,ids,0)
            values=[z.clone() for z in [bank.up,bank.down,bank.y]]
            if tag==next(iter(graphs)):base=values
            exact[tag]=[torch.equal(x,y) for x,y in zip(values,base)]
        t=b.measure({k:v[0] for k,v in graphs.items()},3 if smoke else (9 if index==0 else 13),rng,prime=0.12)
        scores={k:median(r[k][0] for r in t) for k in graphs}
        save(kind="sample",name=name,ids=ids,seed=800700+index,errors=errors,exact=exact,
             samples=t,telemetry=b.telemetry())
        if index==0:
            best={k:min((s for s in scores if s.split('/')[0]==k),key=scores.get) for k in METHODS}
            save(kind="frozen",selected=best)
            print(best,flush=True)
            graphs={k:v for k,v in graphs.items() if k in best.values() or k.endswith('/0')}
        print(name,[(k,round(scores[k],2)) for k in best.values()],flush=True)
    save(kind="complete")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    with args.out.open("x") as out,torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):
        run(out,args.smoke)

