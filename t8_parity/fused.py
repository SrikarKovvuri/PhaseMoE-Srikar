"""Packed BF16 T8. Fuse first projection with FP32 SwiGLU, then reduce in slot order."""
import torch
import triton
import triton.language as tl
from t8_dispatch.kernel import _votes


@triton.jit
def _activation(g, u, ACT: tl.constexpr):
    # Numerical probes differ only in their FP32 sigmoid evaluation.
    if ACT == 0:
        denom = 1.0 + tl.exp(-g)
        inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;",constraints="=f,f",
            args=[denom],dtype=tl.float32,is_pure=True,pack=1)
        return (g * inv) * u
    elif ACT == 1:
        return (g / (1.0 + tl.exp(-g))) * u
    elif ACT == 2:
        th = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;",constraints="=f,f",
            args=[g*0.5],dtype=tl.float32,is_pure=True,pack=1)
        return (g * (0.5 * th + 0.5)) * u
    else:
        return tl.div_rn(g, 1.0 + tl.exp(-g)) * u


@triton.jit
def _expert(X,W,Y,Ids, DOWN:tl.constexpr, BK:tl.constexpr,
            ROWS:tl.constexpr, ACT:tl.constexpr):
    # Launch on every possible slot; exactly one owner per live expert.
    pid = tl.program_id(0)
    tiles:tl.constexpr = 32 if DOWN else 16
    K:tl.constexpr = 512 if DOWN else 2048
    N:tl.constexpr = 2048 if DOWN else 1024
    width:tl.constexpr = 64 if DOWN else 32
    stride:tl.constexpr = 2048 if DOWN else 512
    task = pid // tiles
    tile = pid % tiles
    dest_col = tile * width + tl.arange(0,width)
    e = tl.load(Ids + task)
    if (e < 0) | (e >= 256):
        tl.store(Y + task*stride + dest_col, tl.full((width,),0.,tl.bfloat16))
        return
    lo, hi, first = _votes(Ids,e)
    if task != first:
        return
    r = tl.arange(0,8)
    byte = (tl.where(r<4,lo,hi) >> ((r%4)*8).to(tl.uint32)) & 255
    index = tl.inline_asm_elementwise(
        asm="{ .reg .b32 b; brev.b32 b, $1; clz.b32 $0, b; }",
        constraints="=r,r",args=[byte],dtype=tl.int32,is_pure=True,pack=1)
    live = byte != 0
    dest = tl.where(live,r*8 + index,0)
    src = dest if DOWN else r
    j = tl.arange(0,64)
    if DOWN or ROWS == 32:
        physical = j
    else:
        # Each group of 2*ROWS loads matched up/gate rows from [up32|gate32].
        physical = (j//(2*ROWS))*ROWS + j%ROWS + ((j//ROWS)%2)*32
    weights = W + e.to(tl.int64)*(K*N)
    cols = tile*64 + physical
    ks = tl.arange(0,BK)
    acc = tl.full((64,8),0.,tl.float32)
    for k in range(0,K//BK):
        ix = k*BK+ks
        w = tl.load(weights + cols[:,None]*K + ix[None,:])
        x = tl.load(X + src[:,None]*K + ix[None,:])
        acc = tl.dot(w,tl.trans(x),acc=acc)
    if DOWN:
        result = acc
    else:
        pair = tl.reshape(acc,(32//ROWS,2,ROWS,8))
        up, gate = tl.split(tl.permute(pair,(0,2,3,1)))
        result = tl.reshape(_activation(gate,up,ACT),(32,8))
    tl.store(Y + dest[:,None]*stride + dest_col[None,:],
             tl.trans(result).to(tl.bfloat16), mask=live[:,None])


@triton.jit
def _combine(X, P, Ids, Out, BN:tl.constexpr):
    task = tl.program_id(0)
    tok = task//(2048//BN)
    col = task%(2048//BN)*BN + tl.arange(0,BN)
    total = tl.full((BN,),0.,tl.float32)
    for i in tl.static_range(8):
        slot = tok*8+i
        expert = tl.load(Ids+slot)
        weight = tl.where((expert >= 0) & (expert < 256),tl.load(P+slot),0.)
        value = tl.load(X+slot*2048+col).to(tl.float32)
        total = tl.fma(weight,value,total)
    tl.store(Out+tok*2048+col,total.to(tl.bfloat16))


def project(x,w,out,ids,down,rows=8,act=0,bk=128,stages=4):
    if rows not in (1,8,16,32) or act not in (0,1,2,3) or bk not in (64,128) or stages not in (2,3,4):
        raise ValueError("Unsupported tile or operation")
    if (ids.shape!=(8,8) or ids.dtype!=torch.int32
            or x.shape!=((64,512) if down else (8,2048))
            or w.shape!=((256,2048,512) if down else (256,1024,2048))
            or out.shape!=((64,2048) if down else (64,512))
            or not all(a.dtype==torch.bfloat16 for a in (x,w,out))
            or not x.is_cuda or any(a.device!=x.device or not a.is_contiguous() for a in (x,w,out,ids))):
        raise ValueError("Unsupported projection arguments")
    return _expert[(64*(32 if down else 16),)](
        x,w,out,ids,down,bk,32 if down else rows,0 if down else act,
        num_warps=4,num_stages=stages)


def combine(down,p,ids,out,method):
    if method=="native":
        from flashinfer.fused_moe.cute_dsl.moe_utils import moe_unpermute
        # Expanded rows are already in assignment order. The index tensor
        # participates only in the negative-slot mask in this specialization.
        moe_unpermute(permuted_input=down,output=out,
            expanded_idx_to_permuted_idx=ids,topk_scales=p,num_tokens=8,top_k=8,
            enable_pdl=False,input_is_expanded=True)
    elif method=="fma":
        _combine[(128,)](down,p,ids,out,128,num_warps=1)
    else:
        raise ValueError(method)


def execute(x,w1,w2,p,ids,out,config):
    """Worker guard enforces the unquantized, unsharded FusedTopKRouter contract."""
    rows,act,reduction,bk,stages = config
    if p.shape!=(8,8) or p.dtype!=torch.float32 or out.shape!=(8,2048) or out.dtype!=torch.bfloat16:
        raise ValueError("Unexpected router or output form")
    if any(t.device!=x.device or not t.is_contiguous() for t in (p,out)):
        raise ValueError("Layout mismatch")
    mid=x.new_empty((64,512))
    down=x.new_empty((64,2048))
    fc1=project(x,w1,mid,ids,False,rows,act,bk,stages)
    fc2=project(mid,w2,down,ids,True)
    combine(down,p,ids,out,reduction)
    return fc1,fc2

