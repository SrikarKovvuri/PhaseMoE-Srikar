"""Counterfactual. Same packed FP32 activation and output slots as f7.
Every assignment executes independently, including duplicate expert work.
"""
import triton
import triton.language as tl
from t8_parity.fused import _activation


@triton.jit
def _direct(X,W,Y,Ids, DOWN:tl.constexpr, BK:tl.constexpr,
            ROWS:tl.constexpr, ACT:tl.constexpr):
    # Launch on every possible slot; one program per slot and output tile.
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
    r = tl.arange(0,8)
    live = r == task // 8
    dest = tl.where(live,task,0)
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
