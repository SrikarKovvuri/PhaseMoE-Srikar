"""T8 BF16 research kernels. Fixed row count. No implicit change to vLLM."""
import torch
import triton
import triton.language as tl


@triton.jit
def _votes(ids, expert):
    # Every lane loads two live slots. Both ballots precede any divergent exit.
    return tl.inline_asm_elementwise(
        asm="""
        {
            .reg .b32 lane, a, b, lo, hi, first;
            .reg .b64 addr;
            .reg .pred p, q, empty;
            mov.u32 lane, %laneid;
            mul.wide.u32 addr, lane, 4;
            add.u64 addr, addr, $3;
            ld.global.u32 a, [addr];
            ld.global.u32 b, [addr+128];
            setp.eq.u32 p, a, $4;
            setp.eq.u32 q, b, $4;
            vote.sync.ballot.b32 lo, p, 0xffffffff;
            vote.sync.ballot.b32 hi, q, 0xffffffff;
            setp.eq.u32 empty, lo, 0;
            selp.b32 first, hi, lo, empty;
            brev.b32 first, first;
            clz.b32 first, first;
            @empty add.u32 first, first, 32;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
            mov.b32 $2, first;
        }
        """,
        constraints="=r,=r,=r,l,r",
        args=[ids.to(tl.uint64),expert.to(tl.uint32)],
        dtype=(tl.uint32,tl.uint32,tl.int32),is_pure=False,pack=1,
    )


@triton.jit
def _stripe(X,W,Y,P,Indices,Experts,Count,
            K:tl.constexpr,N:tl.constexpr,DOWN:tl.constexpr,
            MODE:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,
            SINGLE:tl.constexpr):
    # N x 8 accumulator, one warp MMA m16n8 along the eight token dimension.
    tl.static_assert(N % BN == 0 and K % BK == 0)
    prog=tl.program_id(0)
    task=prog//(N//BN)
    cols=(prog%(N//BN))*BN+tl.arange(0,BN)
    rows=tl.arange(0,8)
    if MODE==0:
        # Same mathematics and shapes as the implicit projection, but read
        # compact slots from a native 16-wide padded grouping descriptor.
        if task*16>=tl.load(Count):
            return
        expert=tl.load(Experts+task)
        slot=tl.load(Indices+task*16+rows)
        live=slot<64
    else:
        expert=tl.load(Experts+task)
        if MODE==1:
            lo,hi,first=_votes(Experts,expert)
            if task!=first:
                return
            # Top-8 is distinct per token. Each byte is zero or a power of two.
            if SINGLE:
                one=((lo==0) & ((hi & (hi-1))==0)) | ((hi==0) & ((lo & (lo-1))==0))
            else:
                one=False
            if one:
                slot=task+tl.zeros((8,),tl.int32)
                live=rows==task//8
            else:
                byte=(tl.where(rows<4,lo,hi)>>((rows%4)*8).to(tl.uint32))&255
                bit=tl.inline_asm_elementwise(
                    asm="{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
                    constraints="=r,r",args=[byte],dtype=tl.int32,is_pure=True,pack=1)
                slot=rows*8+bit
                live=byte!=0
        else:
            # Direct control, one slot per program.
            slot=task+tl.zeros((8,),tl.int32)
            live=rows==task//8

    # Every live slot has a verified expert in [0,256). For FC1 implicit
    # ownership slot//8 == row. The same eight activation rows are used by
    # every expert, so the FC1 activation load does not depend on the ballots.
    if DOWN:
        src=tl.where(live,slot,0)
    elif MODE==0:
        src=tl.where(live,slot//8,0)
    else:
        src=rows
    ks=tl.arange(0,BK)
    base=W+expert.to(tl.int64)*(K*N)
    acc=tl.full((BN,8),0.0,tl.float32)
    for k in range(0,K//BK):
        off=k*BK+ks
        w=tl.load(base+cols[:,None]*K+off[None,:])
        x=tl.load(X+src[:,None]*K+off[None,:])
        acc=tl.dot(w,tl.trans(x),acc=acc)
    dest=tl.where(live,slot,0)
    if DOWN:
        acc*=tl.load(P+dest)[None,:]
    tl.store(Y+dest[:,None]*N+cols[None,:],tl.trans(acc).to(tl.bfloat16),mask=live[:,None])


def linear(key,x,w,y,probs,desc,down,cfg):
    """Only for externally validated, unpadded, distinct, nonnegative K8 IDs."""
    ids,experts,count=desc
    e,n,k=w.shape
    mode={"stripe_sg":0,"stripe":1,"singleton":1,"stripe_direct":2}[key]
    if (e!=256 or (n,k) not in ([(2048,512),(3072,1024)] if down else [(1024,2048),(2048,3072)])
        or x.shape!=(64 if down else 8,k) or y.shape not in ((64,n),(8,8,n))
        or any(a.dtype!=torch.bfloat16 or not a.is_contiguous() or not a.is_cuda for a in (x,w,y))
        or torch.version.hip or any(a.device != x.device for a in (w,y,experts,count))
        or any(a.dtype!=torch.int32 or not a.is_contiguous() for a in (experts,count))
        or experts.numel()!=64 or count.numel()!=1
        or (ids is not None and (ids.device!=x.device or ids.dtype!=torch.int32
                                  or not ids.is_contiguous() or ids.numel()!=1024))
        or (mode==0)!=(ids is not None) or cfg["BLOCK_SIZE_M"]!=16
        or down and (probs.device!=x.device or probs.dtype!=torch.float32 or probs.shape!=(8,8) or not probs.is_contiguous())):
        raise ValueError("T8-only kernel contract violation")
    bn,bk=cfg["BLOCK_SIZE_N"],cfg["BLOCK_SIZE_K"]
    if bn not in (32,64,128) or bk not in (64,128) or n%bn or k%bk:
        raise ValueError("Unsupported tile")
    return _stripe[(64*(n//bn),)](x,w,y,probs,ids,experts,count,k,n,down,mode,bn,bk,
            key=="singleton",num_warps=cfg["num_warps"],num_stages=cfg["num_stages"])

