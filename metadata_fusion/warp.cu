extern "C" __global__ void pack_warp(
    const ID_TYPE* ids, long long* order, long long* inverse, long long* counts,
    long long* offsets, long long* ends, int assignments, int block_m) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int warp_prefix[WARPS][64];
    __shared__ int count[64];
    __shared__ int base[64];
    for (int j = tid; j < WARPS * 64; j += WARPS * 32) {
        warp_prefix[j / 64][j % 64] = 0;
    }
    __syncthreads();
    const bool live = tid < assignments;
    const int expert = live ? static_cast<int>(ids[tid]) : 0;
    const unsigned active = __ballot_sync(0xffffffffu, live);
    int local_rank = 0;
    if (live) {
        const unsigned peers = __match_any_sync(active, expert);
        local_rank = __popc(peers & ((1u << lane) - 1u));
        if (local_rank == 0) warp_prefix[warp][expert] = __popc(peers);
    }
    __syncthreads();
    for (int e = tid; e < 64; e += WARPS * 32) {
        int sum = 0;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            int n = warp_prefix[w][e];
            warp_prefix[w][e] = sum;
            sum += n;
        }
        count[e] = sum;
        counts[e] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        const int low_count = count[lane], high_count = count[lane + 32];
        int low = low_count, high = high_count;
        int low_tiles = (low + block_m - 1) / block_m;
        int high_tiles = (high + block_m - 1) / block_m;
        #pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int a = __shfl_up_sync(0xffffffffu, low, d);
            int b = __shfl_up_sync(0xffffffffu, high, d);
            int c = __shfl_up_sync(0xffffffffu, low_tiles, d);
            int f = __shfl_up_sync(0xffffffffu, high_tiles, d);
            if (lane >= d) {low += a; high += b; low_tiles += c; high_tiles += f;}
        }
        high += __shfl_sync(0xffffffffu, low, 31);
        high_tiles += __shfl_sync(0xffffffffu, low_tiles, 31);
        offsets[lane] = base[lane] = low - low_count;
        offsets[lane + 32] = base[lane + 32] = high - high_count;
        ends[lane] = low_tiles;
        ends[lane + 32] = high_tiles;
        if (lane == 0) offsets[64] = assignments;
    }
    __syncthreads();
    if (live) {
        int index = base[expert] + warp_prefix[warp][expert] + local_rank;
        inverse[tid] = index;
        order[index] = tid;
    }
}
