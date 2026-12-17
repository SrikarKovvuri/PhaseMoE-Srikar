/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
// Modified for PhaseMoE. Original kernel lines 50-129 unchanged.
// Pinned SGLang 76115e58bc1e0309133714fce838d078b4d93f0d.
// NVRTC preamble specializes warp.cuh's forward scan for int32, warp width 32,
// and removes unused TVM, host code and nonselected compile-time branches.
using int32_t = int;
using uint32_t = unsigned int;
#define CEILDIV(x, y) (((x) + (y) - 1) / (y))
namespace device::warp {
inline constexpr uint32_t kFullMask = 0xffffffffu;
__device__ __forceinline__ int inclusive_sum(int val, uint32_t lane_id, uint32_t active_mask) {
#pragma unroll
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
      const auto n = __shfl_up_sync(active_mask, val, offset, 32);
      if (lane_id >= offset) val = val + n;
    }
    return val;
}
}
// False kMapInvalidExpertsToSentinel means this overload is never instantiated.
template <typename T> __device__ int sentinel_expert_bucket(T, int);
// One lane per assignment and one per bucket (including -1). Keep each
// assignment's histogram rank in a register until its bucket offset is known.
template <typename scalar_t, bool kWriteInactivePrefixCount, bool kMapInvalidExpertsToSentinel, bool kPadExpertIds>
__global__ void moe_align_single_cta_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t numel,
    int32_t num_buckets,
    int32_t block_size,
    uint32_t sorted_capacity,
    uint32_t expert_capacity,
    bool pad_sorted_token_ids,
    bool ignore_invalid_expert) {
  extern __shared__ int32_t buckets[];
  int32_t* warp_sums = buckets + blockDim.x;
  const int tid = threadIdx.x;
  const unsigned mask = __ballot_sync(device::warp::kFullMask, true);
  const scalar_t expert = tid < numel ? topk_ids[tid] : scalar_t{};
  buckets[tid] = 0;
  __syncthreads();

  int bucket = -1, rank = 0;
  if (tid < numel && (!ignore_invalid_expert || expert >= 0)) {
    if constexpr (kMapInvalidExpertsToSentinel) {
      bucket = sentinel_expert_bucket(expert, num_buckets);
    } else {
      bucket = static_cast<int32_t>(expert) + 1;
    }
    rank = atomicAdd(&buckets[bucket], 1);
  }
  if (pad_sorted_token_ids) {
    for (uint32_t i = tid; i < sorted_capacity; i += blockDim.x) {
      sorted_token_ids[i] = numel;
    }
  }
  __syncthreads();

  // Scanning block counts gives both the expert-map index and the token offset.
  const uint32_t count = buckets[tid];
  const uint32_t divisor = block_size;
  const int blocks = (count + divisor - 1) / divisor;
  const int lane = tid % warpSize;
  const int warp = tid / warpSize;
  const int num_warps = CEILDIV(blockDim.x, warpSize);
  const int inclusive = device::warp::inclusive_sum(blocks, lane, mask);
  if (lane == warpSize - 1 || tid == blockDim.x - 1) warp_sums[warp] = inclusive;
  __syncthreads();

  // Warp zero scans the warp totals, including the last partial warp.
  if (warp == 0) {
    const int sum = lane < num_warps ? warp_sums[lane] : 0;
    const int prefix = device::warp::inclusive_sum(sum, lane, mask);
    if (lane < num_warps) warp_sums[lane] = prefix;
  }
  __syncthreads();
  const int first = (warp == 0 ? 0 : warp_sums[warp - 1]) + inclusive - blocks;
  const int total = warp_sums[num_warps - 1];
  buckets[tid] = first * block_size;
  if (tid == 0) {
    if constexpr (kWriteInactivePrefixCount) {
      *reinterpret_cast<int2*>(total_tokens_post_pad) = make_int2(total * block_size, blocks);
    } else {
      *total_tokens_post_pad = total * block_size;
    }
  }
  for (int i = 0; i < blocks; ++i) {
    expert_ids[first + i] = tid - 1;
  }
  if constexpr (kPadExpertIds) {
    for (uint32_t i = total + tid; i < expert_capacity; i += blockDim.x) {
      expert_ids[i] = -1;
    }
  }
  __syncthreads();
  if (bucket >= 0) {
    sorted_token_ids[buckets[bucket] + rank] = tid;
  }
}
