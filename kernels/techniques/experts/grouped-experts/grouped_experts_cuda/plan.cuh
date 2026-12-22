// The one-block plan of a call's routes (grouped_experts.h, enqueue_plan): grouped_experts.cu's plan kernel runs it
// alone, and a launch that plans beside other work of its own (mma_experts.cu's plan_fp4_inputs and plan_fp8_inputs:
// the routes' operands, which need each route's expert and not its item) runs it as its first block.
#pragma once
#include "grouped_experts.h"
#include "crit_kcore/reduce.cuh"

namespace crit::techniques::grouped_experts {

// A one-block plan's ids: [routes] int64 or int32, each expert's slot (null: expert e in slot e).
struct Plan {
    const long long* ids64 = nullptr;
    const int* ids32 = nullptr;
    int routes = 0, experts = 0;
    const int* slots = nullptr;
    Items items;
};

// Route r's slot, or -1 for a route the plan leaves out (no expert, one past `experts`, or a negative slot).
__device__ __forceinline__ int route_slot(const Plan& p, int r) {
    const long long e = p.ids64 ? p.ids64[r] : static_cast<long long>(p.ids32[r]);
    if(e < 0 || e >= p.experts) return -1;
    return p.slots ? p.slots[e] : static_cast<int>(e);
}

// The routes sorted by (expert, route) by a bitonic sort of blockDim.x keys (a power of two >= routes) in dynamic
// shared memory (blockDim.x words), then cut into items of `width`. Every thread of the block calls it.
__device__ __forceinline__ void plan_block(const Plan& p) {
    extern __shared__ unsigned keys[];
    __shared__ int buffer[32];
    const Items& items = p.items;
    const int t = threadIdx.x, P = blockDim.x;
    unsigned key = 0xFFFFFFFFu;
    if(t < p.routes) {
        const long long e = p.ids64 ? p.ids64[t] : static_cast<long long>(p.ids32[t]);
        int s = -1;
        if(e >= 0 && e < p.experts) s = p.slots ? p.slots[e] : static_cast<int>(e);
        key = s >= 0 ? (static_cast<unsigned>(e) << 10) | static_cast<unsigned>(t) : 0xFFFFFC00u | static_cast<unsigned>(t);
    }
    keys[t] = key;
    for(int i = t; i < items.capacity * items.width; i += P) items.routes[i] = -1;
    __syncthreads();
    for(int size = 2; size <= P; size <<= 1)
        for(int stride = size >> 1; stride > 0; stride >>= 1) {
            const int j = t ^ stride;
            if(j > t) {
                const unsigned a = keys[t], b = keys[j];
                if((a > b) == ((t & size) == 0)) {
                    keys[t] = b;
                    keys[j] = a;
                }
            }
            __syncthreads();
        }
    const unsigned k = keys[t];
    const bool valid = t < p.routes && k < 0xFFFFFC00u;
    const bool first = valid && (t == 0 || (keys[t - 1] >> 10) != (k >> 10));
    const int start = crit::kcore::block_scan<true>(first ? t : 0, buffer);
    const int rank = t - start;
    const int flag = valid && rank % items.width == 0;
    const int index = crit::kcore::block_scan<false>(flag, buffer) - 1;
    if(valid) {
        items.routes[index * items.width + rank % items.width] = static_cast<int>(k & 1023u);
        if(flag) items.slot[index] = p.slots ? p.slots[k >> 10] : static_cast<int>(k >> 10);
        if(items.first) {
            if(flag) items.first[index] = t;
            if(t == P - 1 || keys[t + 1] >= 0xFFFFFC00u) items.first[index + 1] = t + 1;
        }
    }
    if(t == P - 1) *items.count = index + 1;
}

// The larger plan, a stable counting sort in three launches: `counts` [blocks][experts], then [experts]. Launch one counts
// each block of kCountRoutes routes' routes by expert (and clears the items' routes).
__device__ __forceinline__ int route_expert(const Plan& p, int r) {
    return r < p.routes && route_slot(p, r) >= 0 ? static_cast<int>(p.ids64 ? p.ids64[r] : p.ids32[r]) : -1;
}

__device__ __forceinline__ void count_routes(const Plan& p, int* counts) {
    extern __shared__ int held[];   // [experts]
    const int t = threadIdx.x, P = blockDim.x;
    for(int e = t; e < p.experts; e += P) held[e] = 0;
    const int cells = p.items.capacity * p.items.width;
    for(int i = blockIdx.x * P + t; i < cells; i += gridDim.x * P) p.items.routes[i] = -1;
    __syncthreads();
    const int e = route_expert(p, blockIdx.x * P + t);
    if(e >= 0) atomicAdd(&held[e], 1);
    __syncthreads();
    for(int i = t; i < p.experts; i += P) counts[static_cast<long long>(blockIdx.x) * p.experts + i] = held[i];
}

// Launch two, one block of a thread an expert: the counts become each block's first position among its expert's routes,
// the last row each expert's first item; the items' slots, their count and (items of kWideRoutes) first rows.
__device__ __forceinline__ void place_items(const Plan& p, int blocks, int* counts) {
    __shared__ int buffer[32];
    const Items& items = p.items;
    const int e = threadIdx.x;
    int n = 0;
    if(e < p.experts)
        for(int b = 0; b < blocks; b += 8) {
            int held[8];   // read together: the loads overlap
#pragma unroll
            for(int i = 0; i < 8; ++i) held[i] = b + i < blocks ? counts[static_cast<long long>(b + i) * p.experts + e] : 0;
#pragma unroll
            for(int i = 0; i < 8; ++i) {
                if(b + i < blocks) counts[static_cast<long long>(b + i) * p.experts + e] = n;
                n += held[i];
            }
        }
    const int own = (n + items.width - 1) / items.width;
    const int item_end = crit::kcore::block_scan<false>(own, buffer), item = item_end - own;
    const int end = crit::kcore::block_scan<false>(n, buffer), start = end - n;
    if(e < p.experts) counts[static_cast<long long>(blocks) * p.experts + e] = item;
    for(int u = 0; u < own; ++u) {
        items.slot[item + u] = p.slots ? p.slots[e] : e;
        if(items.first) items.first[item + u] = start + u * items.width;
    }
    if(e == static_cast<int>(blockDim.x) - 1) {
        *items.count = item_end;
        if(items.first) items.first[item_end] = end;
    }
}

// Launch three, launch one's blocks: each route at its position, its block's first plus its expert's routes before it here.
__device__ __forceinline__ void place_routes(const Plan& p, int blocks, const int* counts) {
    extern __shared__ __align__(16) int held[];   // [kCountRoutes]
    const int t = threadIdx.x, r = blockIdx.x * blockDim.x + t, e = route_expert(p, r);
    held[t] = e;
    __syncthreads();
    if(e < 0) return;
    int rank = 0;
    for(int i = 0; i < t; i += 4) {
        const int4 k = *reinterpret_cast<const int4*>(held + i);
        rank += (k.x == e) + (i + 1 < t && k.y == e) + (i + 2 < t && k.z == e) + (i + 3 < t && k.w == e);
    }
    const int at = counts[static_cast<long long>(blockIdx.x) * p.experts + e] + rank;
    p.items.routes[counts[static_cast<long long>(blocks) * p.experts + e] * p.items.width + at] = r;
}

// The threads a one-block plan of `routes` routes takes (a power of two, at least a warp).
inline int plan_threads(int routes) {
    int threads = 32;
    while(threads < routes) threads <<= 1;
    return threads;
}

}  // namespace crit::techniques::grouped_experts
