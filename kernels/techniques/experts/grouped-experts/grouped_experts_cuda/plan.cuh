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
    }
    if(t == P - 1) *items.count = index + 1;
}

// The threads a one-block plan of `routes` routes takes (a power of two, at least a warp).
inline int plan_threads(int routes) {
    int threads = 32;
    while(threads < routes) threads <<= 1;
    return threads;
}

}  // namespace crit::techniques::grouped_experts
