// Top-k expert routing of one token row in one warp: topk-routing's route kernel (a warp a row) and grouped-experts'
// one-launch layer (each block routes its call's rows itself, no route launch before it) run this one routine, so the
// two give the same ids and weights bit for bit.
//
// Each lane holds the logits of experts lane, lane + 32, ... (PER of them: experts <= 32 * PER); the scores, the
// selection by repeated warp argmax (the larger key, then the lower id; kc::order_key ranks NaN below every number,
// -inf included, and the lanes past the experts below NaN) and the weights stay in registers. A row costs one read of
// its logits and one write of its picks.
#pragma once
#include "crit_kcore/reduce.cuh"

#include <climits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace crit::kcore {

struct RouteRule {
    int softmax = 1;            // 1 softmax, 0 sigmoid
    int before = 0;             // score every expert before selection (else score the selected logits)
    int renormalize = 0;        // divide by max(sum + epsilon, floor)
    float epsilon = 0.0f, floor = 0.0f, scaling = 1.0f;
    int logits = 0;             // the logits' dtype: 0 FP32, 1 BF16, 2 FP16 (read as FP32 values)
    int round = 0;              // the weights rounded to a dtype and back before they are stored: 0 none, 1 BF16, 2 FP16
};

constexpr int kRouteMaxExperts = 1024, kRouteMaxTop = 32;

__device__ __forceinline__ float route_logit(const void* __restrict__ row, int e, int dtype) {
    if(dtype == 1) return __bfloat162float(static_cast<const __nv_bfloat16*>(row)[e]);
    if(dtype == 2) return __half2float(static_cast<const __half*>(row)[e]);
    return static_cast<const float*>(row)[e];
}

// Row `row` of logits [rows][ld] (rule.logits' dtype), bias [experts] FP32 or null -> ids[row * top + k] (selection
// order) and weights[row * top + k] FP32 (NaN stored as 0), k < top <= 32, experts <= 32 * PER. Every lane of the warp
// calls it; ids and weights may be global or shared memory.
template <int PER>
__device__ __forceinline__ void route_row(const void* __restrict__ logits, int ld, int row, int experts, int top,
                                          const float* __restrict__ bias, const RouteRule& rule, long long* ids,
                                          float* weights) {
    const int lane = threadIdx.x & 31;
    const void* l = static_cast<const char*>(logits) + static_cast<long long>(row) * ld * (rule.logits ? 2 : 4);
    float x[PER], score[PER];
    int choice[PER];
#pragma unroll
    for(int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        x[i] = e < experts ? route_logit(l, e, rule.logits) : -CUDART_INF_F;
    }
    if(rule.before && rule.softmax) {   // a NaN anywhere in the row makes every score NaN, as a softmax does
        float m = -CUDART_INF_F;
#pragma unroll
        for(int i = 0; i < PER; ++i) m = fmaxf(m, x[i]);
        m = warp_max(m);
        float s = 0.0f;
#pragma unroll
        for(int i = 0; i < PER; ++i) {
            score[i] = lane + 32 * i < experts ? expf(x[i] - m) : 0.0f;
            s += score[i];
        }
        s = warp_sum(s);
#pragma unroll
        for(int i = 0; i < PER; ++i) score[i] = score[i] / s;
    } else if(rule.before) {
#pragma unroll
        for(int i = 0; i < PER; ++i) score[i] = 1.0f / (1.0f + expf(-x[i]));
    } else {
#pragma unroll
        for(int i = 0; i < PER; ++i) score[i] = x[i];
    }
#pragma unroll
    for(int i = 0; i < PER; ++i) {
        const int e = lane + 32 * i;
        const float c = score[i] + (bias && e < experts ? bias[e] : 0.0f);
        choice[i] = e < experts ? order_key(c) : kPastKey;
    }
    unsigned taken = 0;
    int picked = -1;          // lane k keeps pick k
    float picked_value = 0.0f, picked_logit = 0.0f;
    for(int k = 0; k < top; ++k) {
        int best = INT_MIN, at = 0x7fffffff;
#pragma unroll
        for(int i = 0; i < PER; ++i) {
            const int e = lane + 32 * i;
            if((taken >> i) & 1u) continue;
            const int key = e < experts ? e : experts + e;   // past the experts: never before a real one
            if(choice[i] > best || (choice[i] == best && key < at)) {
                best = choice[i];
                at = key;
            }
        }
        warp_argmax(best, at);   // the larger key, then the lower id
        float s = 0.0f, lx = 0.0f;
#pragma unroll
        for(int i = 0; i < PER; ++i)
            if(lane + 32 * i == at) {
                s = score[i];
                lx = x[i];
                taken |= 1u << i;
            }
        const int owner = at & 31;
        s = __shfl_sync(0xffffffffu, s, owner);
        lx = __shfl_sync(0xffffffffu, lx, owner);
        if(lane == k) {
            picked = at;
            picked_value = s;
            picked_logit = lx;
        }
    }
    // Weights in selection order: the picked scores, or the picked logits' softmax / sigmoid.
    float w = picked_value;
    if(!rule.before) {
        if(rule.softmax) {
            float m = lane < top ? picked_logit : -CUDART_INF_F;
            m = warp_max(m);
            float e = lane < top ? expf(picked_logit - m) : 0.0f;
            float sum = 0.0f;
            for(int k = 0; k < top; ++k) sum += __shfl_sync(0xffffffffu, e, k);
            w = e / sum;
        } else {
            w = 1.0f / (1.0f + expf(-picked_logit));
        }
    }
    if(rule.renormalize) {
        float sum = 0.0f;
        for(int k = 0; k < top; ++k) sum += __shfl_sync(0xffffffffu, w, k);
        w = w / fmaxf(sum + rule.epsilon, rule.floor);
    }
    w = w * rule.scaling;
    if(rule.round == 1) w = __bfloat162float(__float2bfloat16(w));
    if(rule.round == 2) w = __half2float(__float2half(w));
    if(lane < top) {
        ids[static_cast<long long>(row) * top + lane] = picked;
        weights[static_cast<long long>(row) * top + lane] = isnan(w) ? 0.0f : w;
    }
}

// The lanes a row's logits take: experts <= 32 * route_per(experts).
__host__ __device__ constexpr int route_per(int experts) {
    return experts <= 32 ? 1 : experts <= 64 ? 2 : experts <= 128 ? 4 : experts <= 256 ? 8 : experts <= 512 ? 16 : 32;
}

// route_row at the PER of `experts` (route_per), for a caller whose expert count is a run-time value.
__device__ __forceinline__ void route_row_any(const void* __restrict__ logits, int ld, int row, int experts, int top,
                                              const float* __restrict__ bias, const RouteRule& rule, long long* ids,
                                              float* weights) {
    switch(route_per(experts)) {
        case 1: route_row<1>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
        case 2: route_row<2>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
        case 4: route_row<4>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
        case 8: route_row<8>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
        case 16: route_row<16>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
        default: route_row<32>(logits, ld, row, experts, top, bias, rule, ids, weights); break;
    }
}

}  // namespace crit::kcore
