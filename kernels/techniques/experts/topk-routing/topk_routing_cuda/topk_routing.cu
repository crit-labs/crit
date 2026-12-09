// Top-k routing, a warp per token row (topk_routing.h). Each lane holds the logits of experts lane, lane + 32, ...; the
// scores, the selection by repeated warp argmax (the larger value, then the lower id) and the weights stay in
// registers, so a row costs one read of its logits and one write of its picks.
#include "topk_routing.h"
#include "crit_tuning.h"
#include "crit_kcore/load.cuh"
#include "crit_kcore/routing.cuh"

namespace crit::techniques::topk_routing {
namespace {

namespace kc = crit::kcore;

// Knobs (kernel.json, structure warp-rows; crit_tuning.h picks them per experts, top and token count):
//   WARPS  warps a block
//   ROWS   token rows a warp takes, one after another
// Neither changes what a row computes: a row is one warp's, its selection and weights in registers. The row is the
// kernel core's kc::route_row (crit_kcore/routing.cuh), which grouped-experts' one-launch layer runs too: the same ids
// and weights bit for bit.

__host__ __device__ inline kc::RouteRule core_rule(const Rule& r) {
    kc::RouteRule c;
    c.softmax = r.softmax, c.before = r.before, c.renormalize = r.renormalize;
    c.epsilon = r.epsilon, c.floor = r.floor, c.scaling = r.scaling;
    c.logits = r.logits, c.round = r.round;
    return c;
}

template <int PER, int WARPS, int ROWS>
__global__ void __launch_bounds__(WARPS * 32) route_kernel(const void* __restrict__ logits, int ld, int tokens,
                                                           int experts, int top, const float* __restrict__ bias,
                                                           kc::RouteRule rule, long long* __restrict__ ids,
                                                           float* __restrict__ weights) {
    kc::griddep_start();   // a programmatic dependent of the logits' kernel
    const int first = (blockIdx.x * WARPS + static_cast<int>(threadIdx.x) / 32) * ROWS;
#pragma unroll 1
    for(int i = 0; i < ROWS; ++i) {
        const int row = first + i;
        if(row >= tokens) return;   // the whole warp leaves together
        kc::route_row<PER>(logits, ld, row, experts, top, bias, rule, ids, weights);
    }
}

template <int PER, int WARPS, int ROWS>
void launch(const void* logits, int ld, int tokens, int experts, int top, const float* bias, const Rule& rule,
            long long* ids, float* weights, cudaStream_t stream) {
    constexpr int per_block = WARPS * ROWS;
    kc::launch_programmatic(route_kernel<PER, WARPS, ROWS>, dim3((tokens + per_block - 1) / per_block),
                            dim3(WARPS * 32), 0, stream, logits, ld, tokens, experts, top, bias, core_rule(rule), ids,
                            weights);
}

template <int WARPS, int ROWS>
void launch_experts(const void* logits, int ld, int tokens, int experts, int top, const float* bias, const Rule& rule,
                    long long* ids, float* weights, cudaStream_t stream) {
    if(experts <= 32) launch<1, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
    else if(experts <= 64) launch<2, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
    else if(experts <= 128) launch<4, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
    else if(experts <= 256) launch<8, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
    else if(experts <= 512) launch<16, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
    else launch<32, WARPS, ROWS>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream);
}

}  // namespace

cudaError_t enqueue_route(const void* logits, int ld, int tokens, int experts, int top, const float* bias,
                          const Rule& rule, long long* ids, float* weights, cudaStream_t stream) {
    if(!logits || !ids || !weights || tokens < 0 || experts < 1 || experts > kMaxExperts || top < 1 || top > experts ||
       top > kMaxTop || ld < experts || rule.logits < 0 || rule.logits > 2 || rule.round < 0 || rule.round > 2)
        return cudaErrorInvalidValue;
    if(tokens == 0) return cudaSuccess;
    // The configuration crit_tuning.h's table names for these experts, top and token count (0, the defaults, else).
    switch(crit_lookup_warp_rows(experts, top, tokens)) {
#define CRIT_TR_CASE(index, warps, rows)                                                              \
    case index:                                                                                       \
        launch_experts<warps, rows>(logits, ld, tokens, experts, top, bias, rule, ids, weights, stream); \
        break;
        CRIT_CONFIGS_warp_rows(CRIT_TR_CASE)
#undef CRIT_TR_CASE
        default:
            return cudaErrorInvalidConfiguration;
    }
    return cudaGetLastError();
}

}  // namespace crit::techniques::topk_routing
