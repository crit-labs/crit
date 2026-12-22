// The gated-delta prompt on tensor cores at FP32's accuracy (structure delta-prompt-pairs): the chunked WY form of
// delta-prefill-tc (delta_tensor_cores.cu: the algorithm's names and sources) with no operand rounded to one 16-bit
// value. The keys and queries are a model's BF16 rows, which a tensor core multiplies exactly: their L2 normalization is
// one FP32 factor a row, applied to the products' FP32 sums, never to the 16-bit operand (the idea of NInfer's chunked
// recurrence, Apache-2.0, which keeps the significands and normalizes by a power of two; written here from the idea).
// Every FP32 operand (the state, T diag(beta), P, the deltas) is a BF16 pair, x = hi + lo with hi = bf16(x) and
// lo = bf16(x - hi): 17 bits of significand, two or three products for one, over FP32's range.
//
// Per value head h and CHUNK tokens with start state S [dk][dv], raw keys K and queries Q, their factors a_i = 1 / |k_i|
// and b_i = scale / |q_i|, values V and cumulative log decays G:
//   A = strictly lower (beta_i e^{G_i - G_j} a_i a_j k_i . k_j),  T = (I + A)^-1,  Tb = T diag(beta)
//   delta = Tb (V - diag(a e^G) K S)
//   O = diag(b e^G) Q S + P delta,  P = lower (e^{G_i - G_j} b_i a_j q_i . k_j)
//   S' = e^{G_last} S + K^T diag(a e^{G_last - G}) delta
// Pass 1 (block per key head and chunk, every chunk at once) writes each value head's Tb and P as pairs and the factors;
// pass 2 (block per value head and 8 x WARPS value columns, the chunks in order) keeps S [dk][8 value columns] of each
// warp in FP32 MMA accumulators. A product's result is the next one's B operand after an 8 x 8 transpose between the
// warp's lanes (movmatrix), so a warp shares nothing with the others but the staged chunk, and the block has one barrier
// a chunk. The keys, queries and values are staged from the model's rows themselves.
//
// The rows are one sequence's: `meta` (a captured prompt chunk's, on the device) says how many of them are real and whose
// state they continue; the others are zeros of beta 0 and decay 1, which leave the state's bits, and output zeros. A
// token's bits depend on its chunk and the tokens before it, never on the padding behind it.
#include "recurrent_kernels.h"

#include <cuda_bf16.h>

#include <cstdint>

#include "crit_kcore/load.cuh"
#include "crit_kcore/scan_chunk.cuh"
#include "crit_tuning.h"

#if !defined(CRIT_SWEEP_BUILD) || defined(CRIT_SWEEP_STRUCTURE_delta_prompt_pairs)
#define CRIT_DELTA_PAIRS 1
#endif

namespace crit::recurrent_kernels {
namespace {

constexpr int kPairChunk = 32, kPairPrepThreads = 256;

// One value head's chunk as pass 2 stages it (a multiple of 16 bytes).
struct alignas(16) PairControl {
    __nv_bfloat16 tb[2][kPairChunk][kPairChunk];   // T diag(beta): hi, lo
    __nv_bfloat16 p[2][kPairChunk][kPairChunk];    // the decayed causal q . k: hi, lo
    float key[kPairChunk];                         // a_i e^{G_i}
    float query[kPairChunk];                       // b_i e^{G_i}
    float suffix[kPairChunk];                      // a_i e^{G_last - G_i}
    float decay, pad[3];                           // e^{G_last}
};
static_assert(sizeof(PairControl) % 16 == 0, "staged 16 bytes at a time");

#if defined(CRIT_DELTA_PAIRS)
using kcore::scan::BfPair;
using kcore::scan::bf16_pair;

// Offset in 16-bit values of (row, 16-byte chunk) of a tile of rows of W values, its chunks XOR-swizzled by the row.
template <int W>
__device__ __forceinline__ int pair_swz(int row, int chunk) {
    static_assert(W == 32 || W == 64 || W == 128, "rows of 64, 128 or 256 bytes");
    constexpr int S = W == 128 ? 4 : W == 64 ? 3 : 2;   // log2(row bytes) - 4
    return static_cast<int>(kcore::swizzle<3, 4, S>(static_cast<std::uint32_t>(row * W * 2 + chunk * 16)) >> 1);
}
// The A operand (16 rows x 16 columns) of a tile at row 16 m, column 16 ks; `trans`: of the tile's transpose, rows its
// columns 16 ks .., columns its rows 16 m ...
template <int W>
__device__ __forceinline__ void pair_a(std::uint32_t (&a)[4], const __nv_bfloat16* tile, int m, int ks, int lane) {
    const int lm = lane >> 3;
    kcore::ldmatrix_x4(a[0], a[1], a[2], a[3], tile + pair_swz<W>(16 * m + 8 * (lm & 1) + (lane & 7), 2 * ks + (lm >> 1)));
}
template <int W>
__device__ __forceinline__ void pair_a_trans(std::uint32_t (&a)[4], const __nv_bfloat16* tile, int m, int ks, int lane) {
    const int lm = lane >> 3;
    kcore::ldmatrix_x4_trans(a[0], a[1], a[2], a[3],
                             tile + pair_swz<W>(16 * m + 8 * (lm >> 1) + (lane & 7), 2 * ks + (lm & 1)));
}
__device__ __forceinline__ void pair_mma(float (&c)[4], const std::uint32_t (&a)[4], const std::uint32_t (&b)[2]) {
    kcore::mma_bf16_m16n8k16(c, a[0], a[1], a[2], a[3], b[0], b[1]);
}

struct PairRows {   // the sequence's real rows and its state's index, from the device's row or the host
    int count, sequence;
};
__device__ __forceinline__ PairRows pair_rows(const DeltaPrompt& in) {
    PairRows r{in.rows, 0};
    if(in.meta) {
        r.count = min(in.meta[1], in.rows);
        r.sequence = in.meta[2];
        if(r.sequence < 0) r.count = 0;
    }
    return r;
}

// ---------------------------------------------------------------------------------------------- pass 1
template <int DK>
struct PairPrepShared {
    __nv_bfloat16 k[kPairChunk * DK], q[kPairChunk * DK];
    float a[2][kPairChunk][kPairChunk + 4];
    float gate[2][kPairChunk], beta[2][kPairChunk], fk[kPairChunk], fq[kPairChunk];
};

template <int DK>
__global__ void __launch_bounds__(kPairPrepThreads) delta_pairs_prepare_kernel(DeltaShape d, DeltaPrompt in,
                                                                               PairControl* controls, int chunks) {
    constexpr int C = kPairChunk;
    extern __shared__ __align__(16) unsigned char smem[];
    auto& sm = *reinterpret_cast<PairPrepShared<DK>*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int c = blockIdx.x, kh = blockIdx.y, t0 = c * C, ratio = d.v_heads / d.k_heads;
    const int n = pair_rows(in).count - t0;   // the chunk's real rows (C or more: all of them)
    if(n <= 0) return;
    // The rows as they are stored, and their sums of squares: a warp two rows, 16 lanes a row of 8 values each at DK 128
    constexpr int ROW_THREADS = DK / 8;
    for(int e = tid; e < C * ROW_THREADS; e += kPairPrepThreads) {
        const int i = e / ROW_THREADS, x = e % ROW_THREADS;
        const auto* kr = static_cast<const __nv_bfloat16*>(in.k) + std::size_t(t0 + (i < n ? i : 0)) * in.k_row + std::size_t(kh) * in.k_head + 8 * x;
        const auto* qr = static_cast<const __nv_bfloat16*>(in.q) + std::size_t(t0 + (i < n ? i : 0)) * in.q_row + std::size_t(kh) * in.q_head + 8 * x;
        const uint4 kv = kcore::ldg16(kr, i < n), qv = kcore::ldg16(qr, i < n);
        *reinterpret_cast<uint4*>(sm.k + pair_swz<DK>(i, x)) = kv;
        *reinterpret_cast<uint4*>(sm.q + pair_swz<DK>(i, x)) = qv;
        float ks = 0.f, qs = 0.f;
#pragma unroll
        for(int w = 0; w < 4; ++w) {
            const std::uint32_t kw = kcore::word_of(kv, w), qw = kcore::word_of(qv, w);
            const float k0 = __uint_as_float(kw << 16), k1 = __uint_as_float(kw & 0xffff0000u);
            const float q0 = __uint_as_float(qw << 16), q1 = __uint_as_float(qw & 0xffff0000u);
            ks = fmaf(k1, k1, fmaf(k0, k0, ks));
            qs = fmaf(q1, q1, fmaf(q0, q0, qs));
        }
#pragma unroll
        for(int step = ROW_THREADS / 2; step; step >>= 1) {   // a butterfly over the row's lanes
            ks += __shfl_xor_sync(0xffffffffu, ks, step);
            qs += __shfl_xor_sync(0xffffffffu, qs, step);
        }
        if(x == 0) {
            sm.fk[i] = in.normalize_keys ? 1.f / sqrtf(ks + in.epsilon) : 1.f;
            sm.fq[i] = in.normalize_queries ? in.scale / sqrtf(qs + in.epsilon) : in.scale;
        }
    }
    __syncthreads();
    // K K^T and Q K^T, a warp a 16 x 8 tile
    const int mt = warp >> 2, nt = warp & 3, g = lane >> 2, tq = lane & 3;
    float kk[4] = {0.f, 0.f, 0.f, 0.f}, qk[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for(int ks = 0; ks < DK / 16; ++ks) {
        std::uint32_t ak[4], aq[4], b[2];
        pair_a<DK>(ak, sm.k, mt, ks, lane);
        pair_a<DK>(aq, sm.q, mt, ks, lane);
        kcore::ldmatrix_x2(b[0], b[1], sm.k + pair_swz<DK>(8 * nt + (lane & 7), 2 * ks + ((lane >> 3) & 1)));
        pair_mma(kk, ak, b);
        pair_mma(qk, aq, b);
    }
    for(int h0 = 0; h0 < ratio; h0 += 2) {
        const int heads = min(2, ratio - h0);
        __syncthreads();
        if(tid < 2 * C) {
            const int hh = tid / C, i = tid % C;
            const bool live = hh < heads && i < n;
            const std::size_t row = t0 + (i < n ? i : 0), h = kh * ratio + h0 + (hh < heads ? hh : 0);
            float gate = live ? in.log_decay[row * in.gate_row + h] : 0.f;
            sm.beta[hh][i] = live ? in.beta[row * in.beta_row + h] : 0.f;
#pragma unroll
            for(int step = 1; step < C; step *= 2) {   // the cumulative log decays, by a prefix sum over the warp
                const float before = __shfl_up_sync(0xffffffffu, gate, step);
                if(i >= step) gate += before;
            }
            sm.gate[hh][i] = gate;
        }
        __syncthreads();
        for(int hh = 0; hh < heads; ++hh) {
            PairControl& out = controls[std::size_t(kh * ratio + h0 + hh) * chunks + c];
#pragma unroll
            for(int half = 0; half < 2; ++half) {
                const int i = 16 * mt + g + 8 * half, j = 8 * nt + 2 * tq;
                float av[2], pv[2];
#pragma unroll
                for(int u = 0; u < 2; ++u) {
                    const float dec = j + u <= i ? expf(sm.gate[hh][i] - sm.gate[hh][j + u]) * sm.fk[j + u] : 0.f;
                    av[u] = j + u < i ? sm.beta[hh][i] * dec * sm.fk[i] * kk[2 * half + u] : 0.f;
                    pv[u] = j + u <= i ? dec * sm.fq[i] * qk[2 * half + u] : 0.f;
                }
                *reinterpret_cast<float2*>(sm.a[hh][i] + j) = make_float2(av[0], av[1]);
                const BfPair pair = bf16_pair(pv[0], pv[1]);
                *reinterpret_cast<std::uint32_t*>(&out.p[0][i][j]) = pair.hi;
                *reinterpret_cast<std::uint32_t*>(&out.p[1][i][j]) = pair.lo;
            }
            if(tid < C) {
                const float last = sm.gate[hh][C - 1], gate = sm.gate[hh][tid], prefix = expf(gate);
                out.key[tid] = sm.fk[tid] * prefix;
                out.query[tid] = sm.fq[tid] * prefix;
                out.suffix[tid] = sm.fk[tid] * expf(last - gate);
                // (the state's own factor, compounded over a prompt's chunks: rounded once, as the scan's decays are)
                if(tid == 0) out.decay = static_cast<float>(exp(static_cast<double>(last)));
            }
        }
        __syncthreads();
        if(tid < heads * C) {   // T = (I + A)^-1 a column a thread, then T diag(beta) as pairs
            const int hh = tid / C, j = tid % C;
            PairControl& out = controls[std::size_t(kh * ratio + h0 + hh) * chunks + c];
            float t[C];
            kcore::scan::unit_lower_inverse_column<C>(sm.a[hh][0], C + 4, j, t);
            const float bj = sm.beta[hh][j];
#pragma unroll
            for(int i = 0; i < C; ++i) {
                const float x = t[i] * bj;
                out.tb[0][i][j] = __float2bfloat16_rn(x);
                out.tb[1][i][j] = __float2bfloat16_rn(x - __bfloat162float(__float2bfloat16_rn(x)));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- pass 2
template <int DK, int WARPS>
struct PairStage {
    __nv_bfloat16 k[kPairChunk * DK], q[kPairChunk * DK];
    PairControl control;
    __nv_bfloat16 v[kPairChunk * 8 * WARPS];
};

template <int DK, int WARPS, int STAGES>
__global__ void __launch_bounds__(32 * WARPS, 1) delta_pairs_scan_kernel(DeltaShape d, DeltaPrompt in,
                                                                         const PairControl* controls, int chunks) {
    constexpr int C = kPairChunk, MT = C / 16, KT = DK / 16, THREADS = 32 * WARPS;
    extern __shared__ __align__(16) unsigned char smem[];
    auto* stages = reinterpret_cast<PairStage<DK, WARPS>*>(smem);
    using Ring = kcore::CpAsyncRing<STAGES>;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.x, kh = h / (d.v_heads / d.k_heads), v0 = blockIdx.y * 8 * WARPS, col = v0 + 8 * warp + 2 * tq;
    const bool live = v0 + 8 * warp < d.dv;
    const PairRows real = pair_rows(in);
    const int count = real.count, work = (count + C - 1) / C;
    float* oh = in.out + std::size_t(h) * d.dv + col;
    auto load = [&](int c) {
        PairStage<DK, WARPS>& s = stages[Ring::slot(c)];
        const int t0 = c * C;
        for(int e = tid; e < C * DK / 8; e += THREADS) {
            const int row = e / (DK / 8), ch = e % (DK / 8), t = t0 + row;
            const std::size_t at = t < count ? t : 0;
            kcore::cp_async16(s.k + pair_swz<DK>(row, ch), static_cast<const __nv_bfloat16*>(in.k) + at * in.k_row + std::size_t(kh) * in.k_head + 8 * ch, t < count);
            kcore::cp_async16(s.q + pair_swz<DK>(row, ch), static_cast<const __nv_bfloat16*>(in.q) + at * in.q_row + std::size_t(kh) * in.q_head + 8 * ch, t < count);
        }
        const PairControl& from = controls[std::size_t(h) * chunks + c];
        for(int e = tid; e < 4 * C * C / 8; e += THREADS) {   // Tb and P, hi and lo: four tiles, swizzled
            const int tile = e / (C * C / 8), in_tile = e % (C * C / 8), row = in_tile / (C / 8), ch = in_tile % (C / 8);
            kcore::cp_async16(&s.control.tb[0][0][0] + tile * C * C + pair_swz<C>(row, ch), &from.tb[0][0][0] + e * 8);
        }
        constexpr int FACTORS = (sizeof(PairControl) - 4 * C * C * sizeof(__nv_bfloat16)) / 16;
        for(int e = tid; e < FACTORS; e += THREADS) kcore::cp_async16(s.control.key + 4 * e, from.key + 4 * e);
        for(int e = tid; e < C * WARPS; e += THREADS) {
            const int row = e / WARPS, w = e % WARPS, t = t0 + row;
            const bool valid = t < count && v0 + 8 * w < d.dv;
            kcore::cp_async16(s.v + row * 8 * WARPS + 8 * w, static_cast<const __nv_bfloat16*>(in.v) + (valid ? std::size_t(t) * in.v_row + std::size_t(h) * in.v_head + v0 + 8 * w : 0), valid);
        }
        Ring::commit();
    };
    // S [16 kt + g (+ 8)][value col (+ 1)] in accumulators
    float s[KT][4];
    if(work && live) {
        const float* from = in.state_in + std::size_t(real.sequence) * in.state_sequence + std::size_t(h) * DK * d.dv;
#pragma unroll
        for(int kt = 0; kt < KT; ++kt)
#pragma unroll
            for(int i = 0; i < 2; ++i) {
                const float2 x = *reinterpret_cast<const float2*>(from + std::size_t(16 * kt + g + 8 * i) * d.dv + col);
                s[kt][2 * i] = x.x;
                s[kt][2 * i + 1] = x.y;
            }
    }
    for(int c = 0; c < STAGES - 1 && c < work; ++c) load(c);
    for(int c = 0; c < work; ++c) {
        if(c + STAGES - 1 <= work) Ring::wait();   // STAGES - 2 newer chunks may still be in flight
        else {                                     // the last chunks: every copy has been issued
            kcore::cp_async_wait_all();
            __syncthreads();
        }
        if(c + STAGES - 1 < work) load(c + STAGES - 1);
        if(!live) continue;
        const PairStage<DK, WARPS>& in_s = stages[Ring::slot(c)];
        const PairControl& ctl = in_s.control;
        float x[MT][4], o[MT][4];
#pragma unroll
        for(int m = 0; m < MT; ++m)
#pragma unroll
            for(int e = 0; e < 4; ++e) x[m][e] = o[m][e] = 0.f;
#pragma unroll
        for(int ks = 0; ks < KT; ++ks) {   // K S and Q S
            std::uint32_t hi[2], lo[2];
            kcore::scan::bf16_pair_b(hi, lo, s[ks]);
#pragma unroll
            for(int m = 0; m < MT; ++m) {
                std::uint32_t a[4];
                pair_a<DK>(a, in_s.k, m, ks, lane);
                pair_mma(x[m], a, hi);
                pair_mma(x[m], a, lo);
                pair_a<DK>(a, in_s.q, m, ks, lane);
                pair_mma(o[m], a, hi);
                pair_mma(o[m], a, lo);
            }
        }
        // Y = V - diag(a e^G) K S, then delta = Tb Y
        std::uint32_t hi[MT][2], lo[MT][2];
#pragma unroll
        for(int m = 0; m < MT; ++m) {
#pragma unroll
            for(int i = 0; i < 2; ++i) {
                const int row = 16 * m + g + 8 * i;
                const std::uint32_t vw = *reinterpret_cast<const std::uint32_t*>(in_s.v + row * 8 * WARPS + 8 * warp + 2 * tq);
                const float f = ctl.key[row];
                x[m][2 * i] = fmaf(-f, x[m][2 * i], __uint_as_float(vw << 16));
                x[m][2 * i + 1] = fmaf(-f, x[m][2 * i + 1], __uint_as_float(vw & 0xffff0000u));
            }
            kcore::scan::bf16_pair_b(hi[m], lo[m], x[m]);
        }
        float w[MT][4];
#pragma unroll
        for(int m = 0; m < MT; ++m) {
#pragma unroll
            for(int e = 0; e < 4; ++e) w[m][e] = 0.f;
#pragma unroll
            for(int kt = 0; kt <= m; ++kt) {
                std::uint32_t a[4];
                pair_a<C>(a, &ctl.tb[0][0][0], m, kt, lane);
                pair_mma(w[m], a, hi[kt]);
                pair_mma(w[m], a, lo[kt]);
                pair_a<C>(a, &ctl.tb[1][0][0], m, kt, lane);
                pair_mma(w[m], a, hi[kt]);
            }
        }
        // O = diag(b e^G) Q S + P delta
#pragma unroll
        for(int m = 0; m < MT; ++m) kcore::scan::bf16_pair_b(hi[m], lo[m], w[m]);
#pragma unroll
        for(int m = 0; m < MT; ++m) {
#pragma unroll
            for(int e = 0; e < 4; ++e) o[m][e] *= ctl.query[16 * m + g + 8 * (e >> 1)];
#pragma unroll
            for(int kt = 0; kt <= m; ++kt) {
                std::uint32_t a[4];
                pair_a<C>(a, &ctl.p[0][0][0], m, kt, lane);
                pair_mma(o[m], a, hi[kt]);
                pair_mma(o[m], a, lo[kt]);
                pair_a<C>(a, &ctl.p[1][0][0], m, kt, lane);
                pair_mma(o[m], a, hi[kt]);
            }
#pragma unroll
            for(int i = 0; i < 2; ++i) {
                const int t = c * C + 16 * m + g + 8 * i;
                if(t < in.rows)
                    *reinterpret_cast<float2*>(oh + std::size_t(t) * in.out_row) =
                        t < count ? make_float2(o[m][2 * i], o[m][2 * i + 1]) : make_float2(0.f, 0.f);
            }
        }
        // S' = e^{G_last} S + K^T diag(a e^{G_last - G}) delta
#pragma unroll
        for(int m = 0; m < MT; ++m) {
#pragma unroll
            for(int e = 0; e < 4; ++e) w[m][e] *= ctl.suffix[16 * m + g + 8 * (e >> 1)];
            kcore::scan::bf16_pair_b(hi[m], lo[m], w[m]);
        }
        const float decay = ctl.decay;
#pragma unroll
        for(int ks = 0; ks < KT; ++ks) {
#pragma unroll
            for(int e = 0; e < 4; ++e) s[ks][e] *= decay;
#pragma unroll
            for(int m = 0; m < MT; ++m) {
                std::uint32_t a[4];
                pair_a_trans<DK>(a, in_s.k, m, ks, lane);
                pair_mma(s[ks], a, hi[m]);
                pair_mma(s[ks], a, lo[m]);
            }
        }
    }
    if(!live) return;
    if(work) {
        float* to = in.state_out + std::size_t(real.sequence) * in.state_sequence + std::size_t(h) * DK * d.dv;
#pragma unroll
        for(int kt = 0; kt < KT; ++kt)
#pragma unroll
            for(int i = 0; i < 2; ++i)
                *reinterpret_cast<float2*>(to + std::size_t(16 * kt + g + 8 * i) * d.dv + col) =
                    make_float2(s[kt][2 * i], s[kt][2 * i + 1]);
    }
    for(int t = work * C + g; t < in.rows; t += 8)   // the padding past the last chunk
        *reinterpret_cast<float2*>(oh + std::size_t(t) * in.out_row) = make_float2(0.f, 0.f);
}

template <int DK, int WARPS, int STAGES>
cudaError_t delta_pairs_launch(const DeltaShape& d, const DeltaPrompt& in, PairControl* controls, int chunks,
                               cudaStream_t stream) {
    constexpr int prep = sizeof(PairPrepShared<DK>), scan = STAGES * sizeof(PairStage<DK, WARPS>);
    cudaError_t e = cudaFuncSetAttribute(delta_pairs_prepare_kernel<DK>, cudaFuncAttributeMaxDynamicSharedMemorySize, prep);
    if(e == cudaSuccess)
        e = cudaFuncSetAttribute(delta_pairs_scan_kernel<DK, WARPS, STAGES>, cudaFuncAttributeMaxDynamicSharedMemorySize, scan);
    if(e != cudaSuccess) return e;
    delta_pairs_prepare_kernel<DK><<<dim3(chunks, d.k_heads), kPairPrepThreads, prep, stream>>>(d, in, controls, chunks);
    delta_pairs_scan_kernel<DK, WARPS, STAGES><<<dim3(d.v_heads, (d.dv + 8 * WARPS - 1) / (8 * WARPS)), 32 * WARPS, scan,
                                                 stream>>>(d, in, controls, chunks);
    return cudaGetLastError();
}

template <int DK>
cudaError_t delta_pairs(const DeltaShape& d, const DeltaPrompt& in, PairControl* controls, int chunks, cudaStream_t stream) {
    switch(crit_lookup_delta_prompt_pairs(d.k_heads, d.v_heads, d.dk, d.dv, in.rows)) {   // the knobs: work layout only
#define CRIT_CASE(index, warps, stages)                                                                              \
    case index: return delta_pairs_launch<DK, warps, stages>(d, in, controls, chunks, stream);
        CRIT_CONFIGS_delta_prompt_pairs(CRIT_CASE)
#undef CRIT_CASE
    default: return cudaErrorInvalidConfiguration;
    }
}
#endif  // CRIT_DELTA_PAIRS

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

}  // namespace

bool delta_pairs_supported(const DeltaShape& d) {
    return d.k_heads > 0 && d.v_heads > 0 && d.v_heads % d.k_heads == 0 && (d.dk == 64 || d.dk == 128) && d.dv > 0 &&
           d.dv % 8 == 0 && d.v_heads <= 65535 && d.k_heads <= 65535;
}

std::size_t delta_pairs_scratch_bytes(const DeltaShape& d, int rows) {
    return !delta_pairs_supported(d) || rows < 1 ? 0 : std::size_t(d.v_heads) * ((rows + kPairChunk - 1) / kPairChunk) * sizeof(PairControl);
}

cudaError_t enqueue_delta_prompt_pairs(const DeltaShape& d, const DeltaPrompt& in, void* scratch, cudaStream_t stream) {
#if !defined(CRIT_DELTA_PAIRS)
    return cudaErrorNotSupported;
#else
    if(!in.rows) return cudaSuccess;
    if(!delta_pairs_supported(d) || in.rows < 0 || !in.q || !in.k || !in.v || !in.log_decay || !in.beta || !in.state_in ||
       !in.state_out || !in.out || !scratch || !aligned16(scratch) || !aligned16(in.q) || !aligned16(in.k) ||
       !aligned16(in.v) || ((in.q_row | in.q_head | in.k_row | in.k_head | in.v_row | in.v_head) & 7u) ||
       (reinterpret_cast<std::uintptr_t>(in.out) & 7u) || (in.out_row & 1u))
        return cudaErrorInvalidValue;
    const int chunks = (in.rows + kPairChunk - 1) / kPairChunk;
    auto* controls = static_cast<PairControl*>(scratch);
    return d.dk == 64 ? delta_pairs<64>(d, in, controls, chunks, stream) : delta_pairs<128>(d, in, controls, chunks, stream);
#endif
}

}  // namespace crit::recurrent_kernels
