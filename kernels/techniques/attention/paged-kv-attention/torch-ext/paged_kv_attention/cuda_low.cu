// paged-kv-attention's low-precision prompt tile over FP8 pages (structure cuda-low-prefill; prefill_low with qk "fp8",
// pv "fp8"; quality mode speed only): a causal prompt chunk of one sequence whose stored E4M3 keys and values go to the
// FP8 tensor cores as they are, never converted. kernel.json's "cuda" section names this source: the library of the
// variants with CRIT_VARIANT_Q 1 holds this tile alone (cuda_window.cu the others').
//
// A program (CTA) reads one tile of 16 rows a warp (row j is token j / G, query head j % G of a KV head) over the KV
// head's positions 0 .. the tile's last, in blocks of BN from 0, staged through a cp.async ring the warps share. The
// arithmetic (attention-state's code/low_precision.py, qk "fp8", is its host form):
// - a row's query at its own scale (amax / 448) as two E4M3 terms, the value and 16 times its rounding error, both
//   multiplied with the stored key codes (m16n8k32, FP32 sums), the score first + second / 16, times the query's and the
//   position's key scale;
// - an online softmax a block: the probabilities relative to the block's largest score of the row, times the positions'
//   value scales over the largest one the row sees there, times 448, as E4M3, multiplied with the stored value codes
//   from a zero accumulator (one block's sum), then added to the row's FP32 output at the block's own factor;
// - row sums of the FP32 probabilities, never of their codes.
// A row's bits follow its own query and the positions at or below its own: not the rows beside it, the tile, the
// chunk or the prompt's length.
//
// The method follows SageAttention2's 8-bit form (Zhang et al., ICML 2025, arXiv 2411.10958: FP8 P V on tensor cores with
// FP32 sums a block), applied to codes the cache stores already; the paged ring, the swizzled rows and the reuse of the
// scores' accumulators as the next product's operand are cuda_window.cu's, after FlashInfer (Apache-2.0).
#if defined(CRIT_VARIANT_Q) && CRIT_VARIANT_Q
#include "crit_tuning.h"

#include "crit_kcore/attention_softmax.cuh"
#include "crit_kcore/device.cuh"
#include "crit_kcore/formats.cuh"
#include "crit_kcore/load.cuh"
#include "crit_kcore/mma.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace kc = crit::kcore;

// The launch's arguments, mirrored by the package's _LowParams (pointers and 64-bit integers first).
struct LowParams {
    const void* q;             // BF16 [cols][hq][D], element strides below
    const unsigned char* kp;   // E4M3 [slots][hkv][D]
    const unsigned char* vp;
    const float* ks;           // fp8:row: a scale a slot and KV head; null (fp8): k_mult, v_mult for every position
    const float* vs;
    const int* table;          // the sequence's pages
    const long long* first;    // the chunk's first position on the device, or null: first0
    void* out;                 // BF16 [cols][hq][D]
    float* lse;                // FP32 [cols][hq] or null
    const float* sinks;        // FP32 [hq] (natural log) or null
    long long stride_qt, stride_qh, stride_ot, stride_oh, first0;
    int cols, hq, hkv, page;
    float scale, k_mult, v_mult, pad;   // scale: the softmax scale times log2(e)
};

namespace {

constexpr int D = CRIT_VARIANT_D, KIND = CRIT_VARIANT_KIND;
constexpr int BN = 64;           // positions a block: the arithmetic's own (a row's sums follow it), not a knob
constexpr int CH = D / 16;       // 16-byte chunks of a row
constexpr int KS = D / 32;       // k-steps of Q K^T
constexpr int NT = BN / 8;       // n8 tiles of a block's scores
constexpr int NV = D / 8;        // n8 tiles of the output
constexpr int TILES = 4;         // products interleaved, so that none waits on the one before it
constexpr int CHUNKS = 2;        // value chunks (two n8 tiles each) interleaved the same way
constexpr int STAGE = BN * (2 * D + 8);
constexpr float TOP = 448.0f, SECOND = 16.0f, TINY = 1e-30f;

// Byte offset of 16-byte chunk ch of row `row`, chunks XOR-swizzled so that 8 rows read in one column of chunks hit
// different bank groups (cuda_window.cu's sw8).
__device__ __forceinline__ int sw8(int row, int ch) {
    return row * D + ((ch ^ (D >= 128 ? (row & 7) : ((row >> 1) & 3))) << 4);
}

// POW2: a page holds a power of two positions (every copy's address by shifts: a division a copy costs 15% of the tile).
template <int WARPS, int STAGES, bool POW2>
__global__ void __launch_bounds__(WARPS * 32, 1) cw_low(const LowParams p) {
    static_assert(STAGES >= 2, "a stage is read while the next one lands");
    constexpr int THREADS = WARPS * 32, ROWS = WARPS * 16;
    extern __shared__ __align__(128) unsigned char smem[];
    const int tid = threadIdx.x, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int g = p.hq / p.hkv, kvh = blockIdx.y;
    const int row0 = blockIdx.x * ROWS, total = p.cols * g;
    const int first = int(p.first ? *p.first : p.first0);
    const int n = first + (min(row0 + ROWS, total) - 1) / g + 1;   // the positions the tile reads
    const int seen = first + row0 / g + 1;                         // those every row of it sees
    int row[2], lim[2];
    bool live[2];
#pragma unroll
    for(int h = 0; h < 2; ++h) {
        row[h] = row0 + (tid >> 5) * 16 + gid + 8 * h;
        live[h] = row[h] < total;
        if(!live[h]) row[h] = 0;
        lim[h] = live[h] ? first + row[h] / g : -1;
    }

    // -- the queries' two E4M3 terms, as the A operand (rows gid and gid + 8, k 32 s + 4 tig .. + 3 and + 16)
    uint32_t a1[KS][4], a2[KS][4];
    float qs[2];
#pragma unroll
    for(int h = 0; h < 2; ++h) {
        const __nv_bfloat16* q = reinterpret_cast<const __nv_bfloat16*>(p.q) + (row[h] / g) * p.stride_qt +
                                 (kvh * g + row[h] % g) * p.stride_qh;
        float x[4 * CH], top = 0.0f;
#pragma unroll
        for(int i = 0; i < CH; ++i) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + 16 * i + 4 * tig);
            x[4 * i] = kc::bf16_lo(w.x), x[4 * i + 1] = kc::bf16_hi(w.x);
            x[4 * i + 2] = kc::bf16_lo(w.y), x[4 * i + 3] = kc::bf16_hi(w.y);
#pragma unroll
            for(int j = 0; j < 4; ++j) top = fmaxf(top, fabsf(x[4 * i + j]));
        }
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
        top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
        const float s = __fdiv_rn(fmaxf(top, TINY), TOP);
        qs[h] = __fmul_rn(s, p.scale);
#pragma unroll
        for(int i = 0; i < CH; ++i) {
            uint32_t w1 = 0, w2 = 0;
#pragma unroll
            for(int j = 0; j < 4; ++j) {
                const float y = __fdiv_rn(x[4 * i + j], s);
                const uint32_t c = kc::e4m3_encode_satfinite(y) & 0xffu;
                const float rest = __fmul_rn(__fsub_rn(y, kc::e4m3_value(c)), SECOND);
                w1 |= c << (8 * j);
                w2 |= (kc::e4m3_encode_satfinite(rest) & 0xffu) << (8 * j);
            }
            a1[i / 2][2 * (i & 1) + h] = w1;
            a2[i / 2][2 * (i & 1) + h] = w2;
        }
    }

    // -- the paged ring: every thread's copies of a block, their pages' table entries read a block ahead
    constexpr int COPIES = 2 * BN * CH, EACH = (COPIES + THREADS - 1) / THREADS;
    const int blocks = (n + BN - 1) / BN;
    int page[EACH], scale_page = 0;
    const int shift = 31 - __clz(p.page);
    auto page_of = [&](int pos) { return POW2 ? pos >> shift : pos / p.page; };
    auto slot = [&](int entry, int pos) {
        return POW2 ? ((long long)entry << shift) + (pos & (p.page - 1))
                    : (long long)entry * p.page + (pos - page_of(pos) * p.page);
    };
    auto entries = [&](int b) {
#pragma unroll
        for(int j = 0; j < EACH; ++j) {
            const int pos = b * BN + (tid + THREADS * j) % (BN * CH) / CH;
            page[j] = pos < n ? p.table[page_of(pos)] : 0;
        }
        const int pos = b * BN + tid % BN;
        scale_page = KIND == 2 && pos < n ? p.table[page_of(pos)] : 0;
    };
    auto issue = [&](int b) {
        unsigned char* st = smem + (b % STAGES) * STAGE;
#pragma unroll
        for(int j = 0; j < EACH; ++j) {
            const int i = tid + THREADS * j;
            if(i >= COPIES) continue;
            const int c = i % (BN * CH), x = c / CH, pos = b * BN + x;
            const bool values = i >= BN * CH, ok = pos < n;
            const long long at = ok ? (slot(page[j], pos) * p.hkv + kvh) * D + (c % CH) * 16 : 0;
            kc::cp_async16(st + (values ? BN * D : 0) + sw8(x, c % CH), (values ? p.vp : p.kp) + at, ok);
        }
        if(KIND == 2 && tid < 2 * BN) {
            const int pos = b * BN + tid % BN;
            const bool ok = pos < n;
            const long long at = ok ? slot(scale_page, pos) * p.hkv + kvh : 0;
            kc::cp_async_ca<4>(st + 2 * BN * D + tid * 4, (tid < BN ? p.ks : p.vs) + at, ok);
        }
    };
    entries(0);
#pragma unroll
    for(int b = 0; b < STAGES - 1; ++b) {
        if(b < blocks) {
            issue(b);
            entries(b + 1);
        }
        kc::cp_async_commit();
    }

    float acc[NV][4], m[2], l[2];
#pragma unroll
    for(int t = 0; t < NV; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    kc::softmax_rows_init(m, l);

    for(int b = 0; b < blocks; ++b) {
        kc::cp_async_wait<STAGES - 2>();
        __syncthreads();   // block b landed, block b - 1 read (its stage free)
        if(b + STAGES - 1 < blocks) {
            issue(b + STAGES - 1);
            entries(b + STAGES);
        }
        kc::cp_async_commit();
        const unsigned char* st = smem + (b % STAGES) * STAGE;
        const float* ks = reinterpret_cast<const float*>(st + 2 * BN * D);
        const float* vs = ks + BN;

        // -- the scores, Q K^T of both terms on one load of the keys
        float s[NT][4];
#pragma unroll
        for(int t0 = 0; t0 < NT; t0 += TILES) {
            float s2[TILES][4];
#pragma unroll
            for(int k = 0; k < KS; k += 2) {
                uint32_t key[TILES][4];
#pragma unroll
                for(int t = 0; t < TILES; ++t)
                    kc::ldmatrix_x4(key[t][0], key[t][1], key[t][2], key[t][3],
                                    st + sw8(8 * (t0 + t) + (lane & 7), 2 * k + (lane >> 3)));
#pragma unroll
                for(int e = 0; e < 2; ++e) {
                    const uint32_t *a = a1[k + e], *r = a2[k + e];
#pragma unroll
                    for(int t = 0; t < TILES; ++t) {
                        const uint32_t k0 = key[t][2 * e], k1 = key[t][2 * e + 1];
                        if(k + e == 0) kc::mma_e4m3_m16n8k32_zero(s[t0 + t], a[0], a[1], a[2], a[3], k0, k1);
                        else kc::mma_e4m3_m16n8k32(s[t0 + t], a[0], a[1], a[2], a[3], k0, k1);
                    }
#pragma unroll
                    for(int t = 0; t < TILES; ++t) {
                        const uint32_t k0 = key[t][2 * e], k1 = key[t][2 * e + 1];
                        if(k + e == 0) kc::mma_e4m3_m16n8k32_zero(s2[t], r[0], r[1], r[2], r[3], k0, k1);
                        else kc::mma_e4m3_m16n8k32(s2[t], r[0], r[1], r[2], r[3], k0, k1);
                    }
                }
            }
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i) {
                    const float ps = KIND == 2 ? ks[8 * (t0 + t) + 2 * tig + (i & 1)] : p.k_mult;
                    s[t0 + t][i] = __fmul_rn(fmaf(s2[t][i], 1.0f / SECOND, s[t0 + t][i]), __fmul_rn(ps, qs[i >> 1]));
                }
        }

        // -- the largest value scale a row sees in the block, and the causal mask where a row does not see it whole
        float vtop[2] = {1.0f, 1.0f};
        const bool whole = (b + 1) * BN <= seen;
        if(KIND == 2) {
#pragma unroll
            for(int h = 0; h < 2; ++h) {
                float v = 0.0f;
#pragma unroll
                for(int t = 0; t < NT; ++t)
#pragma unroll
                    for(int i = 0; i < 2; ++i) {
                        const int x = 8 * t + 2 * tig + i;
                        if(whole || b * BN + x <= lim[h]) v = fmaxf(v, vs[x]);
                    }
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
                v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
                vtop[h] = fmaxf(v, TINY);
                if(whole) {
                    vtop[1] = vtop[0];
                    break;
                }
            }
        }
        if(!whole) {
#pragma unroll
            for(int t = 0; t < NT; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i)
                    if(b * BN + 8 * t + 2 * tig + (i & 1) > lim[i >> 1]) s[t][i] = -INFINITY;
        }

        // -- the online softmax: s becomes the probabilities over the block's own maximum times the value factors
        float alpha[2], beta[2];
#pragma unroll
        for(int h = 0; h < 2; ++h) {
            float bm = -INFINITY;
#pragma unroll
            for(int t = 0; t < NT; ++t) bm = fmaxf(bm, fmaxf(s[t][2 * h], s[t][2 * h + 1]));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
            bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
            const float top = fmaxf(m[h], bm), sub = top == -INFINITY ? 0.0f : top;
            const float base = bm == -INFINITY ? 0.0f : bm;
            const float take = bm == top ? (bm == -INFINITY ? 0.0f : 1.0f) : kc::ex2(__fsub_rn(bm, sub));
            const float to_codes = __fdiv_rn(TOP, vtop[h]);
            alpha[h] = top == m[h] ? 1.0f : kc::ex2(__fsub_rn(m[h], sub));
            float sum = 0.0f;
#pragma unroll
            for(int t = 0; t < NT; ++t)
#pragma unroll
                for(int i = 0; i < 2; ++i) {
                    const float pr = kc::ex2(__fsub_rn(s[t][2 * h + i], base));
                    sum = __fadd_rn(sum, pr);
                    const float f = KIND == 2 ? __fmul_rn(vs[8 * t + 2 * tig + i], to_codes) : TOP;
                    s[t][2 * h + i] = __fmul_rn(pr, f);
                }
            l[h] = fmaf(l[h], alpha[h], __fmul_rn(sum, take));
            m[h] = top;
            beta[h] = __fmul_rn(take, __fdiv_rn(KIND == 2 ? vtop[h] : p.v_mult, TOP));
        }

        // -- P V. The k slots 4 tig .. + 3 of each 16-position half hold positions 2 tig, + 1, 8 + 2 tig, + 1 of both
        // operands (a sum over k takes them in any order), so the scores' layout packs without a shuffle.
        uint32_t a[BN / 32][4];
#pragma unroll
        for(int j = 0; j < BN / 32; ++j)
#pragma unroll
            for(int i = 0; i < 4; ++i) {
                const int t = 4 * j + 2 * (i >> 1), h = i & 1;
                a[j][i] = (kc::e4m3x2_encode_satfinite(s[t][2 * h], s[t][2 * h + 1]) & 0xffffu) |
                          (kc::e4m3x2_encode_satfinite(s[t + 1][2 * h], s[t + 1][2 * h + 1]) << 16);
            }
        const bool moved = __any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f);
        const unsigned char* sv = st + BN * D;
#pragma unroll
        for(int c0 = 0; c0 < CH; c0 += CHUNKS) {
            float o[2 * CHUNKS][4];
#pragma unroll
            for(int j = 0; j < BN / 32; ++j) {
                uint32_t v[CHUNKS][4];   // a lane's positions 2 tig, + 1 of each 8, value columns 2 gid, + 1
#pragma unroll
                for(int c = 0; c < CHUNKS; ++c)
                    kc::ldmatrix_x4_trans(v[c][0], v[c][1], v[c][2], v[c][3], sv + sw8(32 * j + lane, c0 + c));
#pragma unroll
                for(int c = 0; c < 2 * CHUNKS; ++c) {   // c even: the chunk's even value columns, c odd: its odd ones
                    const uint32_t* w = v[c / 2];
                    const uint32_t pick = (c & 1) ? 0x7531u : 0x6420u;
                    const uint32_t v0 = __byte_perm(w[0], w[1], pick), v1 = __byte_perm(w[2], w[3], pick);
                    if(j == 0) kc::mma_e4m3_m16n8k32_zero(o[c], a[j][0], a[j][1], a[j][2], a[j][3], v0, v1);
                    else kc::mma_e4m3_m16n8k32(o[c], a[j][0], a[j][1], a[j][2], a[j][3], v0, v1);
                }
            }
#pragma unroll
            for(int c = 0; c < 2 * CHUNKS; ++c) {
                float* out = acc[2 * c0 + c];
                if(moved) {   // (x 1 changes no bit: skipped where no row's maximum moved)
#pragma unroll
                    for(int i = 0; i < 4; ++i) out[i] = __fmul_rn(out[i], alpha[i >> 1]);
                }
#pragma unroll
                for(int i = 0; i < 4; ++i) out[i] = fmaf(o[c][i], beta[i >> 1], out[i]);
            }
        }
    }
    kc::cp_async_wait<0>();

    // -- the result: output tile 2 c + e holds value columns 16 c + 2 (its column) + e
#pragma unroll
    for(int h = 0; h < 2; ++h) {
        float sum = kc::softmax_row_total(l[h]), top = m[h], keep = 1.0f;
        if(!live[h]) continue;
        const int head = kvh * g + row[h] % g;
        if(p.sinks) {
            const kc::SoftmaxFold2 f = kc::softmax_sink2(top, sum, p.sinks[head]);
            top = f.m, sum = f.l, keep = f.keep;
        }
        __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(p.out) + (row[h] / g) * p.stride_ot + head * p.stride_oh;
#pragma unroll
        for(int c = 0; c < CH; ++c)
#pragma unroll
            for(int i = 0; i < 2; ++i) {
                const float x = kc::softmax_finish(__fmul_rn(acc[2 * c][2 * h + i], keep), sum);
                const float y = kc::softmax_finish(__fmul_rn(acc[2 * c + 1][2 * h + i], keep), sum);
                *reinterpret_cast<uint32_t*>(out + 16 * c + 2 * (2 * tig + i)) = kc::pack_bf16x2(x, y);
            }
        if(p.lse && tig == 0) p.lse[(long long)(row[h] / g) * p.hq + head] = kc::softmax_lse2(top, sum);
    }
}

#ifndef CRIT_VARIANT_SMEM
#define CRIT_VARIANT_SMEM 101376  // the GPU's shared memory a block (opt-in), as cuda_window.cu: a build check names none
#endif
// A configuration: warps (0: four) and stages (0: two; fewer where the GPU's shared memory does not hold them).
struct Knobs { int warps, stages; };
#define CW_LOW(i, warps, stages) Knobs{warps, stages},
constexpr Knobs kLow[] = {CRIT_CONFIGS_cuda_low_prefill(CW_LOW)};
constexpr int NL = sizeof(kLow) / sizeof(kLow[0]);

template <int I, bool POW2>
int launch(const LowParams* p, cudaStream_t stream) {
    constexpr int WARPS = kLow[I].warps ? kLow[I].warps : 4;
    constexpr int WANT = kLow[I].stages ? kLow[I].stages : 2, FIT = CRIT_VARIANT_SMEM / STAGE;
    constexpr int STAGES = WANT <= FIT ? WANT : (FIT < 2 ? 2 : FIT);
    static kc::PerDevice<cudaError_t> optin;
    const cudaError_t e = kc::shared_memory_optin(optin, cw_low<WARPS, STAGES, POW2>, STAGES * STAGE);
    if(e != cudaSuccess) return int(e);
    const int rows = p->cols * (p->hq / p->hkv);
    cw_low<WARPS, STAGES, POW2><<<dim3((rows + 16 * WARPS - 1) / (16 * WARPS), p->hkv), WARPS * 32, STAGES * STAGE,
                                  stream>>>(*p);
    return int(cudaGetLastError());
}

template <int I = 0>
int launch_config(int i, const LowParams* p, cudaStream_t stream) {
    if constexpr(I < NL) {
        if(i != I) return launch_config<I + 1>(i, p, stream);
        return (p->page & (p->page - 1)) == 0 ? launch<I, true>(p, stream) : launch<I, false>(p, stream);
    } else return int(cudaErrorInvalidValue);
}

}  // namespace

extern "C" int crit_cl_params_size() { return int(sizeof(LowParams)); }

extern "C" int crit_cl_launch(const LowParams* p, void* stream) {
    const int i = crit_lookup_cuda_low_prefill(D, p->hq, p->hkv, p->page, KIND, p->cols);
    return launch_config(i, p, static_cast<cudaStream_t>(stream));
}

extern "C" const char* crit_cl_error(int e) { return cudaGetErrorString(static_cast<cudaError_t>(e)); }
#endif
