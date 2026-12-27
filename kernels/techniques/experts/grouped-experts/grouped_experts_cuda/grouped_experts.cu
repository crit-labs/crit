// Routed SwiGLU experts over bundles (grouped_experts.h). BF16 mma.sync m16n8k16 (sm_80 and newer) for every weight
// format: a warp owns 16 output rows of one expert and every route of its item, so each output is the same chain of
// MMAs whether its item holds 1 route or 32, and decode rows and prompt chunks compute the same function.
#include "grouped_experts.h"
#include "plan.cuh"
#include "crit_formats.h"
#include "crit_tuning.h"
#include "crit_kcore/epilogue.cuh"
#include "crit_kcore/formats.cuh"
#include "crit_kcore/load.cuh"
#include "crit_kcore/mma.cuh"
#include "crit_kcore/reduce.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace crit::techniques::grouped_experts {
namespace {

namespace kc = crit::kcore;   // the kernel core: decoders, the MMA, cp.async, reductions, declared functions

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

constexpr int kPad = 8;   // BF16 elements of padding per staged route row (16 bytes): conflict-free fragment loads

// ----------------------------------------------------------------------------------------------- weight tiles

template <int F>
constexpr bool kZp = F == int(Format::int4_zp);   // INT4 with a zero point: two BF16 parts a value, two MMAs
template <int F>   // E4M3 codes a byte a weight: the FP8 formats, MXFP8's exponent a 32 beside them
constexpr bool kFp8 = F == int(Format::fp8_channel) || F == int(Format::fp8_block) || F == int(Format::mxfp8);

template <int F>
struct Raw {
    uint32_t w[F == int(Format::bf16) ? 8 : kFp8<F> ? 4 : 2];
    uint32_t s;
};

template <int F, int TILES>
__host__ __device__ constexpr int depth() {   // 64-k blocks of weights in flight per warp (deeper with fewer rows)
    return F == int(Format::bf16) ? (TILES == 1 ? 3 : 2)
           : kFp8<F> ? (TILES == 1 ? 4 : 3)
           : (TILES == 1 ? 6 : 4);
}

// The lane's scale word of a 4-bit format's weights k .. k + 15 of `row` (int4_zp: its scale and zero point).
template <int F>
__device__ __forceinline__ uint32_t load_scale(const std::uint8_t* scales, int row, int K, int k,
                                               const std::uint8_t* zeros = nullptr, int group = 0) {
    if constexpr(kZp<F>) {
        const long long at = static_cast<long long>(row) * (K / group) + k / group;
        return uint32_t(__ldg(reinterpret_cast<const uint16_t*>(scales) + at)) | (uint32_t(__ldg(zeros + at)) << 16);
    } else if constexpr(F == int(Format::mxfp4) || F == int(Format::mxfp8)) {
        return __ldg(scales + static_cast<long long>(row) * (K / 32) + k / 32);
    } else {
        return __ldg(scales + static_cast<long long>(row) * (K / 16) + k / 16);
    }
}

// The lane's 16 weights k .. k + 15 of `row` (k a multiple of 16).
template <int F>
__device__ __forceinline__ Raw<F> load_raw(const std::uint8_t* codes, const std::uint8_t* scales, int row, int K,
                                           int k, const std::uint8_t* zeros = nullptr, int group = 0) {
    Raw<F> r;
    if constexpr(F == int(Format::bf16)) {
        const uint4* p = reinterpret_cast<const uint4*>(codes + (static_cast<long long>(row) * K + k) * 2);
        const uint4 a = __ldg(p), b = __ldg(p + 1);
        r.w[0] = a.x; r.w[1] = a.y; r.w[2] = a.z; r.w[3] = a.w;
        r.w[4] = b.x; r.w[5] = b.y; r.w[6] = b.z; r.w[7] = b.w;
        r.s = 0;
    } else if constexpr(kFp8<F>) {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(codes + static_cast<long long>(row) * K + k));
        r.w[0] = a.x; r.w[1] = a.y; r.w[2] = a.z; r.w[3] = a.w;
        r.s = F == int(Format::mxfp8) ? load_scale<F>(scales, row, K, k) : 0;
    } else {
        const uint2 a = __ldg(reinterpret_cast<const uint2*>(codes + static_cast<long long>(row) * (K / 2) + k / 2));
        r.w[0] = a.x; r.w[1] = a.y;
        r.s = load_scale<F>(scales, row, K, k, zeros, group);
    }
    return r;
}

// int4_zp's 16 weights as 8 BF16 pairs hi and 8 lo (element order), hi + lo exact (the kernel core's split decoder).
template <int F>
__device__ __forceinline__ void decode_split(const Raw<F>& r, uint32_t* hi, uint32_t* lo) {
    const int zero = int(r.s >> 16);
    const float s = kc::f16_value(r.s);
    kc::int4x8_zp_to_bf16x2_split(r.w[0], zero, s, hi, lo);
    kc::int4x8_zp_to_bf16x2_split(r.w[1], zero, s, hi + 4, lo + 4);
}

// Raw weights as 8 BF16 pairs (element order), exact.
template <int F>
__device__ __forceinline__ void decode(const Raw<F>& r, uint32_t* f) {
    if constexpr(F == int(Format::bf16)) {
#pragma unroll
        for(int i = 0; i < 8; ++i) f[i] = r.w[i];
    } else if constexpr(kFp8<F>) {
#pragma unroll
        for(int i = 0; i < 4; ++i) kc::e4m3x4_to_bf16x2(r.w[i], f + 2 * i);
        if constexpr(F == int(Format::mxfp8)) {   // times a power of two: exact in BF16
            const bf162 s2 = kc::e8m0_bf16x2(r.s);
#pragma unroll
            for(int i = 0; i < 8; ++i) f[i] = kc::u32_of(__hmul2(kc::bf162_of(f[i]), s2));
        }
    } else if constexpr(F == int(Format::int4)) {
        const bf16 s = __float2bfloat16_rn(kc::e4m3_value(r.s));
        const bf162 s2 = __halves2bfloat162(s, s);
        kc::int4x8_to_bf16x2_scaled(r.w[0], s2, f);
        kc::int4x8_to_bf16x2_scaled(r.w[1], s2, f + 4);
    } else {
        bf162 s2;
        if constexpr(F == int(Format::mxfp4)) {
            s2 = kc::e8m0_bf16x2(r.s);
        } else {
            const bf16 s = __float2bfloat16_rn(kc::e4m3_value(r.s));
            s2 = __halves2bfloat162(s, s);
        }
        kc::e2m1x8_to_bf16x2(r.w[0], f);
        kc::e2m1x8_to_bf16x2(r.w[1], f + 4);
#pragma unroll
        for(int i = 0; i < 8; ++i) f[i] = kc::u32_of(__hmul2(kc::bf162_of(f[i]), s2));
    }
}

// 4-bit codes through a table in shared memory (kc::four_bit_pair_table): byte -> the BF16 pair of its two codes (low
// nibble first), exact; the decode items' weights cost a lookup and a multiply a pair.
template <int F>
constexpr bool kFour = F == int(Format::nvfp4) || F == int(Format::int4) || F == int(Format::mxfp4);

template <int F>
__device__ __forceinline__ void decode_table(const Raw<F>& r, const uint32_t* table, uint32_t* f) {
    bf162 s2;
    if constexpr(F == int(Format::mxfp4)) {
        s2 = kc::e8m0_bf16x2(r.s);
    } else {
        const bf16 s = __float2bfloat16_rn(kc::e4m3_value(r.s));
        s2 = __halves2bfloat162(s, s);
    }
#pragma unroll
    for(int w = 0; w < 2; ++w)
#pragma unroll
        for(int i = 0; i < 4; ++i)
            f[4 * w + i] = kc::u32_of(__hmul2(kc::bf162_of(table[(r.w[w] >> (8 * i)) & 0xFFu]), s2));
}

// ----------------------------------------------------------------------------------------------- the expert pass

struct Pass {
    const std::uint8_t* store;
    Layout layout;
    const int* item_slot;
    const int* item_routes;
    const int* item_count;
    const bf16* in;      // gate/up: x [tokens][hidden]; down: h [routes][inter]
    int in_div;          // a route's input row is route / in_div (top for gate/up, 1 for down)
    void* out;           // gate/up: h BF16 [routes][inter]; down: y FP32 [routes][hidden]
    int chunk;           // k values staged per pass (a multiple of 64)
};

template <int F, bool A4, bool GATEUP>
__device__ __forceinline__ float row_factor(const std::uint8_t* bundle, const Layout& L, int row) {
    if constexpr(F == int(Format::fp8_channel)) {
        return reinterpret_cast<const float*>(bundle + (GATEUP ? L.gate_up_scale : L.down_scale))[row];
    } else if constexpr(F == int(Format::nvfp4) || F == int(Format::int4)) {
        float f = reinterpret_cast<const float*>(bundle + (GATEUP ? L.gate_up_inverse : L.down_inverse))[row];
        if constexpr(A4) f = __fmul_rn(f, reinterpret_cast<const float*>(bundle + L.input)[GATEUP ? 2 : 3]);
        return f;
    } else {
        return 1.0f;
    }
}

// The item's 16-bit inputs k0 .. k0 + count into shared memory asynchronously (cp.async, zero-filled past the routes):
// the next chunk lands while the current one computes.
__device__ __forceinline__ void stage_async(const Pass& p, const int* routes, int rows, int K, int k0, int count,
                                            bf16* tile) {
    const int width = p.chunk + kPad, per = count / 8;
    for(int i = threadIdx.x; i < rows * per; i += blockDim.x) {
        const int j = i / per, c = (i % per) * 8, r = routes[j];
        const bf16* src = p.in + static_cast<long long>(r >= 0 ? r / p.in_div : 0) * K + k0 + c;
        kc::cp_async16(tile + j * width + c, src, r >= 0);
    }
    kc::cp_async_commit();
}

// The fp8:block scale-grid row of a matrix row: gate/up holds gate's grid and then up's ([2 ceil(I / 128)][ceil(H /
// 128)]), so an inter width of 64 mod 128 keeps gate and up blocks apart; down's grid is its own.
template <bool GATEUP>
__device__ __forceinline__ int block_row(int row, int inter) {
    if constexpr(GATEUP) return row < inter ? row / 128 : (inter + 127) / 128 + (row - inter) / 128;
    return row / 128;
}

// One block: item blockIdx.y, WARPS warps of TILES MMA row tiles each: down, 16 output rows a tile; gate/up, 8 inter
// rows a tile, its 8 gate rows over the same 8 up rows, so a lane holds both halves of its SwiGLU. Which rows a warp
// owns changes no output's MMA chain, so decode (TILES 1: more warps an expert) and prompt (TILES 2) agree bit for bit.
// DEPTH: 64-k blocks of weights in flight per warp (0: the format's depth<F, TILES>()). READ (decode items; the
// kernel's 1 or 2): how a warp asks for its weights, 1 a 64-k block at a time (8 bytes a lane of a 4-bit format, 16 of
// FP8), 2 128 bytes of a row at a time (4 blocks of a 4-bit format, 2 of FP8; BF16's blocks are 128 bytes already);
// the knob's 0 is the launch's choice by the pass's K (2 from kLineK on). The knobs (kernel.json's structures decode,
// prompt and prompt-wide: WARPS, TILES, DEPTH, READ and the staged chunk) change no output's operations or their
// order: every configuration gives the same bits.
constexpr int kLineK = 256;   // READ 0: a pass of this many k values or more (a whole request of either format)
template <int F, int NT, int TILES, int WARPS, int DEPTH, bool GATEUP, bool A4, int READ>
__global__ void __launch_bounds__(WARPS * 32) expert_kernel(Pass p) {
    kc::griddep_start();   // every kernel of the experts' chain launches as the one before's programmatic dependent
    constexpr int R = 8 * NT, ROWS = 2 * TILES, D = DEPTH > 0 ? DEPTH : depth<F, TILES>();
    static_assert(TILES == 1 || TILES % 2 == 0, "W4A4's 16-row blocks are a warp pair (TILES 1) or tile pairs");
    static_assert(!(A4 && GATEUP && TILES == 1) || WARPS % 2 == 0, "W4A4 pairs warps for a 16-row block");
    constexpr bool kBlock = F == int(Format::fp8_block);
    extern __shared__ __align__(16) unsigned char smem[];
    bf16* tile = reinterpret_cast<bf16*>(smem);
    __shared__ int routes[R];
    constexpr bool kTable = NT == 1 && kFour<F>;   // decode items: 4-bit codes through a shared table
    __shared__ uint32_t table[kTable ? 256 : 1];
    const int u = blockIdx.y;
    if(u >= *p.item_count) return;
    for(int j = threadIdx.x; j < R; j += blockDim.x) routes[j] = p.item_routes[static_cast<long long>(u) * R + j];
    if constexpr(kTable) kc::four_bit_pair_table<F == int(Format::int4)>(table);
    __syncthreads();
    int active = 0;
#pragma unroll
    for(int n = 0; n < NT; ++n)
        if(routes[8 * n] >= 0) active = n + 1;
    const Layout& L = p.layout;
    const std::uint8_t* bundle = p.store + static_cast<long long>(p.item_slot[u]) * L.bytes;
    const int H = L.hidden, I = L.inter;
    const int K = GATEUP ? H : I, M = GATEUP ? I : H;
    const std::uint8_t* codes = bundle + (GATEUP ? L.gate_up : L.down);
    const std::uint8_t* scales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale);
    const std::uint8_t* zeros = kZp<F> ? bundle + (GATEUP ? L.gate_up_inverse : L.down_inverse) : nullptr;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int r0 = (blockIdx.x * WARPS + warp) * (GATEUP ? 8 : 16) * TILES;
    const bool live = r0 < M;
    int rows[ROWS];
#pragma unroll
    for(int t = 0; t < TILES; ++t) {
        if constexpr(GATEUP) {
            rows[2 * t] = r0 + 8 * t + g;
            rows[2 * t + 1] = up_row0(L) + r0 + 8 * t + g;
        } else {
            rows[2 * t] = r0 + 16 * t + g;
            rows[2 * t + 1] = r0 + 16 * t + 8 + g;
        }
    }
    float acc[TILES][NT][4], part[kBlock ? TILES : 1][kBlock ? NT : 1][4];
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NT; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = 0.0f;
    if constexpr(kBlock) {
#pragma unroll
        for(int t = 0; t < TILES; ++t)
#pragma unroll
            for(int n = 0; n < NT; ++n)
#pragma unroll
                for(int i = 0; i < 4; ++i) part[t][n][i] = 0.0f;
    }
    const int blocks = K / 64, width = p.chunk + kPad;
    // Decode items (one n-tile) read their B fragments straight from global memory (the routes' rows of x or h, or
    // the routes' W4A4 operands a pre-pass quantized): no staging, no barrier in the k loop; the same operands.
    constexpr bool kDirect = NT == 1;
    // Prompt items stage chunk c + 1 into the other half of shared memory while chunk c computes (W4A4 inputs come
    // quantized once per route from a4_inputs, so every input is plain BF16 here).
    constexpr bool kAsync = !kDirect;
    const bf16* brow = nullptr;
    if constexpr(kDirect) {
        const int r = routes[g];
        brow = r >= 0 ? p.in + static_cast<long long>(r / p.in_div) * K + 16 * t4 : nullptr;
    }
    // One 64-k block's decode and MMAs from its operands in registers: the weights `raw` of the warp's rows and (decode
    // items) the routes' inputs `b_now`. Every path below runs it for blocks 0 .. blocks - 1 in order.
    const int tile_elems = 8 * NT * width;
    auto block = [&](int kb, const Raw<F>* raw, const uint4* b_now) {
        const int k = 64 * kb, kk = k % p.chunk;
        uint32_t fr[ROWS][8], fl[kZp<F> ? ROWS : 1][8];
#pragma unroll
        for(int r = 0; r < ROWS; ++r) {
            if constexpr(kZp<F>) decode_split<F>(raw[r], fr[r], fl[r]);
            else if constexpr(kTable) decode_table<F>(raw[r], table, fr[r]);
            else decode<F>(raw[r], fr[r]);
        }
#pragma unroll
        for(int n = 0; n < NT; ++n) {
            if(n >= active) break;
            uint4 v0, v1;
            if constexpr(kDirect) {
                v0 = b_now[0];
                v1 = b_now[1];
            } else {
                const bf16* half = kAsync ? tile + ((k / p.chunk) & 1) * tile_elems : tile;
                const uint4* bp = reinterpret_cast<const uint4*>(half + (8 * n + g) * width + kk + 16 * t4);
                v0 = bp[0];
                v1 = bp[1];
            }
            const uint32_t bw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};   // route 8n + g
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int s = 0; s < 4; ++s) {
                    kc::mma_bf16_m16n8k16(kBlock ? part[kBlock ? t : 0][kBlock ? n : 0] : acc[t][n],
                                          fr[2 * t][2 * s], fr[2 * t + 1][2 * s], fr[2 * t][2 * s + 1],
                                          fr[2 * t + 1][2 * s + 1], bw[2 * s], bw[2 * s + 1]);
                    if constexpr(kZp<F>)   // the same MMA on the weights' lo parts
                        kc::mma_bf16_m16n8k16(acc[t][n], fl[2 * t][2 * s], fl[2 * t + 1][2 * s],
                                              fl[2 * t][2 * s + 1], fl[2 * t + 1][2 * s + 1], bw[2 * s],
                                              bw[2 * s + 1]);
                }
        }
        if constexpr(kBlock) {
            if((kb & 1) || kb + 1 == blocks) {   // the end of a 128-k scale block
                const int kblocks = (K + 127) / 128;
                const float* bs = reinterpret_cast<const float*>(scales);
#pragma unroll
                for(int t = 0; t < TILES; ++t) {
                    const float s_lo = bs[block_row<GATEUP>(rows[2 * t], I) * kblocks + kb / 2];
                    const float s_hi = bs[block_row<GATEUP>(rows[2 * t + 1], I) * kblocks + kb / 2];
#pragma unroll
                    for(int n = 0; n < NT; ++n) {
                        if(n >= active) break;
#pragma unroll
                        for(int i = 0; i < 4; ++i) {
                            acc[t][n][i] = __fmaf_rn(part[t][n][i], i < 2 ? s_lo : s_hi, acc[t][n][i]);
                            part[t][n][i] = 0.0f;
                        }
                    }
                }
            }
        }
    };
    // The routes' inputs of block kb (decode items), zeros for a lane without a route.
    auto inputs = [&](int kb, uint4* into) {
        if(brow) {
            into[0] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * kb));
            into[1] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * kb) + 1);
        } else {
            into[0] = into[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // Decode items may ask for 128 bytes of a row at a time (READ 2): the weights of kGroup blocks loaded together
    // (each lane its bytes of every one, as load_raw gives them), S such steps in flight (the D blocks of the other
    // path); the blocks past the last whole step are read alone. The same operands in the same MMAs: the other path's
    // bits. What it buys is the size of a request: a block at a time, a warp asks for 32 bytes of a row (a 4-bit
    // format) or 64 (FP8), the rest of the same cache lines one block later, and a decode pass is a few warps a
    // multiprocessor, each waiting on its own chain of such requests. RTX 5090, weights from DRAM, by blocks and by
    // 128 bytes: NVFP4 2560 x 640 experts, gate/up at 1 / 4 / 8 tokens 28.4 / 93.2 / 182.5 us and 16.8 / 50.2 / 95.9
    // (0.65 and 1.1 to 1.5 TB/s), down 10.5 / 29.3 / 50.0 and 10.2 / 26.6 / 46.0; FP8 4096 x 1536 gate/up at 1 / 4
    // tokens 74.5 / 263.7 and 63.0 / 217.6. 64 bytes a request (two 4-bit blocks) gave 20.3 us where 128 give 16.8,
    // 192 and 256 give 18; BF16 blocks are 128 bytes and gain nothing from 256.
    constexpr bool kLines = kDirect && F != int(Format::bf16) && READ == 2;
    auto by_lines = [&]() {
        if constexpr(kLines) {   // (the other kernels instantiate nothing here)
            constexpr int kGroup = (kFour<F> || kZp<F>) ? 4 : 2, S = D > kGroup ? D / kGroup : 1;
            const int steps = live ? blocks / kGroup : 0;   // a warp past the matrix's rows multiplies nothing
            Raw<F> ring[S][kGroup][ROWS];
            uint4 bring[S][kGroup][2];
            auto fetch = [&](int st, int slot) {
#pragma unroll
                for(int h = 0; h < kGroup; ++h) {
#pragma unroll
                    for(int r = 0; r < ROWS; ++r)
                        ring[slot][h][r] = load_raw<F>(codes, scales, rows[r], K, 64 * (kGroup * st + h) + 16 * t4, zeros,
                                                       L.group);
                    inputs(kGroup * st + h, bring[slot][h]);
                }
            };
#pragma unroll
            for(int d = 0; d < S; ++d)
                if(d < steps) fetch(d, d);
            for(int s0 = 0; s0 < steps; s0 += S) {
#pragma unroll
                for(int d = 0; d < S; ++d) {
                    const int st = s0 + d;
                    if(st >= steps) break;
                    Raw<F> raw[kGroup][ROWS];
                    uint4 b_now[kGroup][2];
#pragma unroll
                    for(int h = 0; h < kGroup; ++h) {
#pragma unroll
                        for(int r = 0; r < ROWS; ++r) raw[h][r] = ring[d][h][r];
                        b_now[h][0] = bring[d][h][0];
                        b_now[h][1] = bring[d][h][1];
                    }
                    if(st + S < steps) fetch(st + S, d);
#pragma unroll
                    for(int h = 0; h < kGroup; ++h) block(kGroup * st + h, raw[h], b_now[h]);
                }
            }
            for(int kb = steps * kGroup; live && kb < blocks; ++kb) {
                Raw<F> raw[ROWS];
                uint4 b_now[2];
#pragma unroll
                for(int r = 0; r < ROWS; ++r)
                    raw[r] = load_raw<F>(codes, scales, rows[r], K, 64 * kb + 16 * t4, zeros, L.group);
                inputs(kb, b_now);
                block(kb, raw, b_now);
            }
        }
    };
    // A block at a time (READ 1, prompt items, BF16): D blocks of weights in flight.
    auto by_blocks = [&]() {
        Raw<F> ring[D][ROWS];
        uint4 bring[kDirect ? D : 1][2];   // decode items: B operands in flight as deep as the weights
        if(live) {
#pragma unroll
            for(int d = 0; d < D; ++d)
                if(d < blocks) {
#pragma unroll
                    for(int r = 0; r < ROWS; ++r)
                        ring[d][r] = load_raw<F>(codes, scales, rows[r], K, 64 * d + 16 * t4, zeros, L.group);
                    if constexpr(kDirect) {
                        if(brow) {
                            bring[d][0] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * d));
                            bring[d][1] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * d) + 1);
                        } else {
                            bring[d][0] = bring[d][1] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
        }
        if constexpr(kAsync) stage_async(p, routes, 8 * active, K, 0, K < p.chunk ? K : p.chunk, tile);
        for(int b0 = 0; b0 < blocks; b0 += D) {
#pragma unroll
            for(int d = 0; d < D; ++d) {
                const int kb = b0 + d;
                if(kb >= blocks) break;
                const int k = 64 * kb, kk = k % p.chunk;
                if(kAsync && kk == 0) {   // chunk k / chunk landed; every warp is done with the other half
                    kc::cp_async_wait_all();
                    __syncthreads();
                    const int next = k + p.chunk;
                    if(next < K)
                        stage_async(p, routes, 8 * active, K, next, K - next < p.chunk ? K - next : p.chunk,
                                    tile + ((next / p.chunk) & 1) * tile_elems);
                }
                if(!live) continue;
                uint32_t fr[ROWS][8], fl[kZp<F> ? ROWS : 1][8];
#pragma unroll
                for(int r = 0; r < ROWS; ++r) {
                    if constexpr(kZp<F>) decode_split<F>(ring[d][r], fr[r], fl[r]);
                    else if constexpr(kTable) decode_table<F>(ring[d][r], table, fr[r]);
                    else decode<F>(ring[d][r], fr[r]);
                }
                uint4 b_now[2];
                if constexpr(kDirect) {
                    b_now[0] = bring[d][0];
                    b_now[1] = bring[d][1];
                }
                if(kb + D < blocks) {
#pragma unroll
                    for(int r = 0; r < ROWS; ++r) ring[d][r] =
                            load_raw<F>(codes, scales, rows[r], K, 64 * (kb + D) + 16 * t4, zeros, L.group);
                    if constexpr(kDirect) {
                        if(brow) {
                            bring[d][0] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * (kb + D)));
                            bring[d][1] = __ldg(reinterpret_cast<const uint4*>(brow + 64 * (kb + D)) + 1);
                        }
                    }
                }
#pragma unroll
                for(int n = 0; n < NT; ++n) {
                    if(n >= active) break;
                    uint4 v0, v1;
                    if constexpr(kDirect) {
                        v0 = b_now[0];
                        v1 = b_now[1];
                    } else {
                        const bf16* half = kAsync ? tile + ((k / p.chunk) & 1) * tile_elems : tile;
                        const uint4* bp = reinterpret_cast<const uint4*>(half + (8 * n + g) * width + kk + 16 * t4);
                        v0 = bp[0];
                        v1 = bp[1];
                    }
                    const uint32_t bw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};   // route 8n + g
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
#pragma unroll
                        for(int s = 0; s < 4; ++s) {
                            kc::mma_bf16_m16n8k16(kBlock ? part[kBlock ? t : 0][kBlock ? n : 0] : acc[t][n],
                                                  fr[2 * t][2 * s], fr[2 * t + 1][2 * s], fr[2 * t][2 * s + 1],
                                                  fr[2 * t + 1][2 * s + 1], bw[2 * s], bw[2 * s + 1]);
                            if constexpr(kZp<F>)   // the same MMA on the weights' lo parts
                                kc::mma_bf16_m16n8k16(acc[t][n], fl[2 * t][2 * s], fl[2 * t + 1][2 * s],
                                                      fl[2 * t][2 * s + 1], fl[2 * t + 1][2 * s + 1], bw[2 * s],
                                                      bw[2 * s + 1]);
                        }
                }
                if constexpr(kBlock) {
                    if((kb & 1) || kb + 1 == blocks) {   // the end of a 128-k scale block
                        const int kblocks = (K + 127) / 128;
                        const float* bs = reinterpret_cast<const float*>(scales);
#pragma unroll
                        for(int t = 0; t < TILES; ++t) {
                            const float s_lo = bs[block_row<GATEUP>(rows[2 * t], I) * kblocks + kb / 2];
                            const float s_hi = bs[block_row<GATEUP>(rows[2 * t + 1], I) * kblocks + kb / 2];
#pragma unroll
                            for(int n = 0; n < NT; ++n) {
                                if(n >= active) break;
#pragma unroll
                                for(int i = 0; i < 4; ++i) {
                                    acc[t][n][i] = __fmaf_rn(part[t][n][i], i < 2 ? s_lo : s_hi, acc[t][n][i]);
                                    part[t][n][i] = 0.0f;
                                }
                            }
                        }
                    }
                }
            }
        }
    };
    if constexpr(kLines) by_lines();
    else by_blocks();
    if(!live && !(A4 && GATEUP && TILES == 1)) return;   // a W4A4 pair meets at its barriers (every gate/up warp lives)
    if constexpr(GATEUP) {
        // C fragment: c0, c1 = gate row rows[2t] for routes 2 t4, 2 t4 + 1; c2, c3 = up row rows[2t + 1], same routes.
        bf16* h = reinterpret_cast<bf16*>(p.out);
        float fg[TILES], fu[TILES];
#pragma unroll
        for(int t = 0; t < TILES; ++t) {
            fg[t] = row_factor<F, A4, true>(bundle, L, rows[2 * t]);
            fu[t] = row_factor<F, A4, true>(bundle, L, rows[2 * t + 1]);
        }
        const float g_dn = A4 ? reinterpret_cast<const float*>(bundle + L.input)[1] : 0.0f;
#pragma unroll
        for(int n = 0; n < NT; ++n) {
            if(n >= active) break;
#pragma unroll
            for(int c = 0; c < 2; ++c) {
                float hv[TILES];
#pragma unroll
                for(int t = 0; t < TILES; ++t)
                    hv[t] = L.activation == 1
                        ? kc::gelu_tanh_mul(__fmul_rn(acc[t][n][c], fg[t]), __fmul_rn(acc[t][n][2 + c], fu[t]))
                        : L.activation == 2
                        ? kc::softcapped_swiglu(__fmul_rn(acc[t][n][c], fg[t]), __fmul_rn(acc[t][n][2 + c], fu[t]),
                                                L.gate_cap, L.up_cap)
                        : L.activation == 4
                        ? kc::clamped_swiglu(__fmul_rn(acc[t][n][c], fg[t]), __fmul_rn(acc[t][n][2 + c], fu[t]),
                                             L.gate_cap, L.up_cap)
                        : L.activation == 3
                        ? kc::relu_mul(__fmul_rn(acc[t][n][c], fg[t]), __fmul_rn(acc[t][n][2 + c], fu[t]))
                        : kc::swiglu_declared(__fmul_rn(acc[t][n][c], fg[t]), __fmul_rn(acc[t][n][2 + c], fu[t]));
                if constexpr(A4) {   // a 16-row block of inter rows of this route: one block of the down's input
                    // Tiles 2q and 2q + 1 (rows r0 + 16q .. + 15) are one block; with one tile a warp, the block's other
                    // 8 rows are the paired warp's (warp ^ 1).
                    constexpr int kPairs = TILES == 1 ? 1 : TILES / 2;
                    float decoded[kPairs];
#pragma unroll
                    for(int q = 0; q < kPairs; ++q) {
                        float amax = 0.0f;
#pragma unroll
                        for(int t = 2 * q; t < (TILES == 1 ? 1 : 2 * q + 2); ++t) amax = kc::abs_max(amax, hv[t]);
#pragma unroll
                        for(int o = 4; o < 32; o <<= 1)   // warp_max_from<4>, NaN-carrying
                            amax = kc::abs_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        if constexpr(TILES == 1) {
                            __shared__ float pair[WARPS][8];
                            __syncthreads();
                            if(g == 0) pair[warp][2 * t4 + c] = amax;
                            __syncthreads();
                            amax = kc::abs_max(amax, pair[warp ^ 1][2 * t4 + c]);
                        }
                        decoded[q] = kc::nvfp4_block_scale(amax, g_dn);
                    }
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
                        hv[t] = kc::nvfp4_operand(hv[t], g_dn, decoded[TILES == 1 ? 0 : t / 2]);
                }
                const int r = routes[8 * n + 2 * t4 + c];
                if(r >= 0 && live) {
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
                        h[static_cast<long long>(r) * I + r0 + 8 * t + g] = __float2bfloat16_rn(hv[t]);
                }
            }
        }
    } else {
        float* y = reinterpret_cast<float*>(p.out);
        float f[ROWS];
#pragma unroll
        for(int r = 0; r < ROWS; ++r) f[r] = row_factor<F, A4, false>(bundle, L, rows[r]);
#pragma unroll
        for(int n = 0; n < NT; ++n) {
            if(n >= active) break;
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i) {
                    const int r = routes[8 * n + 2 * t4 + (i & 1)];
                    const int row = rows[2 * t + (i >> 1)];
                    if(r >= 0) y[static_cast<long long>(r) * H + row] = __fmul_rn(acc[t][n][i], f[2 * t + (i >> 1)]);
                }
        }
    }
}

// ----------------------------------------------------------------------------------------------- plans

// One block of P threads (a power of two >= routes): the routes sorted by (expert, route) by a bitonic sort in
// shared memory, then cut into items of `width` (plan.cuh's plan_block).
__global__ void plan_kernel(Plan p) {
    kc::griddep_start();
    plan_block(p);
}

// The larger plan's three launches (plan.cuh).
__global__ void count_routes_kernel(Plan p, int* counts) {
    kc::griddep_start();
    count_routes(p, counts);
}
__global__ void place_items_kernel(Plan p, int blocks, int* counts) {
    kc::griddep_start();
    place_items(p, blocks, counts);
}
__global__ void place_routes_kernel(Plan p, int blocks, const int* counts) {
    kc::griddep_start();
    place_routes(p, blocks, counts);
}

__global__ void items_kernel(const long long* order, const int* counts, const int* starts, const int* item_end,
                             int experts, const int* slots, Items items) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int u = static_cast<int>(i / items.width), j = static_cast<int>(i % items.width);
    if(u >= items.capacity) return;
    const int total = item_end[experts - 1];
    if(i == 0) {
        *items.count = total;
        if(items.first) items.first[total] = starts[experts - 1] + counts[experts - 1];
    }
    if(u >= total) {
        items.routes[i] = -1;
        return;
    }
    int lo = 0, hi = experts - 1;   // the first expert whose items end past u
    while(lo < hi) {
        const int mid = (lo + hi) / 2;
        if(item_end[mid] > u) hi = mid;
        else lo = mid + 1;
    }
    const int e = lo, base = e ? item_end[e - 1] : 0;
    const int pos = (u - base) * items.width + j;
    items.routes[i] = pos < counts[e] ? static_cast<int>(order[starts[e] + pos]) : -1;
    if(j == 0) {
        items.slot[u] = slots ? slots[e] : e;
        if(items.first) items.first[u] = starts[e] + pos;
    }
}

// out[t] = the sum of token t's routes; with add.out, add.out[t] = gated_add(that sum, add.rows[t], add.gate[t])
// instead (the kernel core's gated add, in add.out's type): a block's rows finished with the add that follows them.
__global__ void combine_kernel(const void* y, bool half, const long long* ids64, const int* ids32, const float* weights,
                               const int* slots, int experts, int top, int hidden, bool skip, float* out, Add add) {
    kc::griddep_start();
    const int t = blockIdx.y;
    const int c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    if(c >= hidden) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for(int j = 0; j < top; ++j) {
        const long long r = static_cast<long long>(t) * top + j;
        const long long e = ids64 ? ids64[r] : static_cast<long long>(ids32[r]);
        if(e < 0 || e >= experts || (skip && slots && slots[e] < 0)) continue;
        const float w = weights[r];
        float4 v;
        if(half) {
            const uint2 pair = *reinterpret_cast<const uint2*>(static_cast<const bf16*>(y) + r * hidden + c);
            v = make_float4(__uint_as_float(pair.x << 16), __uint_as_float(pair.x & 0xffff0000u),   // BF16 is FP32's
                            __uint_as_float(pair.y << 16), __uint_as_float(pair.y & 0xffff0000u));  // upper half
        } else {
            v = *reinterpret_cast<const float4*>(static_cast<const float*>(y) + r * hidden + c);
        }
        acc.x = __fmaf_rn(w, v.x, acc.x);
        acc.y = __fmaf_rn(w, v.y, acc.y);
        acc.z = __fmaf_rn(w, v.z, acc.z);
        acc.w = __fmaf_rn(w, v.w, acc.w);
    }
    if(!add.out) {
        *reinterpret_cast<float4*>(out + static_cast<long long>(t) * hidden + c) = acc;
        return;
    }
    const kc::Out rows = static_cast<kc::Out>(add.rows_kind), done = static_cast<kc::Out>(add.out_kind);
    const float g = add.act == kc::kNoGate ? 0.0f
                                           : kc::load(add.gate, static_cast<kc::Out>(add.gate_kind), t * add.gate_stride);
    const float sums[4] = {acc.x, acc.y, acc.z, acc.w};
#pragma unroll
    for(int i = 0; i < 4; ++i) {
        const float v = kc::load(add.rows, rows, t * add.rows_stride + c + i);
        kc::store(add.out, done, t * add.out_stride + c + i, kc::gated_add(sums[i], v, g, add.act));
    }
}

__global__ void quantize_kernel(const float* x, int rows, int cols, float g, std::int8_t* values, float* scales) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int blocks = cols / 16;
    if(i >= static_cast<long long>(rows) * blocks) return;
    const float* v = x + i * 16;
    float amax = 0.0f;
    for(int k = 0; k < 16; ++k) amax = kc::abs_max(amax, v[k]);
    const float decoded = kc::nvfp4_block_scale(amax, g);
    for(int k = 0; k < 16; ++k) {
        float value = 0.0f;
        if(decoded > 0.0f) {
            const float q = __fdiv_rn(__fmul_rn(v[k], g), decoded);
            const int code = kc::e2m1_code(fabsf(q));
            value = 2.0f * kc::e2m1_magnitude(code) * ((q < 0.0f && code) ? -1.0f : 1.0f);
        }
        values[i * 16 + k] = static_cast<std::int8_t>(value);
    }
    scales[i] = __fdiv_rn(decoded, g);
}

// Item u's routes' W4A4 gate/up operands for the direct decode pass: x quantized per route at its expert's input
// scale, e2m1 x decoded scale (exact BF16), [routes][hidden]; the function staging computes for prompt items.
__global__ void a4_inputs_kernel(const bf16* x, int top, const std::uint8_t* store, Layout L, Items it, bf16* out) {
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int H = L.hidden, blocks = H / 16;
    const int i = blockIdx.y * blockDim.x + threadIdx.x, j = i / blocks, b = i % blocks;
    if(j >= it.width) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + j];
    if(r < 0) return;
    const std::uint8_t* bundle = store + static_cast<long long>(it.slot[u]) * L.bytes;
    const float g = reinterpret_cast<const float*>(bundle + L.input)[0];
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<long long>(r / top) * H + 16 * b);
    const uint4 a = __ldg(src), c = __ldg(src + 1);
    const uint32_t words[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    float v[16], amax = 0.0f;
#pragma unroll
    for(int q = 0; q < 8; ++q) {
        const float2 f = __bfloat1622float2(kc::bf162_of(words[q]));
        v[2 * q] = f.x;
        v[2 * q + 1] = f.y;
        amax = kc::abs_max(kc::abs_max(amax, f.x), f.y);
    }
    const float decoded = kc::nvfp4_block_scale(amax, g);
    uint4 o[2];
    uint32_t* w = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for(int q = 0; q < 8; ++q)
        w[q] = kc::pack_bf16x2(kc::nvfp4_operand(v[2 * q], g, decoded), kc::nvfp4_operand(v[2 * q + 1], g, decoded));
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<long long>(r) * H + 16 * b);
    dst[0] = o[0];
    dst[1] = o[1];
}

// ------------------------------------------------------------------------------------------- the declared order
// crit's integer block order (host-expert-arithmetic's host_int.h, which crit's CPU expert tier computes): 4-bit
// weights as integers (2 x E2M1 or INT4) against activations quantized per block (2 x E2M1 per 16 at the expert's
// input scale for nvfp4, INT8 per 32 for int4); each 16-block's dot exact in int32 (dp4a); block b to lane b % 16,
// lane = fmaf(float(dot), fmul(weight scale, activation scale), lane), blocks ascending; the 16 lanes by the halving
// tree; times post[row] (0.25 / global scale for nvfp4, 1 / global scale for int4). SwiGLU and the intermediate's
// quantization are the declared ones. The same bits as the CPU tier's rows, whatever kernel or item computes a route.

constexpr int kDeclaredThreads = 128;

// Item u's routes' inputs, quantized at the route's expert's gate/up input scale: values int8 [routes][hidden],
// scales FP32 [routes][hidden / block].
template <bool INT4>
__global__ void declared_inputs_kernel(const bf16* x, int top, const std::uint8_t* store, Layout L, Items it,
                                       std::int8_t* values, float* scales) {
    constexpr int B = INT4 ? 32 : 16;
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int H = L.hidden, blocks = H / B;
    const int i = blockIdx.y * blockDim.x + threadIdx.x, j = i / blocks, b = i % blocks;
    if(j >= it.width) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + j];
    if(r < 0) return;
    const bf16* v = x + static_cast<long long>(r / top) * H + b * B;
    float f[B], amax = 0.0f;
#pragma unroll
    for(int k = 0; k < B; ++k) {
        f[k] = __bfloat162float(v[k]);
        amax = kc::abs_max(amax, f[k]);
    }
    std::int8_t* out = values + static_cast<long long>(r) * H + b * B;
    if constexpr(INT4) {
        const float d = __fdiv_rn(amax, 127.0f);
#pragma unroll
        for(int k = 0; k < B; ++k) {
            float q = d > 0.0f ? rintf(__fdiv_rn(f[k], d)) : 0.0f;
            q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
            out[k] = static_cast<std::int8_t>(q);
        }
        scales[static_cast<long long>(r) * blocks + b] = d;
    } else {
        const std::uint8_t* bundle = store + static_cast<long long>(it.slot[u]) * L.bytes;
        const float g = reinterpret_cast<const float*>(bundle + L.input)[0];
        const float decoded = kc::nvfp4_block_scale(amax, g);
#pragma unroll
        for(int k = 0; k < B; ++k) {
            int value = 0;
            if(decoded > 0.0f) {
                const float q = __fdiv_rn(__fmul_rn(f[k], g), decoded);
                const int code = kc::e2m1_code(fabsf(q));
                value = int(2.0f * kc::e2m1_magnitude(code));
                if(q < 0.0f && code) value = -value;
            }
            out[k] = static_cast<std::int8_t>(value);
        }
        scales[static_cast<long long>(r) * blocks + b] = __fdiv_rn(decoded, g);
    }
}

// The declared rows of item u's expert: a half-warp per output row, the item's routes 8 at a time.
template <bool INT4, bool GATEUP>
__global__ void __launch_bounds__(256) declared_rows_kernel(const std::int8_t* values, const float* ascales,
                                                            const std::uint8_t* store, Layout L, Items it, float* out) {
    __shared__ float scale_of[256];
    __shared__ int routes[64];
    const int u = blockIdx.y;
    if(u >= *it.count) return;
    for(int i = threadIdx.x; i < 256; i += blockDim.x) scale_of[i] = kc::e4m3_value(static_cast<uint32_t>(i));
    for(int j = threadIdx.x; j < it.width; j += blockDim.x) routes[j] = it.routes[static_cast<long long>(u) * it.width + j];
    __syncthreads();
    const int H = L.hidden, I = L.inter;
    const int K = GATEUP ? H : I, M = GATEUP ? gate_up_rows(L) : H;
    const int row = blockIdx.x * 16 + static_cast<int>(threadIdx.x) / 16;
    if(row >= M) return;   // the whole half-warp leaves together
    const unsigned lane = threadIdx.x % 16u, group = 0xffffu << (threadIdx.x % 32u & 16u);
    const std::uint8_t* bundle = store + static_cast<long long>(it.slot[u]) * L.bytes;
    const std::uint8_t* codes = bundle + (GATEUP ? L.gate_up : L.down) + static_cast<long long>(row) * (K / 2);
    const std::uint8_t* scales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale) + static_cast<long long>(row) * (K / 16);
    const float inverse = reinterpret_cast<const float*>(bundle + (GATEUP ? L.gate_up_inverse : L.down_inverse))[row];
    const float post = INT4 ? inverse : __fmul_rn(0.25f, inverse);
    constexpr int ratio = INT4 ? 2 : 1;
    const int blocks = K / 16, lds = K / (16 * ratio);
    if(it.width == 1 || routes[1] < 0) {   // one route, a decode row's: its loads go out several blocks at a time
        const int r = routes[0];
        if(r < 0) return;
        constexpr int ahead = 5;
        const std::int8_t* v = values + static_cast<long long>(r) * K;
        const float* a = ascales + static_cast<long long>(r) * lds;
        float acc = 0.0f;
        for(int b0 = static_cast<int>(lane); b0 < blocks; b0 += 16 * ahead) {
            uint2 q[ahead];
            int4 x[ahead];
            float ws[ahead], as[ahead];
#pragma unroll
            for(int i = 0; i < ahead; ++i) {
                const int b = b0 + 16 * i;
                if(b >= blocks) continue;
                q[i] = __ldg(reinterpret_cast<const uint2*>(codes + 8 * b));
                x[i] = __ldg(reinterpret_cast<const int4*>(v + 16 * b));
                ws[i] = scale_of[scales[b]];
                as[i] = a[b / ratio];
            }
#pragma unroll
            for(int i = 0; i < ahead; ++i) {
                if(b0 + 16 * i >= blocks) continue;
                int sum = __dp4a(kc::four_bit_int8x4(q[i].x & 0xffffu, INT4), x[i].x, 0);
                sum = __dp4a(kc::four_bit_int8x4(q[i].x >> 16, INT4), x[i].y, sum);
                sum = __dp4a(kc::four_bit_int8x4(q[i].y & 0xffffu, INT4), x[i].z, sum);
                sum = __dp4a(kc::four_bit_int8x4(q[i].y >> 16, INT4), x[i].w, sum);
                acc = __fmaf_rn(float(sum), __fmul_rn(ws[i], as[i]), acc);
            }
        }
        acc = kc::tree_sum_down<16>(acc, group);
        if(lane == 0) out[static_cast<long long>(r) * M + row] = __fmul_rn(acc, post);
        return;
    }
    for(int t0 = 0; t0 < it.width && routes[t0] >= 0; t0 += 8) {
        int r[8];
#pragma unroll
        for(int t = 0; t < 8; ++t) r[t] = t0 + t < it.width ? routes[t0 + t] : -1;
        float acc[8];
#pragma unroll
        for(int t = 0; t < 8; ++t) acc[t] = 0.0f;
        for(int b = static_cast<int>(lane); b < blocks; b += 16) {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(codes + 8 * b));
            const int w0 = kc::four_bit_int8x4(q.x & 0xffffu, INT4), w1 = kc::four_bit_int8x4(q.x >> 16, INT4);
            const int w2 = kc::four_bit_int8x4(q.y & 0xffffu, INT4), w3 = kc::four_bit_int8x4(q.y >> 16, INT4);
            const float ws = scale_of[scales[b]];
#pragma unroll
            for(int t = 0; t < 8; ++t) {
                if(r[t] < 0) continue;
                const int4 x = __ldg(reinterpret_cast<const int4*>(values + static_cast<long long>(r[t]) * K + 16 * b));
                int sum = __dp4a(w0, x.x, 0);
                sum = __dp4a(w1, x.y, sum);
                sum = __dp4a(w2, x.z, sum);
                sum = __dp4a(w3, x.w, sum);
                const float as = ascales[static_cast<long long>(r[t]) * lds + b / ratio];
                acc[t] = __fmaf_rn(float(sum), __fmul_rn(ws, as), acc[t]);
            }
        }
#pragma unroll
        for(int t = 0; t < 8; ++t) {
            float v = acc[t];
#pragma unroll
            v = kc::tree_sum_down<16>(v, group);
            if(lane == 0 && r[t] >= 0) out[static_cast<long long>(r[t]) * M + row] = __fmul_rn(v, post);
        }
    }
}

// The declared intermediate of item u's routes: SwiGLU of their gate/up rows (an ungated relu2 block: relu(u) * u of
// its up rows, gate_up [routes][inter]), quantized at the expert's down input scale (nvfp4, 2 x E2M1 per 16) or as
// INT8 per 32 (int4): values int8 [routes][inter], scales [routes][inter / block].
template <bool INT4>
__global__ void declared_intermediate_kernel(const float* gate_up, const std::uint8_t* store, Layout L, Items it,
                                             std::int8_t* values, float* scales) {
    constexpr int B = INT4 ? 32 : 16;
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int I = L.inter, blocks = I / B;
    const int i = blockIdx.y * blockDim.x + threadIdx.x, j = i / blocks, b = i % blocks;
    if(j >= it.width) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + j];
    if(r < 0) return;
    const bool ungated = L.activation == 3;
    const float* gu = gate_up + static_cast<long long>(r) * gate_up_rows(L) + b * B;
    float h[B], amax = 0.0f;
#pragma unroll
    for(int k = 0; k < B; ++k) {
        h[k] = ungated ? kc::relu_mul(gu[k], gu[k]) : kc::swiglu_declared(gu[k], gu[I + k]);
        amax = kc::abs_max(amax, h[k]);
    }
    std::int8_t* out = values + static_cast<long long>(r) * I + b * B;
    if constexpr(INT4) {
        const float d = __fdiv_rn(amax, 127.0f);
#pragma unroll
        for(int k = 0; k < B; ++k) {
            float q = d > 0.0f ? rintf(__fdiv_rn(h[k], d)) : 0.0f;
            q = q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q;
            out[k] = static_cast<std::int8_t>(q);
        }
        scales[static_cast<long long>(r) * blocks + b] = d;
    } else {
        const std::uint8_t* bundle = store + static_cast<long long>(it.slot[u]) * L.bytes;
        const float g = reinterpret_cast<const float*>(bundle + L.input)[1];
        const float decoded = kc::nvfp4_block_scale(amax, g);
#pragma unroll
        for(int k = 0; k < B; ++k) {
            int value = 0;
            if(decoded > 0.0f) {
                const float q = __fdiv_rn(__fmul_rn(h[k], g), decoded);
                const int code = kc::e2m1_code(fabsf(q));
                value = int(2.0f * kc::e2m1_magnitude(code));
                if(q < 0.0f && code) value = -value;
            }
            out[k] = static_cast<std::int8_t>(value);
        }
        scales[static_cast<long long>(r) * blocks + b] = __fdiv_rn(decoded, g);
    }
}

// ----------------------------------------------------------------------------------------------- launches

int chunk_for(int width, int K) {   // k values staged per pass (a multiple of 64): a decode item stages up to 1024
    if(width == 8) return K <= 1024 ? K : 1024;
    return 256;
}

// One configuration of one width: NT n-tiles of 8 routes an item (1: decode items of 8 routes, read straight from global
// memory; 4: prompt items of 32; 8: wide prompt items of 64), WARPS warps of TILES row tiles, DEPTH blocks in flight,
// CHUNK k values staged per pass (prompt items; decode items stage nothing).
template <int F, int NT, bool GATEUP, bool A4, int WARPS, int TILES, int DEPTH, int CHUNK, int READ>
cudaError_t launch(const Pass& base, const Items& items, cudaStream_t stream) {
    Pass p = base;
    const int K = GATEUP ? p.layout.hidden : p.layout.inter, M = GATEUP ? p.layout.inter : p.layout.hidden;
    p.chunk = NT == 1 ? chunk_for(items.width, K) : CHUNK;
    const int rows_per_block = WARPS * (GATEUP ? 8 : 16) * TILES;
    const dim3 grid((M + rows_per_block - 1) / rows_per_block, items.capacity);
    const size_t bytes = NT == 1 ? 0 : static_cast<size_t>(2) * (8 * NT) * (p.chunk + kPad) * sizeof(bf16);
    const dim3 block(WARPS * 32);
    if constexpr(READ == 0 && NT == 1 && F != int(Format::bf16)) {   // decode items below 128 bytes a block: by K
        if(K >= kLineK)
            return kc::launch_programmatic(expert_kernel<F, NT, TILES, WARPS, DEPTH, GATEUP, A4, 2>, grid, block, bytes,
                                           stream, p);
        return kc::launch_programmatic(expert_kernel<F, NT, TILES, WARPS, DEPTH, GATEUP, A4, 1>, grid, block, bytes,
                                       stream, p);
    } else {
        return kc::launch_programmatic(expert_kernel<F, NT, TILES, WARPS, DEPTH, GATEUP, A4, READ == 2 ? 2 : 1>, grid,
                                       block, bytes, stream, p);
    }
}

// The format's kernel of one configuration; BUILT false (a sweep build of another structure) instantiates nothing,
// and a build instantiates only the weight formats it compiled (crit_formats.h: kernel.json's formats).
template <bool BUILT, int NT, bool GATEUP, int WARPS, int TILES, int DEPTH, int CHUNK, int READ = 1>
cudaError_t formats(const Pass& p, bool a4, const Items& items, cudaStream_t stream) {
    if constexpr(!BUILT) {
        return cudaErrorNotSupported;
    } else {
#if CRIT_FORMAT_nvfp4
        if(a4) return launch<int(Format::nvfp4), NT, GATEUP, true, WARPS, TILES, DEPTH, CHUNK, READ>(p, items, stream);
#endif
#define CRIT_GX_CASE(FMT) \
    case int(FMT): return launch<int(FMT), NT, GATEUP, false, WARPS, TILES, DEPTH, CHUNK, READ>(p, items, stream);
        switch(static_cast<int>(p.layout.format)) {
#if CRIT_FORMAT_bf16
            CRIT_GX_CASE(Format::bf16)
#endif
#if CRIT_FORMAT_fp8_channel
            CRIT_GX_CASE(Format::fp8_channel)
#endif
#if CRIT_FORMAT_fp8_block
            CRIT_GX_CASE(Format::fp8_block)
#endif
#if CRIT_FORMAT_nvfp4
            CRIT_GX_CASE(Format::nvfp4)
#endif
#if CRIT_FORMAT_int4
            CRIT_GX_CASE(Format::int4)
#endif
#if CRIT_FORMAT_mxfp4
            CRIT_GX_CASE(Format::mxfp4)
#endif
#if CRIT_FORMAT_int4_zp
            CRIT_GX_CASE(Format::int4_zp)
#endif
#if CRIT_FORMAT_mxfp8
            CRIT_GX_CASE(Format::mxfp8)
#endif
            default:
                return cudaErrorInvalidValue;
        }
#undef CRIT_GX_CASE
    }
}

// A sweep build (CRIT_SWEEP_BUILD) holds several configurations of the structure it tunes and the defaults of the
// others (one configuration each): it instantiates only the tuned structure's kernels (every structure's when it holds
// only defaults), so a build of 24 configurations compiles 24 sets of format kernels, not 72.
#ifdef CRIT_SWEEP_BUILD
constexpr bool kTuning = CRIT_CONFIG_COUNT_decode > 1 || CRIT_CONFIG_COUNT_prompt > 1 ||
                         CRIT_CONFIG_COUNT_prompt_wide > 1;
constexpr bool kBuiltDecode = !kTuning || CRIT_CONFIG_COUNT_decode > 1;
constexpr bool kBuiltPrompt = !kTuning || CRIT_CONFIG_COUNT_prompt > 1;
constexpr bool kBuiltWide = !kTuning || CRIT_CONFIG_COUNT_prompt_wide > 1;
#else
constexpr bool kBuiltDecode = true, kBuiltPrompt = true, kBuiltWide = true;
#endif

// The configuration crit_tuning.h's table names for the item width's structure, the format, the pass, the shape and
// the call's token count (0, the defaults, where it names none).
template <bool GATEUP>
cudaError_t dispatch(const Pass& p, bool a4, const Items& items, int tokens, cudaStream_t stream) {
    if(a4 && p.layout.format != Format::nvfp4) return cudaErrorInvalidValue;
    const int f = static_cast<int>(p.layout.format), H = p.layout.hidden, I = p.layout.inter;
    const int rows = tokens > 0 ? tokens : 0;
    switch(items.width) {
        case 8:
            switch(crit_lookup_decode(f, a4 ? 1 : 0, GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_DECODE(index, warps, tiles, depth, read) \
    case index: return formats<kBuiltDecode, 1, GATEUP, warps, tiles, depth, 0, read>(p, a4, items, stream);
                CRIT_CONFIGS_decode(CRIT_GX_DECODE)
#undef CRIT_GX_DECODE
                default: return cudaErrorInvalidConfiguration;
            }
        case 32:
            switch(crit_lookup_prompt(f, a4 ? 1 : 0, GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_PROMPT(index, warps, tiles, depth, chunk) \
    case index: return formats<kBuiltPrompt, 4, GATEUP, warps, tiles, depth, chunk>(p, a4, items, stream);
                CRIT_CONFIGS_prompt(CRIT_GX_PROMPT)
#undef CRIT_GX_PROMPT
                default: return cudaErrorInvalidConfiguration;
            }
        case 64:
            switch(crit_lookup_prompt_wide(f, a4 ? 1 : 0, GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_WIDE(index, warps, tiles, depth, chunk) \
    case index: return formats<kBuiltWide, 8, GATEUP, warps, tiles, depth, chunk>(p, a4, items, stream);
                CRIT_CONFIGS_prompt_wide(CRIT_GX_WIDE)
#undef CRIT_GX_WIDE
                default: return cudaErrorInvalidConfiguration;
            }
        default:
            return cudaErrorInvalidValue;
    }
}

bool valid(const Layout& L) {
    return L.bytes > 0 && L.bytes % 16 == 0 && L.hidden >= 64 && L.inter >= 64 && L.hidden % 64 == 0 &&
           L.inter % 64 == 0 && L.gate_up >= 0 && L.down >= 0 &&
           (L.activation == 0 || L.activation == 1 || L.activation == 3 ||
            ((L.activation == 2 || L.activation == 4) && L.gate_cap > 0.0f && L.up_cap > 0.0f)) &&
           (L.format != Format::int4_zp ||
            (L.group >= 16 && L.group % 16 == 0 && L.hidden % L.group == 0 && L.inter % L.group == 0 &&
             L.gate_up_scale >= 0 && L.gate_up_inverse >= 0 && L.down_scale >= 0 && L.down_inverse >= 0));
}
bool valid(const Items& it) {
    return it.slot && it.routes && it.count && it.capacity >= 0 &&
           (it.width == 8 || it.width == 32 || it.width == 64 || (it.width == kWideRoutes && it.first));
}

}  // namespace

cudaError_t enqueue_plan(const long long* ids64, const int* ids32, int routes, int experts, const int* slots,
                         const Items& items, cudaStream_t stream) {
    if((!ids64 && !ids32) || routes < 0 || routes > kSmallPlanRoutes || experts < 1 || experts > kMaxExperts ||
       !valid(items))
        return cudaErrorInvalidValue;
    const int threads = plan_threads(routes);
    const Plan p{ids64, ids32, routes, experts, slots, items};
    return kc::launch_programmatic(plan_kernel, dim3(1), dim3(threads), threads * sizeof(unsigned), stream, p);
}

cudaError_t enqueue_sorted_plan(const long long* ids64, const int* ids32, int routes, int experts, const int* slots,
                                const Items& items, int* counts, cudaStream_t stream) {
    if((!ids64 && !ids32) || routes < 0 || experts < 1 || experts > kCountExperts || !counts || !valid(items))
        return cudaErrorInvalidValue;
    const Plan p{ids64, ids32, routes, experts, slots, items};
    const int blocks = (routes + kCountRoutes - 1) / kCountRoutes, threads = plan_threads(experts);
    if(blocks) {
        const cudaError_t e = kc::launch_programmatic(count_routes_kernel, dim3(blocks), dim3(kCountRoutes),
                                                      experts * sizeof(int), stream, p, counts);
        if(e != cudaSuccess) return e;
    }
    const cudaError_t e = kc::launch_programmatic(place_items_kernel, dim3(1), dim3(threads), 0, stream, p, blocks, counts);
    if(e != cudaSuccess || !blocks) return e;
    return kc::launch_programmatic(place_routes_kernel, dim3(blocks), dim3(kCountRoutes), kCountRoutes * sizeof(int), stream,
                                   p, blocks, static_cast<const int*>(counts));
}

cudaError_t enqueue_items(const long long* order, const int* counts, const int* starts, const int* item_end,
                          int experts, const int* slots, const Items& items, cudaStream_t stream) {
    if(!order || !counts || !starts || !item_end || experts < 1 || experts > kMaxExperts || !valid(items))
        return cudaErrorInvalidValue;
    const long long n = static_cast<long long>(items.capacity) * items.width;
    if(n == 0) return cudaSuccess;
    items_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(order, counts, starts, item_end, experts,
                                                                              slots, items);
    return cudaGetLastError();
}

cudaError_t enqueue_gate_up(const bf16* x, int top, const std::uint8_t* store, const Layout& layout, bool a4,
                            const Items& items, bf16* h, cudaStream_t stream, int tokens) {
    if(!x || top < 1 || !store || !h || !valid(layout) || !valid(items) || (a4 && layout.input < 0))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const Pass p{store, layout, items.slot, items.routes, items.count, x, top, h, 0};
    return dispatch<true>(p, a4, items, tokens, stream);
}

cudaError_t enqueue_down(const bf16* h, const std::uint8_t* store, const Layout& layout, bool a4, const Items& items,
                         float* y, cudaStream_t stream, int tokens) {
    if(!h || !store || !y || !valid(layout) || !valid(items) || (a4 && layout.input < 0)) return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const Pass p{store, layout, items.slot, items.routes, items.count, h, 1, y, 0};
    return dispatch<false>(p, a4, items, tokens, stream);
}

cudaError_t enqueue_combine(const void* y, bool half, const long long* ids64, const int* ids32, const float* weights,
                            const int* slots, int experts, int tokens, int top, int hidden, bool skip_negative,
                            float* out, cudaStream_t stream, const Add& add) {
    const bool adds = add.out != nullptr;
    if(!y || (!ids64 && !ids32) || !weights || (!out && !adds) || experts < 1 || tokens < 0 || top < 1 || hidden % 4)
        return cudaErrorInvalidValue;
    if(adds && (!add.rows || (add.act != kc::kNoGate && !add.gate) ||
                (add.act != kc::kNoGate && add.act != kc::kGateSigmoid && add.act != kc::kGateItself)))
        return cudaErrorInvalidValue;
    if(tokens == 0) return cudaSuccess;
    const dim3 grid((hidden / 4 + 127) / 128, tokens);
    return kc::launch_programmatic(combine_kernel, grid, dim3(128), 0, stream, y, half, ids64, ids32, weights, slots,
                                   experts, top, hidden, skip_negative, out, add);
}

cudaError_t enqueue_a4_inputs(const bf16* x, int top, const std::uint8_t* store, const Layout& layout,
                              const Items& items, bf16* out, cudaStream_t stream) {
    if(!x || top < 1 || !store || !out || !valid(layout) || !valid(items) || layout.format != Format::nvfp4 ||
       layout.input < 0)
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const int per = items.width * (layout.hidden / 16);
    const dim3 grid(items.capacity, (per + kDeclaredThreads - 1) / kDeclaredThreads);
    a4_inputs_kernel<<<grid, kDeclaredThreads, 0, stream>>>(x, top, store, layout, items, out);
    return cudaGetLastError();
}

cudaError_t enqueue_declared_inputs(const bf16* x, int top, const std::uint8_t* store, const Layout& layout,
                                    const Items& items, std::int8_t* values, float* scales, cudaStream_t stream) {
    const bool int4 = layout.format == Format::int4;
    if(!x || top < 1 || !store || !values || !scales || !valid(layout) || !valid(items) ||
       (!int4 && (layout.format != Format::nvfp4 || layout.input < 0)))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const int per = items.width * (layout.hidden / (int4 ? 32 : 16));
    const dim3 grid(items.capacity, (per + kDeclaredThreads - 1) / kDeclaredThreads);
    if(int4) declared_inputs_kernel<true><<<grid, kDeclaredThreads, 0, stream>>>(x, top, store, layout, items, values, scales);
    else declared_inputs_kernel<false><<<grid, kDeclaredThreads, 0, stream>>>(x, top, store, layout, items, values, scales);
    return cudaGetLastError();
}

cudaError_t enqueue_declared_rows(const std::int8_t* values, const float* scales, const std::uint8_t* store,
                                  const Layout& layout, bool gate_up, const Items& items, float* out,
                                  cudaStream_t stream) {
    const bool int4 = layout.format == Format::int4;
    if(!values || !scales || !store || !out || !valid(layout) || !valid(items) ||
       (!int4 && layout.format != Format::nvfp4))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const int rows = gate_up ? gate_up_rows(layout) : layout.hidden;
    const dim3 grid((rows + 15) / 16, items.capacity);
    if(int4 && gate_up) declared_rows_kernel<true, true><<<grid, 256, 0, stream>>>(values, scales, store, layout, items, out);
    else if(int4) declared_rows_kernel<true, false><<<grid, 256, 0, stream>>>(values, scales, store, layout, items, out);
    else if(gate_up) declared_rows_kernel<false, true><<<grid, 256, 0, stream>>>(values, scales, store, layout, items, out);
    else declared_rows_kernel<false, false><<<grid, 256, 0, stream>>>(values, scales, store, layout, items, out);
    return cudaGetLastError();
}

cudaError_t enqueue_declared_intermediate(const float* gate_up, const std::uint8_t* store, const Layout& layout,
                                          const Items& items, std::int8_t* values, float* scales, cudaStream_t stream) {
    const bool int4 = layout.format == Format::int4;
    if(!gate_up || !store || !values || !scales || !valid(layout) || !valid(items) ||
       (layout.activation != 0 && layout.activation != 3) ||
       (!int4 && (layout.format != Format::nvfp4 || layout.input < 0)))
        return cudaErrorInvalidValue;   // the declared order is SwiGLU's or relu2's: its host twin computes those
    if(items.capacity == 0) return cudaSuccess;
    const int per = items.width * (layout.inter / (int4 ? 32 : 16));
    const dim3 grid(items.capacity, (per + kDeclaredThreads - 1) / kDeclaredThreads);
    if(int4) declared_intermediate_kernel<true><<<grid, kDeclaredThreads, 0, stream>>>(gate_up, store, layout, items, values, scales);
    else declared_intermediate_kernel<false><<<grid, kDeclaredThreads, 0, stream>>>(gate_up, store, layout, items, values, scales);
    return cudaGetLastError();
}

cudaError_t enqueue_quantize_e2m1x2(const float* x, int rows, int cols, float global, std::int8_t* values,
                                    float* scales, cudaStream_t stream) {
    if(!x || !values || !scales || rows < 0 || cols % 16 || !(global > 0.0f)) return cudaErrorInvalidValue;
    const long long n = static_cast<long long>(rows) * (cols / 16);
    if(n == 0) return cudaSuccess;
    quantize_kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(x, rows, cols, global, values, scales);
    return cudaGetLastError();
}

}  // namespace crit::techniques::grouped_experts
