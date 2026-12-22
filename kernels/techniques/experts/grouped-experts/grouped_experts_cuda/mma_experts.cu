// Routed SwiGLU experts on the format's own tensor cores (grouped_experts.h, arithmetics "fp4" and "fp8"): one
// mainloop for two MMA atoms, each a decode/prompt structure pair (fp4-decode / fp4-prompt, fp8-decode /
// fp8-prompt), one function of a route and its expert.
//
// - FP4 (nvfp4 bundles with input scales): mma.sync kind::mxf4nvf4 m16n8k64 (the sm_120 family). The routes' gate/up
//   inputs are quantized once per route at the expert's gate/up input scale by crit's declared NVFP4 quantizer
//   (kc::nvfp4_quantize16: E2M1 codes and a UE4M3 block scale a 16-value block, the operands a4_inputs gives the BF16
//   path as e2m1 x decoded scale), into [routes][K / 2] codes and [routes][K / 16] scale bytes; the gate/up epilogue
//   quantizes the intermediate the same way at the down's input scale. The block scales ride in the MMA.
// - FP8 (fp8:channel and fp8:block bundles, W8A8): mma.sync e4m3 m16n8k32 (8.9 on; kind::mxf8f6f4 with unit scales on
//   the sm_120 family, kc::mma_e4m3_m16n8k32_fast). The routes' inputs and the intermediate are quantized per 128
//   values of a row to E4M3 at amax / 448 (crit's declared group quantizer, quantized-projections' fp8_block.h
//   quantize_group), codes [routes][K] and FP32 scales [routes][K / 128]; each 128-k block's sum (four MMAs from zero)
//   is folded into the output's running sum with one fmaf by the activation's scale times the weight's (fp8:block's
//   128 x 128 grid; fp8:channel's row scale multiplies the finished sum).
// - The weights the A operand (16 matrix rows a tile: down's 16 output rows, or gate/up's 8 gate rows over the same 8 up
//   rows, so a lane holds both halves of its SwiGLU), the routes the B operand (8 an n-tile). A lane reads 16 contiguous
//   bytes of each of its rows a 64-byte step (two MMAs: 128 k of FP4, 64 of FP8) and the quad's word transpose gives
//   every lane its fragments. K is cut into k_parts(K) parts at fixed 128-k block boundaries (a function of K
//   alone); every output is one chain a part, over its K in order, and the parts' sums are added in part order
//   (((p0 + p1) + p2) + p3, FP32), whatever its item, its tile or the rows beside it. Decode items run a block's
//   parts on separate warps (more warps on the GPU: one token's grid is small) and add them through shared memory;
//   prompt items run them one after another in a warp, adding each into a second accumulator. The item width (8 for
//   decode rows, 32 or 64 for prompt chunks), the warps, tiles, steps in flight and the staged chunk are speed only,
//   so a prompt item gives every route its decode item's bits.
// - The row factors, crit's declared SwiGLU or GELU's tanh form; the down rows' FP32 outputs unweighted per route;
//   each token's routes summed by combine (route order).
// Other arithmetics than the BF16 path's (the same operands for FP4's W4A4, quantized activations for FP8): not its
// bits.
#include "grouped_experts.h"
#include "plan.cuh"
#include "crit_formats.h"
#include "crit_tuning.h"
#include "crit_kcore/arch.cuh"
#include "crit_kcore/device.cuh"
#include "crit_kcore/epilogue.cuh"
#include "crit_kcore/formats.cuh"
#include "crit_kcore/load.cuh"
#include "crit_kcore/mma.cuh"
#include "crit_kcore/mma_fp8.cuh"
#include "crit_kcore/routing.cuh"
#include "crit_kcore/tasks.cuh"
#include "crit_kcore/tile.cuh"

namespace crit::techniques::grouped_experts {
namespace {

namespace kc = crit::kcore;
using bf16 = __nv_bfloat16;

enum : int { kFp4 = 0, kFp8 = 1 };
template <int A>
constexpr int kStepK = A == kFp4 ? 128 : 64;   // k values a 64-byte step of a row holds (two MMAs)
template <int A>
constexpr int kCodesPerByte = A == kFp4 ? 2 : 1;
constexpr int kGroup = 128;                    // FP8's activation groups and weight blocks: 128 k
constexpr int kCodePad = 16;   // bytes of padding a staged route row of codes: conflict-free fragment reads
constexpr int kScalePad = 8;   // ... and of scales

#if CRIT_KCORE_HAS_BLOCK_SCALED_MMA
constexpr bool kHasFp4 = true;
#else
constexpr bool kHasFp4 = false;
#endif
#if CRIT_KCORE_HAS_FP8_MMA
constexpr bool kHasFp8 = true;
#else
constexpr bool kHasFp8 = false;
#endif

struct MmaPass {
    const std::uint8_t* store;
    Layout layout;
    const int* item_slot;
    const int* item_routes;
    const int* item_count;
    const std::uint8_t* codes;    // the routes' operands: [routes][K / codes a byte]
    const void* scales;           // FP4: UE4M3 [routes][K / 16]; FP8: FP32 [routes][K / 128]
    void* out;                    // gate/up: FP4 the intermediate's codes [routes][inter / 2], FP8 h BF16
                                  // [routes][inter]; down: y FP32 [routes][hidden]
    std::uint8_t* out_scales;     // FP4 gate/up: the intermediate's scales [routes][inter / 16]
    int chunk;                    // k values a prompt item stages a pass (a multiple of 128)
    const float* rcp;             // FP4 with row scales: each route's 1 / g of its operands (fp4_rows_kernel), else
                                  // null (the bundle's input scales); gate/up then writes h BF16 for the next quantizer
    int terms;                    // FP4 with row scales: the operands' terms (1, or 2: [term 1 | term 2] a route row)
    bool half;                    // down: y in BF16 (each value rounded once) instead of FP32
};

__device__ __forceinline__ float input_scale(const std::uint8_t* bundle, const Layout& L, int i) {
    return reinterpret_cast<const float*>(bundle + L.input)[i];
}

// The FP8 weight scale of a matrix row and 128-k block: fp8:block's grid (gate/up holds gate's grid, then up's), 1 for
// fp8:channel (its row scale multiplies the finished sum).
template <bool GATEUP>
__device__ __forceinline__ float fp8_block_scale(const std::uint8_t* scales, const Layout& L, int row, int kb) {
    if(L.format != Format::fp8_block) return 1.0f;
    const int K = GATEUP ? L.hidden : L.inter, I = L.inter;
    const int kblocks = (K + 127) / 128;
    const int brow = GATEUP ? (row < I ? row / 128 : (I + 127) / 128 + (row - I) / 128) : row / 128;
    return __ldg(reinterpret_cast<const float*>(scales) + brow * kblocks + kb);
}

// The 16-value block v of a route at global scale g: two E2M1 codes a byte (8 bytes) and the UE4M3 scale byte.
__device__ __forceinline__ void quantize_block(const float* v, float g, uint2& codes, std::uint8_t& scale) {
    float amax = 0.0f;
#pragma unroll
    for(int i = 0; i < 16; ++i) amax = kc::abs_max(amax, v[i]);
    uint32_t c[16], s;
    kc::nvfp4_quantize16(v, amax, g, c, s);
    uint32_t w[2] = {0u, 0u};
#pragma unroll
    for(int i = 0; i < 16; ++i) w[i / 8] |= c[i] << (4 * (i % 8));
    codes = make_uint2(w[0], w[1]);
    scale = static_cast<std::uint8_t>(s);
}

// Route r's FP4 gate/up operands, its 16-value block b: x [tokens][hidden] BF16 (route r reads token r / top)
// quantized at its expert's gate/up input scale (the bundle in its slot) into the operands' row `row`.
__device__ __forceinline__ void fp4_input_block(const bf16* x, int top, const std::uint8_t* bundle, const Layout& L, int r,
                                                int row, int b, std::uint8_t* codes, std::uint8_t* scales) {
    const int H = L.hidden, blocks = H / 16;
    const float g = input_scale(bundle, L, 0);
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<long long>(r / top) * H + 16 * b);
    const uint4 a = __ldg(src), c = __ldg(src + 1);
    const uint32_t words[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
    float v[16];
#pragma unroll
    for(int q = 0; q < 8; ++q) {
        const float2 f = __bfloat1622float2(kc::bf162_of(words[q]));
        v[2 * q] = f.x;
        v[2 * q + 1] = f.y;
    }
    uint2 out;
    std::uint8_t s;
    quantize_block(v, g, out, s);
    *reinterpret_cast<uint2*>(codes + static_cast<long long>(row) * (H / 2) + 8 * b) = out;
    scales[static_cast<long long>(row) * blocks + b] = s;
}

// Item u's routes' FP4 gate/up operands (fp4_input_block). One thread a 16-value block of one route.
__global__ void fp4_inputs_kernel(const bf16* x, int top, const std::uint8_t* store, Layout L, Items it,
                                  std::uint8_t* codes, std::uint8_t* scales) {
    kc::griddep_start();   // a programmatic dependent of the plan (grouped_experts.cu)
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int blocks = L.hidden / 16;
    const int i = blockIdx.y * blockDim.x + threadIdx.x, j = i / blocks, b = i % blocks;
    if(j >= it.width) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + j];
    if(r < 0) return;
    fp4_input_block(x, top, store + static_cast<long long>(it.slot[u]) * L.bytes, L, r,
                    it.first ? it.first[u] + j : r, b, codes, scales);
}

// The plan (block 0, plan.cuh) and every planned route's FP4 gate/up operands (blocks 1 on: one thread a 16-value
// block of one route, fp4_input_block at the route's own expert) in one launch: the plan and fp4_inputs_kernel's
// values, one launch less.
__global__ void plan_fp4_inputs_kernel(Plan p, const bf16* x, int top, const std::uint8_t* store, Layout L,
                                       std::uint8_t* codes, std::uint8_t* scales) {
    kc::griddep_start();
    if(blockIdx.x == 0) {
        plan_block(p);
        return;
    }
    const int blocks = L.hidden / 16;
    const long long i = static_cast<long long>(blockIdx.x - 1) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(i / blocks), b = static_cast<int>(i % blocks);
    if(r >= p.routes) return;
    const int s = route_slot(p, r);
    if(s < 0) return;
    fp4_input_block(x, top, store + static_cast<long long>(s) * L.bytes, L, r, r, b, codes, scales);
}

// Item u's routes' FP4 operands at a scale of each route's own (no input scales): route r's row r / div of rows
// [..][K] BF16 at global scale g = 6 * 448 / amax(row) (1 for a row of zeros), each 16-value block by crit's declared
// NVFP4 quantizer (codes and UE4M3 block scale); with terms 2 also what the first term leaves (the row minus its
// decoded operands) at the same g, so both terms' products share one accumulator. Codes [routes][terms * K / 2] and
// scales [routes][terms * K / 16] (term 1, then term 2 a row), rcp[r] = 1 / g. One block a route, 128 threads.
__global__ void fp4_rows_kernel(const bf16* rows, int div, int K, Items it, int terms, std::uint8_t* codes,
                                std::uint8_t* scales, float* rcp) {
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + blockIdx.y];
    if(r < 0) return;
    const bf16* src = rows + static_cast<long long>(r / div) * K;
    float amax = 0.0f;
    for(int i = 8 * threadIdx.x; i < K; i += 8 * blockDim.x) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(src + i));
        const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for(int q = 0; q < 4; ++q) {
            const float2 f = __bfloat1622float2(kc::bf162_of(words[q]));
            amax = kc::abs_max(kc::abs_max(amax, f.x), f.y);
        }
    }
#pragma unroll
    for(int o = 16; o > 0; o >>= 1) amax = kc::abs_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    __shared__ float warps[32];
    if((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = 0.0f;
    for(int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) amax = kc::abs_max(amax, warps[w]);
    const float g = amax > 0.0f && amax <= 3.402823466e38f ? __fdiv_rn(2688.0f, amax) : 1.0f;
    if(threadIdx.x == 0) rcp[r] = __fdiv_rn(1.0f, g);
    const int blocks = K / 16;
    const long long crow = static_cast<long long>(r) * terms * (K / 2);
    const long long srow = static_cast<long long>(r) * terms * blocks;
    for(int b = threadIdx.x; b < blocks; b += blockDim.x) {
        const uint4* at = reinterpret_cast<const uint4*>(src + 16 * b);
        const uint4 a = __ldg(at), c = __ldg(at + 1);
        const uint32_t words[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
        float v[16];
#pragma unroll
        for(int q = 0; q < 8; ++q) {
            const float2 f = __bfloat1622float2(kc::bf162_of(words[q]));
            v[2 * q] = f.x;
            v[2 * q + 1] = f.y;
        }
        for(int t = 0; t < terms; ++t) {
            float bmax = 0.0f;
#pragma unroll
            for(int i = 0; i < 16; ++i) bmax = kc::abs_max(bmax, v[i]);
            uint32_t q[16], sc;
            kc::nvfp4_quantize16(v, bmax, g, q, sc);
            uint32_t w2[2] = {0u, 0u};
#pragma unroll
            for(int i = 0; i < 16; ++i) w2[i / 8] |= q[i] << (4 * (i % 8));
            *reinterpret_cast<uint2*>(codes + crow + t * (K / 2) + 8 * b) = make_uint2(w2[0], w2[1]);
            scales[srow + t * blocks + b] = static_cast<std::uint8_t>(sc);
            if(t + 1 < terms) {   // what this term leaves: the values minus their decoded operands
                const float decoded = sc == 0x7Fu ? 0.0f : kc::e4m3_value(sc);
#pragma unroll
                for(int i = 0; i < 16; ++i)
                    v[i] = __fsub_rn(v[i], __fdiv_rn(__fmul_rn(kc::e2m1_value(q[i]), decoded), g));
            }
        }
    }
}

// Route r's FP8 operands, its group grp, crit's declared group quantizer: each 128 values of a row (route r's row
// r / div of rows [..][K] BF16) in E4M3 at scale amax / 448 (codes the nearest, ties to even, saturating; a zero group's
// scale 0 and codes 0; a NaN or an infinity makes the scale NaN, which its sums carry). A warp a group, four values a
// lane: every lane of the warp calls it.
__device__ __forceinline__ void fp8_input_group(const bf16* rows, int div, int K, int r, int grp, int lane,
                                                std::uint8_t* codes, float* scales) {
    const int groups = K / kGroup;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(rows + static_cast<long long>(r / div) * K + kGroup * grp + 4 * lane));
    const float2 lo = __bfloat1622float2(kc::bf162_of(w.x)), hi = __bfloat1622float2(kc::bf162_of(w.y));
    const float v[4] = {lo.x, lo.y, hi.x, hi.y};
    float amax = 0.0f;
#pragma unroll
    for(int i = 0; i < 4; ++i) amax = kc::abs_max(amax, v[i]);
#pragma unroll
    for(int o = 1; o < 32; o <<= 1) amax = kc::abs_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float scale = __fdiv_rn(amax, 448.0f);
    uint32_t packed = 0u;
#pragma unroll
    for(int i = 0; i < 4; ++i)
        packed |= (scale > 0.0f ? kc::e4m3_encode_satfinite(__fdiv_rn(v[i], scale)) & 0xffu : 0u) << (8 * i);
    *reinterpret_cast<uint32_t*>(codes + static_cast<long long>(r) * K + kGroup * grp + 4 * lane) = packed;
    if(lane == 0) scales[static_cast<long long>(r) * groups + grp] = scale;
}

// Item u's routes' FP8 operands (fp8_input_group).
__global__ void fp8_inputs_kernel(const bf16* rows, int div, int K, Items it, std::uint8_t* codes, float* scales) {
    const int u = blockIdx.x;
    if(u >= *it.count) return;
    const int groups = K / kGroup, warp = (blockIdx.y * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int j = warp / groups, grp = warp % groups;
    if(j >= it.width) return;
    const int r = it.routes[static_cast<long long>(u) * it.width + j];
    if(r < 0) return;
    fp8_input_group(rows, div, K, r, grp, lane, codes, scales);
}

// The plan (block 0, plan.cuh) and every planned route's FP8 operands of rows read by route r / div (blocks 1 on: a
// warp a group of one route, fp8_input_group) in one launch: the plan and fp8_inputs_kernel's values, one launch
// less.
__global__ void plan_fp8_inputs_kernel(Plan p, const bf16* rows, int div, int K, std::uint8_t* codes, float* scales) {
    kc::griddep_start();
    if(blockIdx.x == 0) {
        plan_block(p);
        return;
    }
    const int groups = K / kGroup, lane = threadIdx.x & 31;
    const long long warp = (static_cast<long long>(blockIdx.x - 1) * blockDim.x + threadIdx.x) >> 5;
    const int r = static_cast<int>(warp / groups), grp = static_cast<int>(warp % groups);
    if(r >= p.routes || route_slot(p, r) < 0) return;
    fp8_input_group(rows, div, K, r, grp, lane, codes, scales);
}

// The item's staged operands, k0 .. k0 + count of `rows` routes, into shared memory asynchronously (zero-filled past
// the routes): codes rows of chunk / codes a byte + kCodePad bytes, then scale rows (FP4 chunk / 16 bytes, FP8 chunk /
// 128 floats) + kScalePad.
template <int A>
__host__ __device__ constexpr int code_row(int chunk) { return chunk / kCodesPerByte<A> + kCodePad; }
template <int A>
__host__ __device__ constexpr int scale_row(int chunk) { return (A == kFp4 ? chunk / 16 : 4 * (chunk / kGroup)) + kScalePad; }
template <int A>
__host__ __device__ constexpr int half_bytes(int chunk) { return 64 * code_row<A>(chunk) + 64 * scale_row<A>(chunk); }

template <int A>
__device__ __forceinline__ void stage(const MmaPass& p, const int* routes, int rows, int K, int k0, int count,
                                      std::uint8_t* half) {
    const int cw = code_row<A>(p.chunk), sw = scale_row<A>(p.chunk);
    std::uint8_t* sbase = half + 64 * cw;   // codes of 64 routes at most, then their scales
    const int rowb = K / kCodesPerByte<A>, per = count / kCodesPerByte<A> / 16;   // 16-byte pieces of a route's codes
    for(int i = threadIdx.x; i < rows * per; i += blockDim.x) {
        const int j = i / per, c = (i % per) * 16, r = routes[j];
        const std::uint8_t* src = p.codes + static_cast<long long>(r >= 0 ? r : 0) * rowb + k0 / kCodesPerByte<A> + c;
        kc::cp_async16(half + j * cw + c, src, r >= 0);
    }
    const std::uint8_t* scales = static_cast<const std::uint8_t*>(p.scales);
    const int srow = A == kFp4 ? K / 16 : 4 * (K / kGroup), s0 = A == kFp4 ? k0 / 16 : 4 * (k0 / kGroup);
    const int sper = count / kGroup;   // FP4: 8-byte pieces (128 k); FP8: 4-byte pieces (one float a 128 k)
    for(int i = threadIdx.x; i < rows * sper; i += blockDim.x) {
        const int j = i / sper, c = i % sper, r = routes[j];
        const std::uint8_t* src = scales + static_cast<long long>(r >= 0 ? r : 0) * srow + s0;
        if constexpr(A == kFp4) kc::cp_async_ca<8>(sbase + j * sw + 8 * c, src + 8 * c, r >= 0);
        else kc::cp_async_ca<4>(sbase + j * sw + 4 * c, src + 4 * c, r >= 0);
    }
    kc::cp_async_commit();
}

// The parts K is cut into (the same for a pair's decode and prompt structures, so their sums are one expression):
// 4 from 2,048 k, 2 from 512, else 1; part q covers the 128-k blocks [q * blocks / parts, (q + 1) * blocks / parts).
__host__ __device__ constexpr int k_parts(int K) { return K >= 2048 ? 4 : K >= 512 ? 2 : 1; }
// A decode block's warp groups (row tiles of WARPS warps' worth, each run by k_parts warps, one a part).
__host__ __device__ constexpr int decode_groups(int warps, int parts) { return warps / parts > 0 ? warps / parts : 1; }

template <int DEPTH, int ROWS>
struct WeightRing {
    uint4 w[DEPTH][ROWS];       // a step's 16 bytes of each of the lane's rows
    uint2 s[DEPTH][ROWS / 2];   // FP4: the step's two scale words of the lane's scale row a tile
};

// An item's outputs as a warp's row tiles and n-tiles end (acc: their sums): gate/up's SwiGLU (or GELU) rows, quantized
// for the down pass (FP4 with input scales) or as h in BF16 for its quantizer (FP8, FP4 with row scales); down's rows
// by their factors, unweighted, a route's row each. routes: the warp's n-tiles' routes (8 a tile, -1 none), active of
// them live; rows and r0 the warp's matrix rows.
// PACKED (fp4-wide): `packed` holds the warp's first operand row, its live routes and a scratch of shared memory; gate/up
// then writes its codes to the packed rows, 8 bytes a store, and down its rows through the scratch, 16 bytes a store.
struct Packed {
    int first = 0, count = 0;
    unsigned char* scratch = nullptr;
};
template <int A, int TILES, int NT, bool GATEUP, int ROWS, bool PACKED = false>
__device__ __forceinline__ void finish(const MmaPass& p, const std::uint8_t* bundle, const std::uint8_t* wscales,
                                       float (&acc)[TILES][NT][4], const int (&rows)[ROWS], const int* routes,
                                       int active, int r0, int g, int t4, const Packed& packed = {}) {
    const Layout& L = p.layout;
    const int H = L.hidden, I = L.inter;
    (void)H, (void)I;
    if constexpr(GATEUP) {
        // c0, c1: gate row rows[2t] (inter r0 + 8t + g) for routes 2 t4, 2 t4 + 1; c2, c3: its up row, same routes.
        float fg[TILES], fu[TILES];
        if constexpr(A == kFp4) {
            const float* inverse = reinterpret_cast<const float*>(bundle + L.gate_up_inverse);
            const float in_rcp = p.rcp ? 1.0f : input_scale(bundle, L, 2);   // row scales: the route's, below
#pragma unroll
            for(int t = 0; t < TILES; ++t) {
                fg[t] = __fmul_rn(inverse[rows[2 * t]], in_rcp);
                fu[t] = __fmul_rn(inverse[rows[2 * t + 1]], in_rcp);
            }
        } else {
            const bool channel = L.format == Format::fp8_channel;
#pragma unroll
            for(int t = 0; t < TILES; ++t) {
                fg[t] = channel ? reinterpret_cast<const float*>(wscales)[rows[2 * t]] : 1.0f;
                fu[t] = channel ? reinterpret_cast<const float*>(wscales)[rows[2 * t + 1]] : 1.0f;
            }
        }
#pragma unroll
        for(int n = 0; n < NT; ++n) {
            if(n >= active) break;
#pragma unroll
            for(int c = 0; c < 2; ++c) {
                const int at = 8 * n + 2 * t4 + c;
                const int r = !PACKED ? routes[at] : at < packed.count ? packed.first + at : -1;
                const float rr = A == kFp4 && p.rcp ? (r >= 0 ? p.rcp[r] : 0.0f) : 1.0f;   // the route's 1 / g
                float hv[TILES];
#pragma unroll
                for(int t = 0; t < TILES; ++t) {
                    const float gv = A == kFp4 && p.rcp ? __fmul_rn(__fmul_rn(acc[t][n][c], fg[t]), rr)
                                                        : __fmul_rn(acc[t][n][c], fg[t]);
                    const float uv = A == kFp4 && p.rcp ? __fmul_rn(__fmul_rn(acc[t][n][2 + c], fu[t]), rr)
                                                        : __fmul_rn(acc[t][n][2 + c], fu[t]);
                    hv[t] = L.activation == 1   ? kc::gelu_tanh_mul(gv, uv)
                            : L.activation == 2 ? kc::softcapped_swiglu(gv, uv, L.gate_cap, L.up_cap)
                            : L.activation == 4 ? kc::clamped_swiglu(gv, uv, L.gate_cap, L.up_cap)
                            : L.activation == 3 ? kc::relu_mul(gv, uv)
                                                : kc::swiglu_declared(gv, uv);
                }
                if(A == kFp8 || p.rcp) {   // h in BF16: the group (or row-scale) quantizer reads it next
                    bf16* h = reinterpret_cast<bf16*>(p.out);
                    if(r >= 0) {
#pragma unroll
                        for(int t = 0; t < TILES; ++t)
                            h[static_cast<long long>(r) * I + r0 + 8 * t + g] = __float2bfloat16_rn(hv[t]);
                    }
                    continue;
                } else {
                    std::uint8_t* hc = reinterpret_cast<std::uint8_t*>(p.out);
                    const float g_dn = input_scale(bundle, L, 1);
#pragma unroll
                    for(int q = 0; q < TILES / 2; ++q) {
                        // tiles 2q and 2q + 1: inter rows r0 + 16q .. + 15, one block of the down's input
                        float amax = kc::abs_max(kc::abs_max(0.0f, hv[2 * q]), hv[2 * q + 1]);
#pragma unroll
                        for(int o = 4; o < 32; o <<= 1) amax = kc::abs_max(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        uint32_t code2[2], s;
                        kc::nvfp4_quantize_pair(hv[2 * q], hv[2 * q + 1], amax, g_dn, code2, s);
                        if constexpr(PACKED) {   // the 16 codes gathered on lane g = 0
                            uint32_t w[2] = {code2[0] << (4 * g), code2[1] << (4 * g)};
#pragma unroll
                            for(int o = 4; o < 32; o <<= 1) {
                                w[0] |= __shfl_xor_sync(0xffffffffu, w[0], o);
                                w[1] |= __shfl_xor_sync(0xffffffffu, w[1], o);
                            }
                            if(r >= 0 && g == 0)
                                *reinterpret_cast<uint2*>(hc + static_cast<long long>(r) * (I / 2) + (r0 + 16 * q) / 2) =
                                    make_uint2(w[0], w[1]);
                        } else {   // inter rows i (lane g) and i + 1 (lane g + 1, lane ^ 4) of each tile: one byte, low
                                   // nibble first
#pragma unroll
                            for(int h = 0; h < 2; ++h) {
                                const uint32_t other = __shfl_xor_sync(0xffffffffu, code2[h], 4);
                                if(r >= 0 && !(g & 1))
                                    hc[static_cast<long long>(r) * (I / 2) + (r0 + 16 * q + 8 * h + g) / 2] =
                                        static_cast<std::uint8_t>(code2[h] | (other << 4));
                            }
                        }
                        if(r >= 0 && g == 0)
                            p.out_scales[static_cast<long long>(r) * (I / 16) + (r0 + 16 * q) / 16] =
                                static_cast<std::uint8_t>(s);
                    }
                }
            }
        }
    } else {
        float* y = reinterpret_cast<float*>(p.out);
        bf16* y16 = reinterpret_cast<bf16*>(p.out);   // p.half
        float f[ROWS];
        if constexpr(A == kFp4) {
            const float* inverse = reinterpret_cast<const float*>(bundle + L.down_inverse);
            const float in_rcp = p.rcp ? 1.0f : input_scale(bundle, L, 3);   // row scales: the route's, below
#pragma unroll
            for(int r = 0; r < ROWS; ++r) f[r] = __fmul_rn(inverse[rows[r]], in_rcp);
        } else {
            const bool channel = L.format == Format::fp8_channel;
#pragma unroll
            for(int r = 0; r < ROWS; ++r) f[r] = channel ? reinterpret_cast<const float*>(wscales)[rows[r]] : 1.0f;
        }
#pragma unroll
        for(int n = 0; n < NT; ++n) {
            if(n >= active) break;
            if constexpr(PACKED) {   // the 8 routes' rows of the warp into the scratch, then out 16 bytes a store
                constexpr int W = 16 * TILES;
#pragma unroll
                for(int t = 0; t < TILES; ++t)
#pragma unroll
                    for(int i = 0; i < 4; ++i) {
                        const float v = __fmul_rn(acc[t][n][i], f[2 * t + (i >> 1)]);
                        const int at = (2 * t4 + (i & 1)) * W + 16 * t + 8 * (i >> 1) + g;
                        if(p.half) reinterpret_cast<bf16*>(packed.scratch)[at] = __float2bfloat16_rn(v);
                        else reinterpret_cast<float*>(packed.scratch)[at] = v;
                    }
                __syncwarp();
                const int size = p.half ? 2 : 4, chunks = W * size / 16;
                for(int c = threadIdx.x & 31; c < 8 * chunks; c += 32) {
                    const int j = c / chunks, at = 16 * (c % chunks);
                    if(8 * n + j < packed.count)
                        *reinterpret_cast<uint4*>(static_cast<unsigned char*>(p.out) +
                                                  (static_cast<long long>(routes[8 * n + j]) * H + r0) * size + at) =
                            *reinterpret_cast<const uint4*>(packed.scratch + j * W * size + at);
                }
                __syncwarp();
                continue;
            }
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i) {
                    const int r = routes[8 * n + 2 * t4 + (i & 1)];
                    const int row = rows[2 * t + (i >> 1)];
                    if(r >= 0) {
                        const float v = __fmul_rn(acc[t][n][i], f[2 * t + (i >> 1)]);
                        const float o = A == kFp4 && p.rcp ? __fmul_rn(v, p.rcp[r]) : v;
                        const long long at = static_cast<long long>(r) * H + row;
                        if(p.half) y16[at] = __float2bfloat16_rn(o);
                        else y[at] = o;
                    }
                }
        }
    }
}

// One block: item blockIdx.y, WARPS warps of TILES MMA row tiles each. NT n-tiles of 8 routes (1: decode items, the
// routes' operands read straight from global memory; 4 or 8: prompt items, staged a chunk at a time). FETCH (decode
// items): 0, a lane loads 16 contiguous bytes of a step's row and a quad transpose gives it its fragment words; 1, a
// lane loads its four fragment words directly (bytes 16 s + 4 t4 of the step, s = 0..3): the same registers, so the
// same MMAs and bits, with four 4-byte loads in place of one 16-byte load and the transpose's shuffles.
template <int A, int NT, int TILES, int WARPS, int DEPTH, bool GATEUP, int FETCH = 0, int TERMS = 1>
__global__ void __launch_bounds__((NT == 1 && WARPS < 4 ? 4 : WARPS) * 32) mma_kernel(MmaPass p) {
    kc::griddep_start();   // a programmatic dependent of the kernel before it
    constexpr bool kHas = A == kFp4 ? kHasFp4 : kHasFp8;
    if constexpr(!kHas) {
        (void)p;
        __trap();
    } else {
    constexpr int R = 8 * NT, ROWS = 2 * TILES, STEP = kStepK<A>;
    constexpr bool kWords = NT == 1 && FETCH == 1;   // fragment words loaded directly
    static_assert(FETCH == 0 || NT == 1, "FETCH 1 is a decode item's");
    constexpr bool kFp8Fold = A == kFp8;
    static_assert(!(A == kFp4 && GATEUP) || TILES % 2 == 0, "FP4's intermediate blocks of 16 rows are tile pairs");
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int routes[R];
    const int u = blockIdx.y;
    if(u >= *p.item_count) return;
    for(int j = threadIdx.x; j < R; j += blockDim.x) routes[j] = p.item_routes[static_cast<long long>(u) * R + j];
    __syncthreads();
    int active = 0;
#pragma unroll
    for(int n = 0; n < NT; ++n)
        if(routes[8 * n] >= 0) active = n + 1;
    const Layout& L = p.layout;
    const std::uint8_t* bundle = p.store + static_cast<long long>(p.item_slot[u]) * L.bytes;
    const int H = L.hidden, I = L.inter;
    const int K = GATEUP ? H : I, M = GATEUP ? I : H;
    const std::uint8_t* wcodes = bundle + (GATEUP ? L.gate_up : L.down);
    const std::uint8_t* wscales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    // The K parts: a decode block's warps are groups x parts (warp = group * P + part), a prompt warp runs every part.
    constexpr bool kSplitWarps = NT == 1;
    const int P = k_parts(K), G = kSplitWarps ? decode_groups(WARPS, P) : WARPS;
    const int part = kSplitWarps ? warp % P : 0, grp = kSplitWarps ? warp / P : warp;
    constexpr int SB = A == kFp4 ? 1 : 2;   // steps a 128-k block
    static_assert(TERMS == 1 || A == kFp4, "two operand terms are FP4's");
    const int KA = TERMS * K;   // the operands' k: each term's K values a route row, term after term
    auto part_step = [&](int q) { return q * (KA / kGroup) / P * SB; };
    const int r0 = (blockIdx.x * G + grp) * (GATEUP ? 8 : 16) * TILES;
    const bool live = r0 < M;
    int rows[ROWS];
#pragma unroll
    for(int t = 0; t < TILES; ++t) {
        rows[2 * t] = GATEUP ? r0 + 8 * t + g : r0 + 16 * t + g;            // A row g
        rows[2 * t + 1] = GATEUP ? up_row0(L) + r0 + 8 * t + g : r0 + 16 * t + 8 + g;  // A row g + 8
    }
    const int steps = K / STEP, rowb = K / kCodesPerByte<A>, rows_s = K / 16;
    const int asteps = TERMS * steps, arowb = KA / kCodesPerByte<A>, arows_s = KA / 16;   // the operands' rows
    const int sb = kSplitWarps ? part_step(part) : 0, se = kSplitWarps ? part_step(part + 1) : asteps;
    // The lane's 16 bytes of a step of each row, and (FP4) the scale words of the row it gives the MMA (A row g + 8
    // (t4 & 1)).
    auto fetch = [&](WeightRing<DEPTH, ROWS>& ring, int slot, int ast) {
        const int st = TERMS == 1 ? ast : ast % steps;   // a later term's step reads the same weights
#pragma unroll
        for(int r = 0; r < ROWS; ++r) {
            const std::uint8_t* at = wcodes + static_cast<long long>(rows[r]) * rowb + 64 * st;
            if constexpr(kWords) {
                const auto* w = reinterpret_cast<const std::uint32_t*>(at + 4 * t4);
                ring.w[slot][r] = make_uint4(__ldg(w), __ldg(w + 4), __ldg(w + 8), __ldg(w + 12));
            } else {
                ring.w[slot][r] = __ldg(reinterpret_cast<const uint4*>(at + 16 * t4));
            }
        }
        if constexpr(A == kFp4) {
#pragma unroll
            for(int t = 0; t < TILES; ++t)
                ring.s[slot][t] = __ldg(reinterpret_cast<const uint2*>(
                    wscales + static_cast<long long>(rows[2 * t + (t4 & 1)]) * rows_s + 8 * st));
        }
    };
    float acc[TILES][NT][4], part_sum[kFp8Fold ? TILES : 1][kFp8Fold ? NT : 1][4];
    float total[kSplitWarps ? 1 : TILES][kSplitWarps ? 1 : NT][4];   // prompt items: the parts added so far
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NT; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = 0.0f;
    if constexpr(kFp8Fold) {   // FP8: each 128-k block's sum from zero
#pragma unroll
        for(int t = 0; t < TILES; ++t)
#pragma unroll
            for(int n = 0; n < NT; ++n)
#pragma unroll
                for(int i = 0; i < 4; ++i) part_sum[t][n][i] = 0.0f;
    }

    constexpr bool kDirect = NT == 1;
    // Decode items: the route's codes (and FP4 scales) straight from global memory, as deep as the weights.
    const std::uint8_t* bcodes = nullptr;
    const std::uint8_t* bscales = nullptr;
    if constexpr(kDirect) {
        const int r = routes[g];
        if(r >= 0) {
            bcodes = p.codes + static_cast<long long>(r) * arowb + (kWords ? 4 : 16) * t4;
            if constexpr(A == kFp4) bscales = static_cast<const std::uint8_t*>(p.scales) + static_cast<long long>(r) * arows_s;
        }
    }
    const int cw = code_row<A>(p.chunk), sw = scale_row<A>(p.chunk), hb = half_bytes<A>(p.chunk);
    WeightRing<DEPTH, ROWS> ring;
    uint4 bring[kDirect ? DEPTH : 1];
    uint2 sring[kDirect && A == kFp4 ? DEPTH : 1];
    auto fetch_b = [&](int slot, int st) {
        if constexpr(kDirect) {
            if(bcodes) {
                if constexpr(kWords) {
                    const auto* w = reinterpret_cast<const std::uint32_t*>(bcodes + 64 * st);
                    bring[slot] = make_uint4(__ldg(w), __ldg(w + 4), __ldg(w + 8), __ldg(w + 12));
                } else {
                    bring[slot] = __ldg(reinterpret_cast<const uint4*>(bcodes + 64 * st));
                }
                if constexpr(A == kFp4) sring[slot] = __ldg(reinterpret_cast<const uint2*>(bscales + 8 * st));
            } else {
                bring[slot] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr(A == kFp4) sring[slot] = make_uint2(0u, 0u);
            }
        }
    };
    // FP8: the end of a 128-k block (two steps): each output's block sum folded into its running sum by the activation's
    // scale times the weight's, in block order.
    auto fold = [&](int kb, const std::uint8_t* half, int kk) {
        if constexpr(kFp8Fold) {
            float ws[TILES][2];
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int h = 0; h < 2; ++h) ws[t][h] = fp8_block_scale<GATEUP>(wscales, L, rows[2 * t + h], kb);
#pragma unroll
            for(int n = 0; n < NT; ++n) {
                if(n >= active) break;
                float as[2];
#pragma unroll
                for(int c = 0; c < 2; ++c) {
                    const int j = 8 * n + 2 * t4 + c, r = routes[j];
                    if constexpr(kDirect)
                        as[c] = r >= 0 ? __ldg(static_cast<const float*>(p.scales) + static_cast<long long>(r) * (K / kGroup) + kb)
                                       : 0.0f;
                    else
                        as[c] = *reinterpret_cast<const float*>(half + 64 * cw + j * sw + 4 * (kk / kGroup));
                }
#pragma unroll
                for(int t = 0; t < TILES; ++t)
#pragma unroll
                    for(int i = 0; i < 4; ++i) {
                        acc[t][n][i] = __fmaf_rn(part_sum[t][n][i], __fmul_rn(as[i & 1], ws[t][i >> 1]),
                                                 acc[t][n][i]);
                        part_sum[t][n][i] = 0.0f;
                    }
            }
        }
    };
    if(live) {
#pragma unroll
        for(int d = 0; d < DEPTH; ++d)
            if(sb + d < se) {
                fetch(ring, d, sb + d);
                fetch_b(d, sb + d);
            }
    }
    int done = 0, part_end = part_step(1);   // prompt items: the parts added into total, the end of the current one
    if constexpr(!kDirect) stage<A>(p, routes, 8 * active, KA, 0, KA < p.chunk ? KA : p.chunk, smem);
    for(int s0 = sb; s0 < se; s0 += DEPTH) {
#pragma unroll
        for(int d = 0; d < DEPTH; ++d) {
            const int st = s0 + d;
            if(st >= se) break;
            const int k = STEP * st, kk = k % (kDirect ? KA : p.chunk);
            if constexpr(!kDirect) {
                if(kk == 0) {   // chunk k / chunk landed; every warp is done with the other half
                    kc::cp_async_wait_all();
                    __syncthreads();
                    const int next = k + p.chunk;
                    if(next < KA)
                        stage<A>(p, routes, 8 * active, KA, next, KA - next < p.chunk ? KA - next : p.chunk,
                                 smem + ((next / p.chunk) & 1) * hb);
                }
            }
            if(!live) continue;
            uint32_t a[ROWS][4];
#pragma unroll
            for(int r = 0; r < ROWS; ++r) {
                if constexpr(kWords) {
                    a[r][0] = ring.w[d][r].x, a[r][1] = ring.w[d][r].y, a[r][2] = ring.w[d][r].z, a[r][3] = ring.w[d][r].w;
                } else {
                    kc::quad_transpose(ring.w[d][r], t4, lane, a[r]);
                }
            }
            uint2 sa[TILES];
            if constexpr(A == kFp4) {
#pragma unroll
                for(int t = 0; t < TILES; ++t) sa[t] = ring.s[d][t];
            }
            uint32_t bd[4] = {0u, 0u, 0u, 0u};
            uint2 sbd = make_uint2(0u, 0u);
            if constexpr(kDirect) {
                if constexpr(kWords) bd[0] = bring[d].x, bd[1] = bring[d].y, bd[2] = bring[d].z, bd[3] = bring[d].w;
                else kc::quad_transpose(bring[d], t4, lane, bd);
                if constexpr(A == kFp4) sbd = sring[d];
            }
            if(st + DEPTH < se) {
                fetch(ring, d, st + DEPTH);
                fetch_b(d, st + DEPTH);
            }
            const std::uint8_t* half = kDirect ? nullptr : smem + ((k / p.chunk) & 1) * hb;
#pragma unroll
            for(int n = 0; n < NT; ++n) {
                if(n >= active) break;
                uint32_t b[4];
                uint2 sb = make_uint2(0u, 0u);
                if constexpr(kDirect) {
#pragma unroll
                    for(int i = 0; i < 4; ++i) b[i] = bd[i];
                    sb = sbd;
                } else {
                    const std::uint8_t* row = half + (8 * n + g) * cw + kk / kCodesPerByte<A>;
#pragma unroll
                    for(int i = 0; i < 4; ++i) b[i] = *reinterpret_cast<const uint32_t*>(row + 16 * i + 4 * t4);
                    if constexpr(A == kFp4) sb = *reinterpret_cast<const uint2*>(half + 64 * cw + (8 * n + g) * sw + kk / 16);
                }
#pragma unroll
                for(int m = 0; m < 2; ++m)
#pragma unroll
                    for(int t = 0; t < TILES; ++t) {
                        if constexpr(A == kFp4)
                            kc::mma_nvf4_m16n8k64(acc[t][n], a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1],
                                                  a[2 * t + 1][2 * m + 1], b[2 * m], b[2 * m + 1],
                                                  m ? sa[t].y : sa[t].x, m ? sb.y : sb.x);
                        else
                            kc::mma_e4m3_m16n8k32_fast(part_sum[t][n], a[2 * t][2 * m], a[2 * t + 1][2 * m],
                                                       a[2 * t][2 * m + 1], a[2 * t + 1][2 * m + 1], b[2 * m],
                                                       b[2 * m + 1]);
                    }
            }
            if constexpr(kFp8Fold) {
                if(st & 1) fold(st / 2, half, kk);   // a 128-k block is two steps (K a multiple of 128)
            }
            if constexpr(!kSplitWarps) {
                if(st + 1 == part_end) {   // a part ends: its chain added into total, in part order; the next from zero
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
#pragma unroll
                        for(int n = 0; n < NT; ++n)
#pragma unroll
                            for(int i = 0; i < 4; ++i) {
                                total[t][n][i] = done ? __fadd_rn(total[t][n][i], acc[t][n][i]) : acc[t][n][i];
                                acc[t][n][i] = 0.0f;
                            }
                    ++done;
                    part_end = part_step(done + 1);
                }
            }
        }
    }
    if constexpr(kSplitWarps) {
        // Decode items: the parts' sums, each warp's, added in part order by the group's part-0 warp.
        if(P > 1) {
            float* parts = reinterpret_cast<float*>(smem);   // [G][P - 1][TILES * 4][32]
            if(part > 0) {
#pragma unroll
                for(int t = 0; t < TILES; ++t)
#pragma unroll
                    for(int i = 0; i < 4; ++i)
                        parts[((grp * (P - 1) + part - 1) * TILES * 4 + 4 * t + i) * 32 + lane] = acc[t][0][i];
            }
            __syncthreads();
            if(part > 0) return;
            for(int q = 1; q < P; ++q)
#pragma unroll
                for(int t = 0; t < TILES; ++t)
#pragma unroll
                    for(int i = 0; i < 4; ++i)
                        acc[t][0][i] = __fadd_rn(acc[t][0][i],
                                                 parts[((grp * (P - 1) + q - 1) * TILES * 4 + 4 * t + i) * 32 + lane]);
        }
    } else {
#pragma unroll
        for(int t = 0; t < TILES; ++t)
#pragma unroll
            for(int n = 0; n < NT; ++n)
#pragma unroll
                for(int i = 0; i < 4; ++i) acc[t][n][i] = total[t][n][i];
    }
    if(!live) return;
    finish<A, TILES, NT, GATEUP, ROWS>(p, bundle, wscales, acc, rows, routes, active, r0, g, t4);
    }
}

// FP4 prompt items through a block tile: WM x WN warps, warp (wm, wn) mma_kernel's TILES row tiles of row group wm
// for n-tiles wn * NT / WN .. (wn + 1) * NT / WN - 1 of the item. The block's weight rows (a 128-k step's codes and
// scales) and the item's routes are staged a step at a time through a STAGES-deep cp.async ring the block shares, so
// a weight fragment leaves global memory once a block and feeds WN warps, and no weight waits in registers. Every
// output is mma_kernel's chain a part over the same steps, its parts added in part order: mma_kernel's bits.
template <int NT, int TILES, int WM, int WN, int STAGES, bool GATEUP, int TERMS>
__global__ void __launch_bounds__(WM * WN * 32) tile_kernel(MmaPass p) {
    if constexpr(!kHasFp4) {
        (void)p;
        __trap();
    } else {
    constexpr int R = 8 * NT, NTW = NT / WN, ROWS = 2 * TILES, AROWS = WM * TILES * 16;
    constexpr int ACW = 64 + kCodePad, ASW = 8 + kScalePad;   // a staged weight row's bytes: a step's codes, scales
    constexpr int BHALF = half_bytes<kFp4>(128), SLOT = BHALF + AROWS * (ACW + ASW);
    constexpr int RT = GATEUP ? 8 : 16;   // matrix rows a tile (gate/up: 8 gate rows over the same 8 up rows)
    static_assert(NT % WN == 0 && NT <= 8 && STAGES >= 2, "items of up to 64 routes, two stages or more");
    static_assert(!GATEUP || TILES % 2 == 0, "FP4's intermediate blocks of 16 rows are tile pairs");
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int routes[R];
    const int u = blockIdx.y;
    if(u >= *p.item_count) return;
    for(int j = threadIdx.x; j < R; j += blockDim.x) routes[j] = p.item_routes[static_cast<long long>(u) * R + j];
    __syncthreads();
    int active = 0;
#pragma unroll
    for(int n = 0; n < NT; ++n)
        if(routes[8 * n] >= 0) active = n + 1;
    const Layout& L = p.layout;
    const std::uint8_t* bundle = p.store + static_cast<long long>(p.item_slot[u]) * L.bytes;
    const int H = L.hidden, I = L.inter;
    const int K = GATEUP ? H : I, M = GATEUP ? I : H;
    const std::uint8_t* wcodes = bundle + (GATEUP ? L.gate_up : L.down);
    const std::uint8_t* wscales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int P = k_parts(K), KA = TERMS * K;
    auto part_step = [&](int q) { return q * (KA / kGroup) / P; };
    const int rbase = blockIdx.x * WM * RT * TILES;
    const int r0 = rbase + wm * RT * TILES;
    const bool live = r0 < M;
    int rows[ROWS];
#pragma unroll
    for(int t = 0; t < TILES; ++t) {
        rows[2 * t] = GATEUP ? r0 + 8 * t + g : r0 + 16 * t + g;            // A row g
        rows[2 * t + 1] = GATEUP ? up_row0(L) + r0 + 8 * t + g : r0 + 16 * t + 8 + g;  // A row g + 8
    }
    const int steps = K / kStepK<kFp4>, asteps = TERMS * steps, rowb = K / 2, rows_s = K / 16;
    const int n0 = wn * NTW;
    const int act = active - n0 < 0 ? 0 : (active - n0 > NTW ? NTW : active - n0);   // the warp's live n-tiles
    // One step into a slot: staged weight row j is row j % 8 of half (j / 8) % 2 (gate/up: gate, up; down: rows
    // + 0, + 8) of the block's tile j / 16 (row group j / (16 TILES)); zeros for a row group past M. Then the routes'.
    auto stage_step = [&](int ast, int slot) {
        unsigned char* base = smem + slot * SLOT;
        unsigned char* ac = base + BHALF;
        unsigned char* as = ac + AROWS * ACW;
        const int st = TERMS == 1 ? ast : ast % steps;   // a later term's step reads the same weights
        auto matrix_row = [&](int j, bool& ok) {   // staged row j's matrix row (ok false: a row group past M)
            const int tile = j >> 4, h = (j >> 3) & 1, gg = j & 7;
            const int g0 = rbase + (tile / TILES) * RT * TILES, tt = tile % TILES;
            ok = g0 < M;
            return !ok ? 0LL : GATEUP ? static_cast<long long>((h ? I : 0) + g0 + 8 * tt + gg) : g0 + 16 * tt + 8 * h + gg;
        };
        for(int i = threadIdx.x; i < AROWS * 4; i += blockDim.x) {
            const int j = i >> 2, c = i & 3;
            bool ok;
            const long long row = matrix_row(j, ok);
            kc::cp_async16(ac + j * ACW + 16 * c, wcodes + row * rowb + 64 * st + 16 * c, ok);
        }
        for(int j = threadIdx.x; j < AROWS; j += blockDim.x) {
            bool ok;
            const long long row = matrix_row(j, ok);
            kc::cp_async_ca<8>(as + j * ASW, wscales + row * rows_s + 8 * st, ok);
        }
        stage<kFp4>(p, routes, 8 * active, KA, kStepK<kFp4> * ast, kStepK<kFp4>, base);   // commits the group
    };
    float acc[TILES][NTW][4], total[TILES][NTW][4];
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NTW; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = 0.0f;
#pragma unroll
    for(int s0 = 0; s0 < STAGES - 1; ++s0) {
        if(s0 < asteps) stage_step(s0, s0);
        else kc::cp_async_commit();
    }
    int done = 0, part_end = part_step(1);
    for(int st = 0; st < asteps; ++st) {
        kc::cp_async_wait<STAGES - 2>();   // step st landed; every warp is done with step st - 1's slot
        __syncthreads();
        const int nx = st + STAGES - 1;
        if(nx < asteps) stage_step(nx, nx % STAGES);
        else kc::cp_async_commit();
        if(live && act > 0) {
            const unsigned char* base = smem + (st % STAGES) * SLOT;
            const unsigned char* ac = base + BHALF;
            const unsigned char* as = ac + AROWS * ACW;
            uint32_t a[ROWS][4];
            uint2 sa[TILES];
            const int q = lane >> 3, qr = lane & 7;   // ldmatrix: the lane's matrix and row
#pragma unroll
            for(int t = 0; t < TILES; ++t) {
                // matrix q of block m: half q & 1 (rows g, g + 8 of the tile) at chunk 2 m + (q >> 1); lane (g, t4)
                // gets word t4 of row g of each, a[2t + h][chunk] as the 4-byte reads gave it
                const unsigned char* row = ac + (((wm * TILES + t) * 2 + (q & 1)) * 8 + qr) * ACW + 16 * (q >> 1);
#pragma unroll
                for(int m = 0; m < 2; ++m)
                    kc::ldmatrix_x4(a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1], a[2 * t + 1][2 * m + 1],
                                    row + 32 * m);
                sa[t] = *reinterpret_cast<const uint2*>(as + (((wm * TILES + t) * 2 + (t4 & 1)) * 8 + g) * ASW);
            }
            constexpr int BCW = code_row<kFp4>(kStepK<kFp4>), BSW = scale_row<kFp4>(kStepK<kFp4>);
#pragma unroll
            for(int n = 0; n < NTW; ++n) {
                if(n >= act) break;
                uint32_t b[4];   // matrix i: the n-tile's 8 route rows at chunk i; lane (g, t4) word t4 of row g
                kc::ldmatrix_x4(b[0], b[1], b[2], b[3], base + (8 * (n0 + n) + qr) * BCW + 16 * q);
                const uint2 sb = *reinterpret_cast<const uint2*>(base + 64 * BCW + (8 * (n0 + n) + g) * BSW);
#pragma unroll
                for(int m = 0; m < 2; ++m)
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
                        kc::mma_nvf4_m16n8k64(acc[t][n], a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1],
                                              a[2 * t + 1][2 * m + 1], b[2 * m], b[2 * m + 1],
                                              m ? sa[t].y : sa[t].x, m ? sb.y : sb.x);
            }
        }
        if(st + 1 == part_end) {   // a part ends: its chain added into total, in part order; the next from zero
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int n = 0; n < NTW; ++n)
#pragma unroll
                    for(int i = 0; i < 4; ++i) {
                        total[t][n][i] = done ? __fadd_rn(total[t][n][i], acc[t][n][i]) : acc[t][n][i];
                        acc[t][n][i] = 0.0f;
                    }
            ++done;
            part_end = part_step(done + 1);
        }
    }
    if(!live || act == 0) return;
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NTW; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = total[t][n][i];
    finish<kFp4, TILES, NTW, GATEUP, ROWS>(p, bundle, wscales, acc, rows, routes + 8 * n0, act, r0, g, t4);
    }
}

// fp4-tile's warp-specialized form (PRODUCER 1): tile_kernel's consumer warps, fragments, MMAs and part sums (so its
// bits), with the block's copies issued by one more warp. The producer runs up to STAGES steps ahead: a step's weight
// codes are tensor-map boxes of the bundle's rows (TMA, 64-byte rows swizzled as tile.cuh's offset<64>; gate/up: the
// block's gate rows, then its up rows), the weights' scales and the routes' codes and scales cp.async copies of every
// lane, all completing the slot's full mbarrier (expect_tx, cp.async.mbarrier.arrive.noinc); a consumer warp done with
// a slot arrives on its empty mbarrier, so no barrier of the whole block a step. (After the warp-specialized GEMMs of
// CUTLASS, BSD-3-Clause, as mma-rows' FP4 prompt tile.)
template <int NT, int TILES, int WM, int WN, int STAGES, bool GATEUP>
struct WsTile {
    static constexpr int AROWS = WM * TILES * 16, ASW = 8 + kScalePad;
    static constexpr int BHALF = half_bytes<kFp4>(128);
    static constexpr int kW = 0, kB = AROWS * 64, kS = kB + BHALF;
    static constexpr int SLOT = (kS + AROWS * ASW + 1023) / 1024 * 1024;   // the TMA swizzle's period
    static constexpr int BOX = GATEUP ? AROWS / 2 : AROWS;                   // rows a box (gate/up: two boxes)
    static constexpr int SMEM = 1024 + STAGES * SLOT;
};

template <int NT, int TILES, int WM, int WN, int STAGES, bool GATEUP, int TERMS>
__global__ void __launch_bounds__((WM * WN + 1) * 32) ws_kernel(MmaPass p, const __grid_constant__ CUtensorMap wmap) {
    if constexpr(!kHasFp4 || !CRIT_KCORE_HAS_TMA) {
        (void)p;
        __trap();
    } else {
    using C = WsTile<NT, TILES, WM, WN, STAGES, GATEUP>;
    constexpr int R = 8 * NT, NTW = NT / WN, ROWS = 2 * TILES, AROWS = C::AROWS, CW = WM * WN;
    constexpr int ASW = C::ASW, SLOT = C::SLOT;
    constexpr int RT = GATEUP ? 8 : 16;
    static_assert(NT % WN == 0 && NT <= 8 && STAGES >= 2, "items of up to 64 routes, two stages or more");
    static_assert(!GATEUP || TILES % 2 == 0, "FP4's intermediate blocks of 16 rows are tile pairs");
    static_assert(C::BOX <= 256, "a tensor-map box of at most 256 rows");
    extern __shared__ __align__(16) unsigned char ws_raw[];
    unsigned char* smem = ws_raw + ((1024u - (kc::smem_u32(ws_raw) & 1023u)) & 1023u);
    __shared__ int routes[R];
    __shared__ __align__(8) uint64_t bars[2 * STAGES];
    uint64_t* full = bars;
    uint64_t* empty = bars + STAGES;
    const int u = blockIdx.y;
    if(u >= *p.item_count) return;
    for(int j = threadIdx.x; j < R; j += blockDim.x) routes[j] = p.item_routes[static_cast<long long>(u) * R + j];
    if(threadIdx.x == 0) {
#pragma unroll
        for(int s = 0; s < STAGES; ++s) {
            kc::mbarrier_init(full + s, 33);   // the producer's lanes, each once its copies landed, and its TMA
            kc::mbarrier_init(empty + s, CW);
        }
        kc::fence_barrier_init();
    }
    __syncthreads();
    int active = 0;
#pragma unroll
    for(int n = 0; n < NT; ++n)
        if(routes[8 * n] >= 0) active = n + 1;
    const Layout& L = p.layout;
    const std::uint8_t* bundle = p.store + static_cast<long long>(p.item_slot[u]) * L.bytes;
    const int H = L.hidden, I = L.inter;
    const int K = GATEUP ? H : I, M = GATEUP ? I : H;
    const std::uint8_t* wscales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int P = k_parts(K), KA = TERMS * K;
    auto part_step = [&](int q) { return q * (KA / kGroup) / P; };
    const int rbase = blockIdx.x * WM * RT * TILES;
    const int steps = K / kStepK<kFp4>, asteps = TERMS * steps, rows_s = K / 16;

    if(warp == CW) {
        // The producer: step ast into slot ast % STAGES once every consumer warp released it.
        const int brow = KA / 2, bsrow = KA / 16;   // a route's codes and scales (every term's)
        const std::uint8_t* bscales = static_cast<const std::uint8_t*>(p.scales);
        const int routes_live = 8 * active;
        for(int ast = 0; ast < asteps; ++ast) {
            const int slot = ast % STAGES;
            if(ast >= STAGES) kc::mbarrier_wait(empty + slot, uint32_t((ast / STAGES - 1) & 1));
            unsigned char* base = smem + slot * SLOT;
            unsigned char* as = base + C::kS;
            const int st = TERMS == 1 ? ast : ast % steps;
            auto matrix_row = [&](int j, bool& ok) {
                const int tile = j >> 4, h = (j >> 3) & 1, gg = j & 7;
                const int g0 = rbase + (tile / TILES) * RT * TILES, tt = tile % TILES;
                ok = g0 < M;
                return !ok ? 0LL
                           : GATEUP ? static_cast<long long>((h ? up_row0(L) : 0) + g0 + 8 * tt + gg) : g0 + 16 * tt + 8 * h + gg;
            };
            if(lane == 0) {   // the step's weight codes: the block's rows as boxes (rows past the matrix read zero)
                kc::mbarrier_arrive_expect_tx(full + slot, uint32_t(AROWS * 64));
                kc::tma_load_3d(base + C::kW, &wmap, 64 * st, rbase, p.item_slot[u], full + slot);
                if constexpr(GATEUP)
                    kc::tma_load_3d(base + C::kW + C::BOX * 64, &wmap, 64 * st, up_row0(L) + rbase, p.item_slot[u], full + slot);
            }
            for(int j = lane; j < AROWS; j += 32) {
                bool ok;
                const long long row = matrix_row(j, ok);
                kc::cp_async_ca<8>(as + j * ASW, wscales + row * rows_s + 8 * st, ok);
            }
            // the routes' codes and scales of the step, stage()'s layout
            constexpr int cw = code_row<kFp4>(kStepK<kFp4>), sw = scale_row<kFp4>(kStepK<kFp4>);
            unsigned char* bstage = base + C::kB;
            unsigned char* sbase = bstage + 64 * cw;
            const int k0 = kStepK<kFp4> * ast;
            for(int i = lane; i < routes_live * 4; i += 32) {
                const int j = i >> 2, c = (i & 3) * 16, r = routes[j];
                kc::cp_async16(bstage + j * cw + c,
                               p.codes + static_cast<long long>(r >= 0 ? r : 0) * brow + k0 / 2 + c, r >= 0);
            }
            for(int j = lane; j < routes_live; j += 32) {
                const int r = routes[j];
                kc::cp_async_ca<8>(sbase + j * sw, bscales + static_cast<long long>(r >= 0 ? r : 0) * bsrow + k0 / 16,
                                   r >= 0);
            }
            kc::cp_async_mbarrier_arrive(full + slot);
        }
        kc::cp_async_wait_all();
        return;
    }

    const int wm = warp / WN, wn = warp % WN;
    const int r0 = rbase + wm * RT * TILES;
    const bool live = r0 < M;
    int rows[ROWS];
#pragma unroll
    for(int t = 0; t < TILES; ++t) {
        rows[2 * t] = GATEUP ? r0 + 8 * t + g : r0 + 16 * t + g;
        rows[2 * t + 1] = GATEUP ? up_row0(L) + r0 + 8 * t + g : r0 + 16 * t + 8 + g;
    }
    const int n0 = wn * NTW;
    const int act = active - n0 < 0 ? 0 : (active - n0 > NTW ? NTW : active - n0);
    float acc[TILES][NTW][4], total[TILES][NTW][4];
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NTW; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = 0.0f;
    int done = 0, part_end = part_step(1);
    for(int st = 0; st < asteps; ++st) {
        const int slot = st % STAGES;
        kc::mbarrier_wait(full + slot, uint32_t((st / STAGES) & 1));
        if(live && act > 0) {
            const unsigned char* base = smem + slot * SLOT;
            const unsigned char* as = base + C::kS;
            const unsigned char* bb = base + C::kB;   // the routes' codes and scales
            uint32_t a[ROWS][4];
            uint2 sa[TILES];
            const int q = lane >> 3, qr = lane & 7;
#pragma unroll
            for(int t = 0; t < TILES; ++t) {
                // tile_kernel's staged row j = (tile * 2 + half) * 8 + row: in the boxes gate/up's half h of tile t
                // is at row h * BOX + 8 t + row, down's at row j
                const int tg = wm * TILES + t;
                const int sr = GATEUP ? (q & 1) * C::BOX + 8 * tg + qr : (tg * 2 + (q & 1)) * 8 + qr;
#pragma unroll
                for(int m = 0; m < 2; ++m)
                    kc::ldmatrix_x4(a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1], a[2 * t + 1][2 * m + 1],
                                    base + C::kW + kc::tile::offset<64>(sr, (q >> 1) + 2 * m));
                sa[t] = *reinterpret_cast<const uint2*>(as + (((wm * TILES + t) * 2 + (t4 & 1)) * 8 + g) * ASW);
            }
            constexpr int BCW = code_row<kFp4>(kStepK<kFp4>), BSW = scale_row<kFp4>(kStepK<kFp4>);
#pragma unroll
            for(int n = 0; n < NTW; ++n) {
                if(n >= act) break;
                uint32_t b[4];
                kc::ldmatrix_x4(b[0], b[1], b[2], b[3], bb + (8 * (n0 + n) + qr) * BCW + 16 * q);
                const uint2 sb = *reinterpret_cast<const uint2*>(bb + 64 * BCW + (8 * (n0 + n) + g) * BSW);
#pragma unroll
                for(int m = 0; m < 2; ++m)
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
                        kc::mma_nvf4_m16n8k64(acc[t][n], a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1],
                                              a[2 * t + 1][2 * m + 1], b[2 * m], b[2 * m + 1],
                                              m ? sa[t].y : sa[t].x, m ? sb.y : sb.x);
            }
        }
        __syncwarp();
        if(lane == 0) kc::mbarrier_arrive(empty + slot);   // the warp is done with the slot
        if(st + 1 == part_end) {
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int n = 0; n < NTW; ++n)
#pragma unroll
                    for(int i = 0; i < 4; ++i) {
                        total[t][n][i] = done ? __fadd_rn(total[t][n][i], acc[t][n][i]) : acc[t][n][i];
                        acc[t][n][i] = 0.0f;
                    }
            ++done;
            part_end = part_step(done + 1);
        }
    }
    if(!live || act == 0) return;
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int n = 0; n < NTW; ++n)
#pragma unroll
            for(int i = 0; i < 4; ++i) acc[t][n][i] = total[t][n][i];
    finish<kFp4, TILES, NTW, GATEUP, ROWS>(p, bundle, wscales, acc, rows, routes + 8 * n0, act, r0, g, t4);
    }
}

// fp4-wide: FP4 items of 128 routes whose operands lie packed in item order (Items::first), so a step of a block's whole
// tile is a few boxes of the copy engine's: the weights' codes and scales (3-D tensor maps over the store) and the
// routes' (2-D, the operands' rows), one thread issuing them up to STAGES steps of 256 k ahead. A block runs one row
// tile of an item after another (task t: item t / tiles, row tile t % tiles, blockIdx.x + n gridDim.x), its slots and
// their barriers' phases carried from one to the next, so a tile's first steps land while the last one's outputs are
// written. The consumer warps' fragments, MMAs, parts and part-order sums are tile_kernel's: its bits.
constexpr int kWideK = 256;
template <int NT, int TILES, int WM, int WN, int STAGES, bool GATEUP>
struct Wide {
    static constexpr int R = 8 * NT, AROWS = WM * TILES * 16, CW = WM * WN;
    static constexpr int BOX = GATEUP ? AROWS / 2 : AROWS;   // rows a box of weights (gate/up: gate's, then up's)
    static constexpr int KB = kWideK / 2, KS = kWideK / 16;  // a row's bytes a step: codes, scales
    static constexpr int kW = 0, kB = AROWS * KB, kWS = kB + R * KB, kBS = kWS + AROWS * KS;
    static constexpr int kBytes = kBS + R * KS;
    static constexpr int SLOT = (kBytes + 1023) / 1024 * 1024;   // the 128-byte swizzle's period
    static constexpr int SCRATCH = GATEUP ? 0 : 8 * 16 * TILES * 4;   // a down warp's rows of 8 routes on their way out
    static constexpr int SMEM = 1024 + STAGES * SLOT + CW * SCRATCH;
    static constexpr int ROWS_BLOCK = WM * TILES * (GATEUP ? 8 : 16);   // matrix rows a task
    // Registers a thread: the block's even share of BLOCKS blocks' 64K, of which the producer warps (four, one a
    // sub-core) give all but 32 to the consumers (setmaxnreg).
    static constexpr int PRODUCERS = 4, THREADS = (CW + PRODUCERS) * 32;
    static constexpr int share(int blocks) {
        const int even = 65536 / (blocks * THREADS) / 8 * 8;
        return even > 248 ? 248 : even;
    }
    static constexpr int consumer(int blocks) {
        const int more = share(blocks) + (share(blocks) - 32) * PRODUCERS / CW / 8 * 8;
        return more > 248 ? 248 : more;
    }
};
struct WideMaps {
    CUtensorMap weights, weight_scales, codes, scales;
};

template <int NT, int TILES, int WM, int WN, int STAGES, int BLOCKS, bool GATEUP>
__global__ void __launch_bounds__(Wide<NT, TILES, WM, WN, STAGES, GATEUP>::THREADS, BLOCKS)
wide_kernel(const __grid_constant__ MmaPass p, const __grid_constant__ Items it, const __grid_constant__ WideMaps maps) {
    if constexpr(!kHasFp4 || !CRIT_KCORE_HAS_TMA) {
        __trap();
    } else {
    using C = Wide<NT, TILES, WM, WN, STAGES, GATEUP>;
    constexpr int R = C::R, NTW = NT / WN, ROWS = 2 * TILES, CW = C::CW, SLOT = C::SLOT, RT = GATEUP ? 8 : 16;
    static_assert(NT % WN == 0 && STAGES >= 2 && C::BOX <= 256 && R <= 256, "a box holds at most 256 rows");
    static_assert(!GATEUP || TILES % 2 == 0, "FP4's intermediate blocks of 16 rows are tile pairs");
    extern __shared__ __align__(16) unsigned char wide_raw[];
    unsigned char* smem = wide_raw + ((1024u - (kc::smem_u32(wide_raw) & 1023u)) & 1023u);
    __shared__ __align__(8) uint64_t bars[2 * STAGES];
    uint64_t* full = bars;
    uint64_t* empty = bars + STAGES;
    const Layout& L = p.layout;
    const int H = L.hidden, I = L.inter, K = GATEUP ? H : I, M = GATEUP ? I : H;
    const int tiles = (M + C::ROWS_BLOCK - 1) / C::ROWS_BLOCK, tasks = *it.count * tiles, steps = K / kWideK;
    if(static_cast<int>(blockIdx.x) >= tasks) return;
    if(threadIdx.x == 0) {
#pragma unroll
        for(int s = 0; s < STAGES; ++s) {
            kc::mbarrier_init(full + s, 1);
            kc::mbarrier_init(empty + s, CW);
        }
        kc::fence_barrier_init();
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;

    if(warp >= CW) {
        kc::registers_dec<32>();
        if(warp != CW || lane != 0) return;
        int step = 0;
        for(int task = blockIdx.x; task < tasks; task += gridDim.x) {
            const int u = task / tiles, row = (task % tiles) * C::ROWS_BLOCK, slot_z = it.slot[u], first = it.first[u];
            for(int st = 0; st < steps; ++st, ++step) {
                const int slot = step % STAGES;
                if(step >= STAGES) kc::mbarrier_wait(empty + slot, uint32_t((step / STAGES - 1) & 1));
                unsigned char* base = smem + slot * SLOT;
                uint64_t* bar = full + slot;
                kc::mbarrier_arrive_expect_tx(bar, uint32_t(C::kBytes));
                kc::tma_load_3d(base + C::kW, &maps.weights, C::KB * st, row, slot_z, bar);
                kc::tma_load_3d(base + C::kWS, &maps.weight_scales, C::KS * st, row, slot_z, bar);
                if constexpr(GATEUP) {
                    kc::tma_load_3d(base + C::kW + C::BOX * C::KB, &maps.weights, C::KB * st, up_row0(L) + row, slot_z, bar);
                    kc::tma_load_3d(base + C::kWS + C::BOX * C::KS, &maps.weight_scales, C::KS * st, up_row0(L) + row,
                                    slot_z, bar);
                }
                kc::tma_load_2d(base + C::kB, &maps.codes, C::KB * st, first, bar);
                kc::tma_load_2d(base + C::kBS, &maps.scales, C::KS * st, first, bar);
            }
        }
        return;
    }
    kc::registers_inc<C::consumer(BLOCKS)>();

    const int wm = warp / WN, wn = warp % WN, n0 = wn * NTW;
    const int P = k_parts(K);
    auto part_half = [&](int q) { return q * (K / kGroup) / P; };   // the 128-k block part q begins at
    int step = 0;
    for(int task = blockIdx.x; task < tasks; task += gridDim.x) {
        const int u = task / tiles, r0 = (task % tiles) * C::ROWS_BLOCK + wm * RT * TILES;
        const int first = it.first[u], count = it.first[u + 1] - first - 8 * n0;   // the warp's live routes
        const int act = count <= 0 ? 0 : count >= 8 * NTW ? NTW : (count + 7) >> 3;
        const bool live = r0 < M && act > 0;
        float acc[TILES][NTW][4], total[TILES][NTW][4];
#pragma unroll
        for(int t = 0; t < TILES; ++t)
#pragma unroll
            for(int n = 0; n < NTW; ++n)
#pragma unroll
                for(int i = 0; i < 4; ++i) acc[t][n][i] = 0.0f;
        int done = 0, part_end = part_half(1);
        for(int st = 0; st < steps; ++st, ++step) {
            const int slot = step % STAGES;
            kc::mbarrier_wait(full + slot, uint32_t((step / STAGES) & 1));
            if(live) {
                const unsigned char* base = smem + slot * SLOT;
                const int q = lane >> 3, qr = lane & 7;
#pragma unroll
                for(int half = 0; half < 2; ++half) {
                    uint32_t a[ROWS][4];
                    uint2 sa[TILES];
#pragma unroll
                    for(int t = 0; t < TILES; ++t) {
                        // half h of row tile t: gate/up's box h, rows 8 t on; down's rows 16 t + 8 h on
                        const int tg = wm * TILES + t;
                        const int sr = GATEUP ? (q & 1) * C::BOX + 8 * tg + qr : 16 * tg + 8 * (q & 1) + qr;
                        const int ss = GATEUP ? (t4 & 1) * C::BOX + 8 * tg + g : 16 * tg + 8 * (t4 & 1) + g;
#pragma unroll
                        for(int m = 0; m < 2; ++m)
                            kc::ldmatrix_x4(a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1],
                                            a[2 * t + 1][2 * m + 1],
                                            base + C::kW + kc::tile::offset<128>(sr, (q >> 1) + 2 * m + 4 * half));
                        sa[t] = *reinterpret_cast<const uint2*>(base + C::kWS + ss * C::KS + 8 * half);
                    }
                    // a 64-k step of every cell before the next: a cell's MMAs lie TILES x NTW apart
#pragma unroll
                    for(int m = 0; m < 2; ++m)
#pragma unroll
                        for(int n = 0; n < NTW; ++n) {
                            if(n >= act) break;
                            uint32_t b[2];
                            kc::ldmatrix_x2(b[0], b[1],
                                            base + C::kB + kc::tile::offset<128>(8 * (n0 + n) + qr, (q & 1) + 2 * m + 4 * half));
                            const uint32_t sb = *reinterpret_cast<const uint32_t*>(base + C::kBS + (8 * (n0 + n) + g) * C::KS +
                                                                                   8 * half + 4 * m);
#pragma unroll
                            for(int t = 0; t < TILES; ++t)
                                kc::mma_nvf4_m16n8k64(acc[t][n], a[2 * t][2 * m], a[2 * t + 1][2 * m],
                                                      a[2 * t][2 * m + 1], a[2 * t + 1][2 * m + 1], b[0], b[1],
                                                      m ? sa[t].y : sa[t].x, sb);
                        }
                    if(2 * st + half + 1 == part_end) {   // a part ends: its chain into total, in part order
#pragma unroll
                        for(int t = 0; t < TILES; ++t)
#pragma unroll
                            for(int n = 0; n < NTW; ++n)
#pragma unroll
                                for(int i = 0; i < 4; ++i) {
                                    total[t][n][i] = done ? __fadd_rn(total[t][n][i], acc[t][n][i]) : acc[t][n][i];
                                    acc[t][n][i] = 0.0f;
                                }
                        ++done;
                        part_end = part_half(done + 1);
                    }
                }
            }
            __syncwarp();
            if(lane == 0) kc::mbarrier_arrive(empty + slot);   // the warp is done with the slot
        }
        if(!live) continue;
        int rows[ROWS];
#pragma unroll
        for(int t = 0; t < TILES; ++t) {
            rows[2 * t] = GATEUP ? r0 + 8 * t + g : r0 + 16 * t + g;
            rows[2 * t + 1] = GATEUP ? up_row0(L) + r0 + 8 * t + g : r0 + 16 * t + 8 + g;
        }
        const std::uint8_t* bundle = p.store + static_cast<long long>(it.slot[u]) * L.bytes;
        const Packed out{first + 8 * n0, count, smem + STAGES * SLOT + warp * C::SCRATCH};
        finish<kFp4, TILES, NTW, GATEUP, ROWS, true>(p, bundle, nullptr, total, rows,
                                                     it.routes + static_cast<long long>(u) * R + 8 * n0, act, r0, g, t4, out);
    }
    }
}

// ----------------------------------------------------------------------------------------------- one launch a layer

// fp4-decode's calls of at most kLayerRoutes routes in items of 8 as one persistent launch (grouped_experts.h,
// enqueue_fp4_layer; the kernel core's tasks, crit_kcore/tasks.cuh): plan_fp4_inputs, fp4_gate_up and fp4_down's
// work without their launch boundaries. Every block plans the call's routes itself in one warp (plan_block's items;
// block 0 also writes them out), then takes tasks in queue order: the routes' operands (fp4_input_block, a thread a
// 16-value block), each item's gate/up row tiles, each item's down row tiles. A row tile issues its weights before it
// waits: gate/up on every operand, down on its own item's gate/up tiles. A row tile is mma_kernel's decode block (FETCH
// 1, the parts of K on separate warps, added in part order, then finish), so every buffer holds the three launches'
// bits.
// 4 warps a block (k_parts' largest count), two blocks a multiprocessor: one block's epilogue, waits and queue round
// trips overlap the other's weight reads (a 35B hybrid MoE NVFP4 decode round 1.0 % faster than 8 warps, one block a
// multiprocessor); 2 row tiles a warp, 3 steps of weights in flight (4 spill past 255 registers).
constexpr int kLayerThreads = 128, kLayerWarps = kLayerThreads / 32, kLayerTiles = 2, kLayerDepth = 3;
constexpr int kLayerWidth = 8;
constexpr int kLayerInputs = kc::kTaskCounters, kLayerItems = kLayerInputs + 1;   // the operands', then an item's
static_assert(kLayerItems + kLayerRoutes == kLayerSync, "the layer launch's ints (grouped_experts.h)");
constexpr unsigned kFull = 0xFFFFFFFFu;

struct LayerCall {
    Plan plan;           // the call's ids (routes <= kLayerRoutes) and items (width 8)
    const bf16* x;       // [tokens][hidden]: route r reads token r / top
    int top;
    MmaPass gate_up;     // codes, scales: the routes' operands; out, out_scales: the intermediate's
    MmaPass down;        // codes, scales: the intermediate's; out: y
    int* sync;           // kLayerSync ints, zero between launches
    LayerRoute route;    // route.logits non-null: the launch routes the tokens itself (plan.ids64 its output)
    kc::RouteRule rule;  // route's rule, as the kernel core's route_row takes it
};

// plan_block's items of at most 32 routes in one warp: the same keys through the same bitonic network, its two scans
// as ballots. Into shared memory (slot [32], routes [32][8], *count) and, when `out`, into p.items as well. Every lane
// of the warp calls it.
__device__ __forceinline__ void plan_warp(const Plan& p, int* slot, int* routes, int* count, bool out) {
    const int t = threadIdx.x & 31;
    unsigned key = 0xFFFFFFFFu;
    if(t < p.routes) {
        const long long e = p.ids64 ? p.ids64[t] : static_cast<long long>(p.ids32[t]);
        int s = -1;
        if(e >= 0 && e < p.experts) s = p.slots ? p.slots[e] : static_cast<int>(e);
        key = s >= 0 ? (static_cast<unsigned>(e) << 10) | static_cast<unsigned>(t) : 0xFFFFFC00u | static_cast<unsigned>(t);
    }
    for(int size = 2; size <= 32; size <<= 1)
        for(int stride = size >> 1; stride > 0; stride >>= 1) {
            const unsigned other = __shfl_xor_sync(kFull, key, stride);
            key = ((t & stride) == 0) == ((t & size) == 0) ? min(key, other) : max(key, other);
        }
    const unsigned before = __shfl_up_sync(kFull, key, 1);
    const bool valid = t < p.routes && key < 0xFFFFFC00u;
    const bool first = valid && (t == 0 || (before >> 10) != (key >> 10));
    const unsigned upto = kFull >> (31 - t);   // lanes 0 .. t
    const unsigned firsts = __ballot_sync(kFull, first);
    const int rank = valid ? t - (31 - __clz(firsts & upto)) : 0;   // from its expert's first route
    const bool flag = valid && rank % kLayerWidth == 0;
    const unsigned flags = __ballot_sync(kFull, flag);
    const int index = __popc(flags & upto) - 1;
    const Items& items = p.items;
    for(int i = t; i < kLayerRoutes * kLayerWidth; i += 32) routes[i] = -1;
    if(out)
        for(int i = t; i < items.capacity * items.width; i += 32) items.routes[i] = -1;
    __syncwarp();
    if(valid) {
        const int route = static_cast<int>(key & 1023u);
        const int s = p.slots ? p.slots[key >> 10] : static_cast<int>(key >> 10);
        routes[index * kLayerWidth + rank % kLayerWidth] = route;
        if(flag) slot[index] = s;
        if(out) {
            items.routes[index * kLayerWidth + rank % kLayerWidth] = route;
            if(flag) items.slot[index] = s;
        }
    }
    if(t == 0) {
        *count = __popc(flags);
        if(out) *items.count = __popc(flags);
    }
}

// Row tile `tile` of an item (slot, its 8 routes in shared memory) in the layer launch: mma_kernel<kFp4, 1,
// kLayerTiles, kLayerWarps, kLayerDepth, GATEUP, 1>'s block blockIdx.x = tile. Its weights are issued first, then the
// block waits until *counter reaches target; the operands, written in this launch, are read through L2. parts: shared
// memory for the parts' sums. Every thread of the block calls it.
template <bool GATEUP>
__device__ __forceinline__ void layer_tile(const MmaPass& p, int slot, const int* routes, int tile, const int* counter,
                                           int target, float* parts) {
    constexpr int TILES = kLayerTiles, ROWS = 2 * TILES, DEPTH = kLayerDepth;
    const Layout& L = p.layout;
    const std::uint8_t* bundle = p.store + static_cast<long long>(slot) * L.bytes;
    const int K = GATEUP ? L.hidden : L.inter, M = GATEUP ? L.inter : L.hidden;
    const std::uint8_t* wcodes = bundle + (GATEUP ? L.gate_up : L.down);
    const std::uint8_t* wscales = bundle + (GATEUP ? L.gate_up_scale : L.down_scale);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int P = k_parts(K), G = decode_groups(kLayerWarps, P), part = warp % P, grp = warp / P;
    const int r0 = (tile * G + grp) * (GATEUP ? 8 : 16) * TILES;
    const bool live = grp < G && r0 < M;
    int rows[ROWS];
#pragma unroll
    for(int t = 0; t < TILES; ++t) {
        rows[2 * t] = GATEUP ? r0 + 8 * t + g : r0 + 16 * t + g;
        rows[2 * t + 1] = GATEUP ? up_row0(L) + r0 + 8 * t + g : r0 + 16 * t + 8 + g;
    }
    const int rowb = K / 2, rows_s = K / 16;
    const int sb = part * (K / kGroup) / P, se = (part + 1) * (K / kGroup) / P;   // the part's steps
    WeightRing<DEPTH, ROWS> ring;
    auto fetch = [&](int d, int st) {
#pragma unroll
        for(int r = 0; r < ROWS; ++r) {
            const auto* w = reinterpret_cast<const std::uint32_t*>(wcodes + static_cast<long long>(rows[r]) * rowb +
                                                                   64 * st + 4 * t4);
            ring.w[d][r] = make_uint4(__ldg(w), __ldg(w + 4), __ldg(w + 8), __ldg(w + 12));
        }
#pragma unroll
        for(int t = 0; t < TILES; ++t)
            ring.s[d][t] = __ldg(reinterpret_cast<const uint2*>(
                wscales + static_cast<long long>(rows[2 * t + (t4 & 1)]) * rows_s + 8 * st));
    };
    if(live) {
#pragma unroll
        for(int d = 0; d < DEPTH; ++d)
            if(sb + d < se) fetch(d, sb + d);
    }
    kc::wait_count(counter, target);
    // The route's operand words (route g of the item: the MMA's B column g), through L2.
    const int r = routes[g];
    const std::uint8_t* bcodes = r >= 0 ? p.codes + static_cast<long long>(r) * rowb + 4 * t4 : nullptr;
    const std::uint8_t* bscales =
        r >= 0 ? static_cast<const std::uint8_t*>(p.scales) + static_cast<long long>(r) * rows_s : nullptr;
    uint4 bring[DEPTH];
    uint2 sring[DEPTH];
    auto fetch_b = [&](int d, int st) {
        if(bcodes) {
            const auto* w = reinterpret_cast<const unsigned*>(bcodes + 64 * st);
            bring[d] = make_uint4(__ldcg(w), __ldcg(w + 4), __ldcg(w + 8), __ldcg(w + 12));
            sring[d] = __ldcg(reinterpret_cast<const uint2*>(bscales + 8 * st));
        } else {
            bring[d] = make_uint4(0u, 0u, 0u, 0u);
            sring[d] = make_uint2(0u, 0u);
        }
    };
    float acc[TILES][1][4];
#pragma unroll
    for(int t = 0; t < TILES; ++t)
#pragma unroll
        for(int i = 0; i < 4; ++i) acc[t][0][i] = 0.0f;
    if(live) {
#pragma unroll
        for(int d = 0; d < DEPTH; ++d)
            if(sb + d < se) fetch_b(d, sb + d);
        for(int s0 = sb; s0 < se; s0 += DEPTH) {
#pragma unroll
            for(int d = 0; d < DEPTH; ++d) {
                const int st = s0 + d;
                if(st >= se) break;
                uint32_t a[ROWS][4];
#pragma unroll
                for(int q = 0; q < ROWS; ++q)
                    a[q][0] = ring.w[d][q].x, a[q][1] = ring.w[d][q].y, a[q][2] = ring.w[d][q].z, a[q][3] = ring.w[d][q].w;
                uint2 sa[TILES];
#pragma unroll
                for(int t = 0; t < TILES; ++t) sa[t] = ring.s[d][t];
                const uint32_t b[4] = {bring[d].x, bring[d].y, bring[d].z, bring[d].w};
                const uint2 sbd = sring[d];
                if(st + DEPTH < se) {
                    fetch(d, st + DEPTH);
                    fetch_b(d, st + DEPTH);
                }
#pragma unroll
                for(int m = 0; m < 2; ++m)
#pragma unroll
                    for(int t = 0; t < TILES; ++t)
                        kc::mma_nvf4_m16n8k64(acc[t][0], a[2 * t][2 * m], a[2 * t + 1][2 * m], a[2 * t][2 * m + 1],
                                              a[2 * t + 1][2 * m + 1], b[2 * m], b[2 * m + 1], m ? sa[t].y : sa[t].x,
                                              m ? sbd.y : sbd.x);
            }
        }
    }
    // The parts' sums, each warp's, added in part order by the group's part-0 warp (mma_kernel's decode items).
    if(P > 1) {
        if(part > 0) {
#pragma unroll
            for(int t = 0; t < TILES; ++t)
#pragma unroll
                for(int i = 0; i < 4; ++i)
                    parts[((grp * (P - 1) + part - 1) * TILES * 4 + 4 * t + i) * 32 + lane] = acc[t][0][i];
        }
        __syncthreads();
        if(part == 0) {
            for(int q = 1; q < P; ++q)
#pragma unroll
                for(int t = 0; t < TILES; ++t)
#pragma unroll
                    for(int i = 0; i < 4; ++i)
                        acc[t][0][i] = __fadd_rn(acc[t][0][i],
                                                 parts[((grp * (P - 1) + q - 1) * TILES * 4 + 4 * t + i) * 32 + lane]);
        }
    }
    if(part == 0 && live)
        finish<kFp4, TILES, 1, GATEUP, ROWS>(p, bundle, wscales, acc, rows, routes, routes[0] >= 0 ? 1 : 0, r0, g, t4);
}

// A layer tile's rows (G groups of TILES MMA row tiles) for a pass of K.
__host__ __device__ constexpr int layer_rows(bool gate_up, int K) {
    return decode_groups(kLayerWarps, k_parts(K)) * (gate_up ? 8 : 16) * kLayerTiles;
}

// ROUTE_PER: 0, the call's routes are its ids; else the launch routes the tokens itself from the router's logits
// (c.route), route_row<ROUTE_PER> a warp a token (ROUTE_PER of the experts a lane: any PER from route_per(experts) up
// gives the same bits). Apart instantiations, so the plain launch keeps its registers.
template <int ROUTE_PER>
__global__ void __launch_bounds__(kLayerThreads, 2) layer_kernel(LayerCall c) {
    kc::griddep_start();   // a programmatic dependent of the router's kernels
    if constexpr(!kHasFp4) {
        (void)c;
        __trap();
    } else {
    __shared__ int slot[kLayerRoutes], routes[kLayerRoutes * kLayerWidth], count, task;
    __shared__ float parts[3 * kLayerTiles * 4 * 32];   // groups x (parts - 1) <= 3 at 4 warps (k_parts 1, 2, 4)
    Plan plan = c.plan;
    if constexpr(ROUTE_PER > 0) {   // the call's routes from the router's logits, a warp a token row; then planned here
        __shared__ long long routed[kLayerRoutes];
        __shared__ float routed_weights[kLayerRoutes];
        const int tokens = plan.routes / c.top;
        for(int row = static_cast<int>(threadIdx.x) >> 5; row < tokens; row += kLayerWarps)
            kc::route_row<ROUTE_PER>(c.route.logits, c.route.ld, row, plan.experts, c.top, c.route.bias, c.rule,
                                     routed, routed_weights);
        __syncthreads();
        if(blockIdx.x == 0 && static_cast<int>(threadIdx.x) < plan.routes) {   // the routes the combine reads
            const_cast<long long*>(c.plan.ids64)[threadIdx.x] = routed[threadIdx.x];
            c.route.weights[threadIdx.x] = routed_weights[threadIdx.x];
        }
        plan.ids64 = routed;
    }
    if(threadIdx.x < 32) plan_warp(plan, slot, routes, &count, blockIdx.x == 0);
    __syncthreads();
    const Layout& L = c.gate_up.layout;
    const int H = L.hidden, I = L.inter, blocks = H / 16, items = count;
    const int inputs = (plan.routes * blocks + kLayerThreads - 1) / kLayerThreads;
    const int gate_up = (I + layer_rows(true, H) - 1) / layer_rows(true, H);
    const int down = (H + layer_rows(false, I) - 1) / layer_rows(false, I);
    const int total = inputs + items * (gate_up + down);
    for(;;) {
        const int j = kc::take_task(c.sync, task);
        if(j >= total) break;
        if(j < inputs) {
            const int i = j * kLayerThreads + static_cast<int>(threadIdx.x), r = i / blocks;
            if(r < plan.routes) {
                const int s = route_slot(plan, r);
                if(s >= 0)
                    fp4_input_block(c.x, c.top, c.gate_up.store + static_cast<long long>(s) * L.bytes, L, r, r, i % blocks,
                                    const_cast<std::uint8_t*>(c.gate_up.codes),
                                    static_cast<std::uint8_t*>(const_cast<void*>(c.gate_up.scales)));
            }
            kc::count_done(c.sync + kLayerInputs);
        } else if(j < inputs + items * gate_up) {
            const int q = j - inputs, u = q / gate_up;
            layer_tile<true>(c.gate_up, slot[u], routes + u * kLayerWidth, q % gate_up, c.sync + kLayerInputs, inputs,
                             parts);
            kc::count_done(c.sync + kLayerItems + u);
        } else {
            const int q = j - inputs - items * gate_up, u = q / down;
            layer_tile<false>(c.down, slot[u], routes + u * kLayerWidth, q % down, c.sync + kLayerItems + u, gate_up,
                              parts);
        }
    }
    kc::end_tasks(c.sync, kLayerSync);
    }
}

__global__ void probe_kernel(int* found) { found[0] = kHasFp4 ? 1 : 0, found[1] = kHasFp8 ? 1 : 0; }

// ----------------------------------------------------------------------------------------------- launches

template <int A, int NT, bool GATEUP, int WARPS, int TILES, int DEPTH, int CHUNK, int FETCH = 0, int TERMS = 1>
cudaError_t launch(const MmaPass& base, const Items& items, cudaStream_t stream) {
    MmaPass p = base;
    const int K = GATEUP ? p.layout.hidden : p.layout.inter, M = GATEUP ? p.layout.inter : p.layout.hidden;
    const int KA = TERMS * K;   // the operands' k (every term's)
    p.chunk = NT == 1 ? KA : (KA < CHUNK ? KA : CHUNK);
    // Decode items: groups x parts warps a block (k_parts), the parts' sums through shared memory; prompt items: WARPS.
    const int parts = k_parts(K), groups = NT == 1 ? decode_groups(WARPS, parts) : WARPS;
    const int threads = NT == 1 ? groups * parts * 32 : WARPS * 32;
    const int rows_per_block = groups * (GATEUP ? 8 : 16) * TILES;
    const dim3 grid((M + rows_per_block - 1) / rows_per_block, items.capacity);
    const size_t bytes = NT == 1 ? static_cast<size_t>(groups) * (parts - 1) * TILES * 4 * 32 * sizeof(float)
                                 : 2 * static_cast<size_t>(half_bytes<A>(p.chunk));
    if(bytes > 48 * 1024) {
        static kc::PerDevice<cudaError_t> optin;
        if(const cudaError_t e =
               kc::shared_memory_optin(optin, mma_kernel<A, NT, TILES, WARPS, DEPTH, GATEUP, FETCH, TERMS>, int(bytes));
           e != cudaSuccess)
            return e;
    }
    return kc::launch_programmatic(mma_kernel<A, NT, TILES, WARPS, DEPTH, GATEUP, FETCH, TERMS>, grid, dim3(threads),
                                   bytes, stream, p);
}

template <int NT, bool GATEUP, int TILES, int WM, int WN, int STAGES, int TERMS, int PRODUCER = 0>
cudaError_t launch_tile(const MmaPass& base, const Items& items, cudaStream_t stream) {
    MmaPass p = base;
    p.chunk = kStepK<kFp4>;   // the routes staged a step at a time
    const int M = GATEUP ? p.layout.inter : p.layout.hidden;
    const int rows_per_block = WM * (GATEUP ? 8 : 16) * TILES;
    const dim3 grid((M + rows_per_block - 1) / rows_per_block, items.capacity);
    const size_t bytes = STAGES * static_cast<size_t>(half_bytes<kFp4>(kStepK<kFp4>) +
                                                      WM * TILES * 16 * (64 + kCodePad + 8 + kScalePad));
    if constexpr(PRODUCER != 0) {
        using C = WsTile<NT, TILES, WM, WN, STAGES, GATEUP>;
        const Layout& L = p.layout;
        const int K = GATEUP ? L.hidden : L.inter;
        CUtensorMap wmap{};
        // the store's matrices of this pass, one a slot: [slots][rows][K / 2] bytes (the slot count only bounds reads)
        if(kc::make_tensor_map_3d(&wmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, p.store + (GATEUP ? L.gate_up : L.down),
                                  uint64_t(1) << 24, uint64_t(GATEUP ? gate_up_rows(L) : L.hidden), uint64_t(K / 2),
                                  uint64_t(K / 2), uint64_t(L.bytes), uint32_t(C::BOX), 64u,
                                  CU_TENSOR_MAP_SWIZZLE_64B) != CUDA_SUCCESS)
            return cudaErrorInvalidValue;
        auto kernel = ws_kernel<NT, TILES, WM, WN, STAGES, GATEUP, TERMS>;
        static kc::PerDevice<cudaError_t> optin_ws;
        if(const cudaError_t e = kc::shared_memory_optin(optin_ws, kernel, C::SMEM); e != cudaSuccess) return e;
        kernel<<<grid, (WM * WN + 1) * 32, C::SMEM, stream>>>(p, wmap);
        return cudaGetLastError();
    }
    auto kernel = tile_kernel<NT, TILES, WM, WN, STAGES, GATEUP, TERMS>;
    if(bytes > 48 * 1024) {
        static kc::PerDevice<cudaError_t> optin;
        if(const cudaError_t e = kc::shared_memory_optin(optin, kernel, int(bytes)); e != cudaSuccess) return e;
    }
    kernel<<<grid, WM * WN * 32, bytes, stream>>>(p);
    return cudaGetLastError();
}

// fp4-wide: as many blocks as the device holds at once, each running tasks until none is left.
template <int NT, bool GATEUP, int TILES, int WM, int WN, int STAGES, int BLOCKS>
cudaError_t launch_wide(const MmaPass& p, const Items& items, cudaStream_t stream) {
    using C = Wide<NT, TILES, WM, WN, STAGES, GATEUP>;
    const Layout& L = p.layout;
    const uint64_t K = GATEUP ? L.hidden : L.inter, M = GATEUP ? L.inter : L.hidden, any = uint64_t(1) << 24;
    const uint64_t rows = GATEUP ? gate_up_rows(L) : L.hidden;
    const auto type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
    const auto swizzled = CU_TENSOR_MAP_SWIZZLE_128B;
    WideMaps maps{};
    if(kc::make_tensor_map_3d(&maps.weights, type, p.store + (GATEUP ? L.gate_up : L.down), any, rows, K / 2, K / 2,
                              uint64_t(L.bytes), C::BOX, C::KB, swizzled) != CUDA_SUCCESS ||
       kc::make_tensor_map_3d(&maps.weight_scales, type, p.store + (GATEUP ? L.gate_up_scale : L.down_scale), any, rows,
                              K / 16, K / 16, uint64_t(L.bytes), C::BOX, C::KS) != CUDA_SUCCESS ||
       kc::make_tensor_map_2d(&maps.codes, type, p.codes, uint64_t(items.rows), K / 2, K / 2, C::R, C::KB, swizzled) !=
           CUDA_SUCCESS ||
       kc::make_tensor_map_2d(&maps.scales, type, p.scales, uint64_t(items.rows), K / 16, K / 16, C::R, C::KS) !=
           CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    auto kernel = wide_kernel<NT, TILES, WM, WN, STAGES, BLOCKS, GATEUP>;
    static kc::PerDevice<cudaError_t> optin;
    if(const cudaError_t e = kc::shared_memory_optin(optin, kernel, C::SMEM); e != cudaSuccess) return e;
    constexpr int threads = C::THREADS;
    static kc::PerDevice<int> held;
    const long long resident = kc::resident_ctas(held, kernel, threads, C::SMEM);
    const long long tasks = static_cast<long long>(items.capacity) * ((M + C::ROWS_BLOCK - 1) / C::ROWS_BLOCK);
    kernel<<<static_cast<unsigned>(resident < tasks ? resident : tasks), threads, C::SMEM, stream>>>(p, items, maps);
    return cudaGetLastError();
}

#ifdef CRIT_SWEEP_BUILD
constexpr bool kMmaTuning = CRIT_CONFIG_COUNT_fp4_decode > 1 || CRIT_CONFIG_COUNT_fp4_prompt > 1 ||
                            CRIT_CONFIG_COUNT_fp4_tile > 1 || CRIT_CONFIG_COUNT_fp4_wide > 1 ||
                            CRIT_CONFIG_COUNT_fp8_decode > 1 || CRIT_CONFIG_COUNT_fp8_prompt > 1;
constexpr bool kBuiltFp4Decode = !kMmaTuning || CRIT_CONFIG_COUNT_fp4_decode > 1;
constexpr bool kBuiltFp4Prompt = !kMmaTuning || CRIT_CONFIG_COUNT_fp4_prompt > 1;
constexpr bool kBuiltFp4Tile = !kMmaTuning || CRIT_CONFIG_COUNT_fp4_tile > 1;
constexpr bool kBuiltFp4Wide = !kMmaTuning || CRIT_CONFIG_COUNT_fp4_wide > 1;
constexpr bool kBuiltFp8Decode = !kMmaTuning || CRIT_CONFIG_COUNT_fp8_decode > 1;
constexpr bool kBuiltFp8Prompt = !kMmaTuning || CRIT_CONFIG_COUNT_fp8_prompt > 1;
#else
constexpr bool kBuiltFp4Decode = true, kBuiltFp4Prompt = true, kBuiltFp4Tile = true, kBuiltFp4Wide = true,
               kBuiltFp8Decode = true, kBuiltFp8Prompt = true;
#endif
// The arithmetics of the weight formats the build compiled (crit_formats.h): FP4's of nvfp4, FP8's of the FP8 formats.
constexpr bool kFp4Format = CRIT_FORMAT_nvfp4, kFp8Format = CRIT_FORMAT_fp8_channel || CRIT_FORMAT_fp8_block;

template <bool BUILT, int A, int NT, bool GATEUP, int WARPS, int TILES, int DEPTH, int CHUNK, int FETCH = 0>
cudaError_t built(const MmaPass& p, const Items& items, cudaStream_t stream) {
    if constexpr(!BUILT) {
        (void)p, (void)items, (void)stream;
        return cudaErrorNotSupported;
    } else if constexpr(A == kFp4) {   // FP4 with row scales may run two operand terms
        return p.terms == 2 ? launch<A, NT, GATEUP, WARPS, TILES, DEPTH, CHUNK, FETCH, 2>(p, items, stream)
                            : launch<A, NT, GATEUP, WARPS, TILES, DEPTH, CHUNK, FETCH, 1>(p, items, stream);
    } else {
        return launch<A, NT, GATEUP, WARPS, TILES, DEPTH, CHUNK, FETCH>(p, items, stream);
    }
}

// fp4-tile's TILES 0: 2 row tiles a warp for gate/up, 4 for down (on an RTX 5090 at 128 to 8,192 tokens, 2560 x 640 x
// 512 experts top 10 and 2048 x 768 x 128 top 8, down with 4 took 0.81-1.02x the time of 2; gate/up with 4 up to
// 1.09x, so it keeps 2).
template <bool GATEUP, int TILES>
constexpr int tile_tiles() { return TILES ? TILES : GATEUP ? 2 : 4; }

// fp4-tile's PRODUCER 0: the warp-specialized form for gate/up, the block's cp.async ring for down (on an RTX 5090 at
// 512 to 8,192 tokens, 2560 x 640 x 512 experts top 10 and 2048 x 768 x 128 top 8: gate/up 1.02-1.36x faster
// warp-specialized, down 0.83-1.16x of the ring at its best TILES 2, slower from 2,048 tokens).
template <bool GATEUP, int PRODUCER>
constexpr int tile_producer() { return PRODUCER ? PRODUCER - 1 : GATEUP ? 1 : 0; }

// fp4-tile: items of 64 routes through the block tile, by the operands' terms.
template <bool BUILT, bool GATEUP, int WM, int WN, int TILES, int STAGES, int PRODUCER>
cudaError_t built_tile(const MmaPass& p, const Items& items, cudaStream_t stream) {
    if constexpr(!BUILT || 8 % WN != 0) {
        (void)p, (void)items, (void)stream;
        return cudaErrorNotSupported;
    } else {
        return p.terms == 2 ? launch_tile<8, GATEUP, TILES, WM, WN, STAGES, 2, PRODUCER>(p, items, stream)
                            : launch_tile<8, GATEUP, TILES, WM, WN, STAGES, 1, PRODUCER>(p, items, stream);
    }
}

template <bool BUILT, bool GATEUP, int WM, int WN, int TILES, int STAGES, int BLOCKS>
cudaError_t built_wide(const MmaPass& p, const Items& items, cudaStream_t stream) {
    if constexpr(!BUILT) {
        (void)p, (void)items, (void)stream;
        return cudaErrorNotSupported;
    } else {
        return launch_wide<kWideRoutes / 8, GATEUP, TILES, WM, WN, STAGES, BLOCKS>(p, items, stream);
    }
}

// FP4's gate/up tiles come in pairs (the intermediate's 16-row blocks): one tile a warp runs two.
template <int A, bool GATEUP, int TILES>
constexpr int tiles_of() { return A == kFp4 && GATEUP && TILES == 1 ? 2 : TILES; }

template <bool GATEUP>
cudaError_t dispatch_fp4(const MmaPass& p, const Items& items, int tokens, int tile, cudaStream_t stream) {
    const int H = p.layout.hidden, I = p.layout.inter, rows = tokens > 0 ? tokens : 0;
    switch(items.width) {
        case 8:
            switch(crit_lookup_fp4_decode(GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP4D(index, warps, tiles, depth, fetch) \
    case index: return built<kBuiltFp4Decode && kFp4Format, kFp4, 1, GATEUP, warps, tiles_of<kFp4, GATEUP, tiles>(), depth, 128, fetch>(p, items, stream);
                CRIT_CONFIGS_fp4_decode(CRIT_GX_FP4D)
#undef CRIT_GX_FP4D
                default: return cudaErrorInvalidConfiguration;
            }
        case 32:
        case 64:
            if(items.width == 64 && tile) break;   // fp4-tile, below
            switch(crit_lookup_fp4_prompt(GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP4P(index, warps, tiles, depth, chunk)                                                                   \
    case index:                                                                                                           \
        return items.width == 32                                                                                          \
            ? built<kBuiltFp4Prompt && kFp4Format, kFp4, 4, GATEUP, warps, tiles_of<kFp4, GATEUP, tiles>(), depth, chunk>(p, items, stream) \
            : built<kBuiltFp4Prompt && kFp4Format, kFp4, 8, GATEUP, warps, tiles_of<kFp4, GATEUP, tiles>(), depth, chunk>(p, items, stream);
                CRIT_CONFIGS_fp4_prompt(CRIT_GX_FP4P)
#undef CRIT_GX_FP4P
                default: return cudaErrorInvalidConfiguration;
            }
        case kWideRoutes:
            if(p.rcp || !items.first || items.rows < 1 || H % kWideK || I % kWideK || p.layout.gate_up_scale % 16 ||
               p.layout.down_scale % 16)
                return cudaErrorInvalidValue;
            switch(crit_lookup_fp4_wide(GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP4W(index, wm, wn, tiles, stages, blocks) \
    case index: return built_wide<kBuiltFp4Wide && kFp4Format, GATEUP, wm, wn, tiles, stages, blocks>(p, items, stream);
                CRIT_CONFIGS_fp4_wide(CRIT_GX_FP4W)
#undef CRIT_GX_FP4W
                default: return cudaErrorInvalidConfiguration;
            }
        default:
            return cudaErrorInvalidValue;
    }
    // Items of 64 routes a call asks the block tile for (Workspace(tile=True)): fp4-tile
    {
            switch(crit_lookup_fp4_tile(GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP4T(index, wm, wn, tiles, stages, producer) \
    case index: return built_tile<kBuiltFp4Tile && kFp4Format, GATEUP, wm, wn, tile_tiles<GATEUP, tiles>(), stages, tile_producer<GATEUP, producer>()>(p, items, stream);
                CRIT_CONFIGS_fp4_tile(CRIT_GX_FP4T)
#undef CRIT_GX_FP4T
                default: return cudaErrorInvalidConfiguration;
            }
    }
}

template <bool GATEUP>
cudaError_t dispatch_fp8(const MmaPass& p, const Items& items, int tokens, cudaStream_t stream) {
    const int f = static_cast<int>(p.layout.format), H = p.layout.hidden, I = p.layout.inter;
    const int rows = tokens > 0 ? tokens : 0;
    switch(items.width) {
        case 8:
            switch(crit_lookup_fp8_decode(f, GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP8D(index, warps, tiles, depth, fetch) \
    case index: return built<kBuiltFp8Decode && kFp8Format, kFp8, 1, GATEUP, warps, tiles, depth, 128, fetch>(p, items, stream);
                CRIT_CONFIGS_fp8_decode(CRIT_GX_FP8D)
#undef CRIT_GX_FP8D
                default: return cudaErrorInvalidConfiguration;
            }
        case 32:
        case 64:
            switch(crit_lookup_fp8_prompt(f, GATEUP ? 1 : 0, H, I, rows)) {
#define CRIT_GX_FP8P(index, warps, tiles, depth, chunk)                                                    \
    case index:                                                                                            \
        return items.width == 32 ? built<kBuiltFp8Prompt && kFp8Format, kFp8, 4, GATEUP, warps, tiles, depth, chunk>(p, items, stream) \
                                 : built<kBuiltFp8Prompt && kFp8Format, kFp8, 8, GATEUP, warps, tiles, depth, chunk>(p, items, stream);
                CRIT_CONFIGS_fp8_prompt(CRIT_GX_FP8P)
#undef CRIT_GX_FP8P
                default: return cudaErrorInvalidConfiguration;
            }
        default:
            return cudaErrorInvalidValue;
    }
}

bool common_layout(const Layout& L) {
    return L.bytes > 0 && L.bytes % 16 == 0 && L.hidden % 128 == 0 && L.inter % 128 == 0 && L.hidden >= 128 &&
           L.inter >= 128 && L.gate_up >= 0 && L.down >= 0 && L.gate_up_scale >= 0 && L.down_scale >= 0 &&
           (L.activation == 0 || L.activation == 1 || L.activation == 3 ||
            ((L.activation == 2 || L.activation == 4) && L.gate_cap > 0.0f && L.up_cap > 0.0f)) &&
           L.gate_up % 16 == 0 && L.down % 16 == 0;
}
bool fp4_layout(const Layout& L) {
    return L.format == Format::nvfp4 && common_layout(L) && L.gate_up_inverse >= 0 && L.down_inverse >= 0 &&
           L.input >= 0 && L.gate_up_scale % 8 == 0 && L.down_scale % 8 == 0;
}
bool fp4_rows_layout(const Layout& L) {   // FP4 with row scales: no input scales needed
    return L.format == Format::nvfp4 && common_layout(L) && L.gate_up_inverse >= 0 && L.down_inverse >= 0 &&
           L.gate_up_scale % 8 == 0 && L.down_scale % 8 == 0;
}
bool fp8_layout(const Layout& L) {
    return (L.format == Format::fp8_channel || L.format == Format::fp8_block) && common_layout(L) &&
           L.gate_up_scale % 4 == 0 && L.down_scale % 4 == 0;
}
bool items_ok(const Items& it) {
    return it.slot && it.routes && it.count && (it.width == 8 || it.width == 32 || it.width == 64) && it.capacity >= 0;
}
bool packed_ok(const Items& it) {   // ... or fp4-wide's
    return items_ok(it) || (it.slot && it.routes && it.count && it.first && it.width == kWideRoutes && it.capacity >= 0);
}

}  // namespace

// found[0]: FP4 MMAs, found[1]: FP8 MMAs in this build's code for the current device.
static int probe(cudaStream_t stream) {
    int* found = nullptr;
    int host[2] = {0, 0};
    if(cudaMallocAsync(&found, 2 * sizeof(int), stream) != cudaSuccess) return 0;
    probe_kernel<<<1, 1, 0, stream>>>(found);
    const bool ok = cudaMemcpyAsync(host, found, 2 * sizeof(int), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                    cudaStreamSynchronize(stream) == cudaSuccess;
    cudaFreeAsync(found, stream);
    return ok ? host[0] | (host[1] << 1) : 0;
}

bool fp4_available(cudaStream_t stream) { return (probe(stream) & 1) != 0; }
bool fp8_available(cudaStream_t stream) { return (probe(stream) & 2) != 0; }

cudaError_t enqueue_fp4_inputs(const bf16* x, int top, const std::uint8_t* store, const Layout& layout,
                               const Items& items, std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream) {
    if(!x || top < 1 || !store || !codes || !scales || !fp4_layout(layout) || !packed_ok(items))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int per = items.width * (layout.hidden / 16);
    const dim3 grid(items.capacity, (per + threads - 1) / threads);
    return kc::launch_programmatic(fp4_inputs_kernel, grid, dim3(threads), 0, stream, x, top, store, layout, items, codes,
                                   scales);
}

cudaError_t enqueue_plan_fp4_inputs(const long long* ids64, const int* ids32, int routes, int experts, const int* slots,
                                    const __nv_bfloat16* x, int top, const std::uint8_t* store, const Layout& layout,
                                    const Items& items, std::uint8_t* codes, std::uint8_t* scales, cudaStream_t stream) {
    if((!ids64 && !ids32) || routes < 0 || routes > kSmallPlanRoutes || experts < 1 || experts > kMaxExperts || !x ||
       top < 1 || !store || !codes || !scales || !fp4_layout(layout) || !items_ok(items) || items.capacity < 1)
        return cudaErrorInvalidValue;
    const int threads = plan_threads(routes) > 128 ? plan_threads(routes) : 128;
    const long long work = static_cast<long long>(routes) * (layout.hidden / 16);
    const dim3 grid(static_cast<unsigned>(1 + (work + threads - 1) / threads));
    const Plan p{ids64, ids32, routes, experts, slots, items};
    return kc::launch_programmatic(plan_fp4_inputs_kernel, grid, dim3(threads), threads * sizeof(unsigned), stream, p, x,
                                   top, store, layout, codes, scales);
}

cudaError_t enqueue_fp4_gate_up(const std::uint8_t* codes, const std::uint8_t* scales, const std::uint8_t* store,
                                const Layout& layout, const Items& items, std::uint8_t* h_codes,
                                std::uint8_t* h_scales, cudaStream_t stream, int tokens, int tile) {
    if(!codes || !scales || !store || !h_codes || !h_scales || !fp4_layout(layout) || !packed_ok(items))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, codes, scales, h_codes, h_scales, 0};
    return dispatch_fp4<true>(p, items, tokens, tile, stream);
}

cudaError_t enqueue_fp4_down(const std::uint8_t* h_codes, const std::uint8_t* h_scales, const std::uint8_t* store,
                             const Layout& layout, const Items& items, void* y, bool half, cudaStream_t stream, int tokens,
                             int tile) {
    if(!h_codes || !h_scales || !store || !y || !fp4_layout(layout) || !packed_ok(items)) return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, h_codes, h_scales, y, nullptr, 0, nullptr, 0,
                    half};
    return dispatch_fp4<false>(p, items, tokens, tile, stream);
}

cudaError_t enqueue_fp4_layer(const long long* ids64, const int* ids32, int routes, int experts, const int* slots,
                              const bf16* x, int top, const std::uint8_t* store, const Layout& layout, const Items& items,
                              std::uint8_t* codes, std::uint8_t* scales, std::uint8_t* h_codes, std::uint8_t* h_scales,
                              float* y, int* sync, cudaStream_t stream, const LayerRoute* route) {
    if((!ids64 && !ids32) || routes < 1 || routes > kLayerRoutes || experts < 1 || experts > kMaxExperts || !x ||
       top < 1 || !store || !codes || !scales || !h_codes || !h_scales || !y || !sync || !fp4_layout(layout) ||
       !items_ok(items) || items.width != kLayerWidth || items.capacity < 1)
        return cudaErrorInvalidValue;
    if(route && (!route->logits || !ids64 || !route->weights || routes % top || top > kc::kRouteMaxTop ||
                 experts > kc::kRouteMaxExperts || route->ld < experts || route->logits_dtype < 0 ||
                 route->logits_dtype > 2 || route->round < 0 || route->round > 2))
        return cudaErrorInvalidValue;
    // the routed launch's PER: 8 to 256 experts (a 256-expert model's), 32 past (the same bits: any PER covering them)
    const int per = !route ? 0 : experts <= 256 ? 8 : 32;
    static kc::PerDevice<int> held[3];
    auto kernel = per == 0 ? layer_kernel<0> : per == 8 ? layer_kernel<8> : layer_kernel<32>;
    const int blocks = kc::resident_ctas(held[per == 0 ? 0 : per == 8 ? 1 : 2], kernel, kLayerThreads, 0);
    LayerCall c{};
    c.plan = Plan{ids64, ids32, routes, experts, slots, items};
    c.x = x, c.top = top, c.sync = sync;
    c.gate_up = MmaPass{store, layout, items.slot, items.routes, items.count, codes, scales, h_codes, h_scales,
                        layout.hidden};
    c.down = MmaPass{store, layout, items.slot, items.routes, items.count, h_codes, h_scales, y, nullptr, layout.inter};
    if(route) {
        c.route = *route;
        c.rule.softmax = route->softmax, c.rule.before = route->before, c.rule.renormalize = route->renormalize;
        c.rule.epsilon = route->epsilon, c.rule.floor = route->floor, c.rule.scaling = route->scaling;
        c.rule.logits = route->logits_dtype, c.rule.round = route->round;
    }
    return kc::launch_programmatic(kernel, dim3(blocks), dim3(kLayerThreads), 0, stream, c);
}

cudaError_t enqueue_fp4_rows(const bf16* rows, int div, int K, const Items& items, int terms, std::uint8_t* codes,
                             std::uint8_t* scales, float* rcp, cudaStream_t stream) {
    if(!rows || div < 1 || K < 128 || K % 128 || (terms != 1 && terms != 2) || !codes || !scales || !rcp ||
       !items_ok(items))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    fp4_rows_kernel<<<dim3(items.capacity, items.width), 128, 0, stream>>>(rows, div, K, items, terms, codes, scales,
                                                                           rcp);
    return cudaGetLastError();
}

cudaError_t enqueue_fp4_gate_up_rows(const std::uint8_t* codes, const std::uint8_t* scales, const float* rcp, int terms,
                                     const std::uint8_t* store, const Layout& layout, const Items& items, bf16* h,
                                     cudaStream_t stream, int tokens, int tile) {
    if(!codes || !scales || !rcp || (terms != 1 && terms != 2) || !store || !h || !fp4_rows_layout(layout) ||
       !items_ok(items))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, codes, scales, h, nullptr, 0, rcp, terms};
    return dispatch_fp4<true>(p, items, tokens, tile, stream);
}

cudaError_t enqueue_fp4_down_rows(const std::uint8_t* h_codes, const std::uint8_t* h_scales, const float* rcp, int terms,
                                  const std::uint8_t* store, const Layout& layout, const Items& items, float* y,
                                  cudaStream_t stream, int tokens, int tile) {
    if(!h_codes || !h_scales || !rcp || (terms != 1 && terms != 2) || !store || !y || !fp4_rows_layout(layout) ||
       !items_ok(items))
        return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, h_codes, h_scales, y, nullptr, 0, rcp, terms};
    return dispatch_fp4<false>(p, items, tokens, tile, stream);
}

cudaError_t enqueue_fp8_inputs(const bf16* rows, int div, int K, const Items& items, std::uint8_t* codes, float* scales,
                               cudaStream_t stream) {
    if(!rows || div < 1 || K < 128 || K % 128 || !codes || !scales || !items_ok(items)) return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    constexpr int threads = 256;   // eight groups a block
    const int warps = items.width * (K / kGroup);
    const dim3 grid(items.capacity, (warps * 32 + threads - 1) / threads);
    fp8_inputs_kernel<<<grid, threads, 0, stream>>>(rows, div, K, items, codes, scales);
    return cudaGetLastError();
}

cudaError_t enqueue_plan_fp8_inputs(const long long* ids64, const int* ids32, int routes, int experts, const int* slots,
                                    const __nv_bfloat16* rows, int div, int K, const Items& items, std::uint8_t* codes,
                                    float* scales, cudaStream_t stream) {
    if((!ids64 && !ids32) || routes < 0 || routes > kSmallPlanRoutes || experts < 1 || experts > kMaxExperts ||
       !rows || div < 1 || K < 128 || K % 128 || !codes || !scales || !items_ok(items) || items.capacity < 1)
        return cudaErrorInvalidValue;
    const int threads = plan_threads(routes) > 256 ? plan_threads(routes) : 256;   // eight groups a block at least
    const long long work = static_cast<long long>(routes) * (K / kGroup) * 32;
    const dim3 grid(static_cast<unsigned>(1 + (work + threads - 1) / threads));
    const Plan p{ids64, ids32, routes, experts, slots, items};
    return kc::launch_programmatic(plan_fp8_inputs_kernel, grid, dim3(threads), threads * sizeof(unsigned), stream, p,
                                   rows, div, K, codes, scales);
}

cudaError_t enqueue_fp8_gate_up(const std::uint8_t* codes, const float* scales, const std::uint8_t* store,
                                const Layout& layout, const Items& items, bf16* h, cudaStream_t stream, int tokens) {
    if(!codes || !scales || !store || !h || !fp8_layout(layout) || !items_ok(items)) return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, codes, scales, h, nullptr, 0};
    return dispatch_fp8<true>(p, items, tokens, stream);
}

cudaError_t enqueue_fp8_down(const std::uint8_t* h_codes, const float* h_scales, const std::uint8_t* store,
                             const Layout& layout, const Items& items, void* y, bool half, cudaStream_t stream, int tokens) {
    if(!h_codes || !h_scales || !store || !y || !fp8_layout(layout) || !items_ok(items)) return cudaErrorInvalidValue;
    if(items.capacity == 0) return cudaSuccess;
    const MmaPass p{store, layout, items.slot, items.routes, items.count, h_codes, h_scales, y, nullptr, 0, nullptr, 0,
                    half};
    return dispatch_fp8<false>(p, items, tokens, stream);
}

}  // namespace crit::techniques::grouped_experts
