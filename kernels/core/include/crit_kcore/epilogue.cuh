// crit's kernel core: epilogues (kernels/core/README.md, "epilogue"). What a finished sum goes through before it is
// stored: crit's declared exp and SwiGLU (bit-exact functions every backend computes alike), the plain activations,
// and stores of a value or of an MMA accumulator fragment in the output's type.
#pragma once
#include "crit_kcore/arch.cuh"
#include "crit_kcore/formats.cuh"

#include <cstddef>
#include <cstdint>

namespace crit::kcore {

// ------------------------------------------------------------------------------------------- declared functions

// crit's declared exp: x clamped to [-87, 88], n = rint(x log2 e), a two-constant Cody-Waite reduction and a degree-8
// polynomial, every step rounded (__fmaf_rn / __fmul_rn: never contracted or approximated), times 2^n. The same bits on
// every device and on crit's CPU tiers.
__device__ __forceinline__ float exp_declared(float x) {
    x = x > 88.0f ? 88.0f : x < -87.0f ? -87.0f : x;
    const float n = rintf(__fmul_rn(x, 1.44269504f));
    float r = __fmaf_rn(n, -0.693145752f, x);
    r = __fmaf_rn(n, -1.42860677e-06f, r);
    float p = 1.98412698e-04f;
    p = __fmaf_rn(p, r, 1.38888889e-03f);
    p = __fmaf_rn(p, r, 8.33333333e-03f);
    p = __fmaf_rn(p, r, 4.16666667e-02f);
    p = __fmaf_rn(p, r, 1.66666667e-01f);
    p = __fmaf_rn(p, r, 0.5f);
    p = __fmaf_rn(p, r, 1.0f);
    p = __fmaf_rn(p, r, 1.0f);
    return __fmul_rn(p, __int_as_float((int(n) + 127) << 23));
}

// crit's declared SwiGLU: (gate / (1 + exp_declared(-gate))) * up, each operation rounded.
__device__ __forceinline__ float swiglu_declared(float gate, float up) {
    return __fmul_rn(__fdiv_rn(gate, __fadd_rn(1.0f, exp_declared(-gate))), up);
}

// relu(gate) * up, each operation rounded: an ungated relu^2 block (experts with no gate rows) as relu(u) * u, its gate
// rows the up rows themselves (grouped experts' activation 3).
__device__ __forceinline__ float relu_mul(float gate, float up) { return __fmul_rn(fmaxf(gate, 0.0f), up); }

// gelu(gate) * up with GELU's tanh form, 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))): the CUDA math library's
// tanhf (within its ulp bound: one function of its argument on a device, not declared bits), every other operation
// rounded, so a row's bits are its own whatever shares its launch.
__device__ __forceinline__ float gelu_tanh_mul(float gate, float up) {
    const float cube = __fmul_rn(__fmul_rn(gate, gate), gate);
    const float inner = __fmul_rn(0.79788456f, __fmaf_rn(0.044715f, cube, gate));
    return __fmul_rn(__fmul_rn(__fmul_rn(0.5f, gate), __fadd_rn(1.0f, tanhf(inner))), up);
}

// SwiGLU whose linear gate factor and up projection are each capped by a tanh: cap_g tanh(gate / cap_g) sigmoid(gate)
// times cap_u tanh(up / cap_u), the sigmoid of the raw gate. The CUDA math library's tanhf and expf (within their ulp
// bounds), every other operation rounded, so a row's bits are its own whatever shares its launch.
__device__ __forceinline__ float softcapped_swiglu(float gate, float up, float gate_cap, float up_cap) {
    const float capped = __fmul_rn(gate_cap, tanhf(__fdiv_rn(gate, gate_cap)));
    const float sig = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-gate)));
    return __fmul_rn(__fmul_rn(capped, sig), __fmul_rn(up_cap, tanhf(__fdiv_rn(up, up_cap))));
}

// SwiGLU whose gate is clamped from above and its up projection into [-up_cap, up_cap]: silu(min(gate, gate_cap)) times
// clamp(up, -up_cap, up_cap). The CUDA math library's expf (within its ulp bound), every other operation rounded, so a
// row's bits are its own whatever shares its launch.
__device__ __forceinline__ float clamped_swiglu(float gate, float up, float gate_cap, float up_cap) {
    const float g = fminf(gate, gate_cap);
    const float u = fminf(fmaxf(up, -up_cap), up_cap);
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
}

// ------------------------------------------------------------------------------------------- activations
// The CUDA math library's functions (expf: within its ulp bound, not declared bits).

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// torch's sigmoid on CUDA, bit for bit: 1 / (1 + exp(-x)) by the CUDA math library's expf and IEEE operations.
__device__ __forceinline__ float sigmoid_torch(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x))); }

// A gated add's value, x + act(g) y in FP32 with the product rounded before the sum (never one fused multiply-add):
// act kGateSigmoid torch's sigmoid of g (sigmoid_torch), kGateItself g, kNoGate x + y. The bits of torch's
// x.float() + act(g.float()) * y.float() for these activations (fused-norms' gated_add, whose Triton kernel computes
// crit_kcore.epilogue.gated_add: the same operations).
constexpr int kNoGate = -1, kGateSigmoid = 3, kGateItself = 4;
__device__ __forceinline__ float gated_add(float x, float y, float g, int act) {
    if(act == kGateSigmoid) y = __fmul_rn(sigmoid_torch(g), y);
    else if(act == kGateItself) y = __fmul_rn(g, y);
    return __fadd_rn(x, y);
}

// ------------------------------------------------------------------------------------------- Triton's arithmetic
// The element-wise steps of python/crit_kcore/epilogue.py with the instructions Triton compiles them to (exp(x) as
// ex2.approx of x log2 e, a division as div.full, a product and a sum contracted), so a CUDA kernel that finishes its
// outputs with one of them gives the bits of the Triton kernel that computes it apart: mma-rows' epilogues and
// fused-norms, whose tests compare them at every BF16 value.

namespace triton {

__device__ __forceinline__ float exp(float x) {
    float e;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(__fmul_rn(x, 1.44269504f)));
    return e;
}
__device__ __forceinline__ float divide(float a, float b) {
    float q;
    asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
    return q;
}
__device__ __forceinline__ float sigmoid(float x) { return divide(1.0f, __fadd_rn(1.0f, exp(-x))); }

// The erf of Triton's libdevice (nvcc's erff rounds a few values otherwise): below 1.00296 a polynomial in x^2 times x
// plus x, from there on 1 - 2^(a polynomial in |x| times -|x| minus |x|) under x's sign.
__device__ __forceinline__ float erf(float x) {
    constexpr uint32_t kNear[7] = {0x38B1E96Au, 0xBA574D20u, 0x3BAAD5EAu, 0xBCDC1BE7u, 0x3DE718AFu, 0xBEC093ACu, 0x3E0375D3u};
    constexpr uint32_t kFar[7] = {0x3789CA3Cu, 0xB9F560B9u, 0x3BAC840Bu, 0xBD0C8162u, 0x3E1CF906u, 0x3F6A937Eu, 0x3F20D842u};
    const bool far = fabsf(x) >= __uint_as_float(0x3F8060FEu);
    const float t = far ? fabsf(x) : __fmul_rn(x, x), by = far ? -fabsf(x) : x;
    float p = __uint_as_float(far ? kFar[0] : kNear[0]);
#pragma unroll
    for(int i = 1; i < 7; ++i) p = __fmaf_rn(p, t, __uint_as_float(far ? kFar[i] : kNear[i]));
    p = __fmaf_rn(p, by, by);
    if(!far) return p;
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(p));
    return copysignf(__fsub_rn(1.0f, e), x);
}

// The activation of code `act` (epilogue.py's act()).
enum Act : int { kSilu = 0, kGelu = 1, kGeluTanh = 2, kSigmoid = 3, kIdentity = 4, kRelu = 5 };
__device__ __forceinline__ float activation(float g, int act) {
    if(act == kSigmoid) return sigmoid(g);
    if(act == kSilu) return __fmul_rn(g, sigmoid(g));
    if(act == kGelu) return __fmul_rn(__fmul_rn(0.5f, g), __fadd_rn(1.0f, erf(__fmul_rn(g, 0.70710678f))));
    if(act == kGeluTanh) {
        const float inner = __fmul_rn(0.79788456f, __fmaf_rn(__fmul_rn(__fmul_rn(0.044715f, g), g), g, g));
        return __fmul_rn(g, sigmoid(__fmul_rn(2.0f, inner)));
    }
    if(act == kRelu) return g > 0.0f ? g : 0.0f;
    return g;
}

// One stream's step of a gated sum, acc + act(g) x, streams in order (fused-norms' stream_sum).
__device__ __forceinline__ float stream_term(float acc, float g, float x, int act) {
    return __fmaf_rn(activation(g, act), x, acc);
}

}  // namespace triton

// ------------------------------------------------------------------------------------------- stores

// The output types an epilogue stores in, by a runtime kind.
enum class Out : int { f32 = 0, bf16 = 1, f16 = 2 };

template <typename T>
__device__ __forceinline__ void store(T* out, size_t at, float v) { out[at] = from_float<T>(v); }

__device__ __forceinline__ void store(void* out, Out kind, size_t at, float v) {
    if(kind == Out::f32) static_cast<float*>(out)[at] = v;
    else if(kind == Out::bf16) static_cast<__nv_bfloat16*>(out)[at] = __float2bfloat16_rn(v);
    else static_cast<__half*>(out)[at] = __float2half_rn(v);
}

// A value of a tensor of a runtime kind (FP32, BF16, FP16) as FP32: an epilogue's other operand.
__device__ __forceinline__ float load(const void* in, Out kind, size_t at) {
    if(kind == Out::f32) return static_cast<const float*>(in)[at];
    if(kind == Out::bf16) return __bfloat162float(static_cast<const __nv_bfloat16*>(in)[at]);
    return __half2float(static_cast<const __half*>(in)[at]);
}

// An m16 x n8 accumulator fragment (c[i] at row r0 + gid + 8 (i >> 1), column c0 + 2 tig + (i & 1), mma.cuh) into a
// row-major T matrix with rows `ld` elements apart, rows >= rows and columns >= cols skipped; adjacent column pairs of
// a 16-bit T go out as one 32-bit store when both are inside (c0 and ld even).
template <typename T>
__device__ __forceinline__ void store_c_fragment(T* out, size_t ld, int r0, int c0, int rows, int cols, const float* c,
                                                 int lane) {
    const int r = r0 + (lane >> 2), col = c0 + 2 * (lane & 3);
#pragma unroll
    for(int h = 0; h < 2; ++h) {
        const int row = r + 8 * h;
        if(row >= rows) continue;
        T* at = out + (size_t)row * ld + col;
        if constexpr(sizeof(T) == 2) {
            if(col + 1 < cols) {
                T pair[2] = {from_float<T>(c[2 * h]), from_float<T>(c[2 * h + 1])};
                *reinterpret_cast<uint32_t*>(at) = *reinterpret_cast<const uint32_t*>(pair);
                continue;
            }
        }
        if(col < cols) at[0] = from_float<T>(c[2 * h]);
        if(col + 1 < cols) at[1] = from_float<T>(c[2 * h + 1]);
    }
}

}  // namespace crit::kcore
