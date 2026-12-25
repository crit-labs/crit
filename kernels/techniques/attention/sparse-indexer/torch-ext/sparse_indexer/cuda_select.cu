// sparse-indexer's select for a few tokens (kernel.json "cuda"): the radix select of _kernels.topk_kernel with a
// slice's scores held in shared memory. Compiled by the build with its crit_tuning.h and loaded by the package
// through ctypes (_crit_cuda.library); launched on the caller's stream, so CUDA graphs capture it.
//
// A program of topk_kernel reads its scores from global memory five times (four digit passes and the write), which
// for a decode call is most of the selection's time: one token's 50,000 scores are 13 programs, each a chain of loads.
// Here a CTA copies its slice once (cp.async, 128 bytes a warp's request), turns the scores into their
// order-preserving keys in place and runs the same five passes in shared memory: a 256-bin histogram a digit by
// shared-memory atomics, the digit's choice by a suffix sum over the bins (a lane a bin), then every thread's
// contiguous run of the slice counted and written at its offset. The picks are topk_kernel's by definition (the k
// largest valid scores, ties to the lower position, a NaN below every number, positions ascending, then -1): no
// arithmetic, so no order to keep.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "crit_tuning.h"
#include "crit_kcore/device.cuh"
#include "crit_kcore/load.cuh"
#include "crit_kcore/radix.cuh"   // the keys and the digit search

namespace {

namespace kc = crit::kcore;

constexpr int kThreads = 256;   // a lane a bin of a digit's histogram
constexpr int kWarps = kThreads / 32;
constexpr int kStatic = 8192;   // room left for the kernel's static shared memory (its histograms) beside a slice
constexpr int kBins = 264;      // a digit's 256 bins and one for the keys a pass does not count
constexpr int kRun = 128;       // the most elements of a slice a thread takes in the write (kThreads x kRun a slice)
constexpr int kPad = 4;         // elements before an array of the slice: its source's place within 16 bytes

struct Select {
    const float* s;       // scores [tokens][n] (rows stride_s apart), or the candidates' scores [tokens][slices x k]
    const int* pos;       // candidates: their positions, -1 for none (nullptr: the scores' own indices)
    const int* ends;      // each token's valid scores
    int* out;             // the tokens' lists [tokens][k]: positions, ascending, then -1
    int* picks;           // several slices: each slice's k best for the second launch [tokens][slices][k], else null
    float* best;          // their scores beside them
    int n, k, slice;      // candidates: slice is the width of the slices that gave them
    long long stride_s, stride_o, stride_p;
    const void* own;      // own_block's list: each token's position, int64 (own_wide) or int32 (nullptr: none)
    int own_wide, block;
};

// CTA (token t, slice p): the k best of the token's valid scores in positions p x slice .. (p + 1) x slice - 1. Where
// they are all of its valid scores they are its list; else they are candidates, among which the second launch selects.
// How many slices a token fills only the device knows, so each launch reads it: a slice past the token's end and the
// second launch of a token with one slice have nothing to do.
__global__ void __launch_bounds__(kThreads) select_kernel(Select a) {
    kc::griddep_start();   // a programmatic dependent of the scores' kernel
    extern __shared__ __align__(16) uint32_t slice_smem[];   // the slice's keys, then (candidates) their positions
    __shared__ int hist[4][kBins];   // a digit pass's histogram each (bin 256: the keys that do not count)
    __shared__ int warp_sum[kWarps][2];
    const int t = blockIdx.x, p = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int end = max(min(a.ends[t], a.n), 0), slices = end > a.slice ? (end + a.slice - 1) / a.slice : 1;
    if(a.pos ? slices == 1 : p >= slices) return;
    const bool list = a.pos || slices == 1;   // what this CTA picks is the token's list
    const int lo = p * a.slice, count = a.pos ? slices * a.k : min(end - lo, a.slice);
    const float* row = a.s + static_cast<long long>(t) * a.stride_s + lo;
    const int* prow = a.pos ? a.pos + static_cast<long long>(t) * a.stride_s + lo : nullptr;
    const long long to = static_cast<long long>(t) * a.stride_p + static_cast<long long>(p) * a.k;
    int* orow = list ? a.out + static_cast<long long>(t) * a.stride_o : a.picks + to;
    float* srow = list ? nullptr : a.best + to;
    // The slice into shared memory, once. An element sits at its source's place within 16 bytes (kPad elements of
    // room before each array), so where the device has bulk copies the 16-byte aligned middle of the slice is one
    // copy an array (a multiprocessor takes small copies at about 8 GB/s, a bulk copy several times faster) and only
    // the few elements before and after it go one by one; elsewhere every element does (a warp's request 128 bytes).
    auto phase = [](const void* at) { return static_cast<int>((reinterpret_cast<std::uintptr_t>(at) >> 2) & 3); };
    uint32_t* keys = slice_smem + phase(row);
    int* where = reinterpret_cast<int*>(slice_smem + (count + 3) / 4 * 4 + kPad) + (prow ? phase(prow) : 0);
    int first = 0, last = 0;   // the bulk copy's elements [first, last) of each array (the same phase: checked)
#if CRIT_KCORE_HAS_TMA
    __shared__ uint64_t landed;
    if(count >= 64 && (!prow || phase(prow) == phase(row))) {
        first = (4 - phase(row)) & 3;
        last = first + (count - first) / 4 * 4;
        if(tid == 0) {
            kc::mbarrier_init(&landed, 1);
            kc::fence_barrier_init();
        }
        __syncthreads();
        if(tid == 0) {
            const uint32_t bytes = static_cast<uint32_t>(last - first) * 4u;
            kc::mbarrier_arrive_expect_tx(&landed, prow ? 2u * bytes : bytes);
            kc::tma_load_1d(keys + first, row + first, bytes, &landed);
            if(prow) kc::tma_load_1d(where + first, prow + first, bytes, &landed);
        }
    }
#endif
    for(int j = tid; j < count; j += kThreads) {
        if(j >= first && j < last) continue;
        kc::cp_async_ca<4>(keys + j, row + j);
        if(prow) kc::cp_async_ca<4>(where + j, prow + j);
    }
    kc::cp_async_commit();
    kc::cp_async_wait_all();
#if CRIT_KCORE_HAS_TMA
    if(last > first) kc::mbarrier_wait(&landed, 0u);
#endif
    __syncthreads();
    for(int j = tid; j < count; j += kThreads) keys[j] = kc::radix_key_bits(keys[j]);   // radix.radix_key in the Triton kernels
#pragma unroll
    for(int d = 0; d < 4; ++d)
        for(int b = tid; b < kBins; b += kThreads) hist[d][b] = 0;
    __syncthreads();
    auto valid = [&](int j) { return !prow || where[j] >= 0; };

    // Four 8-bit passes, the highest digit first: the k-th largest key's digit among the keys matching the prefix.
    // A pass costs one barrier (after its histogram): every warp then reads the 256 bins itself (the core's
    // warp_digit_256, a lane 8 of them), so each finds the digit without a word from the others.
    int need = a.k;
    uint32_t prefix = 0u;
#pragma unroll
    for(int d = 0; d < 4; ++d) {
        const int shift = 24 - 8 * d;
        int* bins = hist[d];
        for(int j = tid; j < count; j += kThreads) {   // (no branch on the data: a key that does not count adds to bin 256)
            const uint32_t key = keys[j];
            const bool counts = valid(j) && (d == 0 || (key >> (shift + 8)) == (prefix >> (shift + 8)));
            atomicAdd(&bins[counts ? (key >> shift) & 0xFFu : 256u], 1);
        }
        __syncthreads();
        const int digit = kc::warp_digit_256(bins, need, d == 0);   // d == 0: every valid key where there are k or fewer
        prefix |= static_cast<uint32_t>(digit) << shift;
    }

    // The threshold key `prefix`: every key above it and `need` of its ties (lowest positions first), ascending. A
    // thread takes a contiguous run of the slice, as masks of its keys above the threshold and of its ties (32
    // elements a word, no branch on the data); the runs before it give its offset and its ties' ranks, and it then
    // writes only its set bits.
    const int run = (count + kThreads - 1) / kThreads;
    const int j0 = min(count, tid * run), j1 = min(count, j0 + run);
    uint32_t over[kRun / 32], equal[kRun / 32];
    int above = 0, ties = 0;
#pragma unroll
    for(int c = 0; c < kRun / 32; ++c) {
        over[c] = equal[c] = 0u;
        if(32 * c < run) {
#pragma unroll 8
            for(int i = 0; i < 32; ++i) {
                const int j = j0 + 32 * c + i;
                const bool live = j < j1 && valid(min(j, count - 1));
                const uint32_t key = keys[min(j, count - 1)];
                over[c] |= static_cast<uint32_t>(live && key > prefix) << i;
                equal[c] |= static_cast<uint32_t>(live && key == prefix) << i;
            }
        }
        above += __popc(over[c]);
        ties += __popc(equal[c]);
    }
    int sum_above = above, sum_ties = ties;   // inclusive prefix sums over the threads: the warp's, then the warps below
#pragma unroll
    for(int off = 1; off < 32; off <<= 1) {
        const int va = __shfl_up_sync(0xffffffffu, sum_above, off), vt = __shfl_up_sync(0xffffffffu, sum_ties, off);
        if(lane >= off) {
            sum_above += va;
            sum_ties += vt;
        }
    }
    if(lane == 31) {
        warp_sum[warp][0] = sum_above;
        warp_sum[warp][1] = sum_ties;
    }
    __syncthreads();
    int all_above = 0, all_ties = 0;
#pragma unroll
    for(int w = 0; w < kWarps; ++w) {
        if(w < warp) {
            sum_above += warp_sum[w][0];
            sum_ties += warp_sum[w][1];
        }
        all_above += warp_sum[w][0];
        all_ties += warp_sum[w][1];
    }
    const int before = sum_ties - ties;                       // the ties before this thread's run
    int allowed = min(max(need - before, 0), ties);           // of its own ties, the first `allowed` are kept
    int at = sum_above - above + min(before, need);           // the keys written before it
#pragma unroll
    for(int c = 0; c < kRun / 32; ++c) {
        uint32_t bits = over[c] | equal[c];
        while(bits) {
            const int i = __ffs(bits) - 1;
            bits &= bits - 1u;
            const bool tie = (equal[c] >> i) & 1u;
            if(tie && allowed <= 0) continue;
            allowed -= tie;
            const int j = j0 + 32 * c + i;
            orow[at] = prow ? where[j] : lo + j;
            if(srow) srow[at] = kc::radix_float(keys[j]);   // a NaN stays a NaN: the candidates' pass keys it as 0 again
            ++at;
        }
    }
    int written = all_above + min(all_ties, need), width = a.k;
    if(list && a.own) {   // own_block_kernel's column: the token's block if it is not complete, right after the picks
        if(tid == 0) {
            const long long q = a.own_wide ? static_cast<const long long*>(a.own)[t] : static_cast<const int*>(a.own)[t];
            long long under = q / a.block;
            if(q < 0 && under * a.block != q) --under;   // torch's floor (C++ division truncates)
            orow[written] = (q + 1) % a.block != 0 ? static_cast<int>(under) : -1;
        }
        ++written;
        width = a.k + 1;
    }
    for(int j = written + tid; j < width; j += kThreads) orow[j] = -1;
}

}  // namespace

// The lists of `tokens` tokens of n scores each: in one launch where a slice holds n, else in two, the slices' picks
// (picks and best [tokens][stride_p], stride_p = the slices x k) between them. own: each token's position (int64 where
// own_wide, else int32), own_block's list written, k + 1 columns. 0, or 2 (operands), 3 (a slice, or the candidates,
// past the shared memory a block gets), 5 (a launch).
extern "C" int crit_si_select(const float* s, const int* ends, int* out, int* picks, float* best, int tokens, int n,
                              int k, int slice, long long stride_s, long long stride_o, const void* own, int own_wide,
                              int block, void* stream) {
    if(!s || !ends || !out || tokens < 1 || n < 1 || k < 1 || slice < 1 || (own && block < 1)) return 2;
    const int parts = (n - 1) / slice + 1;
    const long long stride_p = static_cast<long long>(parts) * k;
    if(parts > 65535 || (parts > 1 && (!picks || !best || stride_p > kThreads * kRun))) return 2;
    static kc::PerDevice<int> limit;
    const int most = limit.get([] {
        int bytes = 0;
        if(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, kc::current_device()) != cudaSuccess)
            (void)cudaGetLastError();
        return bytes;
    });
    // The slice beside the kernel's own shared memory (its histogram and sums: kStatic bytes at most); a candidate
    // takes twice a score's room.
    const size_t first = static_cast<size_t>(slice + kPad) * 4, second = static_cast<size_t>(stride_p + 3 + kPad) * 8;
    const size_t room = static_cast<size_t>(most - kStatic);
    if(first > room || slice > kThreads * kRun || (parts > 1 && second > room)) return 3;
    static kc::PerDevice<cudaError_t> optin;
    if(kc::shared_memory_optin(optin, select_kernel, most - kStatic) != cudaSuccess) return 3;
    Select a{s, nullptr, ends, out, nullptr, nullptr, n, k, slice, stride_s, stride_o, stride_p, own, own_wide, block};
    if(parts > 1) a.picks = picks, a.best = best;
    auto launch = [&](int slices, size_t bytes) {
        return kc::launch_programmatic(select_kernel, dim3(tokens, slices), dim3(kThreads), bytes,
                                       static_cast<cudaStream_t>(stream), a) == cudaSuccess;
    };
    if(!launch(parts, first)) return 5;
    if(parts == 1) return 0;
    a.s = best, a.pos = picks, a.picks = nullptr, a.best = nullptr, a.stride_s = stride_p;
    return launch(1, second) ? 0 : 5;
}

// The most scores a slice holds on the current device (a candidate takes twice a score's room).
extern "C" int crit_si_slice_room() {
    int bytes = 0;
    if(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, kc::current_device()) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    const int room = bytes > kStatic ? (bytes - kStatic) / 4 - 4 * kPad : 0;
    return room < kThreads * kRun ? room : kThreads * kRun;
}
