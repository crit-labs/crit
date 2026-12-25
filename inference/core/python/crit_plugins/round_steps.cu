// Core's round steps (crit_plugins.rounds.RoundSteps): a captured round's bookkeeping in three launches instead of
// about a hundred small torch ones. start: the round's start state (SpeculativeRounds._round's copies) and the counters
// zeroed; end: the chain accept (_accept, where the driver accepts), each row's advance (_advance), the acceptance
// counts (_count) and the rows the width policy judges (_choose); pack: the readback block (_pack) and the next round's
// width per row count (_narrow). Each computes what the torch steps it stands for compute, in integers alone (int64
// state, int32 widths): the same values. publish: the round's results in host memory, with the round's number
// (crit_plugins.round_results). start and publish are a round's first and last launch, so they time it, and the pause
// before it, on the device's own clock. One CTA a launch: a round has few rows. The kernels; round_steps_module.cpp
// checks the tensors and passes their pointers (round_steps.h).
#include "round_steps.h"

namespace crit_round_steps {
namespace {
__device__ __forceinline__ i64 clock_ns() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return (i64)now;
}

__global__ void __launch_bounds__(kThreads) start_kernel(StartArgs a) {
  if (threadIdx.x == 0) a.last[kBegan] = clock_ns();
  for (int i = threadIdx.x; i < a.rows; i += blockDim.x)
#pragma unroll
    for (int k = 0; k < 4; ++k) a.to[k][i] = a.from[k][i];
  for (int i = threadIdx.x; i < a.rows * a.counter_cols; i += blockDim.x) a.counters[i] = 0;
}

__global__ void __launch_bounds__(kThreads) end_kernel(EndArgs a) {
  __shared__ unsigned long long active_rows, offered[kMaxDepths], accepted[kMaxDepths];
  const int W = a.width;
  for (int j = threadIdx.x; j < kMaxDepths; j += blockDim.x) offered[j] = accepted[j] = 0;
  if (threadIdx.x == 0) active_rows = 0;
  __syncthreads();
  for (int r = threadIdx.x; r < a.rows; r += blockDim.x) {
    const i64* pred = a.predictions + (size_t)r * a.cols;
    i64* emitted = a.emitted + (size_t)r * a.cols;
    const bool held = a.hold[r] > 0;
    if (a.chain) {   // _accept
      i64 matched = 0;
      if (W) {
        while (matched < W && a.drafts[(size_t)r * a.draft_cols + matched] == pred[matched]) ++matched;
        matched = min(matched, a.row_width[r]);   // a row keeps at most its own width's drafts
      }
      i64 first_stop = W + 1;
      for (int j = 0; j <= W && first_stop == W + 1; ++j)
        for (int s = 0; s < a.stop_cols; ++s)
          if (pred[j] == a.stops[(size_t)r * a.stop_cols + s]) {
            first_stop = j;
            break;
          }
      i64 count = min(min(matched + 1, first_stop + 1), a.allowance[r]);
      count = count < 0 ? 0 : count;
      if (held) count = 0;
      const i64 before = count - 1 < 0 ? 0 : count - 1;
      a.n_matched[r] = min(matched, before);
      a.n_emitted[r] = count;
      for (int j = 0; j < a.cols; ++j) emitted[j] = j <= W && j < count ? pred[j] : -1;
    }
    // _advance: from the round's start, by the accept's count
    const i64 count = a.n_emitted[r];
    const i64 last = emitted[count - 1 < 0 ? 0 : count - 1];
    a.pending[r] = count > 0 ? last : a.start_pending[r];
    a.frontier[r] = a.start_frontier[r] + count;
    a.allowance[r] = a.start_allowance[r] - count;
    a.out_count[r] = a.start_out_count[r] + count;
    if (!held) {
      i64* catch_up = a.catch_up + (size_t)r * a.cols;
      for (int j = 0; j < a.cols; ++j) catch_up[j] = emitted[j] < 0 ? 0 : emitted[j];
      a.catch_up_count[r] = count;
    }
    // _count: rows that decoded (not held, not finished), each depth's offered and kept drafts
    const bool active = a.hold[r] == 0 && a.start_allowance[r] > 0;
    if (active) atomicAdd(&active_rows, 1ull);
    if (W && active && a.follow[r] < a.forced) {   // a forced row's drafts are its text
      for (int j = 0; j < W; ++j)
        if (a.row_width[r] > j) {
          atomicAdd(&offered[j], 1ull);
          if (a.n_matched[r] > j) atomicAdd(&accepted[j], 1ull);
        }
    }
    // _choose: decoding rows with allowance for every column, not forced, at the round's width or wider
    a.judged[r] = a.hold[r] == 0 && a.start_allowance[r] > W && a.follow[r] < a.forced && a.row_width[r] >= W;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const i64 decoded = active_rows > 0;
    i64* counts = a.draft_counts;
    counts[0] += (i64)active_rows;
    counts[1 + 2 * a.depths + W] += decoded;
    counts[1 + 2 * a.depths + a.widest + 1 + a.form] += decoded;
  }
  for (int j = threadIdx.x; j < W; j += blockDim.x) {
    a.draft_counts[1 + j] += (i64)offered[j];
    a.draft_counts[1 + a.depths + j] += (i64)accepted[j];
  }
}

__global__ void __launch_bounds__(kThreads) pack_kernel(PackArgs a) {
  __shared__ i64 scan[kThreads];
  for (int r = threadIdx.x; r < a.rows; r += blockDim.x) {   // _pack's block
    i64* b = a.block + (size_t)r * a.block_cols;
    b[0] = a.n_emitted[r];
    b[1] = a.n_matched[r];
    b[2] = a.frontier[r];
    for (int j = 0; j < a.cols; ++j) b[a.head + j] = a.emitted[(size_t)r * a.cols + j];
    b[a.words_at] = a.n_matched[r];
    for (int c = 0; c < a.counter_count; ++c) b[a.words_at + 1 + c] = a.counters[(size_t)r * a.counter_cols + c];
  }
  // _narrow: the running maximum over slots of the decoding rows' own widths (-1 for a slot that does not decode),
  // the narrowest captured width holding it, at most the policy's width
  i64 carry = -1;
  for (int base = 0; base < a.slots; base += kThreads) {
    const int i = base + threadIdx.x;
    i64 own = i < a.slots ? (a.allowance[i] > 0 ? a.row_width[i] : -1) : -1;
    scan[threadIdx.x] = own;
    __syncthreads();
    for (int step = 1; step < kThreads; step <<= 1) {   // an inclusive maximum scan of the chunk
      const i64 other = threadIdx.x >= step ? scan[threadIdx.x - step] : -1;
      __syncthreads();
      if (other > scan[threadIdx.x]) scan[threadIdx.x] = other;
      __syncthreads();
    }
    own = scan[threadIdx.x] > carry ? scan[threadIdx.x] : carry;
    const i64 chunk = scan[kThreads - 1];
    __syncthreads();
    carry = chunk > carry ? chunk : carry;
    if (i < a.slots) {
      const i64 v = own < 0 ? 0 : own;
      int at = 0;   // searchsorted (left): the values below v
      while (at < a.widths && a.width_values[at] < v) ++at;
      if (at > a.widths - 1) at = a.widths - 1;
      const i64 need = own >= 0 ? a.width_values[at] : a.width_values[a.widths - 1];
      const i64 table = a.width_table[i];
      a.next_widths[i] = (int32_t)(table < need ? table : need);
    }
  }
}

// The results into the half that the round's number names with the round's times, the other spans where they stand, and
// once all of it is there, the number into that half's first word: a host that reads the number may read the rest.
__global__ void __launch_bounds__(kThreads) publish_kernel(PublishArgs a) {
  const i64 number = a.last[kNumber] + 1, ended = a.last[kEnded], began = a.last[kBegan];
  const i64 half = (number & 1) * a.half_bytes;
  volatile i64* words = a.arrived + half / 8;
  for (int s = 0; s < a.count; ++s) {
    const PublishArgs::Span& span = a.spans[s];
    int32_t* to = span.to + (s < a.results ? half / 4 : 0);
    for (int i = threadIdx.x; i < span.words; i += blockDim.x) to[i] = span.from[i];
  }
  i64 now = 0;
  if (threadIdx.x == 0) {
    now = clock_ns();
    words[1] = began && ended ? began - ended : 0;
    words[2] = began ? now - began : 0;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    a.last[kNumber] = number, a.last[kEnded] = now, a.last[kBegan] = 0;
    words[0] = number;
  }
}
}  // namespace

cudaError_t start(const StartArgs& a, cudaStream_t stream) {
  start_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t end(const EndArgs& a, cudaStream_t stream) {
  end_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t pack(const PackArgs& a, cudaStream_t stream) {
  pack_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}

cudaError_t publish(const PublishArgs& a, cudaStream_t stream) {
  publish_kernel<<<1, kThreads, 0, stream>>>(a);
  return cudaGetLastError();
}
}  // namespace crit_round_steps
