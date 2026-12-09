// Core's round steps (crit_plugins.rounds.RoundSteps): a captured round's bookkeeping in three launches instead of
// about a hundred small torch ones. start: the round's start state (SpeculativeRounds._round's copies) and the
// counters zeroed; end: the chain accept (_accept, where the driver accepts), each row's advance (_advance), the
// acceptance counts (_count) and the rows the width policy judges (_choose); pack: the readback block (_pack) and the
// next round's width per row count (_narrow). Each computes what the torch steps it stands for compute, in integers
// alone (int64 state, int32 widths): the same values. One CTA a launch: a round has few rows.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

namespace {
using i64 = int64_t;
constexpr int kThreads = 256;
constexpr int kMaxDepths = 64;   // drafts a round at most (the counts' shared sums)

struct StartArgs {
  int rows, counter_cols;
  const i64* from[4];   // pending, frontier, allowance, out_count
  i64* to[4];           // their start copies
  i64* counters;        // [rows][counter_cols], zeroed
};

__global__ void __launch_bounds__(kThreads) start_kernel(StartArgs a) {
  for (int i = threadIdx.x; i < a.rows; i += blockDim.x)
#pragma unroll
    for (int k = 0; k < 4; ++k) a.to[k][i] = a.from[k][i];
  for (int i = threadIdx.x; i < a.rows * a.counter_cols; i += blockDim.x) a.counters[i] = 0;
}

struct EndArgs {
  int rows, width, cols, draft_cols, stop_cols, chain, form, forced, depths, widest;
  const i64* predictions;   // [rows][cols]
  const i64* drafts;        // [rows][draft_cols]
  const i64* stops;         // [rows][stop_cols]
  const i64* row_width;
  const i64* hold;
  const i64* follow;
  const i64* start_pending;
  const i64* start_frontier;
  const i64* start_allowance;
  const i64* start_out_count;
  i64* allowance;           // read by the accept (the round's), written by the advance
  i64* n_emitted;
  i64* n_matched;
  i64* emitted;             // [rows][cols]
  i64* pending;
  i64* frontier;
  i64* out_count;
  i64* catch_up;            // [rows][cols]
  i64* catch_up_count;
  i64* draft_counts;        // row rounds, offered by depth, accepted by depth, rounds by width, rounds by form
  i64* judged;              // [rows]
};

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

struct PackArgs {
  int rows, cols, head, words_at, counter_count, counter_cols, block_cols, slots, widths;
  const i64* n_emitted;
  const i64* n_matched;
  const i64* frontier;
  const i64* emitted;        // [rows][cols]
  const i64* counters;       // [rows][counter_cols]
  i64* block;                // [rows][block_cols]
  const i64* allowance;      // [slots]
  const i64* row_width;      // [slots]
  const i64* width_values;   // [widths], ascending
  const int32_t* width_table;  // [slots]
  int32_t* next_widths;      // [slots]
};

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

const i64* in(const torch::Tensor& t) { return t.data_ptr<i64>(); }
i64* out(torch::Tensor& t) { return t.data_ptr<i64>(); }

void check(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt64 && t.is_contiguous(), name,
              ": int64, contiguous, on the device");
}

// The round's start: from[k][:rows] into to[k][:rows], counters[:rows] zeroed.
void start(int64_t rows, std::vector<torch::Tensor> from, std::vector<torch::Tensor> to, torch::Tensor counters) {
  TORCH_CHECK(from.size() == 4 && to.size() == 4, "start: four states and their start copies");
  StartArgs a{};
  a.rows = (int)rows;
  for (int k = 0; k < 4; ++k) {
    check(from[k], "start");
    check(to[k], "start");
    a.from[k] = in(from[k]);
    a.to[k] = out(to[k]);
  }
  check(counters, "counters");
  a.counter_cols = (int)counters.size(1);
  a.counters = out(counters);
  const c10::cuda::CUDAGuard guard(counters.device());
  start_kernel<<<1, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The round's end; tensors in EndArgs' order (state [rows_max][...] contiguous, read and written for rows `rows`).
void end(int64_t rows, int64_t width, int64_t chain, int64_t form, int64_t forced, int64_t depths, int64_t widest,
         std::vector<torch::Tensor> t) {
  TORCH_CHECK(t.size() == 21, "end: 21 tensors");
  for (const auto& x : t) check(x, "end");
  TORCH_CHECK(width < kMaxDepths && depths <= kMaxDepths, "end: at most ", kMaxDepths - 1, " drafts a round");
  EndArgs a{};
  a.rows = (int)rows;
  a.width = (int)width;
  a.chain = (int)chain;
  a.form = (int)form;
  a.forced = (int)forced;
  a.depths = (int)depths;
  a.widest = (int)widest;
  a.cols = (int)t[0].size(1);
  a.draft_cols = (int)t[1].size(1);
  a.stop_cols = (int)t[2].size(1);
  a.predictions = in(t[0]);
  a.drafts = in(t[1]);
  a.stops = in(t[2]);
  a.row_width = in(t[3]);
  a.hold = in(t[4]);
  a.follow = in(t[5]);
  a.start_pending = in(t[6]);
  a.start_frontier = in(t[7]);
  a.start_allowance = in(t[8]);
  a.start_out_count = in(t[9]);
  a.allowance = out(t[10]);
  a.n_emitted = out(t[11]);
  a.n_matched = out(t[12]);
  a.emitted = out(t[13]);
  a.pending = out(t[14]);
  a.frontier = out(t[15]);
  a.out_count = out(t[16]);
  a.catch_up = out(t[17]);
  a.catch_up_count = out(t[18]);
  a.draft_counts = out(t[19]);
  a.judged = out(t[20]);
  TORCH_CHECK(t[13].size(1) == a.cols && t[17].size(1) == a.cols, "end: emitted and catch_up as wide as predictions");
  const c10::cuda::CUDAGuard guard(t[0].device());
  end_kernel<<<1, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The round's pack: the readback block of rows `rows` and every slot's next width.
void pack(int64_t rows, int64_t head, int64_t words_at, int64_t counter_count, torch::Tensor n_emitted,
          torch::Tensor n_matched, torch::Tensor frontier, torch::Tensor emitted, torch::Tensor counters,
          torch::Tensor block, torch::Tensor allowance, torch::Tensor row_width, torch::Tensor width_values,
          torch::Tensor width_table, torch::Tensor next_widths) {
  for (const auto* x : {&n_emitted, &n_matched, &frontier, &emitted, &counters, &block, &allowance, &row_width,
                        &width_values})
    check(*x, "pack");
  TORCH_CHECK(width_table.is_cuda() && width_table.scalar_type() == torch::kInt32 && width_table.is_contiguous() &&
                  next_widths.is_cuda() && next_widths.scalar_type() == torch::kInt32 && next_widths.is_contiguous(),
              "pack: the width tables int32, contiguous, on the device");
  PackArgs a{};
  a.rows = (int)rows;
  a.cols = (int)emitted.size(1);
  a.head = (int)head;
  a.words_at = (int)words_at;
  a.counter_count = (int)counter_count;
  a.counter_cols = (int)counters.size(1);
  a.block_cols = (int)block.size(1);
  a.slots = (int)allowance.size(0);
  a.widths = (int)width_values.size(0);
  a.n_emitted = in(n_emitted);
  a.n_matched = in(n_matched);
  a.frontier = in(frontier);
  a.emitted = in(emitted);
  a.counters = in(counters);
  a.block = out(block);
  a.allowance = in(allowance);
  a.row_width = in(row_width);
  a.width_values = in(width_values);
  a.width_table = width_table.data_ptr<int32_t>();
  a.next_widths = next_widths.data_ptr<int32_t>();
  const c10::cuda::CUDAGuard guard(block.device());
  pack_kernel<<<1, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(a);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("start", &start, "the round's start state and its counters zeroed, in one launch");
  m.def("end", &end, "the round's chain accept, advance, acceptance counts and judged rows, in one launch");
  m.def("pack", &pack, "the round's readback block and next widths, in one launch");
}
