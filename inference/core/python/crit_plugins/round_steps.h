// Core's round steps: the arguments of round_steps.cu's three launches and the functions that enqueue them, shared
// by the kernels (round_steps.cu, the CUDA compiler) and the torch module (round_steps_module.cpp, the host compiler).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace crit_round_steps {
using i64 = int64_t;
constexpr int kThreads = 256;
constexpr int kMaxDepths = 64;   // drafts a round at most (the counts' shared sums)

struct StartArgs {
  int rows, counter_cols;
  const i64* from[4];   // pending, frontier, allowance, out_count
  i64* to[4];           // their start copies
  i64* counters;        // [rows][counter_cols], zeroed
};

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

cudaError_t start(const StartArgs& a, cudaStream_t stream);
cudaError_t end(const EndArgs& a, cudaStream_t stream);
cudaError_t pack(const PackArgs& a, cudaStream_t stream);
}  // namespace crit_round_steps
