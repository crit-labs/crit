// Core's round steps: the arguments of round_steps.cu's four launches and the functions that enqueue them, shared by
// the kernels (round_steps.cu, the CUDA compiler) and the torch module (round_steps_module.cpp, the host compiler).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace crit_round_steps {
using i64 = int64_t;
constexpr int kThreads = 256;
constexpr int kMaxDepths = 64;   // drafts a round at most (the counts' shared sums)

// What the rounds keep on the device from one to the next (crit_plugins.round_results): the number of the round
// published last, when it ended and when the running one began (the device's clock, ns; 0: not timed).
enum Last { kNumber, kEnded, kBegan, kLast };

struct StartArgs {
  int rows, counter_cols;
  const i64* from[4];   // pending, frontier, allowance, out_count
  i64* to[4];           // their start copies
  i64* counters;        // [rows][counter_cols], zeroed
  i64* last;            // its kBegan, written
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

struct PublishArgs {
  static constexpr int kSpans = 12;
  struct Span {
    const int32_t* from;     // device memory
    int32_t* to;             // host memory: the first half's place, for a span of the results
    int words;
  };
  Span spans[kSpans];        // the round's results first
  int count, results;        // the spans, and how many of them are results
  i64 half_bytes;
  i64* last;                 // read, then this round's
  i64* arrived;              // the first half's own words, in host memory (kWords)
  static constexpr int kWords = 3;   // the round's number, the ns the device stood still before it, the ns it ran
};

cudaError_t start(const StartArgs& a, cudaStream_t stream);
cudaError_t end(const EndArgs& a, cudaStream_t stream);
cudaError_t pack(const PackArgs& a, cudaStream_t stream);
cudaError_t publish(const PublishArgs& a, cudaStream_t stream);
}  // namespace crit_round_steps
