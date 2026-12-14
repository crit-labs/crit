// Core's round steps as a torch module (crit_plugins.rounds.RoundSteps): the tensors checked and their pointers given
// to round_steps.cu's launches. Host code alone, so the host compiler builds it: torch's extension headers through the
// CUDA compiler took about a minute.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#include "round_steps.h"

namespace {
using crit_round_steps::EndArgs;
using crit_round_steps::i64;
using crit_round_steps::kMaxDepths;
using crit_round_steps::PackArgs;
using crit_round_steps::StartArgs;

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
  C10_CUDA_CHECK(crit_round_steps::start(a, at::cuda::getCurrentCUDAStream()));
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
  C10_CUDA_CHECK(crit_round_steps::end(a, at::cuda::getCurrentCUDAStream()));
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
  C10_CUDA_CHECK(crit_round_steps::pack(a, at::cuda::getCurrentCUDAStream()));
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("start", &start, "the round's start state and its counters zeroed, in one launch");
  m.def("end", &end, "the round's chain accept, advance, acceptance counts and judged rows, in one launch");
  m.def("pack", &pack, "the round's readback block and next widths, in one launch");
}
