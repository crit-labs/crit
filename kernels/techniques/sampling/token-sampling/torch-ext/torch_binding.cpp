// token-sampling's sampling law (sampling_cuda/sampling.cu) as torch ops: the launches the token-sampling plugin's
// device_rounds.py makes inside a captured round (enqueue_verify, enqueue_sample, enqueue_logprobs) on torch's current
// stream, and the Request rows it stages. Host code only; built by crit's kernel build (crit_kernels.build) for the
// device. An empty tensor stands for an absent buffer.
#include <torch/library.h>
#include "crit_kcore/torch.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <vector>

#include "registration.h"
#include "sampling_cuda/sampling.h"

namespace ts = crit::techniques::token_sampling;

namespace {

void check(cudaError_t error, const char* what) {
    TORCH_CHECK(error == cudaSuccess, "token-sampling: ", what, " failed: ", cudaGetErrorString(error));
}

template<typename T> T* ptr(const torch::Tensor& t) {
    return t.defined() && t.numel() ? reinterpret_cast<T*>(t.data_ptr()) : nullptr;
}

void cuda_tensor(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(!t.defined() || t.numel() == 0 || (t.is_cuda() && t.is_contiguous()), "token-sampling: ", name,
                " is a contiguous CUDA tensor");
}

void logit_rows(const torch::Tensor& logits, int64_t rows) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.stride(1) == 1,
                "token-sampling: logits are FP32 CUDA rows with unit stride");
    TORCH_CHECK(logits.size(0) == rows, "token-sampling: ", rows, " logits rows, not ", logits.size(0));
}

// One Request row of the sampler slot's rules: no bias, penalties
// or suppression (repetition 1). position is the draw position of column 0; a round rewrites it on the device.
torch::Tensor pack_request(double temperature, double top_p, double min_p, int64_t top_k, int64_t seed, int64_t stream,
                           int64_t position, bool race) {
    ts::Request q;
    q.temperature = temperature;
    q.top_p = top_p;
    q.min_p = min_p;
    q.top_k = std::int32_t(top_k);
    q.repetition = 1.;
    q.stream = std::uint32_t(stream);
    q.seed = static_cast<std::uint64_t>(seed);   // the seed's 64 bits, passed as a signed int
    q.position = std::uint64_t(position);
    q.draw = race ? 1u : 0u;
    auto out = torch::zeros({std::int64_t(sizeof(ts::Request))}, torch::kUInt8);
    std::memcpy(out.data_ptr(), &q, sizeof q);
    return out;
}

// sizeof Request, offsetof position, sizeof SparseLaw, offsetof ids, offsetof probabilities, kMaxTopK.
std::vector<int64_t> layout() {
    return {int64_t(sizeof(ts::Request)), int64_t(offsetof(ts::Request, position)), int64_t(sizeof(ts::SparseLaw)),
            int64_t(offsetof(ts::SparseLaw, ids)), int64_t(offsetof(ts::SparseLaw, probabilities)), int64_t(ts::kMaxTopK)};
}

int64_t scratch_bytes(int64_t vocab, int64_t rows) {
    return int64_t(ts::scratch_floats(std::uint32_t(vocab), std::uint32_t(rows)) * sizeof(float));
}

int64_t logprob_scratch_bytes(int64_t vocab, int64_t rows, int64_t n) {
    return int64_t(ts::logprob_scratch_bytes(int(vocab), int(rows), int(n)));
}

ts::Rows rows_of(const torch::Tensor& logits, int64_t vocab, const torch::Tensor& requests, int64_t count, int64_t columns,
                 int64_t position_base, const torch::Tensor& scratch, const torch::Tensor& allowed) {
    logit_rows(logits, count * columns);
    cuda_tensor(allowed, "allowed words");
    cuda_tensor(requests, "requests");
    cuda_tensor(scratch, "scratch");
    TORCH_CHECK(requests.numel() >= count * std::int64_t(sizeof(ts::Request)), "token-sampling: too few staged requests");
    TORCH_CHECK(scratch.numel() * scratch.element_size() >= scratch_bytes(vocab, count * columns),
                "token-sampling: the scratch is smaller than scratch_bytes(vocab, rows)");
    ts::Rows rows;
    rows.logits = logits.data_ptr<float>();
    rows.stride = std::uint32_t(logits.stride(0));
    rows.vocab = std::uint32_t(vocab);
    rows.requests = std::uint32_t(count);
    rows.columns = std::uint32_t(columns);
    rows.request = ptr<const ts::Request>(requests);
    rows.position_base = std::uint32_t(position_base);
    rows.scratch = ptr<float>(scratch);
    if(rows.allowed = ptr<const std::uint32_t>(allowed); rows.allowed) {
        TORCH_CHECK(allowed.scalar_type() == torch::kInt32 && allowed.dim() == 2 && allowed.size(0) >= count &&
                        allowed.size(1) >= (vocab + 31) / 32,
                    "token-sampling: allowed is int32 words [requests][(vocab + 31) / 32 or more]");
        rows.allowed_stride = std::uint32_t(allowed.size(1));
    }
    return rows;
}

ts::Logprobs logprobs_of(int64_t n, const torch::Tensor& chosen, const torch::Tensor& top_ids, const torch::Tensor& top_values) {
    cuda_tensor(chosen, "chosen log-probabilities");
    cuda_tensor(top_ids, "top ids");
    cuda_tensor(top_values, "top log-probabilities");
    ts::Logprobs lp;
    lp.n = std::uint32_t(n);
    lp.chosen = ptr<float>(chosen);
    lp.top_ids = ptr<std::int32_t>(top_ids);
    lp.top_logprobs = ptr<float>(top_values);
    return lp;
}

// predictions [count][columns] int32 of a verify round: drafts [count][columns - 1] int32; sparse laws (SparseLaw
// rows, [count][columns - 1]) or dense laws ([count][columns - 1][vocab] FP32) or neither (greedy drafts). allowed: each
// request's bitmask words (int32 [count or more][words]; empty: every token).
void verify(const torch::Tensor& logits, int64_t vocab, const torch::Tensor& requests, int64_t count, int64_t columns,
            const torch::Tensor& drafts, const torch::Tensor& sparse, const torch::Tensor& dense,
            const torch::Tensor& predictions, const torch::Tensor& scratch, int64_t lp_n, const torch::Tensor& chosen,
            const torch::Tensor& top_ids, const torch::Tensor& top_values, const torch::Tensor& allowed) {
    const c10::cuda::CUDAGuard guard(logits.device());
    cuda_tensor(drafts, "drafts");
    cuda_tensor(sparse, "sparse laws");
    cuda_tensor(dense, "dense laws");
    cuda_tensor(predictions, "predictions");
    TORCH_CHECK(predictions.numel() >= count * columns, "token-sampling: predictions hold every column");
    TORCH_CHECK(columns == 1 || drafts.numel() >= count * (columns - 1), "token-sampling: drafts hold every draft");
    ts::Verify v;
    v.target = rows_of(logits, vocab, requests, count, columns, 0, scratch, allowed);
    v.drafts = ptr<const std::int32_t>(drafts);
    v.draft_laws = ptr<const ts::SparseLaw>(sparse);
    v.draft_probabilities = ptr<const float>(dense);
    v.predictions = ptr<std::int32_t>(predictions);
    v.logprobs = logprobs_of(lp_n, chosen, top_ids, top_values);
    check(ts::enqueue_verify(v, at::cuda::getCurrentCUDAStream()), "enqueue_verify");
}

// One draw per row (count requests x columns) with purpose `purpose` at position + position_base + column; out int32;
// sparse (SparseLaw rows) and dense ([rows][vocab] FP32) laws optional. With tree ([count][columns] int64 root-to-node
// path masks) and tree_tokens ([count][columns] int32 node tokens), the columns are a token tree's nodes: each draws at
// position + position_base + its depth and stages its path's tokens (Rows::tree). allowed: as verify's.
void sample(const torch::Tensor& logits, int64_t vocab, const torch::Tensor& requests, int64_t count, int64_t columns,
            int64_t position_base, int64_t purpose, const torch::Tensor& out, const torch::Tensor& sparse,
            const torch::Tensor& dense, const torch::Tensor& scratch, int64_t lp_n, const torch::Tensor& chosen,
            const torch::Tensor& top_ids, const torch::Tensor& top_values, const torch::Tensor& tree,
            const torch::Tensor& tree_tokens, const torch::Tensor& allowed) {
    const c10::cuda::CUDAGuard guard(logits.device());
    cuda_tensor(out, "tokens");
    cuda_tensor(sparse, "sparse laws");
    cuda_tensor(dense, "dense laws");
    cuda_tensor(tree, "tree masks");
    cuda_tensor(tree_tokens, "tree tokens");
    TORCH_CHECK(out.numel() >= count * columns, "token-sampling: one token per row");
    TORCH_CHECK(!ptr<void>(tree) || (tree.numel() >= count * columns && tree_tokens.numel() >= count * columns),
                "token-sampling: one path mask and token per tree node");
    ts::Rows rows = rows_of(logits, vocab, requests, count, columns, position_base, scratch, allowed);
    rows.tree = ptr<const std::uint64_t>(tree);
    rows.tree_tokens = ptr<const std::int32_t>(tree_tokens);
    check(ts::enqueue_sample(rows, static_cast<crit::core::DrawPurpose>(std::uint32_t(purpose)), ptr<std::int32_t>(out),
                             ptr<float>(dense), ptr<ts::SparseLaw>(sparse), logprobs_of(lp_n, chosen, top_ids, top_values),
                             at::cuda::getCurrentCUDAStream()),
          "enqueue_sample");
}

// Raw rows' log-probabilities: chosen [rows] int32 tokens -> chosen_values [rows], and the n best alternatives. given:
// the rows are log-probabilities already (enqueue_ranked_logprobs: their own values, ranked).
void logprobs(const torch::Tensor& logits, int64_t vocab, const torch::Tensor& chosen, int64_t n,
              const torch::Tensor& chosen_values, const torch::Tensor& top_ids, const torch::Tensor& top_values,
              const torch::Tensor& scratch, bool given) {
    const c10::cuda::CUDAGuard guard(logits.device());
    logit_rows(logits, logits.size(0));
    cuda_tensor(chosen, "chosen tokens");
    cuda_tensor(scratch, "scratch");
    const ts::Logprobs lp = logprobs_of(n, chosen_values, top_ids, top_values);
    const auto enqueue = given ? ts::enqueue_ranked_logprobs : ts::enqueue_logprobs;
    check(enqueue(logits.data_ptr<float>(), int(logits.stride(0)), int(logits.size(0)), int(vocab),
                  ptr<const std::int32_t>(chosen), int(n), lp.chosen, lp.top_ids, lp.top_logprobs, ptr<void>(scratch),
                  at::cuda::getCurrentCUDAStream()),
          given ? "enqueue_ranked_logprobs" : "enqueue_logprobs");
}

int64_t law_scratch_bytes(int64_t vocab, int64_t rows) {
    return int64_t(ts::law_scratch_bytes(std::uint32_t(vocab), std::uint32_t(rows)));
}

// The laws of whole rows (enqueue_laws): logits [rows][>= vocab] FP32 or BF16; heated [rows][vocab], best int64 [rows],
// entropy and total FP32 [rows], weights BF16 [rows][>= vocab] or empty.
void laws(const torch::Tensor& logits, int64_t vocab, const torch::Tensor& heat, double cap, const torch::Tensor& heated,
          const torch::Tensor& best, const torch::Tensor& entropy, const torch::Tensor& weights,
          const torch::Tensor& total, const torch::Tensor& scratch) {
    const c10::cuda::CUDAGuard guard(logits.device());
    const int64_t rows = logits.size(0);
    const bool half = logits.scalar_type() == torch::kBFloat16;
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1 && logits.size(1) >= vocab &&
                (half || logits.scalar_type() == torch::kFloat32), "token-sampling: logits are FP32 or BF16 CUDA rows");
    for(const auto& [t, dtype, count] : {std::tuple{heat, torch::kFloat32, int64_t(1)}, {heated, torch::kFloat32, rows * vocab},
                                        {best, torch::kInt64, rows}, {entropy, torch::kFloat32, rows},
                                        {total, torch::kFloat32, rows}})
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == dtype && t.numel() == count,
                    "token-sampling: a law's output has another shape or dtype than its rows give");
    const bool weighed = weights.numel() > 0;
    TORCH_CHECK(!weighed || (weights.is_cuda() && weights.scalar_type() == torch::kBFloat16 && weights.dim() == 2 &&
                             weights.stride(1) == 1 && weights.size(0) == rows && weights.size(1) >= vocab),
                "token-sampling: weights are BF16 CUDA rows of the vocabulary");
    cuda_tensor(scratch, "scratch");
    TORCH_CHECK(scratch.numel() * scratch.element_size() >= law_scratch_bytes(vocab, rows),
                "token-sampling: the scratch is smaller than law_scratch_bytes(vocab, rows)");
    ts::Laws l;
    l.logits = logits.data_ptr();
    l.half = half;
    l.ld = std::uint32_t(rows > 1 ? logits.stride(0) : logits.size(1));
    l.rows = std::uint32_t(rows);
    l.vocab = std::uint32_t(vocab);
    l.cap = float(cap);
    l.heat = heat.data_ptr<float>();
    l.heated = heated.data_ptr<float>();
    l.best = best.data_ptr<std::int64_t>();
    l.entropy = entropy.data_ptr<float>();
    l.weights = weighed ? weights.data_ptr() : nullptr;
    l.weights_ld = weighed ? std::uint32_t(rows > 1 ? weights.stride(0) : weights.size(1)) : 0;
    l.total = total.data_ptr<float>();
    l.scratch = ptr<void>(scratch);
    check(ts::enqueue_laws(l, at::cuda::getCurrentCUDAStream()), "enqueue_laws");
}

}  // namespace

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("pack_request(float temperature, float top_p, float min_p, int top_k, int seed, int stream, int position, "
          "bool race) -> Tensor", &pack_request);
  ops.def("layout() -> int[]", &layout);
  ops.def("scratch_bytes(int vocab, int rows) -> int", &scratch_bytes);
  ops.def("logprob_scratch_bytes(int vocab, int rows, int n) -> int", &logprob_scratch_bytes);
  ops.def("verify(Tensor logits, int vocab, Tensor requests, int count, int columns, Tensor drafts, Tensor sparse, "
          "Tensor dense, Tensor! predictions, Tensor! scratch, int lp_n, Tensor! chosen, Tensor! top_ids, "
          "Tensor! top_values, Tensor allowed) -> ()");
  ops.def("sample(Tensor logits, int vocab, Tensor requests, int count, int columns, int position_base, int purpose, "
          "Tensor! out, Tensor! sparse, Tensor! dense, Tensor! scratch, int lp_n, Tensor! chosen, Tensor! top_ids, "
          "Tensor! top_values, Tensor tree, Tensor tree_tokens, Tensor allowed) -> ()");
  ops.def("logprobs(Tensor logits, int vocab, Tensor chosen, int n, Tensor! chosen_values, Tensor! top_ids, "
          "Tensor! top_values, Tensor! scratch, bool given) -> ()");
  ops.def("law_scratch_bytes(int vocab, int rows) -> int", &law_scratch_bytes);
  ops.def("laws(Tensor logits, int vocab, Tensor heat, float cap, Tensor! heated, Tensor! best, Tensor! entropy, "
          "Tensor! weights, Tensor! total, Tensor! scratch) -> ()");
#if defined(CUDA_KERNEL)
  ops.impl("laws", torch::kCUDA, &laws);
  ops.impl("verify", torch::kCUDA, &verify);
  ops.impl("sample", torch::kCUDA, &sample);
  ops.impl("logprobs", torch::kCUDA, &logprobs);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
