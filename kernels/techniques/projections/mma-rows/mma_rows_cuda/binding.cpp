// Torch entry points over mma_rows.h: shape, dtype, device and alignment checks, the current stream. Nothing
// allocates and nothing waits for the device, so a CUDA graph captures the calls.
#include <algorithm>
#include <limits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "crit_kcore/torch.cuh"

#include "mma_rows.h"

namespace mr = crit::kernels::mma_rows;

namespace {
constexpr int64_t kAnyRows = std::numeric_limits<int>::max();

void check_ok(cudaError_t e, const char* what) { TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e)); }

bool aligned(const torch::Tensor& t, std::uintptr_t bytes) {
  return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % bytes == 0;
}

void on_device(const torch::Tensor& x, const torch::Tensor& t, const char* what) {
  TORCH_CHECK(t.device() == x.device(), what, ": every tensor is on x's device (", x.device(), "), not ", t.device());
}

void check_x(const torch::Tensor& x, int64_t most, const char* what) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16, what,
              ": x is a 2-D BF16 CUDA tensor [rows][K]");
  TORCH_CHECK(x.size(0) >= 1 && x.size(0) <= most, what, ": 1 to ", most, " rows, not ", x.size(0));
  TORCH_CHECK(x.stride(1) == 1 && x.stride(0) % 8 == 0 && aligned(x, 16), what,
              ": x's rows are contiguous and start on 16-byte boundaries");
}

// What a call's kernel follows from alone: its shape, its formats and its order.
mr::Problem shape(int64_t m, int64_t n, int64_t k, int64_t weights, int64_t acts, int64_t splits) {
  mr::Problem p;
  p.M = static_cast<int>(m);
  p.N = static_cast<int>(n);
  p.K = static_cast<int>(k);
  p.weights = static_cast<int>(weights);
  p.acts = static_cast<int>(acts);
  p.splits = static_cast<int>(splits);
  return p;
}

// A call of `what` as mma_rows.h's Problem, its operands checked: up to `most` rows x, the matrix, and the buffers the
// call computes in. What the call writes is set_out()'s.
mr::Problem product(const char* what, int64_t most, const torch::Tensor& x, const torch::Tensor& w,
                    const std::optional<torch::Tensor>& scales, const std::optional<torch::Tensor>& row_scale,
                    int64_t weights, int64_t acts, double input_scale, bool blocked, int64_t splits,
                    const std::optional<torch::Tensor>& scratch, const std::optional<torch::Tensor>& zeros, int64_t group,
                    const std::optional<torch::Tensor>& act_scale, const std::optional<torch::Tensor>& partial,
                    const std::optional<torch::Tensor>& counters) {
  if (acts == mr::kActFp8Mma && act_scale.has_value()) {   // rows the caller quantized, as E4M3 bytes
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.element_size() == 1 && x.size(0) >= 1 && x.size(0) <= most &&
                    x.stride(1) == 1 && x.stride(0) % 16 == 0 && aligned(x, 16),
                what, ": quantized rows of activations 4 are E4M3 bytes [rows][K], 1 to ", most,
                " contiguous rows that start on 16-byte boundaries");
  } else {
    check_x(x, most, what);
  }
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  TORCH_CHECK(k >= mr::kStep && k % mr::kStep == 0, what, ": K is a multiple of ", mr::kStep, ", not ", k);
  TORCH_CHECK(weights >= mr::kNvfp4 && weights <= mr::kInt4Zp, what,
              ": weights 0 NVFP4, 1 FP8, 2 MXFP8, 3 BF16, 4 INT4 with a zero point");
  const bool valid = acts == mr::kActBf16 || (acts == mr::kActNvfp4 && weights == mr::kNvfp4) ||
                     ((acts == mr::kActFp8Rows || acts == mr::kActFp8Mma) && weights == mr::kFp8) ||
                     ((acts == mr::kActNvfp4Mma || acts == mr::kActNvfp4Pair) && weights == mr::kNvfp4 && blocked) ||
                     (acts == mr::kActFp8Pair && weights == mr::kFp8);
  TORCH_CHECK(valid, what, ": activations 0 BF16 (any weights), 1 FP8 rows (FP8 weights), 2 NVFP4 (NVFP4 weights), "
                     "3 NVFP4 on the FP4 MMA (NVFP4 weights with blocked scales), 4 FP8 rows on the FP8 MMA (FP8 weights), "
                     "5 pairs of NVFP4 rows (as 3), 6 pairs of FP8 rows (FP8 weights)");
  if (mr::on_code_tile(static_cast<int>(acts)) || acts == mr::kActFp8Mma) {
    const c10::cuda::CUDAGuard guard(x.device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int step = mr::code_step(static_cast<int>(weights));
    TORCH_CHECK(acts == mr::kActFp8Mma || k % step == 0, what, ": these activations take K a multiple of ", step,
                ", not ", k);
    TORCH_CHECK(acts != mr::kActFp8Pair || mr::fp8_pair(), what, ": this device or build has no FP8 pairs");
    TORCH_CHECK((acts != mr::kActNvfp4Mma && acts != mr::kActNvfp4Pair) || mr::fp4_mma(), what, ": this device or build has no FP4 MMA");
    TORCH_CHECK(acts != mr::kActFp8Mma || mr::fp8_mma(), what, ": this device or build has no FP8 MMA");
  }
  TORCH_CHECK(splits >= 1 && splits <= mr::kMaxSplits, what, ": 1 to ", mr::kMaxSplits, " splits");
  const int64_t row_bytes =
      weights == mr::kNvfp4 || weights == mr::kInt4Zp ? k / 2 : weights == mr::kBf16 ? 2 * k : k;
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 2 && w.size(1) * w.element_size() == row_bytes &&
                  aligned(w, 16) && n >= 1,
              what, ": w is contiguous [N][", row_bytes, " bytes] on 16 bytes");
  on_device(x, w, what);
  TORCH_CHECK(weights != mr::kBf16 || w.scalar_type() == torch::kBFloat16, what, ": BF16 weights are BF16");
  mr::Problem p = shape(m, n, k, weights, acts, splits);
  p.x = x.data_ptr();
  p.ldx = x.stride(0);
  p.w = static_cast<const std::uint8_t*>(w.data_ptr());
  if (act_scale.has_value()) {
    const torch::Tensor& a = *act_scale;
    TORCH_CHECK(acts == mr::kActFp8Rows || acts == mr::kActFp8Mma, what,
                ": act_scale comes with activations 1 or 4 (FP8 rows the caller quantized)");
    TORCH_CHECK(a.is_cuda() && a.device() == x.device() && a.is_contiguous() && a.scalar_type() == torch::kFloat32 &&
                    a.numel() == m,
                what, ": act_scale is FP32 [rows] on x's device");
    p.act_scale = a.data_ptr<float>();
    p.quantized = true;
  }
  if (acts != mr::kActBf16 && !p.quantized) {
    TORCH_CHECK(scratch.has_value(), what, ": quantized activations take a scratch buffer");
    const torch::Tensor& s = *scratch;
    on_device(x, s, what);
    const int64_t need = (int64_t)mr::scratch_bytes((int)m, (int)k, (int)acts);
    TORCH_CHECK(s.is_contiguous() && aligned(s, 16) && s.numel() * s.element_size() >= need, what,
                ": scratch is contiguous on 16 bytes with ", need, " bytes or more (scratch_bytes)");
    p.scratch = static_cast<std::uint8_t*>(s.data_ptr());
  }
  if (weights == mr::kNvfp4 || weights == mr::kMxfp8) {
    TORCH_CHECK(scales.has_value(), what, ": NVFP4 and MXFP8 weights take their block scales");
    const torch::Tensor& s = *scales;
    on_device(x, s, what);
    TORCH_CHECK(s.is_contiguous() && s.element_size() == 1 && aligned(s, 2), what, ": scales are contiguous bytes");
    if (weights == mr::kMxfp8) {
      TORCH_CHECK(!blocked && s.numel() == n * (k / 32), what, ": MXFP8 scales are E8M0 bytes [N][K / 32]");
    } else if (blocked) {
      TORCH_CHECK(s.numel() == ((n + 127) / 128) * 128 * ((k / 16 + 3) / 4) * 4, what,
                  ": blocked scales are cuBLASLt's 128 x 4 tiles of [N][K / 16]");
      p.ct = static_cast<int>((k / 16 + 3) / 4);
    } else {
      TORCH_CHECK(s.numel() == n * (k / 16), what, ": NVFP4 scales are E4M3 bytes [N][K / 16]");
    }
    p.scales = static_cast<const std::uint8_t*>(s.data_ptr());
  }
  if (weights == mr::kInt4Zp) {
    TORCH_CHECK(scales.has_value() && zeros.has_value() && group >= 32 && group % 32 == 0 && k % group == 0, what,
                ": INT4 weights take FP16 scales and uint8 zeros [N][K / group], the group a multiple of 32 dividing K");
    const torch::Tensor& s = *scales;
    const torch::Tensor& z = *zeros;
    on_device(x, s, what);
    on_device(x, z, what);
    TORCH_CHECK(s.is_contiguous() && s.scalar_type() == torch::kFloat16 && s.numel() == n * (k / group) &&
                    z.is_contiguous() && z.scalar_type() == torch::kUInt8 && z.numel() == n * (k / group),
                what, ": INT4 scales are FP16 and zeros uint8, [N][K / group] each");
    p.scales = static_cast<const std::uint8_t*>(s.data_ptr());
    p.zeros = z.data_ptr<std::uint8_t>();
    p.group = static_cast<int>(group);
  }
  if (weights == mr::kNvfp4 || weights == mr::kFp8) {
    TORCH_CHECK(row_scale.has_value(), what, ": NVFP4 and FP8 weights take a row scale [N]");
    const torch::Tensor& r = *row_scale;
    on_device(x, r, what);
    TORCH_CHECK(r.is_contiguous() && r.scalar_type() == torch::kFloat32 && r.numel() == n && aligned(r, 4), what,
                ": row_scale is FP32 [N]");
    p.row_scale = r.data_ptr<float>();
  }
  if (acts == mr::kActNvfp4 || acts == mr::kActNvfp4Mma) {
    TORCH_CHECK(input_scale > 0, what, ": NVFP4 activations take their input scale (> 0)");
    p.input_scale = static_cast<float>(input_scale);
    p.input_rcp = 1.0f / p.input_scale;
  }
  TORCH_CHECK(partial.has_value() == counters.has_value(), what, ": partial and counters come together");
  if (partial.has_value()) {
    const torch::Tensor& s = *partial;
    const torch::Tensor& c = *counters;
    on_device(x, s, what);
    on_device(x, c, what);
    TORCH_CHECK(s.is_contiguous() && s.scalar_type() == torch::kFloat32 && c.is_contiguous() &&
                    c.scalar_type() == torch::kInt32,
                what, ": partial is FP32 and counters int32 zeros, both contiguous");
    p.partial = s.data_ptr<float>();
    p.partial_size = static_cast<std::size_t>(s.numel());
    p.counters = c.data_ptr<int>();
    p.counter_count = static_cast<int>(std::min<int64_t>(c.numel(), std::numeric_limits<int>::max()));
  }
  return p;
}

// Where a call of `what` writes: out [rows][outputs] in one of the three types.
void set_out(mr::Problem& p, const char* what, const torch::Tensor& x, torch::Tensor& out, int64_t outputs) {
  TORCH_CHECK(out.is_cuda() && out.dim() == 2 && out.size(0) == p.M && out.size(1) == outputs && out.stride(1) == 1,
              what, ": out is [rows][", outputs, "] with contiguous rows");
  on_device(x, out, what);
  const auto type = out.scalar_type();
  TORCH_CHECK(type == torch::kFloat32 || type == torch::kBFloat16 || type == torch::kFloat16, what,
              ": out is FP32, BF16 or FP16");
  p.out = out.data_ptr();
  p.ldo = out.stride(0);
  p.out_kind = type == torch::kFloat32 ? mr::kOutF32 : type == torch::kBFloat16 ? mr::kOutBf16 : mr::kOutF16;
}

// mm_rows' epilogue (mma_rows.h's enum Epilogue) and its operands into p, whose M and N are set; the outputs a row of
// `out` holds.
int64_t set_epilogue(mr::Problem& p, const torch::Tensor& x, const torch::Tensor& out, int64_t epilogue, int64_t parts,
                     int64_t rank, double inverse, double factor, const std::optional<torch::Tensor>& gates,
                     const std::optional<torch::Tensor>& streams, int64_t gate_act) {
  const int64_t m = p.M, n = p.N;
  p.epilogue = static_cast<int>(epilogue);
  p.factor = static_cast<float>(factor);
  if (epilogue == mr::kPlain) return n;
  if (epilogue == mr::kGlu) {
    TORCH_CHECK(n % 16 == 0, "mm_rows: glu takes interleaved gate and up rows, N a multiple of 16");
    p.parts = 2;
    return n / 2;
  }
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "mm_rows: silu_gates and stream_sum give BF16 rows");
  if (epilogue == mr::kSiluGates) {
    TORCH_CHECK(rank >= 1 && rank <= n && gates.has_value() == (rank < n),
                "mm_rows: silu_gates takes 1 to N rows as its rank, and gates [rows][N - rank] for the others");
    if (gates.has_value()) {
      const torch::Tensor& g = *gates;
      on_device(x, g, "mm_rows");
      TORCH_CHECK(g.is_contiguous() && g.scalar_type() == torch::kFloat32 && g.dim() == 2 && g.size(0) == m &&
                      g.size(1) == n - rank,
                  "mm_rows: silu_gates' gates are contiguous FP32 [rows][N - rank]");
      p.gates = g.data_ptr<float>();
    }
    p.rank = static_cast<int>(rank);
    p.inverse = static_cast<float>(inverse);
    return rank;
  }
  TORCH_CHECK(epilogue == mr::kStreamSum, "mm_rows: epilogue 0 none, 1 glu, 2 silu_gates, 3 stream_sum");
  TORCH_CHECK((parts == 2 || parts == mr::kMaxParts) && n % (8 * parts) == 0 && gate_act >= 0 && gate_act <= 4,
              "mm_rows: stream_sum takes 2 or ", mr::kMaxParts, " streams of a multiple of 8 values, and act 0 to 4");
  TORCH_CHECK(streams.has_value(), "mm_rows: stream_sum takes its streams");
  const torch::Tensor& s = *streams;
  on_device(x, s, "mm_rows");
  TORCH_CHECK(s.scalar_type() == torch::kBFloat16 && s.dim() == 3 && s.size(0) == m && s.size(1) == parts &&
                  s.size(2) == n / parts && s.stride(2) == 1,
              "mm_rows: stream_sum's streams are BF16 [rows][parts][N / parts], a stream's values contiguous");
  p.parts = static_cast<int>(parts);
  p.streams = s.data_ptr();
  p.ld_token = s.stride(0);
  p.ld_stream = s.stride(1);
  p.gate_act = static_cast<int>(gate_act);
  return n / parts;
}
}  // namespace

void mm_rows(const torch::Tensor& x, const torch::Tensor& w, const std::optional<torch::Tensor>& scales,
             const std::optional<torch::Tensor>& row_scale, int64_t weights, int64_t acts, double input_scale,
             bool blocked, int64_t splits, const std::optional<torch::Tensor>& scratch, torch::Tensor& out,
             const std::optional<torch::Tensor>& zeros, int64_t group,
             const std::optional<torch::Tensor>& act_scale, int64_t epilogue, int64_t parts, int64_t rank,
             double inverse, double factor, const std::optional<torch::Tensor>& gates,
             const std::optional<torch::Tensor>& streams, int64_t gate_act,
             const std::optional<torch::Tensor>& partial, const std::optional<torch::Tensor>& counters) {
  mr::Problem p = product("mm_rows", mr::kMaxRows, x, w, scales, row_scale, weights, acts, input_scale, blocked, splits,
                          scratch, zeros, group, act_scale, partial, counters);
  const int64_t outputs = set_epilogue(p, x, out, epilogue, parts, rank, inverse, factor, gates, streams, gate_act);
  set_out(p, "mm_rows", x, out, outputs);
  const c10::cuda::CUDAGuard guard(x.device());
  check_ok(mr::enqueue(p, at::cuda::getCurrentCUDAStream()), "mm_rows");
}

void mm_prompt(const torch::Tensor& x, const torch::Tensor& w, const std::optional<torch::Tensor>& scales,
               const std::optional<torch::Tensor>& row_scale, int64_t weights, int64_t acts, double input_scale,
               bool blocked, int64_t splits, const std::optional<torch::Tensor>& scratch, torch::Tensor& out,
               const std::optional<torch::Tensor>& zeros, int64_t group, int64_t glu,
               const std::optional<torch::Tensor>& partial, const std::optional<torch::Tensor>& counters,
               const std::optional<torch::Tensor>& act_scale) {
  TORCH_CHECK(acts != mr::kActFp8Mma, "mm_prompt: activations 4 have no prompt tile (0 to 3, 5 and 6)");
  mr::Problem p = product("mm_prompt", kAnyRows, x, w, scales, row_scale, weights, acts, input_scale, blocked, splits,
                          scratch, zeros, group, act_scale, partial, counters);
  if (mr::on_code_tile(p.acts)) {
    const int steps = p.K / mr::code_step(p.weights);
    TORCH_CHECK(splits <= steps, "mm_prompt: at most one split a step of K (", steps, ")");
    TORCH_CHECK(p.weights != mr::kNvfp4 || aligned(*scales, 16), "mm_prompt: the FP4 MMA's prompt rows copy the scale tiles whole: scales on 16 bytes");
  }
  TORCH_CHECK(glu == 0 || (glu == 1 && p.N % 16 == 0),
              "mm_prompt: glu 1 takes interleaved gate and up rows, N a multiple of 16");
  p.epilogue = glu ? mr::kGlu : mr::kPlain;
  p.parts = glu ? 2 : 1;
  set_out(p, "mm_prompt", x, out, p.N / p.parts);
  const c10::cuda::CUDAGuard guard(x.device());
  check_ok(mr::enqueue_prompt(p, at::cuda::getCurrentCUDAStream()), "mm_prompt");
}

bool owns_rows(int64_t m, int64_t n, int64_t k, int64_t weights, int64_t acts, int64_t splits) {
  mr::Problem p = shape(m, n, k, weights, acts, splits);
  p.partial_size = p.counter_count = 1;   // as a call that brings its partial sums
  return mr::owns_rows(p);
}

int64_t prompt_ctas(int64_t m, int64_t n, int64_t k, int64_t weights, int64_t acts, int64_t splits,
                    int64_t partial_elements, int64_t counters) {
  mr::Problem p = shape(m, n, k, weights, acts, splits);
  p.partial_size = static_cast<std::size_t>(partial_elements);
  p.counter_count = static_cast<int>(std::min<int64_t>(counters, std::numeric_limits<int>::max()));
  return mr::prompt_ctas(p);
}

void quantize_fp8_rows(const torch::Tensor& x, torch::Tensor& q, torch::Tensor& scale) {
  check_x(x, kAnyRows, "quantize_fp8_rows");
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(q.is_cuda() && q.dim() == 2 && q.size(0) == m && q.size(1) == k && q.stride(1) == 1 &&
                  q.element_size() == 1,
              "quantize_fp8_rows: q is E4M3 bytes [rows][K] with contiguous rows");
  TORCH_CHECK(scale.is_cuda() && scale.is_contiguous() && scale.scalar_type() == torch::kFloat32 && scale.numel() == m,
              "quantize_fp8_rows: scale is FP32 [rows]");
  on_device(x, q, "quantize_fp8_rows");
  on_device(x, scale, "quantize_fp8_rows");
  const c10::cuda::CUDAGuard guard(x.device());
  check_ok(mr::enqueue_quantize_fp8_rows(x.data_ptr(), x.stride(0), static_cast<int>(m), static_cast<int>(k),
                                         static_cast<std::uint8_t*>(q.data_ptr()), q.stride(0), scale.data_ptr<float>(),
                                         at::cuda::getCurrentCUDAStream()),
           "quantize_fp8_rows");
}

void quantize_nvfp4(const torch::Tensor& x, double input_scale, torch::Tensor& codes, torch::Tensor& scales) {
  check_x(x, kAnyRows, "quantize_nvfp4");
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(k % 16 == 0, "quantize_nvfp4: K is a multiple of 16, not ", k);
  TORCH_CHECK(input_scale > 0, "quantize_nvfp4: the input scale is > 0");
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() && codes.element_size() == 1 && codes.numel() == m * (k / 2) &&
                  aligned(codes, 8),
              "quantize_nvfp4: codes are contiguous bytes [rows][K / 2] on 8 bytes");
  TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.element_size() == 1 &&
                  scales.numel() == ((m + 127) / 128) * 128 * ((k / 16 + 3) / 4) * 4,
              "quantize_nvfp4: scales are cuBLASLt's 128 x 4 tiles of [rows][K / 16] (rows padded to 128, blocks to 4)");
  on_device(x, codes, "quantize_nvfp4");
  on_device(x, scales, "quantize_nvfp4");
  const float g = static_cast<float>(input_scale);
  const c10::cuda::CUDAGuard guard(x.device());
  check_ok(mr::enqueue_quantize_nvfp4(x.data_ptr(), x.stride(0), static_cast<int>(m), static_cast<int>(k), g, 1.0f / g,
                                      static_cast<std::uint8_t*>(codes.data_ptr()),
                                      static_cast<std::uint8_t*>(scales.data_ptr()), at::cuda::getCurrentCUDAStream()),
           "quantize_nvfp4");
}

void quantize_nvfp4_rows(const torch::Tensor& x, torch::Tensor& codes, torch::Tensor& scales,
                         torch::Tensor& row_scale) {
  check_x(x, kAnyRows, "quantize_nvfp4_rows");
  const int64_t m = x.size(0), k = x.size(1);
  TORCH_CHECK(k % 16 == 0, "quantize_nvfp4_rows: K is a multiple of 16, not ", k);
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous() && codes.element_size() == 1 && codes.numel() == m * (k / 2) &&
                  aligned(codes, 8),
              "quantize_nvfp4_rows: codes are contiguous bytes [rows][K / 2] on 8 bytes");
  TORCH_CHECK(scales.is_cuda() && scales.is_contiguous() && scales.element_size() == 1 &&
                  scales.numel() == ((m + 127) / 128) * 128 * ((k / 16 + 3) / 4) * 4,
              "quantize_nvfp4_rows: scales are cuBLASLt's 128 x 4 tiles of [rows][K / 16] (rows padded to 128, blocks "
              "to 4)");
  TORCH_CHECK(row_scale.is_cuda() && row_scale.is_contiguous() && row_scale.scalar_type() == torch::kFloat32 &&
                  row_scale.numel() == m,
              "quantize_nvfp4_rows: row_scale is FP32 [rows]");
  on_device(x, codes, "quantize_nvfp4_rows");
  on_device(x, scales, "quantize_nvfp4_rows");
  on_device(x, row_scale, "quantize_nvfp4_rows");
  const c10::cuda::CUDAGuard guard(x.device());
  check_ok(mr::enqueue_quantize_nvfp4_rows(x.data_ptr(), x.stride(0), static_cast<int>(m), static_cast<int>(k),
                                           static_cast<std::uint8_t*>(codes.data_ptr()),
                                           static_cast<std::uint8_t*>(scales.data_ptr()), row_scale.data_ptr<float>(),
                                           at::cuda::getCurrentCUDAStream()),
           "quantize_nvfp4_rows");
}

bool fp4_mma(const torch::Tensor& like) {
  TORCH_CHECK(like.is_cuda(), "fp4_mma: a CUDA tensor names the device");
  const c10::cuda::CUDAGuard guard(like.device());
  return mr::fp4_mma();
}

bool fp8_mma(const torch::Tensor& like) {
  TORCH_CHECK(like.is_cuda(), "fp8_mma: a CUDA tensor names the device");
  const c10::cuda::CUDAGuard guard(like.device());
  return mr::fp8_mma();
}

bool fp8_pair(const torch::Tensor& like) {
  TORCH_CHECK(like.is_cuda(), "fp8_pair: a CUDA tensor names the device");
  const c10::cuda::CUDAGuard guard(like.device());
  return mr::fp8_pair();
}

int64_t scratch_bytes(int64_t rows, int64_t k, int64_t acts) {
  return (int64_t)mr::scratch_bytes((int)rows, (int)k, (int)acts);
}

int64_t step_values(int64_t weights) {
  TORCH_CHECK(weights >= mr::kNvfp4 && weights <= mr::kInt4Zp, "step_values: weights 0 NVFP4 .. 4 INT4");
  return mr::step_values(static_cast<int>(weights));
}
