// The prompt tile's dispatch (mma_rows.h, enqueue_prompt): its kernels and launch are prompt_tile.cuh's, compiled a
// weight format and activations a file (tile_formats.h).
#include "mma_rows.h"
#include "code_mma.h"
#include "tile_formats.h"
#include "crit_formats.h"
#include "crit_tuning.h"

namespace crit::kernels::mma_rows {
namespace {

// The call's launch (ctas: its CTAs counted instead), for the weight formats the build compiled (crit_formats.h).
cudaError_t dispatch_prompt(const Problem& p, cudaStream_t stream, int* ctas) {
#if CRIT_FORMAT_nvfp4
  if (p.weights == kNvfp4 && p.acts == kActBf16) return prompt_nvfp4_bf16(p, stream, ctas);
#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the bench's call)
  if (p.weights == kNvfp4 && p.acts == kActNvfp4) return prompt_nvfp4_nvfp4(p, stream, ctas);
#endif
#endif
#if CRIT_FORMAT_fp8
  if (p.weights == kFp8 && p.acts == kActBf16) return prompt_fp8_bf16(p, stream, ctas);
#ifndef CRIT_SWEEP_BUILD   // a sweep build times the activations as they are (the bench's call)
  if (p.weights == kFp8 && p.acts == kActFp8Rows) return prompt_fp8_rows(p, stream, ctas);
#endif
#endif
#if CRIT_FORMAT_mxfp8
  if (p.weights == kMxfp8 && p.acts == kActBf16) return prompt_mxfp8_bf16(p, stream, ctas);
#endif
#if CRIT_FORMAT_bf16
  if (p.weights == kBf16 && p.acts == kActBf16) return prompt_bf16_bf16(p, stream, ctas);
#endif
#if CRIT_FORMAT_int4_zp
  if (p.weights == kInt4Zp && p.acts == kActBf16) return prompt_int4_zp_bf16(p, stream, ctas);
#endif
  return cudaErrorInvalidValue;
}

// The same for the code tiles' acts.
cudaError_t dispatch_codes(const Problem& p, cudaStream_t stream, int* ctas) {
#if CRIT_FORMAT_nvfp4
  if (p.weights == kNvfp4 && p.acts == kActNvfp4Mma) return prompt_fp4_mma(p, stream, ctas);
#ifndef CRIT_SWEEP_BUILD   // a sweep build times one code row an activation row
  if (p.weights == kNvfp4 && p.acts == kActNvfp4Pair) return prompt_fp4_pair(p, stream, ctas);
#endif
#endif
#if CRIT_FORMAT_fp8 && !defined(CRIT_SWEEP_BUILD)
  if (p.weights == kFp8 && p.acts == kActFp8Pair) return prompt_fp8_pair(p, stream, ctas);
#endif
  return cudaErrorInvalidValue;
}

// Whether the code prompt tile takes the matrix's splits of K, a step or more each, and copies its scale tiles whole.
bool codes_fit(const Problem& p) {
  const int step = code_step(p.weights);
  return p.K % step == 0 && p.splits <= p.K / step && reinterpret_cast<std::uintptr_t>(p.scales) % 16 == 0;
}

bool valid_prompt(const Problem& p) {
  return p.M >= 1 && p.K >= kStep && p.K % kStep == 0 && p.N >= 1 && p.splits >= 1 && p.splits <= kMaxSplits;
}

}  // namespace

bool prompt_tile_takes(const Problem& p) {
#ifdef CRIT_SWEEP_BUILD   // the activations dispatch_prompt leaves out there
  if (p.acts == kActNvfp4 || p.acts == kActFp8Rows || terms_of(p.acts) == 2) return false;
#endif
  if (on_code_tile(p.acts) && !codes_fit(p)) return false;
  return p.acts != kActFp8Mma && (p.epilogue == kPlain || p.epilogue == kGlu) && (p.splits == 1 || p.partial_size);
}

cudaError_t enqueue_prompt(const Problem& given, cudaStream_t stream) {
  Problem p = given;
  if (!valid_prompt(p)) return cudaErrorInvalidValue;
  if (!p.partial || !p.counters) p.partial_size = 0, p.counter_count = 0;   // its splits in one CTA a tile
  if (on_code_tile(p.acts)) return enqueue_prompt_codes(p, stream);   // the codes' own prompt tile (code_prompt.cuh)
  if (const cudaError_t e = prepass(p, stream); e != cudaSuccess) return e;
  return dispatch_prompt(p, stream, nullptr);
}

cudaError_t enqueue_prompt_codes(const Problem& given, cudaStream_t stream) {
  Problem p = given;
  auto unaligned = [](const void* at) { return reinterpret_cast<std::uintptr_t>(at) % 16 != 0; };
  if (!valid_prompt(p) || !p.scratch || !codes_fit(p) || (p.weights == kNvfp4 && p.ct != p.K / 64) || unaligned(p.w) ||
      unaligned(p.scratch))
    return cudaErrorInvalidValue;
  if (terms_of(p.acts) == 2) {
    if (const cudaError_t e = prepass(p, stream); e != cudaSuccess) return e;
  } else {   // prepass()'s, its scale tiles padded with zeros
    std::uint8_t* const scales = p.scratch + ((size_t)p.M * p.K / 2 + 15) / 16 * 16;
    const cudaError_t e =
        enqueue_quantize_nvfp4(p.x, p.ldx, p.M, p.K, p.input_scale, p.input_rcp, p.scratch, scales, stream);
    if (e != cudaSuccess) return e;
    p.x = p.scratch;
    p.act_blocks = scales;
  }
  return dispatch_codes(p, stream, nullptr);
}

int prompt_code_ctas(const Problem& p) {
  int ctas = 0;
  return dispatch_codes(p, nullptr, &ctas) == cudaSuccess ? ctas : 0;
}

int prompt_ctas(const Problem& p) {
  int ctas = 0;
  if (!valid_prompt(p)) return 0;
  if (on_code_tile(p.acts)) return codes_fit(p) ? prompt_code_ctas(p) : 0;
  return dispatch_prompt(p, nullptr, &ctas) == cudaSuccess ? ctas : 0;
}

}  // namespace crit::kernels::mma_rows
