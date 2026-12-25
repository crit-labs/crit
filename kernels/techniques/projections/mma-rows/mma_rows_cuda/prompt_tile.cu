// The prompt tile's dispatch (mma_rows.h, enqueue_prompt): its kernels and launch are prompt_tile.cuh's, compiled a
// weight format and activations a file (tile_formats.h).
#include "mma_rows.h"
#include "fp4_mma.h"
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

bool valid_prompt(const Problem& p) {
  return p.M >= 1 && p.K >= kStep && p.K % kStep == 0 && p.N >= 1 && p.splits >= 1 && p.splits <= kMaxSplits;
}

}  // namespace

bool prompt_tile_takes(const Problem& p) {
#ifdef CRIT_SWEEP_BUILD   // the activations dispatch_prompt leaves out there
  if (p.acts == kActNvfp4 || p.acts == kActFp8Rows) return false;
#endif
  if (p.acts == kActNvfp4Mma && (reinterpret_cast<std::uintptr_t>(p.scales) % 16 || p.splits > p.K / kFp4Step))
    return false;
  return p.acts != kActFp8Mma && (p.epilogue == kPlain || p.epilogue == kGlu) && (p.splits == 1 || p.partial_size);
}

cudaError_t enqueue_prompt(const Problem& given, cudaStream_t stream) {
  Problem p = given;
  if (!valid_prompt(p)) return cudaErrorInvalidValue;
  if (!p.partial || !p.counters) p.partial_size = 0, p.counter_count = 0;   // its splits in one CTA a tile
#if CRIT_FORMAT_nvfp4
  if (p.acts == kActNvfp4Mma) return enqueue_prompt_fp4(p, stream);   // the FP4 MMA's own prompt tile (fp4_prompt.cu)
#endif
  if (const cudaError_t e = prepass(p, stream); e != cudaSuccess) return e;
  return dispatch_prompt(p, stream, nullptr);
}

int prompt_ctas(const Problem& p) {
  int ctas = 0;
  if (!valid_prompt(p)) return 0;
#if CRIT_FORMAT_nvfp4
  if (p.acts == kActNvfp4Mma) return p.K % kFp4Step || p.splits > p.K / kFp4Step ? 0 : prompt_fp4_ctas(p);
#endif
  return dispatch_prompt(p, nullptr, &ctas) == cudaSuccess ? ctas : 0;
}

}  // namespace crit::kernels::mma_rows
