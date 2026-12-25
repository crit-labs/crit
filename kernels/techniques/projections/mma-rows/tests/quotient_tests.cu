// tile_parts.cuh's quantizers against the division they stand for: `over`, three instructions with the divisor's
// reciprocal at hand, gives each value the code of the rounded division. For every largest magnitude a row (FP8) or a
// block (NVFP4, at input scales from 2^-10 to 2^14) has among the finite BF16 values, every value up to it; NVFP4 values
// below 2^100, since a quotient by a saturated block scale may lie beyond FP32 above it. Prints the differences, and exits
// with 1 where there are any.
#include "tile_parts.cuh"

#include <cstdio>

namespace crit::kernels::mma_rows {
namespace {

constexpr int kMagnitudes = 0x7F80;    // the finite BF16 magnitudes, 0 on: a block each, the largest of its values
constexpr int kNvfp4Below = (100 + 127) << 7;   // 2^100

// Four magnitudes from `first` on, none past `largest`, each with both signs.
__device__ uint4 both_signs(uint32_t first, uint32_t largest) {
  auto two = [&](uint32_t i) {
    const uint32_t m = min(first + i, largest);
    return m | (m | 0x8000u) << 16;
  };
  return make_uint4(two(0), two(1), two(2), two(3));
}

// f(first): the wrong codes among the magnitudes first .. first + 3, summed over the block's magnitudes into *wrong.
template <class F>
__device__ void every_value(unsigned* wrong, F&& f) {
  unsigned bad = 0;
  for (uint32_t first = 4 * threadIdx.x; first <= blockIdx.x; first += 4 * blockDim.x) bad += f(first);
  if (bad) atomicAdd(wrong, bad);
}

__global__ void fp8_kernel(unsigned* wrong) {
  const float scale = fp8_row_scale(__uint_as_float(blockIdx.x << 16)), inverse = __frcp_rn(scale);
  every_value(wrong, [&](uint32_t first) {
    const uint4 v = both_signs(first, blockIdx.x);
    const uint2 codes = fp8_codes(v, scale, inverse);
    unsigned bad = 0;
    for (int i = 0; i < 4; ++i) {
      const uint32_t w = word_of(v, i);
      const uint32_t want =
          crit::kcore::e4m3x2_encode_satfinite(__fdiv_rn(bf16_lo(w), scale), __fdiv_rn(bf16_hi(w), scale)) & 0xFFFFu;
      bad += ((i < 2 ? codes.x : codes.y) >> (16 * (i & 1)) & 0xFFFFu) != want;
    }
    return bad;
  });
}

__global__ void nvfp4_kernel(float g, float g_rcp, unsigned* wrong) {
  every_value(wrong, [&](uint32_t first) {
    const uint4 largest = both_signs(blockIdx.x, blockIdx.x), v = both_signs(first, blockIdx.x);
    uint32_t lo, hi;
    const float d = e4m3(nvfp4_block(largest, v, g, g_rcp, lo, hi)) * g_rcp;
    unsigned bad = 0;
    for (int i = 0; i < 4; ++i) {
      const uint32_t w = word_of(v, i);
      const uint32_t want = d > 0.f ? crit::kcore::e2m1x2_encode(__fdiv_rn(bf16_lo(w), d), __fdiv_rn(bf16_hi(w), d)) : 0u;
      bad += (hi >> (8 * i) & 0xFFu) != (want & 0xFFu);
    }
    return bad;
  });
}

unsigned* wrong_codes() {
  unsigned* wrong = nullptr;
  if (cudaMalloc(&wrong, sizeof(unsigned)) != cudaSuccess || cudaMemset(wrong, 0, sizeof(unsigned)) != cudaSuccess) exit(2);
  return wrong;
}
unsigned read(const unsigned* wrong) {
  unsigned count = 0;
  if (cudaMemcpy(&count, wrong, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) exit(2);
  return count;
}

}  // namespace
}  // namespace crit::kernels::mma_rows

int main() {
  using namespace crit::kernels::mma_rows;
  unsigned* wrong = wrong_codes();
  fp8_kernel<<<kMagnitudes, 256>>>(wrong);
  const unsigned fp8 = read(wrong);
  printf("FP8 rows: %u pairs of values with another code than the division's\n", fp8);
  unsigned all = fp8;
  for (int e = -10; e < 14; ++e)
    for (int part = 0; part < 4; ++part) {
      const float g = ldexpf(1.f + part * 0.29f, e);
      const unsigned before = read(wrong);
      nvfp4_kernel<<<kNvfp4Below, 256>>>(g, 1.f / g, wrong);
      const unsigned found = read(wrong) - before;
      if (found) printf("NVFP4 under input scale %g: %u pairs of values with another code than the division's\n", g, found);
      all += found;
    }
  return all ? 1 : 0;
}
