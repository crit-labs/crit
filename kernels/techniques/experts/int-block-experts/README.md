# int-block-experts

Integer block expert projections, crit's kernel for its host-expert-arithmetic technique (operation
`integer-block-rows`), built for the engine's device with the engine's tuning or the default knobs:
4-bit weights (NVFP4's E2M1 codes or INT4, one E4M3 scale per 16) against activations quantized per block (E2M1 x 2
for 4-bit activations, INT8 for 8-bit ones), in crit's declared integer order. Each 16-block's dot of the integer values
is exact on any processor; the FP32 step is declared (block b to lane b % 16, `lane = fma(sum, weight scale *
activation scale, lane)` with the product rounded, the halving tree over 16 lanes, times post).

**Why it exists.** The decode rows, the prompt GEMM and crit's CPU rows (`host_int.h`: AVX-512 VNNI, AVX2, scalar)
give the same bits for every output. A CPU expert tier, a device expert cache and the prompt path can split an expert's
work any way, and move experts between tiers while serving, without changing a token: what crit's repeatability,
request-history and honesty gates ask, at integer speed on every processor.

## Applicability

| | |
| --- | --- |
| Weight formats | E2M1 codes (NVFP4) or INT4, two a byte (low nibble the even element), E4M3 scale per 16 weights, a post factor per matrix; rows layout [rows][cols / 2] |
| Activations | int8 values per element (E2M1 x 2 or INT8) and an FP32 scale per 16 or 32 values; the declared quantizers make them from FP32 |
| GPUs | NVIDIA sm_80 and newer (int8 `mma.sync` m16n8k16, `dp4a`); not HIP |
| Shapes | cols a multiple of 64; decode jobs of 1 to 8 tokens on one matrix; prompt jobs of any length; any rows |
| Numerics | bitwise equal to the declared order's scalar oracle and to crit's CPU rows (tests/int_block_tests.cu, an RTX 5090) |
| Determinism | same bits on a repeat; an output independent of its job's other tokens and of the kernel that computed it |
| Measured speed | RTX 5090: decode rows 1.9-3.4 µs per 2.76 MB matrix for 1-8 tokens (from L2); prompt GEMM 24 TOPS on 4096 x 1920 x 2560 in registers (`gemm`); 1.5 to 3.6 times `gemm`'s speed with shared-memory staging (`gemm-staged`, Against the library); `gemm-native` (NVFP4 W4A4, not the declared order) 0.93 to 0.96 of cuBLASLt's NVFP4 GEMM on Qwen3.8-27B's gate\|up and 0.89 to 0.93 on its down at 512-8,192 tokens, 0.93 and 1.14 at 128 (The native GEMM) |

## Interface

```python
from crit_kernels.build import load      # a plugin: crit_plugins.kernels.load_kernel("int-block-experts", folder=...)
ib = load("int-block-experts")
table = ib.matrix_table([(codes, scales, post, int4)])            # one Matrix per matrix
values, scales = ib.quantize_int8(x, 32)                           # or ib.quantize_e2m1x2(x, global_scale)
ib.rows(table, ib.row_jobs([(0, act_rows, out_rows)], dev), max_rows, values, scales, 32, out)   # decode, 1-8 tokens a job
ib.gemm(table, ib.gemm_jobs([(0, first, count)], dev), max_rows, max_count, values, scales, 32, out)   # prompt
ib.gemm_staged(table, ib.gemm_jobs([(0, first, count)], dev), max_rows, max_count, values, scales, 32, out)   # the same bits
codes, bytes_ = ib.quantize_nvfp4(x, global_scale, tiled=False)    # x FP32 or BF16: quantize_e2m1x2's values as NVFP4
ib.gemm_native(table, ib.gemm_jobs([(0, first, count)], dev), max_rows, max_count, codes, bytes_, global_scale, out,
               col_scale=None, tiled=0)   # not the declared order; out FP32 or BF16; tiled: ib.TILED_ACTS | ib.TILED_WEIGHTS
h = ib.swiglu(gate_up)
```

## Structures and knobs

| Structure | Knob | Values | Default | What |
| --- | --- | --- | --- | --- |
| `rows` (decode) | THREADS | 64, 128, 256, 512 | 256 | threads a block, a half-warp an output row |
| | ROWS | 1, 2, 4 | 1 | output rows a half-warp owns (a token's activation block read once for them) |
| | STREAM | 0, 1 | 0 | read codes with L1::no_allocate |
| | UNROLL | 1, 2 | 1 | blocks a lane loads before computing them |
| `gemm` (prompt) | WARPS | 2, 4, 8, 16 | 8 | warps a block |
| | TILES | 1, 2, 4 | 4 | m16n8k16 tiles (8 weight rows each) a warp runs on one A fragment |
| | TOKZ | 1, 2, 4 | 1 | 16-token tiles a block takes along grid.z |
| `gemm-staged` (prompt) | BM, BN | 32-128, 16-64 | 128, 64 | weight rows and tokens a CTA |
| | WM, WN | 2-4, 1-4 | 4, 2 | warps along the rows and the tokens (a warp BM / WM x BN / WN) |
| | GROUP | 1, 2 | 2 | sibling lanes of the tree a stage carries a block of |
| | RUN | 1, 2 | 1 | consecutive blocks of each lane a stage carries |
| | STAGES | 4 | 4 | stages of the cp.async ring |
| `gemm-native` (prompt, NOT the declared order) | TM, TN | 64-256, 64-256 | 128, 128 | tokens and weight rows a CTA (TM 192 too) |
| | WM, WN | 1-6, 2-4 | 2, 4 | consumer warps along the tokens and the rows (beside the producer warp on sm_120a; 12 stream B) |
| | BK | 64, 128 | 64 | bytes of every row a stage (128 or 256 values) |
| | STAGES | 2-6 | 4 | stages of the ring (sm_120a: as many as fit up to this; elsewhere 3 or 4) |
| | GROUP | 8 | 8 | weight-row tiles a group of the persistent CTAs' tile order |
| | EPI | 0, 1, 2 | 1 | sm_120a, BF16 out: 0 register stores, 1 / 2 each warp's 16-row slices by TMA stores from one / two boxes; other GPUs, FP32 out: 1 through shared memory |
| | SPLIT | 0, 1, 2 | 0 | sm_120a: 0 stream-K for launches of few tiles and a long K, 1 every tile whole, 2 stream-K for every last partial wave |
| `declared-quantizers` | none | | | the quantizers and SwiGLU |

The tuned structures are keyed by the matrix shape (N: the largest matrix's rows, K: the activations' width) and the row
count (activation rows for `rows`, tuned at 1, 2, 4 and 8; the job's tokens for `gemm` and `gemm-staged`, tuned at 16,
128, 1,024 and 4,096; `gemm-native` at 128, 512, 1,024, 2,048, 4,096 and 8,192). No knob of the declared structures
changes an output's operations or their order (no order knob); `gemm-native` is outside that promise (kernel.json
`"exactness": "repeatable"` and its `order`).

**`gemm-staged`** is the prompt GEMM on the kernel core's staged mainloop (`blockscaled_*.cuh`), the mechanisms of a
multistage tensor-core GEMM (CUTLASS's mainloop, BSD-3-Clause; written anew, no code copied) in the declared order: the
blocks are visited lane by lane in the order the halving tree takes the lanes (`GroupVisits`), so an output holds its
running lane and the tree's partial sums (5 registers) instead of 16 lanes. Each visit is one stage of a 4-deep cp.async
ring, decoded once a CTA; the warps run one s8 m16n8k16 MMA a 16 x 8 tile and block onto an FP32 bias, so the exact
block sum is one subtraction (`block_sum_s8`, `biased_sum`), then the declared step. Its outputs are `gemm`'s and the
CPU rows' bits.

**`rows`** is an alias of decode-gemv's `rows-int-block` (kernel.json `"alias": {"kernel": "decode-gemv", "of":
"rows-int-block"}`): this package's `rows()` forwards to decode-gemv's `rows_int_block`, built with this kernel's tuning
table for `rows` (without one, decode-gemv's own tuning), and a sweep of `rows` and `select()` follow it there
(kernels/TEMPLATES.md, `alias`). The kernel is the kernel core's declared integer rows (`declared_rows.cuh` on
`multiply.cuh`'s declared paths). The C++ `enqueue_rows` serves C++ callers and the C++ tests, on the same core
template.

## Build, test, tune

```sh
crit kernels build int-block-experts                              # this GPU, default knobs (or --tuning FILE)
python -m pytest kernels/techniques/experts/int-block-experts/tests -q       # needs nvcc for the C++ oracle test
crit kernels sweep int-block-experts --model CHECKPOINT --out TUNING_DIR
```

`tests/int_block_tests.cu` checks the rows and the GEMM against the scalar oracle, bit for bit, and the quantizers and
SwiGLU against their declared host functions; the pytest compiles it against a `crit_tuning.h` of the default knobs and
of another configuration (`crit_kernels.build.tuning_header`). Run it on the target first. An engine that splits
experts between the CPU and the GPU checks crit's `host_int_tests` too, so its CPU rows match on the target CPU. The
sweep's benches (`bench.py`) take the expert shapes (gate/up [2 inter][hidden], down [hidden][inter]) from the
checkpoint's config and keep a configuration only when every output equals the untuned build's bits; `gemm-native`'s
bench takes a dense NVFP4 model's MLP matrices (gate|up fused [2 intermediate][hidden], down [hidden][intermediate])
where the model has no experts, and checks every output against the FP64 product.

## Against the library

Each tuned structure names its yardstick in `kernel.json`, which the sweep times on the same shapes (`library_us`,
`vs_library` = library time / tuned time, above 1 the kernel is faster):

- `rows`: cuBLAS BF16 (`torch.matmul`) on the weights widened to BF16 and the INT8 activations dequantized, both once
  (no library multiplies E2M1 weights by INT8 activations in blocks of 32; it reads four times the weight bytes).
- `gemm-native`: cuBLASLt's NVFP4 block-scaled GEMM (`torch._scaled_mm`) on the same codes and tiled scale bytes as
  the kernel, BF16 output like the kernel's (The native GEMM).
- `gemm` and `gemm-staged`: cuBLASLt's NVFP4 block-scaled GEMM (`torch._scaled_mm` on FP4 tensor cores) on the stored
  codes and E4M3 scales (tiled to its 128 x 4 layout), the activations re-quantized to NVFP4 once (no library takes
  INT8 activations in blocks of 32 against 4-bit weights). It computes in a different order and with 4-bit
  activations, so it is a speed bound, not the same bits.

RTX 5090, torch 2.14.1, a sweep on the expert shapes of a 512-expert model (hidden 2,560, inter 640: gate/up 1280 x
2560, down 2560 x 640), random weights, tuned kernel against library (us):

| Structure | Shape (N x K) | 1 | 2 | 4 | 8 tokens |
| --- | --- | --- | --- | --- | --- |
| `rows` | 1280 x 2560 | 12.3 / 10.2 (0.83) | 16.1 / 16.4 (1.02) | 22.5 / 16.4 (0.73) | 36.9 / 16.4 (0.44) |
| `rows` | 2560 x 640 | 6.1 / 6.1 (1.00) | 8.2 / 8.2 (1.00) | 10.2 / 8.2 (0.80) | 14.3 / 8.2 (0.57) |

| Structure | Shape (N x K) | 16 | 128 | 1,024 | 4,096 tokens |
| --- | --- | --- | --- | --- | --- |
| `gemm` | 1280 x 2560 | 71.7 / 13.6 (0.19) | 79.9 / 13.7 (0.17) | 247.5 / 13.7 (0.055) | 1,062.9 / 26.6 (0.025) |
| `gemm` | 2560 x 640 | 18.4 / 8.2 (0.44) | 22.5 / 8.2 (0.36) | 106.5 / 10.2 (0.096) | 399.4 / 20.5 (0.051) |
| `gemm-staged` | 1280 x 2560 | 36.8 / 12.3 (0.33) | 36.8 / 12.3 (0.33) | 75.8 / 12.3 (0.16) | 294.9 / 26.6 (0.09) |
| `gemm-staged` | 2560 x 640 | 12.3 / 8.2 (0.67) | 14.3 / 8.2 (0.57) | 44.7 / 8.2 (0.18) | 153.6 / 20.4 (0.13) |

The decode rows match cuBLAS at 1-2 tokens and fall behind it from 4 (each token's rows run their own dp4a chain while
cuBLAS reads the widened matrix once for all of them). The staged GEMM is 1.5 to 3.6 times the register GEMM's speed and
1.5 to 11 times slower than cuBLASLt's FP4 GEMM, which does less: 4-bit activations on FP4 tensor cores that apply the
block scales themselves (about 4 times the INT8 MMA rate on an RTX 5090), against one INT8 MMA a 16-element block and
three FP32 operations a block and output on the CUDA cores. What is left to gain is in the copies: each row's codes and
scale word is an L2 request of its own, which activations quantized in the visit order and a weight layout repacked at
load would join (fp8-block-rows does both).

## The native GEMM

`gemm-native` gives up the declared order for speed: it accumulates in the tensor cores the way cuBLASLt and CUTLASS do,
so an output is within FP32 accumulation of the exact product but its bits are not the declared order's and change with
the tuning (not row invariant). The declared structures are the default, and a plugin that selects this one says so in
its facts. For a fixed configuration, `max_count` and `max_rows` an output's bits do not depend on its job's own token
count or on which CTA takes its tile, so a caller that passes one `max_count` per matrix gets one set of bits per row.

It takes 4-bit activations, the arithmetic of cuBLASLt's NVFP4 GEMM: `quantize_nvfp4` packs `quantize_e2m1x2`'s values
as NVFP4 (two codes a byte, and each 16-block's E4M3 scale byte before the division by the global divisor) and writes
the scale bytes row major or in cuBLASLt's 128 x 4 tiled layout. INT8 activations stay on `gemm` / `gemm-staged`.

**sm_120a, E2M1 weights** (`int4=False`): a warp-specialized persistent GEMM after CUTLASS's sm_90 / sm_120 TMA GEMMs
(BSD-3-Clause; the mechanisms, written anew from the PTX ISA).

- **Producer.** One warp fills a ring of STAGES shared-memory stages: two TMA tile copies of the activation and weight
  codes and one bulk copy a 128-row tile of tiled scale bytes, all completing on the stage's full mbarrier.
- **Consumers.** WM x WN warps read their fragments by ldmatrix (the next k-step's while the current one's MMAs run) and
  run kind::mxf4nvf4 block-scaled m16n8k64 MMAs. Persistent CTAs take tiles in `tile_of`'s grouped order, and the
  producer loads the next tile's first stages while the consumers store the last one.
- **Epilogue.** Multiplies by post / global and, given `col_scale`, each column's factor (a stacked matrix's own inverse
  global scale). BF16 outputs of whole tiles go through shared memory by TMA stores (`EPI` 1, the default; 2 alternates
  two boxes); FP32 outputs, partial tiles and `EPI` 0 store from registers.
- **Stream-K.** Launches with few tiles and a long K (tiles filling at most half the CTAs, 64 stages of K or more;
  `SPLIT` 2: the tiles past every launch's last whole wave) share the tiles out over the CTAs by k-iterations: each
  segment's FP32 partial goes to a workspace the op allocates, and a tile's last segment adds them in segment order.
- **The table.** The tensor maps need the host's view of the matrices, which `matrix_table` records on the table tensor
  (`table.crit_host`); a table without the record (a copy, or packed by hand) runs the same kernel with cp.async copies,
  about 0.6 times as fast.
- **Scale bytes** may be row major or tiled (`tiled`: `TILED_ACTS` with every job starting at a multiple of 128 rows,
  `TILED_WEIGHTS`), so a caller with cuBLASLt-layout scales passes them as they are.

**INT4 weights and other GPUs** take a cp.async kernel (`native_tiles`): each 16-block's exact sum on the s8 MMA times
the two scales on the CUDA cores; row-major scale bytes only.

Numerics: within 2e-6 of the FP64 product relative to the products' magnitude, plus one BF16 rounding for BF16 outputs.

RTX 5090, a sweep on Qwen3.8-27B-NVFP4's MLP matrices (BF16 activations quantized once, every scale byte tiled, BF16
output, cold L2) against cuBLASLt's NVFP4 GEMM (`torch._scaled_mm`, the same bytes): tuned / untuned / library, us
(vs_library of the tuned and the untuned kernel):

| Tokens | gate\|up 34816 x 5120 | down 5120 x 17408 |
| --- | --- | --- |
| 128 | 84.0 / 84.0 / 77.8 (0.93, 0.93) | 59.4 / 65.1 / 67.6 (1.14, 1.04) |
| 512 | 236.9 / 243.8 / 219.2 (0.93, 0.90) | 110.6 / 110.6 / 98.6 (0.89, 0.89) |
| 1,024 | 415.8 / 424.0 / 387.1 (0.93, 0.91) | 219.2 / 222.9 / 202.8 (0.93, 0.91) |
| 2,048 | 781.7 / 786.5 / 737.3 (0.94, 0.94) | 399.4 / 404.7 / 370.8 (0.93, 0.92) |
| 4,096 | 1,498.2 / 1,513.5 / 1,439.8 (0.96, 0.95) | 761.1 / 772.1 / 708.7 (0.93, 0.92) |
| 8,192 | 2,944.1 / 2,962.5 / 2,838.2 (0.96, 0.96) | 1,537.7 / 1,568.8 / 1,368.1 (0.89, 0.87) |

Picks: 4 consumer warps of 64 x 64 with two 128-byte stages and the TMA-store epilogue nearly everywhere, 192 x 128 for
gate|up at 8,192, register stores and 5 stages for gate|up at 128; stream-K past the last wave (SPLIT 2) for gate|up at
512 and down at 2,048-4,096. The activations' quantization is the same for both and not in the times: 6.5-74 us on
gate|up's input and 9-238 us on down's.

**Not faster** (RTX 5090, 4,096 tokens, of the library's speed): one bulk copy a row of codes in place of the TMA tiles
(8 times slower), cp.async by four producer warps (0.75), no producer warp (0.65-0.70), 4 consumer warps with 64 x 64
warp tiles (0.80), 128 x 64 tiles (0.60), 256 x 128 or 128 x 256 tiles (0.50-0.55), a fifth stage (no change). Leaving
the stores out entirely gains 9% on gate|up and 2% on down, about half of which the TMA-store epilogue recovers. sm_120
has no setmaxnreg to move registers from the producer to the consumers, so a 64 x 64 warp tile does not fit beside the
producer. Not built: MXFP4 weights (kind::mxf4, UE8M0 scales per 32) on the same kernel.
