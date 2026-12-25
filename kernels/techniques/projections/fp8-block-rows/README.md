# fp8-block-rows

Matched FP8 projections from [crit](https://github.com/crit-labs/crit)'s quantized-projections technique: E4M3 weights
(MXFP8 with its E8M0 block scales, an FP8 checkpoint's 128 x 128 FP32 block scales, or one scale per row) against E4M3
activations quantized per group, in crit's declared per-output order. Per 32-element block: one e4m3 `mma.sync`
m16n8k32 with a zero accumulator (weights the A operand, tokens B, crit's fragment order), then `lane b % 16 =
fma(block sum, weight scale * activation scale, lane)` with the product rounded, the halving tree over 16 lanes, times
post.

**Why it exists.** A decode kernel shaped for 1-8 tokens and a prompt GEMM usually sum in different orders, so a token's
logits depend on whether it was decoded, verified in a speculative round or prefilled. crit's honesty, request-history
and prompt-cache gates compare exactly that. Here `rows` (decode) and `gemm` (prompt) give the same bits for every
output, and an output depends only on its own row and token, never on the job's other tokens.

## Applicability

| | |
| --- | --- |
| Weight formats | E4M3 codes [rows][cols]; scales FP32 or E8M0 bytes [ceil(rows / scale_rows)][cols / scale_k]: MXFP8 (1, 32), 128 x 128 blocks (128, 128), per row (1, cols); a post factor per matrix |
| Activations | E4M3 codes per element and an FP32 scale per group (a multiple of 32); `quantize` makes them from FP32 or BF16 with crit's declared quantizer: MXFP8's 2^(floor(log2 amax) - 8) or amax / 448, round to nearest even, saturating; `quantized_values` gives the same codes times their scales as BF16 in one launch, for a caller that multiplies 16-bit rows of them |
| GPUs | NVIDIA sm_89 and newer (e4m3 `mma.sync`); not HIP |
| Shapes | cols a multiple of 32; decode jobs of 1 to 8 tokens on one matrix; prompt jobs of any length; any rows |
| Numerics | bitwise equal to the declared order's reference kernel on the target GPU (`tests/fp8_block_tests.cu`); within 2e-7 of FP64 relative to the products' magnitude on an RTX 5090. The tensor core's internal block sum is not specified by PTX, so the bits hold on one GPU architecture: check on yours |
| Determinism | same bits on a repeat; an output independent of its job's other tokens and of the kernel that computed it (`rows`, `gemm`, `gemm-staged`; `gemm-native` and `gemm-native-channel` give that up, see below) |
| Outputs | FP32; the prompt GEMMs `gemm_native` and `gemm_native_channel` also BF16 (an FP32 out's value rounded once to nearest even: `out` of dtype bfloat16 selects it) |
| Measured speed | RTX 5090: decode rows read 13.1 MB MXFP8 matrices at 0.85-1.03 TB/s for 1-8 tokens, about a plain streaming read's rate at that size; the prompt GEMMs below |
| Yardstick | [Yardstick](#yardstick) |

## Which prompt GEMM

| Structure | Takes | Bits | Speed (RTX 5090, 2,048 tokens and more) |
| --- | --- | --- | --- |
| `gemm` | Every layout | The declared order, `rows`' | 79-97 TFLOPS |
| `gemm-staged` | Every layout | The same | 180-255 TFLOPS |
| `gemm-native` | MXFP8 throughout | Its own, follow the token count | 390-440 TFLOPS |
| `gemm-native-channel` | Scales constant along K | The same | 480-530 TFLOPS |
| `gemm-native-blocks` | Every other scale layout | The same | 315-350 TFLOPS |

## Structures and knobs

| Structure | What | Knobs (none changes an output's order) |
| --- | --- | --- |
| rows | decode rows, 1 to 8 tokens a job | WARPS (4, 8, 16: the 16 lanes over them), AHEAD (1-4 rounds of loads in flight), STREAM (weight codes with L1::no_allocate) |
| gemm | the prompt GEMM, any token count | WARPS (2-16, 16 weight rows each), TILES (1-8 n-tiles of 8 tokens a warp pass), UNROLL (0: the compiler's, 1, 2, 4) |
| gemm-staged | the prompt GEMM with shared-memory staging (`gemm_staged`, the same bits, plain or visit-order activations) | BM, BN (32-128 weight rows, 16-128 tokens a CTA), WM, WN (warps along each), GROUP (1, 2 sibling lanes a stage), RUN (1, 2 blocks of each lane a stage), STAGES (3, 4: the cp.async ring) |
| gemm-native | the prompt GEMM accumulated in the tensor cores (`gemm_native`): NOT the declared order, not row invariant | TM, TN (64-256 tokens, weight rows a CTA), WM, WN (warps along each), BK (64, 128 bytes of K a stage), STAGES (3, 4), GROUP (weight-row tiles a group of the CTA order), EPI (0: stores from registers while the next tile loads, 1: through shared memory) |
| gemm-native-channel | the prompt GEMM of per-channel matrices (`gemm_native_channel`; `gemm_native(mx=False)` takes it for them): NOT the declared order, not row invariant | TM, TN (64-256), WM, WN, BK (64, 128), STAGES (2-4), GROUP, EPI, as gemm-native's |
| gemm-native-blocks | the prompt GEMM of scales that change along K (`gemm_native(mx=False)` for every other table: 128 x 128 FP32 blocks, MXFP8 with activation scales that are not powers of two): NOT the declared order, not row invariant | as gemm-native-channel's; default_rows: 1-512 tokens 64 x 64 tiles, 4 stages |

The kernels dispatch through the build's `crit_tuning.h`, keyed by the call's max_rows and activation width (N, K) and
its token count (rows: the activation rows given, at most 8; gemm and gemm-staged: max_count). Every lane sums its
blocks in increasing order and the tree is fixed whichever warp, pass, stage or unroll computes them, so every
configuration of the declared structures gives the same bits. The native ones are the exception: their knobs change
which blocks the tensor core sums together, so their bits may change with them and with the token count (kernel.json
`"exactness": "repeatable"` and its `order`).

**`rows`** is an alias of decode-gemv's `rows-fp8-block` (kernel.json `"alias": {"kernel": "decode-gemv", "of":
"rows-fp8-block"}`): this package's `rows()` forwards to decode-gemv's `rows_fp8_block`, built with this kernel's tuning
table for `rows` (without one, decode-gemv's own tuning), and a sweep of `rows` and `select()` follow it there
(kernels/TEMPLATES.md, `alias`). The kernel is the kernel core's declared FP8 rows (`declared_rows.cuh` on
`multiply.cuh`'s declared paths). The C++ `enqueue_rows` serves C++ callers and the C++ tests, on the same core
template.

## Yardstick

cuBLASLt's MXFP8 GEMM (torch._scaled_mm, E4M3 with blocked E8M0 scales on both operands, FP32 output) on the same bytes,
the activations' power-of-two group scales converted to E8M0 once outside the timed call (kernel.json `yardstick`, the
sweep's library_us). RTX 5090, tuned against cuBLASLt, us:

| Structure, shape | Tokens: tuned / library |
| --- | --- |
| `rows`, 5120 x 2560 | 1 to 8: 14.3 / 22.5 |
| `rows`, 12288 x 5120 | 1: 47.1 / 65.5, 8: 49.1 / 65.5 |
| `gemm`, 5120 x 2560 | 32: 51 / 22, 512: 156 / 27, 2,048: 537 / 132 |
| `gemm`, 12288 x 5120 | 32: 137 / 51, 512: 743 / 182, 2,048: 2,457 / 557 |

## Build, test, tune

```sh
crit kernels build fp8-block-rows                                 # for this GPU, default knobs
crit kernels build fp8-block-rows --arch 89 --arch 90a --arch 100a --arch 120a   # build check
python -m pytest kernels/techniques/projections/fp8-block-rows/tests -q
crit kernels sweep fp8-block-rows --model CHECKPOINT --out TUNING_DIR   # or --shapes FILE, --structure gemm
```

The pytest tests load it with `crit_kernels.build.load("fp8-block-rows")`: the decode rows and the GEMM bit for bit,
the GEMM's repeat, and other knob settings of both with the defaults' bits. The sweep's benches (bench.py) take the
checkpoint's FP8 matrices as MXFP8-scaled E4M3 codes against E4M3 activations with power-of-two group scales, check
each configuration against an FP64 reference and for row invariance, and time decode at 1 to 8 tokens and the GEMM at
32 to 2048 tokens.

## Check it first

Run `tests/fp8_block_tests.cu` on the target (`nvcc -std=c++20 -O2 -arch=sm_<cc> -I fp8_block_cuda -I
../../../core/include tests/fp8_block_tests.cu fp8_block_cuda/fp8_block.cu` in the kernel's folder; outside crit's build
the source takes its default knobs): the decode rows and both GEMMs against the reference kernel bit for bit, over
three scale layouts and shuffled jobs, the FP64 bound, and the quantizer against its host twin. Then
`tests/fp8_block_order_tests.cu` (`nvcc -std=c++20 -O2 -arch=sm_<cc> -I tests/order tests/fp8_block_order_tests.cu`)
checks the order's assumption itself on the same GPU: three implementations of the declared order
(`tests/order/fp8_block_device.cuh`, the reference this project's kernels follow) with rows and tokens moved across
tile positions and companions, bit for bit, and the device quantizer against its host twin (`tests/order/fp8_block.h`,
a copy of crit's quantized-projections host code).

## The staged GEMM

`gemm-staged` is the prompt GEMM on the kernel core's declared mainloop (`declared_staged.cuh`), the mechanisms of a
multistage tensor-core GEMM (CUTLASS's mainloop, BSD-3-Clause; written anew, no code copied) in the declared order. The
blocks are visited lane by lane in the order the halving tree takes the lanes (`GroupVisits`, GROUP sibling lanes and
RUN blocks of each a visit), so an output holds its running lanes and the tree's partial sums (5 registers) instead of
16 lanes. Each visit is one stage of a cp.async ring. Its outputs are `gemm`'s and `rows`' bits.

- **The visit order.** With the activations in it (`quantize(..., order=VISIT)`, `gemm_staged(..., order=VISIT)`: each
  row's blocks of 32 in the kernel core's `VisitOrder`, the scales [groups][tokens]) a token's blocks of a visit are one
  contiguous 64-byte piece, which L2 serves at twice the rate of the plain layout's 32-byte pieces.
  quantized-projections quantizes an fp8:block matrix's prompt rows into it.
- **The weight scales.** Only the words of the CTA's distinct weight scale rows are copied (one for a checkpoint's 128 x
  128 blocks); where the CTA's rows share one scale row its scale products are one a token, not one an output.
- **The MMA.** One e4m3 m16n8k32 with a zero accumulator a 16 x 8 tile and block (`block_sum_e4m3_fast`: on sm_120a the
  block-scaled kind::mxf8f6f4 with unit scales, whose block sums are the plain MMA's), then the declared step.

`gemm_staged` takes `gemm`'s arguments and an order; activation rows 16-byte aligned. Untuned it runs 64 x 128 tiles of
2 x 4 warps, GROUP 2, RUN 1, 4 stages, and by default_rows 128 x 32 of 4 x 1 warps to 48 tokens and 64 x 64 of 2 x 2 to
96.

RTX 5090, an FP8 block checkpoint's layout as quantized-projections runs it (FP32 128 x 128 weight scales, activations
per 128 by the amax quantizer from BF16, the visit order), random codes, cold L2, CUDA graph replay, median, untuned;
beside it cuBLASLt's MXFP8 GEMM on the same codes, us:

| Shape (N x K) | 32 | 128 | 512 | 2,048 | 8,192 tokens |
| --- | --- | --- | --- | --- | --- |
| 5120 x 2560 | 39.5 / 25.7 | 44.2 / 29.2 | 74.3 / 31.3 | 247.5 / 121.5 | 920.1 / 438.9 |
| 12288 x 5120 | 115.3 / 60.2 | 152.2 / 68.2 | 321.9 / 162.4 | 1,082.0 / 535.1 | 4,129.4 / 2,152.1 |
| 6144 x 4096 | 55.6 / 41.0 | 60.5 / 40.1 | 150.1 / 82.6 | 457.4 / 227.9 | 1,679.6 / 817.7 |
| 4096 x 4096 | 49.5 / 33.4 | 54.0 / 35.4 | 101.0 / 41.5 | 318.1 / 172.7 | 1,133.4 / 553.4 |
| 24576 x 4096 | 228.0 / 92.8 | 193.3 / 98.8 | 565.3 / 236.0 | 1,984.2 / 881.3 | 8,299.1 / 3,401.6 |
| 4096 x 12288 | 113.2 / 84.6 | 123.5 / 87.2 | 267.4 / 113.8 | 901.7 / 461.3 | 3,241.8 / 1,759.9 |

That is 0.41-0.75 of cuBLASLt and 2.4-3.3 times the register `gemm`'s speed from 512 tokens. On small matrices at 128
tokens the 128-token tile is the wrong pick, which a sweep fixes.

What holds it is latency, not bandwidth: the schedulers issue 35% of cycles, waiting on the MMA's results and
shared-memory reads. **Not faster**: 16 warps a CTA with or without the tree's even half in shared memory (0.77-0.88x),
RUN 2 with 3 stages (0.93-1.03x), straight-line visits with the shared-product path chosen at compile time (1.00-1.01x,
twice the code).

**Weights in the visit order.** A matrix's codes may be stored at load in the visit order too (`to_visit_weights`,
`matrix_table`'s order `VISIT`), which `rows`, `gemm` and `gemm_staged` read with the same bits; the native GEMMs read
plain codes and refuse such a table. The staged GEMM gains at few tokens (1.0-1.53x at 32 and 128), is even at 512 and
0.97-0.99x from 2,048; the decode rows lose (0.66-0.90x), since a CTA's 16 lanes read from 8 parts of a row. So the
plain layout is the default, and quantized-projections takes the visit order only where asked (`fp8_block_layout:
visit`).

## The native GEMM

`gemm-native` gives up the declared order for speed: it accumulates in the tensor cores the way cuBLASLt and CUTLASS do,
so an output is within FP32 accumulation of the exact product but its bits are not `rows`' or `gemm`'s and may change
with the tuning and the job's token count (not row invariant). The declared GEMMs are the default, and a plugin that
selects this structure says so in its facts. Built from crit's kernel core (`tile.cuh`, `load.cuh`, `mma.cuh`) with the
mechanisms of CUTLASS's multistage GEMMs (BSD-3-Clause; written anew, no code copied): CTA tiles of TM tokens x TN
weight rows, a STAGES-deep cp.async ring of BK-byte K-major tiles, and persistent CTAs that issue the next tile's first
stages before the epilogue.

| Call | Runs |
| --- | --- |
| `gemm_native(..., mx=True)` | States that the call is MXFP8 throughout (activation scales MXFP8's powers of two at group 32, from `quantize(kind=MX)`; every matrix E8M0 per 32 of one row with cols a multiple of 128). An sm_120a GPU runs kind::mxf8f6f4 block-scaled m16n8k32 MMAs (a matrix that is not MXFP8 gets NaN outputs); a GPU without them an e4m3 MMA from a zero accumulator a 32-element block |
| `gemm_native(..., mx=False)` | The channel GEMM (scales constant along K) or the blocks GEMM (every other layout) |

Numerics: within 1e-5 of the FP64 product relative to the products' magnitude on the block-scaled path (3.3e-6 measured
at K = 2,560 on an RTX 5090), 2e-6 on the generic path.

RTX 5090, a sweep on the MXFP8 matrices of the shapes above, cold L2, tuned kernel / cuBLASLt's MXFP8 GEMM, us:

| Shape (N x K) | 128 | 512 | 2,048 | 4,096 tokens |
| --- | --- | --- | --- | --- |
| 5120 x 2560 | 14.3 / 22.5 (1.57) | 28.6 / 26.6 (0.93) | 145.4 / 131.1 (0.90) | 276.5 / 249.9 (0.90) |
| 12288 x 5120 | 59.0 / 53.2 (0.90) | 204.8 / 180.3 (0.88) | 620.6 / 553.0 (0.89) | 1,167.4 / 1,054.8 (0.90) |

Picks: 64 x 64 tiles of 128-byte stages at 128 tokens on the small matrix, 128 x 128 (8 warps of 64 x 32) with 3 stages
of 64 bytes elsewhere, 128 x 256 with the shared-memory epilogue at 2,048 tokens and more on the small one. What is left
to cuBLASLt is the mainloop's waits on shared memory with one CTA an SM. Not built: warp-specialized producers (TMA
loads into an mbarrier ring) and a stream-K split for the token counts that leave SMs idle.

## The channel GEMM

`gemm-native-channel` is the prompt GEMM of an FP8 checkpoint's per-channel W8A8 matrices: FP32 weight scales that do
not change along K (scale_k = cols: one a row, a block of scale_rows rows, or the tensor) against activations with one
FP32 scale a token (scales [tokens, 1], quantized-projections' fp8_rows). No scale changes inside a sum, so every block
of K sums in the tensor cores' FP32 accumulator, and the epilogue multiplies each sum by token scale x (weight scale x
post) and rounds it once to FP32 or BF16 (`gemm_epilogue.cuh`). The MMA is `mma_fp8.cuh`'s `mma_e4m3_m16n8k32_fast`: on
sm_120a the block-scaled kind::mxf8f6f4 with unit E8M0 scales, which runs at twice the plain e4m3 mma.sync's rate;
elsewhere the plain e4m3 MMA. `gemm_native(..., mx=False)` takes this kernel when the table's every matrix has FP32
scales constant along K (`matrix_table` marks it `crit_channel`) and the activations have one scale a token;
`gemm_native_channel` calls it directly. A job whose matrix is not channel-scaled gets NaN outputs.

Numerics: within 1e-5 of the FP64 product relative to the products' magnitude, plus BF16's rounding with BF16 out. Not
the declared order and not row invariant. At one configuration (a fixed max_count), an output's bits do not depend on
the job's device-side token count or on which persistent CTA takes its tile.

RTX 5090, a sweep on Qwen3.8-27B's FP8 matrices as the engine stacks them, BF16 out, cold L2; tuned kernel / cuBLASLt's
row-wise scaled FP8 GEMM (torch._scaled_mm) in us, vs_library (> 1: crit faster), and the untuned defaults' vs_library:

| Shape (N x K) | 128 | 512 | 2,048 | 8,192 tokens |
| --- | --- | --- | --- | --- |
| 14336 x 5120 | 61.4 / 79.9 (1.30; 1.27) | 192.5 / 223.3 (1.16; 1.16) | 626.8 / 745.5 (1.19; 1.19) | 2,245.7 / 2,851.9 (1.27; 1.27) |
| 16384 x 5120 | 69.6 / 81.9 (1.18; 1.18) | 215.1 / 288.8 (1.34; 1.19) | 720.9 / 874.5 (1.21; 1.21) | 2,563.1 / 3,251.2 (1.27; 1.27) |
| 34816 x 5120 | 139.3 / 172.1 (1.24; 1.22) | 419.9 / 512.0 (1.22; 1.22) | 1,425.5 / 1,757.2 (1.23; 1.22) | 5,572.7 / 7,158.5 (1.28; 1.24) |
| 5120 x 6144 | 34.8 / 49.2 (1.41; 0.96) | 75.8 / 90.1 (1.19; 1.19) | 270.4 / 333.9 (1.24; 1.20) | 997.1 / 1,273.9 (1.28; 1.27) |
| 5120 x 17408 | 81.9 / 122.9 (1.50; 1.00) | 217.1 / 251.3 (1.16; 1.14) | 688.2 / 903.7 (1.31; 1.31) | 2,742.9 / 3,675.1 (1.34; 1.34) |
| 248320 x 5120 (lm_head) | 950.3 / 986.8 (1.04; 1.03) | 2,746.8 / 3,306.5 (1.20; 1.20) | 10,869.7 / 13,449.2 (1.24; 1.24) | 43,726.4 / 52,857.2 (1.21; 1.20) |

Picks: the defaults (128 x 128, 8 warps of 64 x 32, 3 stages of 128 bytes, the staged epilogue) on most shapes; 128 x
256 with 2 stages on the wide matrices at 512 tokens and more, 256 x 128 at 8,192 on some; at 128 tokens the narrow
matrices need smaller tiles to fill the GPU's SMs. lm_head at 128 tokens is memory bound (1.34 TB/s).

## The blocks GEMM

`gemm-native-blocks` is `gemm_native(..., mx=False)` for every table the channel GEMM does not take: an FP8 block
checkpoint's 128 x 128 FP32 weight scales against activations quantized per group of 128 or with one scale a token, row
scales against grouped activations, MXFP8 matrices against activations whose scales are not powers of two. A scale span
is the run of 32-element blocks over which neither operand's scale changes. Each span's MMAs sum in a span accumulator
in the tensor cores (`mma_e4m3_m16n8k32_fast_zero` on a span's first block), and one FMA a span folds it into the
output's FP32 sum times the span's activation scale x weight scale; a scale constant along K, and post, is applied once
in the epilogue. Within 1e-5 of the FP64 product's magnitude.

Yardstick: cuBLASLt has no FP8 GEMM with FP32 block scales on sm_120 (torch._scaled_mm's 1 x 128 / 128 x 128 scaling
returns CUBLAS_STATUS_NOT_SUPPORTED with torch 2.14.1 on an RTX 5090), so the yardstick is its MXFP8 GEMM on the same
codes, a GEMM with less work (no span sums and folds).

RTX 5090, a sweep on DeepSeek V4 Flash W4A16-FP8's attention projections (128 x 128 FP32 weight blocks, activations per
128), cold L2; tuned kernel / cuBLASLt MXFP8 (us) and vs_library:

| Shape (N x K) | 128 | 512 | 2,048 | 8,192 tokens |
| --- | --- | --- | --- | --- |
| 64 x 4096 | 24.5 / 28.7 (1.17) | 24.5 / 30.7 (1.25) | 26.6 / 30.7 (1.15) | 30.7 / 40.9 (1.33) |
| 256 x 4096 | 24.5 / 30.7 (1.25) | 24.5 / 30.7 (1.25) | 26.6 / 30.7 (1.15) | 67.6 / 49.2 (0.73) |
| 512 x 4096 | 24.5 / 30.7 (1.25) | 24.5 / 30.7 (1.25) | 38.9 / 33.8 (0.87) | 129.1 / 91.2 (0.71) |
| 1024 x 4096 | 24.5 / 30.7 (1.25) | 26.6 / 30.7 (1.15) | 63.5 / 41.0 (0.65) | 260.1 / 192.6 (0.74) |
| 8192 x 1024 | 14.3 / 14.3 (1.00) | 34.8 / 22.5 (0.65) | 125.0 / 86.0 (0.69) | 424.0 / 322.0 (0.76) |
| 32768 x 1024 | 38.9 / 34.8 (0.89) | 129.1 / 88.0 (0.68) | 432.2 / 327.7 (0.76) | 1,611.0 / 1,251.4 (0.78) |
| 8192 x 4096 | 40.9 / 43.0 (1.05) | 129.0 / 91.8 (0.71) | 436.3 / 317.5 (0.73) | 1,509.4 / 1,114.2 (0.74) |
| 4096 x 8192 | 55.3 / 59.4 (1.07) | 118.3 / 81.9 (0.69) | 480.8 / 338.0 (0.70) | 1,576.6 / 1,130.6 (0.72) |

On 8192 x 4096 at 2,048 tokens the span accumulator costs 7% against the channel GEMM, weight blocks with one activation
scale a token another 14%, activations per 128 another 12%. **Not faster**: folding a span tile by tile ahead of the
next span's MMAs (spills), and moving each scale's power of two into the block-scaled MMA with the accumulators rescaled
at each span (0.55 of the yardstick). An activation quantizer with power-of-two group scales (MXFP8's) would let these
matrices take the block-scaled path for their activations and fold only the weight blocks.
