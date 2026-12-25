# decode-gemv

Weight-only decode GEMVs from [crit](https://github.com/crit-labs/crit)'s quantized-projections technique: 1 to 16
rows of 16-bit activations times a matrix stored as NVFP4 (W4A16), FP8 E4M3 with one scale per row or MXFP8's E8M0
scale per 32 inputs (W8A16), BF16, or INT4 with a zero point a group (AWQ, GPTQ: W4A16), with FP32 sums.

| Structure | Calls | What |
| --- | --- | --- |
| gemv-cuda | `gemv`, `gemv_fp8`, `gemv_bf16`, `gemv_int4` | CUDA cores; the weight format is a decoder over the kernel core's (a new format is a decoder, not a kernel) |
| gemv-triton | `gemv_any`; `gemv_triton` (NVFP4, the fma path, 1 to 8 rows); `gemv_fp8_dot` (FP8, the dot path) | Triton, the same five formats: FP32 sums a 16-value group on the CUDA cores (fma), or tl.dot on the values exact in 16 bits (dot) |
| decode-nvfp4 | the decoders | An NVFP4 matrix's values (BF16/FP16, or FP8 rows in units of a row scale) for a provider's GEMM |

**Why it exists.** cuBLASLt does not multiply 16-bit activations by NVFP4 or FP8 weights (its block-scaled and FP8
GEMMs take the narrow format on both operands; flashinfer's mm_bf16_fp4 does W4A16, see the yardsticks), and a
provider's GEMM picks its kernel, and so each output's sum, by the row count: a decode row then changes with the rows
beside it, and batched decoding or a speculative verify window stops matching serial decoding. Here every row reduces
in one fixed order whatever the row count (the rows a warp takes are a choice of speed, never of order), so a row's
result is the same bits alone and beside up to 15 others, and a 16-bit decode row reads each weight once, at about the
device's streaming rate.

## Applicability

| | |
| --- | --- |
| Weight formats | NVFP4: codes [N][K / 2] (element 2i in the low nibble of byte i), E4M3 block scales [N][K / 16] row major, inverse global scale [N] FP32. FP8: E4M3 codes [N][K] with FP32 row scales [N] or E8M0 exponents [N][K / 32] (MXFP8, modelopt's layout). BF16: [N][K]. INT4 with a zero point a group (`gemv_int4`): crit's rows, codes [N][K / 2] unsigned (element 2i in the low nibble of byte i), FP16 scales and uint8 zero points (0 to 16) [N][K / group], a value (code - zero) * scale; `repack_awq` (qweight [K][N / 8] and qzeros in AWQ's 0, 2, 4, 6, 1, 3, 5, 7 nibble order, scales [K / group][N]) and `repack_gptq` (qweight [K / 8][N] packed along K, qzeros with the +1 offset where the checkpoint stores zero - 1, act order's g_idx: the inputs sorted by group, the caller multiplies x[:, perm]) put a checkpoint's tensors there exactly, on the device, through the kernel core's AWQ and GPTQ decoders |
| Activations | BF16 or FP16 [M][K], rows on 16-byte boundaries; M 1 to 16 (CUDA, gemv_any, FP8 dot GEMV), 1 to 8 (Triton NVFP4) |
| FP8 dot GEMV | gemv_fp8_dot(x, w, row_scale, out, fp8_dot_tile(N, K, multiprocessors), partial): a program multiplies a [16 rows x BK] block of the activations by a [BN x BK] block of the E4M3 weights (exact in BF16) with tl.dot, FP32 sums over its part of K; with several parts the programs write FP32 partial sums (dot_partial_elements) and, given tile counters (counters=, int32 zeros, dot_counter_count(N, plan) or more; left zero), the last program of each output tile adds them in part order and applies the row scale in the same launch, else a second kernel does (the same bits either way). The program's shape never depends on the call's row count, so a row's bits are the same alone and beside up to 15 others; fp8_dot_tile picks it from the matrix's shape and the multiprocessor count. K a multiple of 128 |
| FP8 dot GEMV hooks | [Steps fused into the FP8 dot GEMV](#steps-fused-into-the-fp8-dot-gemv) |
| Output | FP32 or the activations' dtype |
| Shapes | NVFP4: K a multiple of 32 (CUDA) or 16 (Triton); FP8: K a multiple of 16 (32 for MXFP8); BF16: K a multiple of 8; INT4: the group a multiple of 32 dividing K (repack: N a multiple of 8); any N |
| GPUs | NVIDIA sm_80 and newer; the hardware E2M1 conversion (cvt.rn.f16x2.e2m1x2) on sm_100a, 103a, 110a, 120a, 121a, the FP16 bit-pattern decode elsewhere: the same bits either way |
| Numerics | a weight's value is exact in FP32 (an E2M1 code times its E4M3 scale; an E4M3 code, times a power of two for MXFP8; (code - zero) times an FP16 scale for INT4) and so is its product with an activation; FP32 sums in a fixed order, one xor-shuffle tree across lanes, the inverse global or row scale once at the end. Within 2e-5 of the FP64 product relative to the products' magnitude (`tests/test_decode_gemv.py`) |
| Determinism | each row's bits independent of the call's other rows, the same on a repeat; the CUDA and the Triton GEMVs (and gemv-triton's two paths) sum in different orders (within FP32 rounding of each other), so a process keeps to one. Every knob but the order knobs (bold below) gives the same bits; a tuning keeps one value of each order knob a matrix for every row count. An untuned build's Triton fma tile is autotuned per shape, the same bits whatever it picks |
| Capture | no allocation, no host synchronization: the CUDA GEMVs replay from a CUDA graph |
| Measured speed | [Measured](#measured) |

## Steps fused into the FP8 dot GEMV

gemv_fp8_dot(..., prologue=None, epilogue=None) takes the kernel core's steps around the dot loop ([Kernels that
fuse](../../../TEMPLATES.md#kernels-that-fuse)), each with the bits of fused-norms' separate call on this GEMV's output:

| Step | Computes |
| --- | --- |
| prologue `("act_mul", ACT)` | Reads x [M][2K] as gates then values and multiplies act(gate) * value (ACT 0 silu, 1 gelu, 2 gelu_tanh) as it loads each block |
| epilogue `("silu_gates", R, divisor, scale, w)` | Columns below R get silu(y / divisor) in out [M][R], the rest scale * sigmoid(y / divisor) in FP32 w [M][N - R] |
| epilogue `("act_mul", ACT)` | The matrix's rows as a gate\|up stack's halves: out [M][N / 2] = act(gate) * value |
| epilogue `("stream_sum", streams, ACT, scale)` | The rows as a mix's S streams (2, 4 or 8): out [M][N / S] = scale * the sum over the streams in order of act(output) * streams[t][s] |
| epilogue `("softplus_decay", bias, rate, beta)` | A b\|a stack's halves (BF16 rows): out FP32 [M][N / 2] = -rate * softplus(a + bias) and beta FP32 [M][N / 2] = sigmoid(b), a gated-delta layer's decay and beta |

The epilogue finishes each output where it is complete. On an RTX 5090 it pays (2.12 us against 2.89 for the GEMV and
silu_gates apart at 2048 x 512, 1 row); the prologue is 2 to 4 times slower at every tile tried (each program makes the
activations of its whole K range again), so quantized-projections offers only the epilogue. On 9.0 and newer the
launches use programmatic dependent launch (triton_any.PDL, on by default): the same bits either way.

## Structures and knobs

| Structure | What | Knobs (order knobs in bold) |
| --- | --- | --- |
| gemv-cuda | the CUDA-core GEMV for every weight format, 1 to 16 rows; key: weights (0 NVFP4, 1 FP8, 2 MXFP8, 3 BF16, 4 INT4 with a zero point, the codes mma-rows uses), N, K | WARPS, ROWS (0: the format's rule from before the knobs), **WPR**, PREF, STREAM |
| gemv-triton | the Triton GEMV for every weight format, 1 to 16 rows (gemv_any); key: weights (gemv-cuda's codes), N, K. MUL 1 (fma): BN rows a program, BK values a step, one FP32 sum a 16-value group carried over K, the group's factor (NVFP4's E4M3 scale, MXFP8's power of two, INT4's scale) after its sum, the row factor after the row's; eight rows a program, more as further programs. MUL 2 (dot): a [16 x BK] activation block by a [BN x BK] weight block decoded exactly to BF16 (FP16 for FP16 activations on NVFP4 and FP8; INT4 as two dots, the value's BF16 rounding and its rest) with tl.dot, SPLIT parts of K added in part order | **MUL**, **BN**, **BK**, WARPS, STAGES, **SPLIT** (all 0: the rule: dot where K is a multiple of 128 and the values are exact in the dot's type, fma otherwise and for MXFP8; the dot's tile by the multiprocessor count, the fma's by Triton's autotuner on the device) |
| rows-int-block | the declared integer decode rows (int-block-experts' rows alias it and forward here): 4-bit weights (E2M1 x 2 or INT4, E4M3 per 16) against int8 activations per 16 or 32, a job of 1 to 8 tokens a matrix of a table; the kernel core's declared rows (declared_rows.cuh, multiply.cuh's DeclaredInt); key N (max rows), K (the activations' width) | THREADS, ROWS, STREAM, UNROLL (none changes an output's order) |
| rows-fp8-block | the declared FP8 decode rows (fp8-block-rows' rows alias it; sm_89 on): E4M3 weights with a scale grid against E4M3 activations per group (DeclaredFp8, ScaleGrid) | WARPS, AHEAD, STREAM (none changes an output's order) |
| decode-nvfp4 | the decoders (an NVFP4 matrix's values in 16 bits or as FP8 rows) | none |

A tuning that names a per-format structure (gemv-nvfp4, gemv-fp8, gemv-bf16, gemv-nvfp4-triton, gemv-fp8-dot) is
migrated into gemv-cuda's and gemv-triton's tables when the kernel is built (kernel.json `retired`,
crit_kernels.build.retire).

The CUDA structures dispatch through the build's `crit_tuning.h` (gemv-cuda per format, matrix N, K and row count); the
Triton ones read `_crit_tuning.knobs()`. The knobs that are not order knobs choose which rows a block or program takes
and how its loads run, never a row's sum order.

## Measured

RTX 5090, a call's GPU time in a captured graph over 4 copies of the matrix (weights from DRAM), BF16 activations and
outputs, untuned, us at 1 / 4 / 8 / 16 rows:

| Weights, shape | gemv-cuda | gemv-triton |
| --- | --- | --- |
| FP8, 34816 x 5120 | 108.6 / 109.9 / 128.0 / 304.2 | 109.9 / 110.5 / 110.9 / 111.3 |
| FP8, 5120 x 17408 | 55.8 / 57.2 / 68.6 / 195.3 | 56.5 / 56.7 / 56.6 / 57.3 |
| BF16, 34816 x 5120 | 212.4 / 215.7 / 259.9 / 253.6 | 213.6 / 214.1 / 214.5 / 215.5 |
| NVFP4, 34816 x 5120 | 61.9 / 73.0 / 95.3 / 178.9 | 76.1 / 76.6 / 77.9 / 82.6 (fma path 67.0 / 92.6 / 154.2 to 8 rows) |
| NVFP4, 5120 x 17408 | 61.6 / 36.3 / 62.3 / 86.9 | 67.5 / 43.7 / 41.8 / 42.6 |
| INT4, 34816 x 5120 | 59.9 / 117.9 / 127.7 / 172.3 | 128.6 / 169.6 / 170.4 / 171.0 |
| INT4, 5120 x 17408 | 31.7 / 36.5 / 53.1 / 94.0 | 72.8 / 75.5 / 76.4 / 93.3 |

The dot path is flat across rows (8-bit and 16-bit weights at the streaming rate); on 4-bit weights the decode bounds
it, behind gemv-cuda at 1-4 rows and ahead from 8 (NVFP4) or level at 16 (INT4). MXFP8 (fma) is level with gemv-cuda to
4 rows and 1.1-1.7x slower at 8-16. A 248320 x 5120 head takes 434 us in NVFP4 (1.65 TB/s) and 752 to 766 us in FP8 on
the dot path at 1 to 16 rows (1.69 TB/s). The tile fp8_dot_tile gives is within 1-6% of the best of a sweep on ten
shapes.

### gemv-triton, swept

Qwen3.8-27B-NVFP4's 23 matrix shapes, against the library:

- NVFP4 against flashinfer mm_bf16_fp4: 5120 x 17408 0.80 / 1.42 / 1.36 / 1.40 / 1.48x its speed at 1 / 2 / 4 / 8 / 16
  rows, 17408 x 5120 1.33 / 0.74 / 0.74 / 0.78 / 0.82x (flashinfer's own time moved between 38.9 and 71.6 us).
- FP8 against cuBLAS on the values widened to BF16: 1.4-2.7x on every shape and row count.
- BF16 against cuBLAS on the same matrix: 1.0-1.6x on the large shapes; 1152 x 4304 (K not a multiple of 128: the fma
  path) 1.50 to 0.52x.

The dot path won every shape it can take; the tuned table is within 0-7% of the untuned rule.

### INT4

gemv-cuda, the best of a sweep, against torch's W4A16 INT4 group GEMM (torch._weight_int4pack_mm, tinygemm) on the same
codes, us (group 128, FP16 scales):

| Shape | 1 row | 4 | 8 | 16 |
| --- | --- | --- | --- | --- |
| 34816 x 5120 | 58.4 / 60.9 | 69.7 / 68.4 | 97.4 / 125.0 | 181.5 / 253.5 |
| 5120 x 17408 | 30.2 / 32.1 | 36.0 / 39.8 | 53.5 / 64.0 | 83.6 / 149.8 |
| 17408 x 5120 | 30.1 / 32.4 | 35.5 / 35.0 | 52.3 / 66.7 | 96.6 / 170.0 |

Level with the library from 1 to 4 rows, ahead from 8 (where mma-rows' INT4 tile is faster still: 1.3-2.4x).

### Yardsticks

kernel.json `yardstick`, the sweep's library_us, by weight format:

| Weights | Library |
| --- | --- |
| FP8 | cuBLAS (torch.matmul) on the E4M3 values times their row scales widened to BF16 once: no library takes FP8 weights against 16-bit activations (twice the weight bytes) |
| BF16 | cuBLAS on the same matrix |
| NVFP4 | flashinfer's mm_bf16_fp4 (W4A16, backend cute-dsl-native) on the stored codes, the block scales in its 128 x 4 layout once, the per-row inverse scale left out |
| INT4 with a zero point | torch's W4A16 INT4 group GEMM (torch._weight_int4pack_mm: a BF16 scale and offset a group) on the same codes repacked once |

Swept on gemv-cuda at 1 / 2 / 4 / 8 / 16 rows, of the library's speed: FP8 12288 x 5120 1.90 / 2.02 / 1.94 / 1.58 /
0.98x, BF16 12288 x 5120 1.03 / 1.05 / 1.05 / 0.98 / 0.84x. The CUDA-core GEMV falls behind the library at 16 rows (BF16
from 8); the Triton NVFP4 fma path is level with flashinfer at 1-2 rows and 1.4x (4 rows) to 2.6x (8 rows) slower past
them; the FP8 dot path stays ahead at every row count.

## Build, test, tune

```sh
crit kernels build decode-gemv                                   # for this GPU, default knobs
crit kernels build decode-gemv --arch 80 --arch 86 --arch 89 --arch 90a --arch 100a --arch 120a   # build check
python -m pytest kernels/techniques/projections/decode-gemv/tests -q
crit kernels sweep decode-gemv --model CHECKPOINT --out TUNING_DIR   # or --shapes FILE, --structure gemv-cuda
```

The tests load the kernel with `crit_kernels.build.load("decode-gemv")`: the FP64 bounds for every format at real widths
(INT4 from AWQ- and GPTQ-packed tensors, GPTQ's act order and both zero conventions), every row count alone and batched
bit for bit, both E2M1 decodes (the Triton switch and a plain-target build of the CUDA source), the decoders' single
rounding, graph capture, the FP8 dot GEMV's bounds, its rows' bits at every row count 1 to 16 and at offsets with and
without parts of K, its tile rule and its capture; and a build with other knobs than the defaults against the default
build's bits. The sweep's benches (bench.py) take the checkpoint's matrices of each structure's format (gemv-cuda and
gemv-triton: all five) and check every configuration against an FP64 reference of the stored values and for row
invariance before timing it. Plugins load the kernel with `crit_plugins.kernels.load_kernel("decode-gemv", ...)`, built
with the engine's tuning (`CRIT_KERNEL_TUNING`) or the default knobs.

The FP8 dot GEMV follows a crit-labs engine's Triton decode GEMV (Apache-2.0), with its tile from a shape rule.
