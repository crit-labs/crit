# mma-rows

Projections of 1 to 64 activation rows on tensor cores, from [crit](https://github.com/crit-labs/crit)'s
quantized-projections technique: a matrix stored as NVFP4, FP8 (E4M3 with a row scale), MXFP8, BF16 or INT4 with a zero
point a group (AWQ, GPTQ) times BF16 rows, the activations used as they are (weight only: W4A16, W8A16) or quantized as
a prompt's are (FP8 per row: W8A8; NVFP4 per 16-value block: W4A4), FP32 sums. The BF16 MMA multiplies every format; the
FP8 MMA takes W8A8 rows (compute capability 8.9 on) and the block-scaled FP4 MMA W4A4 rows (the sm_120 family), both
operands as they are stored. A call can finish the work of the function that reads its products, `mm_prompt` gives any
number of rows the same bits, and the two activation quantizers run alone for a provider's GEMM on the same activations.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## Applicability

| | |
| --- | --- |
| Weight formats | NVFP4: codes [N][K / 2] (element 2i in the low nibble of byte i), E4M3 block scales [N][K / 16] row major or in cuBLASLt's 128 x 4 tiled layout, inverse global scale [N] FP32. FP8: E4M3 [N][K] with FP32 row scales [N]. MXFP8: E4M3 [N][K] with E8M0 exponents [N][K / 32] (modelopt's layout). BF16: [N][K]. INT4 with a zero point (weights `int4_zp`, code 4): crit's rows as decode-gemv's `repack_awq` / `repack_gptq` write them, codes [N][K / 2] unsigned, FP16 scales and uint8 zero points [N][K / group] (`zeros`, `group`: a multiple of 32 dividing K), BF16 activations; a value (code - zero) * scale has up to 15 significant bits, so the kernel core's split decoder gives it as hi + lo, two BF16 values, and each MMA of the weights runs twice (hi, then lo) on the same activations: every product exact, twice the MMAs |
| Activations | BF16 [M][K], M 1 to 64, rows on 16-byte boundaries; used as they are, or quantized in the call: FP8 rows (scale = amax * fp32(1 / 448), at least 1e-12; values e4m3(clamp(x / scale)), the scale after the sum) or NVFP4 blocks under the input scale g (block scale e4m3(min(amax * fp32(1 / 6) * g, 448)), values the nearest E2M1 magnitude, ties to the even code; fp32(1 / g) after the sum) |
| FP8 MMA | acts `fp8_mma` (compute capability 8.9 on; `fp8_mma()` says whether the device runs it): FP8 weights times FP8 rows as codes on mma.m16n8k32, on sm_120a through the block-scaled MMA with unit scales, twice the plain one's rate |
| FP4 MMA | acts `nvfp4_mma` (sm_120a, 121a; `fp4_mma()` says whether the device runs it): NVFP4 weights with their scales in the tiled layout, K a multiple of 128, times the rows in NVFP4 (the `quantize_nvfp4` op's bits) on `mma.sync` kind::mxf4nvf4 m16n8k64, both operands' E4M3 block scales applied inside the MMA |
| Pairs | acts `nvfp4_pair` (NVFP4 weights with blocked scales, K a multiple of 128) and `fp8_pair` (FP8 weights, K a multiple of 64), on the sm_120 family (`pair_mma(weights)`): [a row as the sum of two quantized rows](#rows-as-pairs-of-quantized-rows) |
| Output | FP32, BF16 or FP16, rounded once |
| Shapes | K a multiple of 32, any N |
| GPUs | NVIDIA sm_80 and newer (mma.m16n8k16 with BF16 operands); the hardware E2M1 conversion on sm_100a, 103a, 110a, 120a, 121a, the bit-pattern decode elsewhere (the same values); from sm_90 on every kernel is a programmatic dependent of the launch before it |
| Numerics | every value enters the MMA exactly (on the BF16 MMA an E2M1 code times its E4M3 scale, an E4M3 code, times its power of two for MXFP8, a BF16 weight; a BF16 activation or its quantized value), FP32 accumulation, the row, activation and global scales after the sum. Within 2e-5 of the FP64 product relative to the products' magnitude (`tests/test_mma_rows.py`) |
| Determinism | [the order of a sum](#the-order-of-a-sum) is fixed by N, K, the format and the instruction, never by the device, the build's tuning or the row count. A row's bits are the same alone and among up to 63 others, and on a repeat; `mm_prompt` gives every row of a call of any length the same bits |
| Capture | no allocation and no host synchronization (the caller gives a pre-pass its scratch, and a call of more than 16 rows partial sums and counters, which are left zero): a CUDA graph captures a call |
| Measured speed | [Measured](#measured) |

## Decode rows: the row tile

`mm_rows` runs one kernel for every format and instruction (`row_tile.cuh`; an instruction gives its loads, its rows and
its MMAs). A CTA takes 16 to 128 matrix rows over the whole of K and one or two columns of 8 activation rows, a warp one
split of K of 16 of the matrix rows:

1. Before it waits for the launch ahead, the CTA loads what no kernel of a run writes: its warps' first steps of weights
   and its rows' scales. They are in flight while that launch ends.
2. It reads the activation rows where they lie, or makes them itself in shared memory
   ([rows the tile quantizes itself](#rows-the-tile-quantizes-itself)).
3. Each warp multiplies its split, one chain of MMAs from zero, and leaves the sums in shared memory.
4. After a barrier a thread an output adds the splits in order, applies the scales and the function that reads the
   product ([products that finish their neighbour's work](#products-that-finish-their-neighbours-work)), and stores.

The parts of a sum meet in one CTA, so nothing of an output goes through another CTA, L2 or a second launch.

### Long calls

The row tile reads a weight once for every 16 rows at most, so its time steps up at 17, 33 and 49 rows. The
[prompt tile](#prompt-rows-with-the-decode-tiles-bits) decodes a weight once for 64 rows, with the same bits, and its
time hardly moves from 1 row to 64. `mm_rows` therefore gives a call of more than 16 rows to the prompt tile where the
row tile's chains no longer fit the GPU: where it has no warp for every split of every column of 8 rows at once (knob
COLS). Smaller matrices stay on the row tile, and so do products that finish their neighbour's work and W8A8 rows on the
FP8 MMA, which have no prompt tile.

Such a call takes `partial` and `counters` (`partial_elements(rows, n, splits, acts)` says how much, 0 for none): the
prompt tile's splits of K run in several CTAs with them. A call that brings none stays on the row tile where the matrix
has several splits.

### The order of a sum

`order_splits(rows, columns, weights, acts)` gives the splits of K, each a chain from zero, added in split order. A
chain is a warp's work, one MMA after another, so a sum takes many short ones: as many as leave every chain of the
matrix a warp of its own in 170 CTAs of 16 warps, what a large GPU runs at once, each of at least one step of K (two on
the FP8 and FP4 MMAs). `mm_rows` and `mm_prompt` take the same number.

## Rows as pairs of quantized rows

A 16-bit activation row on the BF16 MMA costs a prompt 4 times the FP8 MMA's time and 8 times the FP4 MMA's. With acts
`nvfp4_pair` and `fp8_pair` a row is quantized twice, the second time what the first left over, and both code rows run
on the fast MMA: half its rate, for almost 16-bit activations. ARCQuant (Sources in
[TECHNIQUE.md](TECHNIQUE.md#sources)) adds the residual as further channels of the weights; here nothing in the weights
changes, as both code rows meet the same ones.

- The row's scale is its largest value's, so no calibrated input scale is needed.
- NVFP4: the error is at most 1/36 of a 16-value block's largest value. FP8: 8 significant bits, as BF16 has.
- The two code rows lie side by side in one MMA. Each keeps a sum of its own per split of K, and the two meet once at
  the end, so decode rows and prompt rows give the same bits.

In a hybrid 27B model with NVFP4 MLPs and FP8 attention projections, on 40 texts against the checkpoint's reference:
mean KL 0.0216 and p99 0.202 with pairs, 0.0201 and 0.185 with BF16 rows, 0.0996 and 2.04 with
each row quantized once.

One RTX 5090, us a call in a captured graph with the weights read from device memory, BF16 rows / pairs:

| Weights, outputs x inputs | 1,024 prompt rows | 1 decode row | 4 decode rows |
| --- | --- | --- | --- |
| NVFP4, 34816 x 5120 | 1,900 / 779 | 75 / 78 | 82 / 86 |
| NVFP4, 5120 x 17408 | 1,044 / 413 | 39 / 50 | 43 / 47 |
| FP8, 34816 x 5120 | 1,867 / 1,532 | 121 / 132 | 124 / 132 |
| FP8, 16384 x 5120 | 1,044 / 751 | 60 / 66 | 60 / 68 |
| FP8, 14336 x 5120 | 921 / 655 | 54 / 60 | 56 / 62 |
| FP8, 5120 x 6144 | 371 / 298 | 25 / 29 | 27 / 33 |

## Prompt rows with the decode tile's bits

`mm_prompt` multiplies any number of rows, each output with the bits `mm_rows` gives the same row (the same matrix,
activations and splits). A prompt's rows then score exactly as the same tokens decode, while a CTA reuses each decoded
weight for 64 rows as a GEMM does: 8 warps of 16 matrix rows each, the 64 rows' sub-steps staged in shared memory
(cp.async, knob PS), every split of K in the CTA with a running total. Quantized activations take a pre-pass for all the
call's rows. A CTA whose 64 activation rows run past M multiplies only its columns of eight rows that hold a row below
M.

**W4A4 rows on the FP4 MMA.** With acts `nvfp4_mma`, `mm_prompt` gives every row the bits the row tile gives it
(`mm_rows` with the same acts and splits). The data movement is a warp-specialized GEMM's (structure
`fp4-prompt-tile`): a producer warp copies one step (128 values) of the CTA's matrix rows and tokens by TMA, and both
operands' scale tiles by bulk copies, into a ring of mbarrier-guarded shared-memory stages; PW consumer warps of PR
16-row tiles each read their fragments by ldmatrix and multiply the CTA's PT tokens. Half of a thread's running totals
stay in registers and half in shared memory. The operands' codes and scale tiles must be on 16-byte addresses.

**W8A8 rows on the FP8 MMA** (acts `fp8_mma`) have no prompt tile: cuBLASLt's FP8 GEMM takes those prompts, in an order
of its own. A caller that needs a prompt's rows as they decode multiplies both on the BF16 MMA (acts `fp8_rows`).

**A tile's splits in several CTAs** (PK). A short prompt or a narrow matrix has few tiles: a 336 x 10240 matrix's 16-row
prompt is 3 CTAs on a 170-multiprocessor GPU, each running all of K. Given `partial` and `counters`, the tile runs its
splits of K in PK CTAs: part 0 adds its splits' chains in order and stores that total, every later split's chain is
stored on its own, and the tile's last CTA adds them in split order, the row tile's additions exactly. PK 0, untuned:

- takes the fewest splits a CTA whose CTAs still fit one wave of resident CTAs and whose sums fit the buffer;
- where the tiles already fill a third of the resident CTAs, only while a CTA keeps 1,024 values of K, and never for a
  BF16 matrix's one-tile weight stream;
- on the FP4 prompt tile, only where the tiles fill a sixteenth of the resident CTAs at most.

`prompt_ctas()` gives a call's CTAs.

**Two row groups a warp** (PR). With PR 2 a warp takes two 16-row groups and reads each staged B fragment once for both,
loading each step's weights at the step (PF 0). PR 0, untuned, takes two groups where their grid's waves of resident
CTAs times two are within a sixteenth of one group's, K has 8 steps or more, and the call is not a BF16 matrix's
one-tile weight stream.

## Products that finish their neighbour's work

A decode step's products sit between small element-wise kernels. `mm_rows` does the one after it in its own launch, for
every format and instruction, with the separate kernels' bits
([kernels that fuse](../../../TEMPLATES.md#kernels-that-fuse)):

| Call | Output |
| --- | --- |
| `epilogue=("silu_gates", rank, divisor, scale, gates)` | `silu(y / divisor)` of the matrix's first `rank` rows, `scale * sigmoid(y / divisor)` of the others into `gates` (fused-norms' `silu_gates`) |
| `epilogue=("stream_sum", streams, act, scale)` | The matrix's rows as 2 or 4 equal parts (`STREAM_PARTS`), one a stream: the sum over the streams of `act(y) * x`, times `scale` (fused-norms' `stream_sum`), N a multiple of 8 times the parts |
| `glu=True` (`mm_prompt` too) | An MLP's gated product `silu(gate) * up`, out [M][N / 2], of the gate and up projections as one matrix whose rows are interleaved by eights (`interleave_glu(gate, up)` for codes, row-major block scales, row scales or BF16 weights; NVFP4 scales go into the tiled layout after they are interleaved): each sum rounded to out's dtype, then the product in FP32, rounded once. Within one BF16 step (the activation's exponential) of the two projections followed by `silu_mul` |

A tile takes the same matrix row of every part, so the parts of one output meet in the CTA's shared memory. `EPILOGUES`
names what a build takes.

## Rows the tile quantizes itself

Quantized activations come from a pre-pass, one kernel that writes the rows' codes or values and their scales into the
scratch, or from the tile (knob READS): each CTA quantizes its rows into its shared memory, with the pre-pass's bits.
That saves a launch and costs every CTA the quantizing, so it wins on small matrices. Untuned, the tile does it for up
to 32,768 values of rows (rows x K) against a matrix of at most 96 MB. `owns_rows(rows, n, k, weights, acts, splits)`
says whether a call would. The environment variable `CRIT_OWN=0` turns it off for an ablation.

## Rows the caller quantized

A caller whose own kernel made the rows can hand them over quantized, with their scales: `mm_rows(rows, ..., acts, ...,
scratch=None, act_scale=scale)` and `mm_prompt(..., act_scale=scale)` launch no pre-pass, need no scratch and give the
bits of the plain call. `QUANTIZED` names the acts a build takes this way: `fp8_rows` takes `quantize_fp8_rows`' codes
widened to BF16 ([M][K], rows on 16-byte boundaries), `fp8_mma` the codes themselves; `scale` is FP32 [M].

## Structures and knobs

| Structure | What | Knobs |
| --- | --- | --- |
| decode-tile | `mm_rows` on the BF16 MMA, every weight format (the key's weights code; a format is a `Row` decoder over the kernel core's, `tile_parts.cuh`) and activation quantization | TILE, HOIST, READS, COLS |
| fp8-tile | `mm_rows` with acts `fp8_mma` | as decode-tile's |
| fp4-tile | `mm_rows` with acts `nvfp4_mma`, `nvfp4_pair` and `fp8_pair` | as decode-tile's |
| prompt-tile | `mm_prompt` on the BF16 MMA, any number of rows with the decode rows' bits | PW (warps a CTA), PT (rows a CTA), PK (CTAs a tile's splits of K run in; 0: one wave's rule), PS (staged sub-steps: 2, or 3 with one barrier a sub-step), PF (weights a step ahead, or at the step), PR (16-row groups a warp; 0: the waves rule) |
| fp4-prompt-tile | `mm_prompt` with acts `nvfp4_mma`, `nvfp4_pair` and `fp8_pair` | PW (consumer warps a CTA), PR (16-row tiles a warp), PT (tokens a CTA), PK (CTAs a tile's splits of K run in; 0: the prompt tile's rule where the tiles fill a sixteenth of the resident CTAs at most) |
| quantizers | `quantize_fp8_rows`, `quantize_nvfp4`, `quantize_nvfp4_rows` (an input scale a row) | none |

The row tile's knobs are 0 unless a tuning names a matrix and row count, and 0 is a rule on the call's shape and the
GPU's size:

| Knob | Untuned |
| --- | --- |
| TILE, matrix rows a CTA | As many as leave 32 CTAs, while each split has a warp of its own. Where the matrix's chains fill half of the GPU and no CTA makes rows itself, as few as leave three CTAs a multiprocessor, which spreads the work evenly |
| HOIST, steps of weights loaded together | Two; one where a step's weights fill the registers (NVFP4 and INT4 on the BF16 MMA, two columns) |
| READS, how a CTA's warps read the activation rows | From its own copy where [it quantizes them itself](#rows-the-tile-quantizes-itself). Else where they lie: each lane 64 bytes in a run, or the four lanes of a quad a cache line together, whose pieces they exchange. A quad's own runs lie in up to four lines, and L1 falls behind where a CTA reads many. One rule for every format says where, by the runs R of a row a load of weights takes (NVFP4 4, FP8 2, BF16 1; INT4 counts as 1, its MMAs take longer than the loads): by lines where R > 1, in CTAs of two columns, and of one whose rows, more than 4, x its splits x R x R come to 256 |
| COLS, columns of 8 rows a CTA | One while the GPU has a warp for every split of every column at once. Else two, so that a weight read once serves 16 rows, and for more than 16 rows 8, which is [the prompt tile](#long-calls) |

TILE is a value of the launch and costs no code; the others are template parameters the build compiles where a tuning
names them. PK is read from the build's `crit_tuning.h` at the call. No knob changes a bit.

## Measured

One RTX 5090, a call's GPU time in a captured graph over matrices that leave the 96 MB L2, untuned, us.

### Decode rows

`mm_rows`, its quantizing included / the [yardstick](#yardsticks) on the same matrices, as many of a shape as come to
0.7 to 1.5 GB, so that no call finds its weights in the L2:

| Matrix, activations | 1 row | 4 | 8 | 16 |
| --- | --- | --- | --- | --- |
| FP8 W8A8 on the FP8 MMA, 17408 x 5120 | 52.4 / 65.6 | 53.8 / 60.8 | 56.0 / 58.2 | 59.4 / 58.7 |
| 5120 x 17408 | 53.5 / 61.7 | 55.2 / 62.1 | 55.5 / 62.0 | 58.1 / 62.0 |
| 12288 x 2048 | 14.8 / 19.3 | 15.1 / 31.9 | 15.5 / 29.4 | 17.4 / 27.2 |
| 2048 x 4096 | 5.6 / 16.5 | 5.6 / 15.6 | 7.3 / 15.9 | 8.4 / 14.7 |
| 272 x 8192 | 2.8 / 15.3 | 4.9 / 14.8 | 4.9 / 7.2 | 5.0 / 7.2 |
| a 248320 x 5120 head | 760 / 1,103 | 762 / 1,225 | 765 / 1,059 | 775 / 972 |
| NVFP4 W4A4 on the FP4 MMA, 34816 x 5120 | 65.6 / 90.9 | 69.6 / 91.0 | 70.1 / 91.0 | 71.9 / 85.1 |
| 5120 x 17408 | 34.6 / 54.6 | 38.0 / 54.7 | 36.6 / 54.7 | 38.5 / 54.7 |
| 8704 x 6656 | 22.0 / 35.8 | 23.6 / 36.3 | 24.8 / 35.6 | 25.7 / 34.5 |
| 6656 x 19968 | 50.1 / 71.7 | 51.4 / 72.2 | 53.0 / 69.7 | 53.2 / 64.2 |
| NVFP4 W4A16, 34816 x 5120 | 64.1 / 66.8 | 65.1 / 67.3 | 68.7 / 68.1 | 79.8 / 71.2 |
| 17408 x 5120 | 31.8 / 34.0 | 31.9 / 34.6 | 33.9 / 35.2 | 42.4 / 36.7 |
| 5120 x 17408 | 31.4 / 34.2 | 33.6 / 34.6 | 34.7 / 35.3 | 43.1 / 36.2 |
| FP8 W8A16, 17408 x 5120 | 55.0 / 107.5 | 54.9 / 116.7 | 55.8 / 116.9 | 57.4 / 117.7 |
| BF16, 5120 x 6144 | 37.4 / 39.9 | 37.6 / 45.9 | 37.9 / 46.6 | 38.4 / 46.3 |
| INT4 (group 128), 34816 x 5120 | 71.5 / 61.0 | 75.0 / 65.3 | 78.9 / 123.3 | 105.3 / 253.9 |
| 17408 x 5120 | 35.7 / 31.9 | 37.2 / 34.1 | 38.5 / 61.5 | 51.8 / 129.1 |
| 5120 x 17408 | 35.3 / 31.4 | 38.1 / 39.3 | 43.2 / 56.0 | 63.1 / 129.6 |

The FP8 and FP4 MMAs multiply codes as they are stored, so the weights' read is the whole cost up to 16 rows. The BF16
MMA reads weights decoded to 16 bits: 4-bit ones take twice the MMAs of FP8 ones a byte read, and from 8 rows on they
are the cost. INT4's values take two MMAs each, which makes calls of 1 to 4 rows up to 17% slower than the library and
those from 8 rows on 1.3 to 2.5 times as fast; decode-gemv's CUDA-core GEMV takes the first ([its
README](../decode-gemv/README.md)).

### Prompt rows

| Matrix, `mm_prompt` | 2,048 / 8,192 rows, us | The library's speed |
| --- | --- | --- |
| NVFP4 W4A16, 34816 x 5120 | 4,060 / 16,731 | flashinfer 3,657 / 14,489 |
| NVFP4 W4A4 on the FP4 MMA, 34816 x 5120 | 886 / 3,520 | cuBLASLt's NVFP4 GEMM 722 / 3,028 |
| NVFP4 W4A4 on the FP4 MMA, 5120 x 17408 | 458 / 1,860 | 362 / 1,467 |
| FP8 W8A16, 17408 x 5120 | 1,925 / 7,843 | cuBLAS on the widened values 1,711 / 7,106 |
| FP8 W8A8, 248320 x 2560 head | 14,000 / 56,800 | 0.83 / 0.85x of cuBLAS |
| BF16, 5120 x 6144 | 781 / 3,184 | 0.83 / 0.80x of cuBLAS |
| MXFP8, 2560 x 6144 | 394 / 1,592 | 0.79x of cuBLAS |

Narrow matrices gain most from PK: FP8 W8A8 336 x 10240 at 16 / 512 / 2,048 rows takes 26 / 64 / 211 us (cuBLAS on the
widened values 13 / 32 / 97), NVFP4 W4A4 324 x 10240 at 16 / 512 rows 19 / 53 us (flashinfer's W4A16 15 / 144).

**What did not make the prompt tile faster**: two CTAs a multiprocessor (0.76-1.04x, also with a register plan that does
not spill), PF 0 with one row group (0.93-0.97x on BF16), 32 activation rows a CTA (0.77-0.95x) and 16 warps a CTA
(0.86-0.94x): the two-group tile's reuse of a staged fragment is worth more than the occupancy. On the FP4 prompt tile,
all totals in registers spill, and cp.async staging by every warp reaches 0.4 of cuBLASLt.

**What did not make the row tile faster**: more weights loaded before the wait (each step a warp holds takes registers
from the warps that run beside it), a step's weights loaded as soon as the last one's are decoded (up to 30% slower),
activation rows loaded ahead of their MMAs or staged in shared memory behind barriers, the prefetch instruction, another
storage order of the weights, and letting the next launch in before the products end (1 to 6% slower: the next product's
reads then compete with this one's).

### Yardsticks

kernel.json `yardstick`, the sweep's library_us:

| Structure, weights | Library |
| --- | --- |
| INT4 | torch's W4A16 INT4 group GEMM (torch._weight_int4pack_mm) on the same codes repacked once |
| decode-tile and prompt-tile, NVFP4 | flashinfer's mm_bf16_fp4 (W4A16, backend cute-dsl-native) on the stored codes, the per-row inverse scale left out |
| decode-tile and prompt-tile, BF16 | cuBLAS (torch.matmul) on the same matrix |
| decode-tile and prompt-tile, FP8 | cuBLAS on the values times their row scales widened to BF16 once (no library takes FP8 weights against BF16 activations; twice the weight bytes) |
| fp8-tile | cuBLASLt's FP8 GEMM (torch._scaled_mm, one scale an operand) on the same weight bytes, the activations quantized once outside its timed call (the tile's time includes its own) |
| fp4-tile | cuBLASLt's block-scaled NVFP4 GEMM (torch._scaled_mm) on the same weight bytes, the activations quantized once outside its timed call (the tile's time includes its own) |

The sweep times a call at a cold L2 between two events, whose clock steps by about 2 us on this GPU, and flashinfer
there with its untuned default tactic, about twice its graph time: compare graph times.

## Build, test, tune

```sh
crit kernels build mma-rows                                      # for this GPU, its rules or its shipped tuning
crit kernels build mma-rows --arch 80 --arch 86 --arch 89 --arch 90a --arch 100a --arch 120a   # build check
python -m pytest kernels/techniques/projections/mma-rows/tests -q
crit kernels sweep mma-rows --model CHECKPOINT --out TUNING_DIR      # or --shapes FILE, --structure decode-tile
```

The sweep's benches (bench.py) take the checkpoint's NVFP4, FP8, BF16 and INT4 matrices (key: the weights' code, N, K),
call the kernel with `order_splits`' splits, and check every configuration against an FP64 reference of the stored
values (the FP4 and FP8 MMAs' against the quantized activations' values) and for row invariance before timing it.
Plugins load the kernel with `crit_plugins.kernels.load_kernel("mma-rows", ...)`, built with the engine's tuning
(`CRIT_KERNEL_TUNING`), the GPU's shipped one, or the rules.

The tests load it with `crit_kernels.build.load("mma-rows")`:

| File | Checks |
| --- | --- |
| `tests/test_mma_rows.py` | The FP64 bounds for every format, activation quantization and output type, every row count 1 to 64 alone and batched bit for bit, which calls the prompt tile runs, the quantizers' bits against the torch quantizers they follow and their quotient at every value (`quotient_tests.cu`), rows the tile or a caller quantized, the FP4 and FP8 MMAs where they run, builds with other knobs bit for bit, graph capture |
| `tests/test_epilogues.py` | `silu_gates` and `stream_sum` in the product's launch bit for bit the separate kernels', for every format, row count and tile, with and without programmatic launch and in a captured graph; the two functions at every BF16 value |
| `tests/test_glu.py` | glu against the two projections and `silu_mul` |
| `tests/test_int4_zp.py` | INT4 with zero points: the exact values and the rows' bits at several shapes and groups, both prompt row groups, capture |
| `tests/test_prompt_tile.py` | `mm_prompt` against `mm_rows` bit for bit for every format, activation quantization and output type, chunks of 1 to 4,096 rows at the role shapes of two checkpoints, a tile's splits in several CTAs |
| `tests/test_bench_configurations.py` | The configurations the sweep builds |

The NVFP4 decode follows a crit-labs engine's tensor-core NVFP4 GEMV (Apache-2.0), generalized to every format, split
K and the quantized activations.
