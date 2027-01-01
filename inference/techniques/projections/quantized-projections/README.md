# Quantized projections: a checkpoint's stored matrices on crit's kernels

The projections slot's plugin for safetensors checkpoints. It loads BF16, FP8, MXFP8, NVFP4, AWQ and GPTQ matrices
as they are stored and multiplies them on crit's kernels, decode rows and prompt rows each on the kernel that suits
them ([the plugin on CUDA](#the-plugin-on-cuda)). Beside it stand the formats' reference codecs on the host: a small
integer codec with one FP32 scale per group, an E4M3FN/BF16 row codec with a double-accumulating oracle, and NVFP4.
Encoded model formats are interchangeable only when their exact word, scale and layout semantics match.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## When to use it

Use the plugin for the projections of a checkpoint in one of these formats (a GGUF file's go through
[gguf-projections](../gguf-projections/README.md)), and the codecs as a host oracle for an implementation of one of
them.

## The reference codecs

### Grouped integers

For an `R x W` matrix and group width `G` (`W % G == 0`), per row group:

```text
L = 2^(bits-1) - 1                       bits is 4 or 8
s = round_to_FP32(max(abs(group)) / L)    an all-zero group uses s = 1
q_i = clamp(round_ties_to_even(w_i / s), -L, L)
reconstructed_w_i = signed(q_i) * s
```

Codes derive from the represented FP32 scale. Scales that cannot be positive finite
FP32 are rejected, and externally built `QuantizedRows` must already hold represented
FP32 values (use `represented_scale(value)` to round one). The encoder uses `[-7, 7]`
or `[-127, 127]`; the decoder accepts the full signed code space. Rows are flattened
row-major; 8-bit codes take one byte, 4-bit codes put even elements in the low nibble
and odd in the high. Only the last byte of the matrix may be padded. The scale index
of flattened element `i` is `i // G`. The host projection computes
`y_r = sum_c reconstructed_w[r,c] * activation[c]` without activation quantization.

### FP8 rows

`RowWeights` hold `K` E4M3FN code bytes and one BF16 multiplier per row;
the weight is `decode(code) * decode_bf16(scale)`. Codes `0x7f` and `0xff` (NaN) are
invalid; scales are nonnegative finite BF16, not negative zero, and a zero scale
requires only signed-zero codes. `fp8::quantize` rounds `maxabs/448` to BF16, then
rounds codes to nearest-even E4M3FN with finite saturation (all-zero rows get zero
scales; an underflowed nonzero scale becomes BF16 word `0x0001`).

### NVFP4

A value decodes as `e2m1(code) * e4m3(block_scale) / global_scale`: E2M1
codes, one E4M3FN scale per 16 row values and one FP32 divisor per tensor. Byte `i`
holds code `2i` in the low nibble and `2i+1` in the high ("adjacent"). Other layouts
(interleaved half-blocks, for example) have identical byte counts and must be converted
explicitly. Quantization uses `global = 6 * 448 / amax(tensor)`, block scale
`e4m3(amax(block) * global / 6)` and codes `e2m1(x * global / scale)`, ties to even,
saturating at 6 and 448; this is the codec's rule, not a claim of bit equality with any
producer. The projection decodes each 16-value block once per row and reuses it for
every token, so decode cost is per weight, not per weight and token.

`four_over_six` (an option of `quantize`) also tries the block scale `e4m3(amax(block) * global / 4)`, which maps the
block maximum to the E2M1 value 4 and so avoids the wide 4-to-6 step for values near it, and keeps whichever scale gives
the smaller squared block error (6 on a tie). The layout is unchanged, so every decoder reads it. On Gaussian weights it
lowers the relative weight error from 0.0951 to 0.0870, and on one small model (Qwen3-1.7B) the mean KL divergence by
14% to 40% on conversations and not at all on a long document: measure the model at hand before adopting it.

## Matched decode and prompt kernels

crit's honesty, request-history and prompt-cache gates compare a token's logits decoded, verified, prefilled and
replayed. A matched pair declares one per-output order that a decode kernel and a prompt GEMM both keep.

### FP8: MXFP8, 128 x 128 blocks, row scales

One order for E4M3 weights against E4M3 activations quantized per
group. Per 32-element block, the block's products are summed by one e4m3 `mma.sync` m16n8k32 with a zero accumulator,
weights the A operand and tokens the B operand, in a declared fragment order (thread q of a quad holds bytes 8q .. 8q
+ 7 of its row or token: 8q .. 8q + 3 in the first register of the pair, 8q + 4 .. 8q + 7 in the second). Then `lane
b % 16 = fma(block sum, weight scale * activation scale, lane)`, with the product rounded and blocks in order, the 16
lanes reduced by the halving tree ((i, i + 8), then (i, i + 4), (i, i + 2), (i, i + 1)), and times post. A kernel may
compute the lanes in any order, split them over warps and tile any number of rows and tokens. The activation quantizer
is declared as well: MXFP8's shared exponent 2^(floor(log2 amax) - 8), or amax / 448, then E4M3 by round to nearest
even with saturation. Its host twin is in [fp8_block.h](code/fp8_block.h), with E8M0 decoding and an FP64 projection
for error bounds; the order written out as device functions, and the kernels that keep it, are crit's
`fp8-block-rows` kernel.

`fp8_block_layout` chooses how an fp8:block matrix's codes are held: `plain` (the default) as stored, or `visit`, each
row's blocks of 32 stored in the kernel core's visit order, which the decode rows and the staged prompt GEMM read with
the same bits. On an RTX 5090 `visit` makes the staged GEMM 1.08-1.53x faster at 32 to 128 tokens and no faster from
512, and the decode rows slower (0.66-0.90x): it suits an engine that prefills short chunks and decodes little.

The order rests on one property of the tensor core: an output's block sum depends only on its own row and token, the
same way at every position of the tile. PTX does not specify the internal accumulation, so the kernel's own fixture
checks the property. The internal sum may differ between GPU architectures and has no CPU twin: check on the target and
keep FP8 projections on one GPU.

### 4-bit weights

[host-expert-arithmetic](../../experts/host-expert-arithmetic/README.md#integer-block-rows)'s integer block
rows are exact on any processor, so CPU rows, GPU decode rows and a GPU prompt GEMM share one order there too. The
operations a kernel for these formats must compute, and how to verify one against this entry's references, are in
[operations.json](operations.json).

## The plugin on CUDA

[device_matrices.py](code/device_matrices.py) loads each stored matrix, picks its kernels at load and says in the
engine's facts what it picked (`decode_kernels` and `prompt_kernels` by role, `prompt_arithmetic` by format). The
kernels are crit's, built for the engine's device with its tuning (`CRIT_KERNEL_TUNING`) or their default knobs. The
libraries' GEMMs (cuBLAS, cuBLASLt) serve where a crit kernel does not take a matrix, and as yardsticks. Every option is
described in [plugin.json](plugin.json).

### Which kernel runs what

With `gemv` and `prompt_gemm` left at `auto`, the matrix's arithmetic chooses the row of this table and the level the
engine's configuration asks of its prompt rows ([exactness](../../../../docs/PLUGINS.md#exactness)) the column. `WxAy`
is weights in x bits times activations in y bits.

| Matrix | Decode rows | Prompt rows, `repeatable` or nothing asked (`native`) | Prompt rows, `row-exact` (`pinned`) | Prompt rows, `exact` (`tile`) |
| --- | --- | --- | --- | --- |
| BF16 | mma-rows' tile | fixed-tile-gemm, K split | fixed-tile-gemm | mma-rows' prompt tile |
| FP8, W8A8 | mma-rows' FP8 MMA (from compute capability 8.9 on), else the tile; the tile for `exact` | fp8-block-rows' `gemm-native-channel` | the same, one configuration | the prompt tile |
| FP8, W8A16 (`fp8_activations: bf16`) | decode-gemv's dot GEMV; the tile for `exact` | decoded to BF16 for fixed-tile-gemm | decoded, fixed-tile-gemm | the prompt tile |
| FP8 in blocks (`fp8:block`) | fp8-block-rows' declared rows | its `gemm-native-blocks` | its `gemm-staged` | its `gemm-staged` |
| MXFP8, W8A8 (`mxfp8_activations: mxfp8`) | the tile on the quantized rows | the tile up to 64 rows, then fp8-block-rows' `gemm-native` | `gemm-native`, one configuration | the prompt tile |
| NVFP4, W4A4 | mma-rows' FP4 MMA (sm_120), else the tile | int-block-experts' `gemm-native` | the same, one configuration | mma-rows' FP4 prompt tile (sm_120), else the prompt tile |
| NVFP4, FP8 with pairs (`nvfp4_pair`, `fp8_pair`) | mma-rows' code tile (sm_120) | needs `prompt_gemm: tile` | needs `prompt_gemm: tile` | mma-rows' code prompt tile |
| NVFP4 or MXFP8 weight only (W4A16, W8A16) | the tile | the tile up to 64 rows, then decoded to BF16 for fixed-tile-gemm | decoded, fixed-tile-gemm | the prompt tile |
| AWQ, GPTQ (INT4, W4A16) | the tile | the prompt tile | the prompt tile | the prompt tile |

- `native`'s GEMMs are the fastest; a prompt row's bits may change with the prompt's length.
- `pinned`'s give a prompt row the same bits at every length, but not its decode row's (`fp8:block`'s and INT4's give
  both).
- `tile` gives every prompt row the bits of the same row decoded, which a strict engine's honesty gate compares.

Under `native`'s column a sweep report beside the engine's tuning has the last word: where it timed the library faster
than crit's GEMM at the matrix's shape on this device, `auto` takes the library's. An option set to one way is that way.
The plugin's `exactness()` states what the loaded matrices keep, and Core refuses an engine whose option keeps less than
its configuration asks.

**Without a kernel.** Where a kernel cannot be built here (no CUDA toolkit, an architecture it does not cover), a torch
fallback serves with the same contract, slower, and the facts say so under `kernels`.

**Short prompts.** A prompt chunk (a call with `prompt=True`) takes the prompt rows' path at every length: one no longer
than a decode call is padded past it with zero rows, dropped from the result, so its rows have the bits they have in a
longer prompt.

**Stacks.** Matrices stacked by rows (q/k/v, gate/up) keep one global scale per row.

### What decode rows and prompt rows multiply

A stored NVFP4 matrix multiplies NVFP4 activations (`activations: nvfp4`, W4A4) or 16-bit ones (`bf16`, W4A16, weight
only), an FP8 one E4M3 rows (`fp8_activations: fp8`, W8A8) or 16-bit ones (`bf16`, W8A16). Quantizing the activations to
4 bits moves every product by several percent, which a preserve-mode engine may not afford.

**Pairs** (`activations: nvfp4_pair`, `fp8_activations: fp8_pair`) lie between: each row is the sum of two quantized
rows, the second the first's error, both on the fast tensor cores
([mma-rows](../../../../kernels/techniques/projections/mma-rows/README.md#rows-as-pairs-of-quantized-rows)). They need
`prompt_gemm: tile`, `gemv: fp4`, `decode_activations: prompt` and the sm_120 family, and give prompts and decode the
same bits. A matrix the tiles do not take (K not a multiple of 128 for NVFP4, 64 for FP8) multiplies 16-bit rows. The
facts and a plan's `prompt_activations` call them `pair`. In a 27B hybrid, exact prompts of 32,768 tokens took 9.7 s
with pairs and 15.1 s with 16-bit rows, at a mean KL of 0.0216 and 0.0201 against the reference.

A call's `prompt` says which rows it multiplies, never its length: decode rows (decode steps, verify windows) or a
prompt chunk. A decode call takes as many rows as the matrix's kernel does (`call_rows(matrix)`, the fact
`projections:call-rows`): 64 on the tile, 16 on decode-gemv's CUDA-core GEMVs and for `fp8:block`, 8 on its Triton GEMV,
and never more than the option `decode_rows` (8 to 64). The facts' `row_invariance.rows` is the fewest of any matrix.

| `decode_activations` | Decode rows multiply | Off the prompt rows (27B widths, of the output's largest value) |
| --- | --- | --- |
| `prompt` (the default) | The prompt rows' activations, exact in BF16: E4M3 with a scale per row for FP8, e2m1 times an E4M3 scale per 16 for W4A4 | At most 1e-5 (FP8) and 7e-7 (W4A4): the summation order only |
| `bf16` | 16-bit activations by the stored values, whatever the prompt rows do | 2.5e-2 (FP8) and 8.8e-2 (W4A4), too much where prompts and decode must agree (cached prompts, histories) |

`decode_formats` sets it for FP8 or NVFP4 alone (`nvfp4=prompt,fp8=bf16`). BF16 and weight-only matrices multiply
16-bit decode rows either way, every product exact in FP32. Without `decode-gemv`, FP8 and W4A4 decode rows under
`prompt` go to cuBLASLt one row per call (`decode_paths`: `cublaslt`), since its scaled GEMM picks its kernel by the row
count.

### MXFP8

Format `mxfp8` loads E4M3 weights with one E8M0 exponent per 32 inputs as modelopt stores them (`weight` [out][in],
`scale` [out][in / 32] bytes). `mxfp8_activations` chooses what they multiply:

- `mxfp8` (W8A8): the checkpoint's own activations, each 32 inputs of a row in E4M3 under the shared power of two
  2^(floor(log2 amax) - 8), from fp8-block-rows' quantizer or its torch twin with the same bits;
- `bf16`: 16-bit rows, prompt rows on the exact values decoded to BF16;
- `auto` (the default): `mxfp8` in quality mode `speed`, `bf16` in `preserve` and where no mode is stated.

### AWQ and GPTQ: INT4 with a zero point a group

Formats `awq` (`qweight` int32 [in][out / 8] in AWQ's nibble order 0, 2, 4, 6, 1, 3, 5, 7, `qzeros` [in / group][out /
8] alike, FP16 `scales` [in / group][out]) and `gptq` (`qweight` [in / 8][out], `qzeros` in sequence with zero = stored
+ `zero_offset`, 1 by default for checkpoints that store zero - 1, 0 for those that store the zero; `g_idx` for act
order) load into crit's INT4 rows: unsigned codes [out][in / 2], FP16 scales and uint8 zero points [out][in / group], a
value (code - zero) * scale. The repacking (`decode-gemv`'s `repack_awq` and `repack_gptq`) is exact. They multiply
16-bit activations (W4A16). GPTQ's act order sorts the inputs by group at load, and every call multiplies x[:, perm].
The group is a multiple of 32 for the kernels; the torch fallback takes any.

Measured on an RTX 5090, us a call:

| Matrix (N x K) | Decode tile at 1 / 4 / 8 / 16 rows | INT4 GEMV at 1 / 4 / 8 / 16 rows | Prompt tile at 128 / 512 / 2,048 rows |
| --- | --- | --- | --- |
| 10240 x 5120 | 21.6 / 23.7 / 26.1 / 36.3 | 20.8 / 23.3 / 30.5 / 57.2 | 152 / 631 / 2,575 |
| 5120 x 17408 | 37.6 / 41.5 / 45.9 / 65.3 | 32.9 / 38.6 / 56.8 / 96.9 | 310 / 1,073 / 4,343 |
| 34816 x 5120 | 79.6 / 83.7 / 89.6 / 116.3 | 62.6 / 75.8 / 111.2 / 200.9 | 607 / 1,951 / 7,927 |

The GEMV is faster at 1 to 4 rows, the tile from 8: `gemv: crossover` with both sweeps' reports takes each. The times
are of a captured graph over matrices that leave the L2.

### Decode rows

`gemv` chooses the kernel. Each keeps a row's bits alone and batched in any call the matrix takes, but each sums in its
own order, so a matrix uses one (`crossover` aside):

| `gemv` | Decode rows run |
| --- | --- |
| `auto` (the default) | Per matrix, the kernel that measures fastest for its arithmetic: the dot GEMV for FP8's 16-bit rows (W8A16), the FP4 MMA for W4A4 rows on the sm_120 family (K a multiple of 128), the FP8 MMA for W8A8 rows from compute capability 8.9 on, the tile for every other |
| `mma` | `mma-rows`' tile in BF16 for every matrix |
| `fp4` | As `auto` without the dot GEMV |
| `crossover` | `decode-gemv`'s CUDA-core GEMV up to the matrix's crossover, the tile past it |
| `native`, `triton` | `decode-gemv`'s CUDA-core GEMVs, or its Triton one, whose cost grows with the rows past a few |

- **The tile** (`mma-rows`) takes 1 to 64 rows of any format: the weights are the A operand of a BF16 MMA, every value
  exact, FP32 sums, and a sum's order fixed by the matrix (`matrix.splits`), never by the rows. K is a multiple of 32.
  A call of more than 16 rows runs on its prompt tile where that is faster, with the same bits.
- **The dot GEMV** (`decode-gemv`) is a Triton program of 16 rows by a block of the matrix on tensor cores. Its cost
  hardly grows with the rows, where the tile's does past 8 (an RTX 5090's 27B `out` 5,120 x 6,144: 22 us at 1 to 16 rows
  against 19 to 25), and it takes hooks the tile does not ([fused calls](#fused-calls)). K is a multiple of 128.
- **The FP4 and FP8 MMAs** (`mma-rows`) quantize the activations as the prompt rows' are and multiply codes by codes,
  so a decoded token and the same token in a prompt take the same arithmetic in another order.
- **`crossover`** reads the split from the two kernels' sweep reports beside the engine's tuning: the largest row count
  at which the GEMV is no slower at every count both timed. Without both reports at the shape, or for decode rows on
  quantized activations, it is 0. A row keeps its bits below it and above it, not across. Decode calls hold up to 8
  rows, so a crossover below that makes the decode rows `repeatable`, and an engine that asks more of them keeps the
  tile for every row. It suits single-sequence decoding without verify windows, and `prompt_gemm: tile` refuses it.
  `decode_crossover` names it per role.

**Short prompts on the tile.** `tile_rows: auto` (the default) also sends weight-only prompts of up to 64 rows through
the tile, whose own path would decode the whole matrix for a GEMM (a fifth of the time for a 23-token prompt of a 27B
model), and keeps W4A4, W8A8 and BF16 prompts on their GEMMs. A number sends every matrix's prompts that far.

### Rows that arrive quantized

A W8A8 matrix on mma-rows' tiles quantizes each call's rows first. Rows that carry their FP8 form
(`crit_plugins.quantized`: the kernel that made them wrote it in its own launch,
[fused-norms](../../norms/fused-norms/README.md)) go to the tiles as they are, with the same bits.
`activation_form(matrix, rows, prompt)` tells the step program which form a call reads (`"fp8_codes"` on the FP8 MMA and
the native prompt GEMM, `"fp8_rows"` on the BF16 tile, or None for one that takes the rows as they are), so the norm is
asked only for a form the product will read.

A decode call may quantize plain rows inside the product's own launch, as it does up to 32,768 values a call
([mma-rows' READS](../../../../kernels/techniques/projections/mma-rows/README.md#rows-the-tile-quantizes-itself)).
`prepass(matrix, rows, prompt)` is false for such a call: there is no launch for the norm to save, so the step program
hands it plain rows.

### Prompt rows

`prompt_gemm` chooses the GEMM; `activations` and `prompt` (weight-only NVFP4's prompt arithmetic: `bf16`, `fp8`,
`fp16_acc`, `nvfp4`) choose what it multiplies. A model plugin may pass each matrix's role (`load(tensors, format, role)`), and
`prompt_roles` gives the roles it names their own arithmetic (`prompt: fp16_acc` with `prompt_roles: gate_up=fp8`).

A weight-only NVFP4 matrix's prompt rows in `fp8` multiply its FP8 rows, decoded at every call, a chunk at a time, and
that costs prompts most of what FP8 activations give them. With `prompt_copy` each target matrix keeps those rows on the
device beside its codes, as an FP8 matrix of its own, and its prompt rows run that matrix's GEMM (the values are the
same). Decode steps read the codes alone. It takes a byte a value more (`prompt_copies` in the facts, priced by
`held_bytes`), so it is for a model whose matrices fit the device twice.

With `prompt: nvfp4` they multiply the codes themselves with NVFP4 activation rows, W4A4 for a matrix whose checkpoint
gives no input scale: `mma-rows` quantizes each row under a scale of its own (6 x 448 over its largest value), and
`int-block-experts`' GEMM multiplies the row's products by it. Nothing is decoded or copied but the block scales. The
facts then say `stored` of NVFP4's prompt activations, which is what the configuration asks. Its activations are the
coarsest, so measure the drift (`crit run ablate --quality`).

#### `native`

crit's own GEMMs, accumulated in the tensor cores: `fp8-block-rows`' `gemm-native-channel` for W8A8 (the row and column
scales in its epilogue) and for weight-only NVFP4 prompts in `fp8`, its block-scaled `gemm-native` for MXFP8 with MXFP8
activations (sm_120a, K a multiple of 128), `int-block-experts`' `gemm-native` for W4A4, and `fixed-tile-gemm`'s split-K
`mm_split` for BF16 matrices and chunks decoded to BF16. They are not row invariant, which the slot contract allows for
prompt rows, and the facts say so (`row_invariance` `prompt_rows` false). Each stays within FP32 accumulation of the
FP64 product of the same quantized activations (2e-6 of the products' magnitude for FP8 rows and W4A4, 1e-5 for
block-scaled MXFP8). Weight-only NVFP4 prompts in `fp16_acc`, and a matrix whose crit kernel is not here, take the
libraries' GEMM.

Measured on an RTX 5090, crit's GEMM against the library's (above 1 crit's is faster), at Qwen3.8-27B's stacked shapes:

| Prompt arithmetic | Kernel | Against | Tuned | Default knobs |
| --- | --- | --- | --- | --- |
| W8A8, 128-8,192 rows | fp8-block-rows `gemm-native-channel` | cuBLASLt's rowwise FP8 GEMM | 1.04-1.50x | 0.96-1.34x |
| MXFP8 W8A8, 128-2,048 rows | fp8-block-rows `gemm-native` | the 16-bit path on the MXFP8 values | | 3.9-33x |
| W4A4, 34816 x 5120, 128-8,192 rows | int-block-experts `gemm-native` | cuBLASLt's block-scaled NVFP4 GEMM | 0.93-0.96x | 0.90-0.96x |
| W4A4, 5120 x 17408, 128 rows | the same | the same | 1.14x | 1.04x |
| W4A4, 5120 x 17408, 512-8,192 rows | the same | the same | 0.89-0.93x | 0.87-0.92x |
| BF16, 16-128 rows | fixed-tile-gemm `mm_split` | cuBLAS | | 1.0-1.14x, one shape 0.80x |
| BF16, past 256 rows | the same | the same | | 0.84-1.00x |

#### `pinned`

cuBLASLt picks a GEMM's algorithm by the row count, and its algorithms split a row's sum differently, so under
`provider` a prompt row computes other bits when the prompt is longer, is cut into other chunks or is padded: a prefix
scores its tokens differently from the whole prompt, by tenths of a nat on a W4A4 engine. `pinned` runs every format's
prompt GEMMs on crit's kernels in one configuration a matrix shape: the quantized ones on `native`'s GEMMs with their
default knobs (`fp8-block-rows:untuned` and `int-block-experts:untuned` in the facts), launched as for 8,192 rows
whatever the call's count, the 16-bit ones on `fixed-tile-gemm`. A row's sums then depend on its own activations and the
matrix only. An `fp8:block` matrix takes `fp8-block-rows`' `gemm-staged`, whose rows keep their bits at every length:
`gemm-native-blocks` states no more than `repeatable`. Where crit's GEMM for a matrix is not here, its prompt rows go
one a call through the library (correct, much slower).

#### `tile`

Every prompt row runs on `mma-rows`' prompt tile (or its FP4 one for matrices on the FP4 MMA): the decode kernel's MMA,
its splits of K and its order, on the activations the decode rows take, while each decoded weight serves 64 rows a CTA
as in a GEMM. Every prompt row's output then has the bits the same row gets as a decode row, at any prompt length, in
any chunk, padded bucket or shared pass (`row_invariance` `prompt_exact` true). It needs `gemv: mma` or `fp4`, and
weight-only NVFP4 prompts in `bf16`. A matrix the decode tile does not take multiplies its prompt rows through the
library, and the facts say `prompt_exact` false. The FP4 prompt tile runs at 760 to 830 TFLOPS from 512 rows on an RTX
5090 (a 27B's gate/up and down), 4 to 5 times the BF16 prompt tile's rate and about 0.8 of cuBLASLt's NVFP4 GEMM
([mma-rows](../../../../kernels/techniques/projections/mma-rows/README.md)).

#### The libraries' GEMMs

`provider` sends every prompt call through cuBLAS or cuBLASLt, `mma-rows`' quantizers before it. `fixed_tiles` keeps a
prompt row's bits for BF16, MXFP8 and weight-only matrices with BF16 prompts. `pinned_cublaslt`, the yardstick of
`pinned`, pins each GEMM shape and format through `pinned-gemm` to one split-K-free cuBLASLt algorithm, chosen without
timing so every process makes the same choice. On an RTX 5090 a pinned NVFP4 GEMM is as fast as torch's past 64 rows;
FP8 rows cost about a third more at 8,192 rows, and small-N BF16 GEMMs at 17-64 rows are slower (a 96 x 5,120 matrix 42
against 18 us).

Prompt rows that decode a matrix (weight-only, W8A16, MXFP8 on 16-bit rows) decode it a chunk of rows at a time, at most
64 MiB of values, into one workspace every matrix on the device shares. The workspaces are declared by `memory()`, and
each is made only when a matrix's load first runs a path that uses it.

### Captured rounds

The plugin provides `rounds:projections` and `prompts:projections`: every decode and prompt path is device work on
buffers sized at load, without a host synchronization. Each matrix runs every path once at load on zero activations, at
every decode count and over a ladder of prompt counts up to 2,048, so no request meets a first use (a Triton compile,
cuBLAS picking a kernel, a CUDA module's first launch). A Triton kernel's first call inside a capture raises and says
so.

### Fused calls

The plugin provides `projections:fused` ([fused calls](../../../../docs/PLUGINS.md#fused-calls)): decode rows take an
epilogue in the product's own launch, with fused-norms' bits, on mma-rows' tiles (every format) and on decode-gemv's
dot GEMV (FP8 matrices).

| Hook | What it finishes | Tiles | Dot GEMV |
| --- | --- | --- | --- |
| `silu_gates` | A low-rank mix's activation and gates | yes | yes |
| `("stream_sum", streams)` | A mix's gated sum of its streams | 2 or 4 | 2, 4 or 8 |
| `act_mul` | A gate\|up stack's gated product (`silu_mul` or `gelu_mul` of its halves) | no | yes |
| `softplus_decay` | A gated delta layer's b\|a stack: the decay and beta, FP32 | no | yes |

`fuses(matrix, hook, rows, prompt)` says which calls; prompt rows and the other paths do the work apart. A
Qwen4-35B-A3B decode step has 162 fewer launches with the tiles' two hooks, about 0.5 us each on an RTX 5090. A
gated-product prologue before a down projection is not offered: it measures 2 to 4 times the plain GEMV's time at decode
shapes.
Option `fusion: off` turns the hooks off for an ablation, with the same bits.

### Re-encoding at load

Three kinds of 16-bit matrix, and FP8 ones by name, may be held in fewer bits, by one FP64 encoder at load: `fp8` is E4M3 with one FP32 scale
a row, `nvfp4` E2M1 codes with an E4M3 scale per 16 values and one FP32 global scale, code for code this entry's
`quantize_row`, and weight only, since no calibrated activation scale exists for it.

| Matrix | Set by | `auto` in `speed` | `auto` in `preserve`, or no mode |
| --- | --- | --- | --- |
| Draft-only (an MTP layer, a draft head) | The model plugin: `load(tensors, format, role, encode=...)`, also from FP8 to `nvfp4` | | |
| The output head (role `head`) | Option `head`: `stored`, `fp8`, `nvfp4`, `auto` | `nvfp4` with exactness `relaxed`, else `fp8`; `fp8` too where the configuration asks `stored` prompt activations of NVFP4 | `stored` |
| Every other 16-bit target matrix | Option `trunk`: the same values | `fp8` | `stored` |
| Target matrices stored in FP8 | Option `fp8_nvfp4`: their roles, or `all` (not the head, nor `trunk_keep`'s) | none | none |

- **Draft-only** encoding is outside the run's weights rule, since the stored target verifies every draft. An MTP layer
  and head of a 27B model move about 0.95 GB a draft step as NVFP4 instead of 1.7 GB as FP8.
- **The head and the trunk** compute every published token, so their re-encoding is part of the `speed` mode's starting
  arithmetic ([precision](../../../../docs/PLUGINS.md#precision)), a measured precision change in `preserve`, and
  `stored` in a run whose `weights_policy` is `as_stored`. A 27B's head moves about 1.3 GB a step in FP8 instead of 2.5
  GB in BF16, and a W8A8 prompt row multiplies at twice the BF16 rate on a device with FP8 tensor cores. `auto` keeps
  the trunk in FP8 because weight-only NVFP4 takes longer there (Qwen4-35B-A3B: decode about 4 %, prefill 16 %).
- **`fp8_nvfp4`** re-encodes stored FP8 matrices to NVFP4: a decode step reads 44 % less of them, and with `prompt:
  nvfp4` their prompt rows run on the FP4 GEMM. It is a second rounding of the target's weights and never on by itself:
  measure the drift role by role. On Qwen3.8-27B NVFP4 (RTX 5090) all of them made a drafting round 17.7 ms -> 15.6 and
  a 1,024-token prompt 106 ms -> 84, with a prompt p99 KLD of 5.7 on one text; the last MLPs, the linear attention's
  output and the head alone took 16.9 ms and 98 ms, with that text's p99 where it was (3.1 against 3.3). Prompt rows in
  FP8 did not lower the drift: it is the weights'.
- **`trunk_keep`** names the roles that stay as stored (default `router,shared_gate,index_qk`: small matrices whose
  outputs pick an expert or a key, where a 3-bit mantissa turns near-ties into other choices).
- **Shapes.** FP8 rows that are no multiple of 16 are padded with zero rows (`row_padding`); a matrix whose columns are
  no multiple of 16 stays as stored. `encoding_problem(encode, rows, columns)` says so before a load.
- **Memory.** The 16-bit copy goes back to the device at the plugin's next call after the model plugin dropped it
  (`release_dropped`), so an expert cache can use the bytes. A device plan made before the load prices a matrix at
  `held_bytes(format, rows, columns, stored, role)`.
- **Facts.** `draft_encoding`, `head_encoding`, `trunk_encoding` and `fp8_encoding` record the stored and encoded format, bytes before
  and after and what chose it; `ROLE:kept` and `trunk_kept` what stayed as stored, and why.

A weight-only NVFP4 matrix, re-encoded or stored without an `input_scale` beside W4A4 ones (ModelOpt's `W4A16_NVFP4`
group under `MIXED_PRECISION`), multiplies 16-bit decode rows through the NVFP4 GEMV and runs its prompt rows in
`prompt`'s arithmetic (`auto`: what the configuration's prompt activations ask of NVFP4, else `bf16`). The facts'
`prompt_activations` name such roles apart: `nvfp4_by_role` for re-encoded ones beside a checkpoint's W4A4 matrices
where they multiply other activations than those (or, stored in FP8, than FP8 ones),
`nvfp4_weight_only` for stored ones.

## What the code supplies

| File | Supplies |
| --- | --- |
| [implementation.py](code/implementation.py) | `QuantizedRows`, `quantize`, `dequantize`, `project` (optional `backend=` hook) |
| [row_fp8.h](code/row_fp8.h) | BF16/E4M3FN conversion, row validation, double-accumulating oracle |
| [nvfp4.py](code/nvfp4.py), [nvfp4.h](code/nvfp4.h) | NVFP4 codec; FP64 oracle in Python, fixed-order FP32 in C++ |
| [fp8_block.h](code/fp8_block.h) | The matched FP8 order's host twin: `quantize_group`, `e8m0`, `project_fp64` |
| [device_matrices.py](code/device_matrices.py) | The device form: every stored format's load, its choice of kernels, the libraries' GEMMs, `reencode` |
| [device_nvfp4.py](code/device_nvfp4.py) | W4A16 decode rows, decoders and the fixed-tile GEMM through crit's kernels, torch fallbacks |

## What the engine supplies

Treat code bytes, represented scales, geometry and codec version as one immutable
representation, and allocate weights and workspace through crit resource services,
retained through completion. A `backend(weights, activation)` must consume that exact
layout and return one value per row; the reference returns its result unchecked. A
native kernel can decode groups while accumulating; if it also quantizes activations,
it must define their blocks, scales and rounding.

## Worked example

Run from `code/`. An odd number of 4-bit elements leaves one padded nibble.

```python
from implementation import quantize, dequantize, project

weights = quantize([[-7.0, 7.0, 0.0]], group=3, bits=4)
assert weights.codes == bytes([0x79, 0x00])
assert weights.scales == (1.0,)
assert dequantize(weights) == ((-7.0, 7.0, 0.0),)
assert project(weights, (1.0, 2.0, 3.0)) == (7.0,)
try:
    project(weights, (1.0,))
except ValueError:
    pass
else:
    raise AssertionError("activation geometry mismatch was admitted")
```

## Adapting it

Changing a codebook, group structure, scale precision, zero point or packing order
creates a different codec; do not relabel those bytes as this one. Changing reduction
order or activation encoding changes the arithmetic and must be verified on its own.
Group width, tiling, placement and fusion are engine choices.
[Artifact loading](../../memory/artifact-loading/README.md) provides the exact encoded bytes and
[expert offloading](../../experts/expert-offload/README.md) chooses their source;
neither may silently change the representation or apply a routing weight twice. A fused
normalization and projection must make intermediate rounding explicit.

**Calibrated activations (W4A4 prompts).** ModelOpt NVFP4 checkpoints carry a static `input_scale` per linear layer. For
prompt GEMMs, quantizing activations to NVFP4 with that global scale (`gs = 1 / input_scale`; per 16 values a UE4M3
scale `e4m3(amax / 6 * gs)` and E2M1 codes, round to nearest even, saturating) runs both operands on block-scaled FP4
tensor cores. Quantize each row on its own so a token's result never depends on the other tokens of a chunk, and check
that the scale really is shared before folding it into one quantization per layer. Grouped block-scaled GEMMs reach
their rate only with enough rows per expert (on an RTX 5090, 260 TFLOPS at about 90 rows per expert and 720-940 at
352-1,408), so measure that before choosing the prompt chunk size, and keep weight-only GEMVs for decode. FlashInfer's
FP4 quantization writes the codes and scales in the swizzled layout cuBLASLt's NVFP4 GEMM reads (16-element vector
scales, tiled, not row-major); check them against this entry's codec on a few rows before trusting the layout. Check the
prompt's drift against the reference, since activations are quantized too.

## Validation

Storage is `ceil(R * W * bits / 8) + 4 * R * W / G` bytes with FP32 scales; smaller
groups trade scale traffic for accuracy. The Python fallback dequantizes the whole
matrix, so it is a formula oracle, not a fast path. Malformed extents, incomplete
groups, nonfinite values and unrepresentable scales are rejected; finite inputs can
still overflow an accumulation.

The [NVFP4 fixture](../../../../tests/inference/nvfp4_tests.cpp) checks every E2M1 and finite
E4M3 code, ties, saturation, zero blocks, an error bound and batched projection against
an FP64 dot. [Host fixtures](../../../../tests/test_techniques.py) cover nibble decoding, odd
extents, zero groups, invalid representations and hook dispatch.
None of these qualify a converted model or establish a speedup.

The device form's tests ([tests/test_device.py](tests/test_device.py)) check row invariance bit for bit on every path,
with crit's kernels and on the torch fallbacks, the fallback decoders against the kernel's bits, CUDA graph capture, and
re-encoding against nvfp4.py code for code. The matched FP8 order's device fixture lives with its kernels
(`fp8-block-rows`).
