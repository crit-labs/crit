# row-ops

The row operations between a model technique's matrix products, one Triton kernel a call (two where a reduction spans
programs), for any model plugin whose techniques run them: each head vector shortened to an L2 length (times a learned
scale and a per-token factor), a row's few values times a small matrix (a bias a token computes for the positions behind
it), an attention's rows times a sink factor and a sigmoid output gate, scaled adds (a convolution joined to its input),
a token's hashed n-grams as table rows and a value row gated by the signed square root of each residual stream's dot
product with a key (hashed n-gram rows), softmax attention of learned queries over a token's normed summary rows (a
residual that attends over depth), gated joins of a row and a message row with their low-rank gates inside, attention of
a few queries over a span of a row's cached positions without a causal mask, and a grouped causal convolution over a
row's block of positions whose taps are a base kernel plus values the row computes (a block drafter's dynamic
convolution), the computed taps of a causal convolution joined to the token's row, a gated recurrent step over a table's
row and a softly capped sum (a block drafter's recurrent head).

**Who calls it.** A model technique asks the model for it (`model.kernel("row-ops")`, declared by the models core's
plugin.json) and falls back to its own torch form where it does not load (no CUDA or Triton, crit's kernels package
not installed). The operations, with their FP64 references, are the techniques' (`operations.json` of
[relative-attention](../../../../models/techniques/mixers/relative-attention/README.md),
[ngram-rows](../../../../models/techniques/inputs/ngram-rows/README.md),
[block-attention](../../../../models/techniques/residuals/block-attention/README.md),
[block-drafter](../../../../models/techniques/drafters/block-drafter/README.md) and
[dflash-drafter](../../../../models/techniques/drafters/dflash-drafter/README.md)); `crit_kernels.contracts` holds the
tolerances. No function names a model: a call gives the shapes.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## Applicability

| | |
| --- | --- |
| Functions | `head_clip`, `small_product`, `sink_gate`, `scaled_add`, `ngram_hash`, `root_gate`, `summary_mix`, `pair_norm`, `gated_join`, `low_rank_gates`, `span_attention`, `dynamic_conv`, `tap_join`, `gated_step`, `capped_add`; signatures and semantics in the package docstring |
| Dtypes | FP32, BF16 or FP16 inputs as each function states; FP32 inside; the roundings each operation names |
| GPUs | NVIDIA GPUs Triton compiles for (sm_80 and newer) |
| Determinism | same bits on a repeat; a row's bits independent of the rows beside it and of the row count; CUDA graph replay equal to eager calls (`tests/test_row_ops.py`) |
| Capture | no host synchronization, every allocation from torch's caching allocator; a shape's first call compiles |

## Knobs

The launch constants are knobs (`kernel.json`), read per call shape from the build's tuning (`_crit_tuning.py`: a
sweep's table, or the defaults). A structure whose programs reduce looks its knobs up by
its shape key alone and marks the ones that set a summation order (`"order": true`), so a row keeps its bits at every
row count; the elementwise structures may pick their speed knobs by row count.

| Structure | Functions | Key | Knobs (default) |
| --- | --- | --- | --- |
| head-clip | `head_clip` | D | WARPS (4, order) |
| small-product | `small_product` | R, E | BLOCK (256), WARPS (4) |
| sink-gate | `sink_gate` | D | WARPS (4) |
| scaled-add | `scaled_add` | | BLOCK (1024), WARPS (4) |
| ngram-hash | `ngram_hash` | SIZE, PER | WARPS (1) |
| root-gate | `root_gate` | H | WARPS (4) |
| summary-mix | `summary_mix` | H | CHUNK (256, order), WARPS (4, order) |
| pair-norm | `pair_norm` | H | BLOCK (1024, order), WARPS (4, order) |
| gated-join | `gated_join` | H | BLOCK (1024), WARPS (4) |
| low-rank-gates | `low_rank_gates` | H, R | BR (8), BK (256, order), BH (64), WARPS (4, order) |
| span-attention | `span_attention` | G, D | CHUNK (512, order), BN (64, order), WARPS (4, order) |
| dynamic-conv | `dynamic_conv` | H | BLOCK (1024), WARPS (4) |
| tap-join | `tap_join` | C | BLOCK (1024), WARPS (4) |
| gated-step | `gated_step` | R | BR (8), BK (128, order), WARPS (4, order) |
| capped-add | `capped_add` | | BLOCK (1024), WARPS (4) |

`crit kernels sweep row-ops --model MODEL` tunes them for a model on this GPU: the benches (`bench.py`) find the
model's widths in its config's standard keys (hidden width, heads, head width) and in the shapes of its tensors (the
small matrices a row multiplies, the low-rank gates' [rank][2 hidden] matrices), never in a tensor's or a key's name,
and skip a structure whose shapes the model does not have. The yardstick of each structure is the torch chain its
technique falls back to.

## Numerics

Against the FP64 references (`crit_kernels.contracts`): FP32 arithmetic plus one rounding of a 16-bit output for the
clips, small products, sink gates, scaled adds and tap joins; the technique's own rows bit for bit for the n-gram hash (integer
arithmetic); 1e-3 and FP32 arithmetic plus one 16-bit rounding for the root gate (its dot product's FP32 sum through the
square root), whose bits are also those of its technique's torch form (casts, product, row_sum's pairwise adds written
out in the kernel, torch's root) and fused-norms' sigmoid_mul; 2e-5 for the summary mix (FP32 out); 1e-4 for a gated
join with its gates given, 2e-2 of the largest value through low-rank gates (a BF16 rounding of a gate row may fall the
other way); the attention tolerance for span attention (BF16 probabilities times BF16 values, FP32 sums); 2e-5 for the
dynamic convolution (FP32 products, a value's few taps added in tap order whatever the knobs); 1e-4 for a gated step's
state and one 16-bit rounding for its output row; 1e-5 for the capped sum.
