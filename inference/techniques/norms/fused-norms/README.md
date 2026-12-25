# The elementwise work around the matmuls, one launch per call

Every transformer layer normalizes, rotates, gates and multiplies its activations between its matmuls: an RMSNorm
before each block (after adding the block's output to the residual stream), query and key norms, rotary positions, the
gated norm of a linear-attention output, an attention output gate, the SiLU product of the MLP's gate and up rows.
Written by hand in torch, each of these is a chain of small kernels, so a decode round launches hundreds of kernels that
each move a few kilobytes. This entry names those operations once, by what they compute, as the `norms` slot, and runs
each as one kernel launch.

## When to use it

Use it in a model plugin for every norm, rotary position and gated product of its layers. It is not needed where a
matmul's epilogue already adds the residual or forms the gated product, or for a normalization the slot does not name
(LayerNorm with a bias, group norms).

## How it works

Every operation reads its inputs in their own dtype (BF16, FP16 or FP32), computes in FP32 and rounds once, to the
dtype asked for (by default the dtype of the tensor it normalizes or gates). The last dimension is contiguous; the
others may have any strides, so a query beside its gate in one projection's output, or one slice of a fused
`[q | k | v | z]` projection, is read where it lies.

| Operation | Computes |
| --- | --- |
| `rms_norm(x, weight, eps, offset=0.0, residual=None, out_dtype=None)` | `x / sqrt(mean(x^2) + eps) * (offset + weight)` per row; with a residual, `residual += x` first, in place and in the residual's own dtype (an FP32 residual stream beside BF16 rows), and the sum as stored is normalized: `(y, residual)`. `offset` 1 for a weight stored as `weight - 1` |
| `rms_norm_heads(x, weight, eps, offset=0.0)` | the same per head of `[tokens][heads][dim]` (query and key norms) |
| `rope(x, positions, freqs, rotary_dim=None, style="half", scale=1.0)` | each head rotated at its token's position on its first `rotary_dim` values (partial rotation leaves the rest). `freqs` are `rotary_dim / 2` FP32 inverse frequencies, the angle `fp32(position) * freq` rounded to FP32 as checkpoints' reference code computes it, or a `[positions][rotary_dim]` table of cos then sin. `half` pairs `(j, j + rotary_dim / 2)` (rotate_half), `interleaved` pairs `(2j, 2j + 1)`; `scale` multiplies cos and sin (an attention factor). In place with `out=x` |
| `rms_norm_rope(x, weight, eps, positions, freqs, ...)` | the head norm, then rope, FP32 between them |
| `gated_rms_norm(x, z, weight, eps, offset=0.0, activation="silu")` | `rms_norm(x) * activation(z)`, silu or sigmoid (a gated linear-attention output) |
| `silu_mul(x, up=None, layout="halves")`, `gelu_mul(..., approximate="none")` | `act(gate) * up`: two tensors, or one row holding both, `[gate \| up]` halves or interleaved |
| `sigmoid_mul(x, gate)` | `x * sigmoid(gate)` (an attention output gate) |
| `l2_norm(x, eps=1e-6)` | `x / sqrt(sum(x^2) + eps)` per row |
| `stream_sum(x, gate=None, activation="none", scale=1.0)` | for x `[tokens][streams][dim]`, `scale * sum_s activation(gate[t][s]) * x[t][s]` in stream order, the gate one per value or one per stream (`[tokens][streams]`), or none (`scale` 1 / streams: their mean): several residual streams mixed into one row |
| `stream_add(streams, x, weights=None)` | `streams[t][s] += weights[t][s] * x[t]` for every stream, in place in the streams' dtype: one row added into every residual stream |
| `softplus_decay(x, bias, rate, gate=None)` | `-rate * softplus(x + bias)` per value of x `[tokens][n]` (a slice of a projection's output, read where it lies), with a gate also `sigmoid(gate)`: a gated delta or state-space layer's log-decay (`rate` its `exp(A_log)`) and beta, FP32 out by default; one launch where torch takes six (a cast, a sigmoid, an add, a softplus, a negation, a multiply) |

Where a layer runs two of these back to back, a fused form (`norms:fused`) does both in one launch, each output with
the bits the separate calls give it:

| Fused form | Is |
| --- | --- |
| `rms_norm_rope_pair(q, k, q_weight, k_weight, eps, positions, freqs, ...)` | `rms_norm_rope` of a layer's queries and of its keys at the same positions, each its own weight: `(q, k)` |
| `rope_pair(q, k, positions, freqs, ...)` | `rope` of a layer's queries and keys (families without query/key norms) |
| `stream_add_norm(streams, x, weights, weight, eps, offset=0.0)` | `stream_add`, then `rms_norm` of every stream as stored (a weight per stream or one for all): `(y, streams)` |
| `silu_gates(x, rank, divisor=1.0, scale=1.0)` | A low-rank mix's activation and gates from its down product's rows, `d = x.float() / divisor`: `(y, w)`, `y = silu(d[:, :rank])` (the up product's activation) and `w = scale * sigmoid(d[:, rank:])` in FP32 (`None` at `n = rank`), with the bits of torch's divide and two `sigmoid_mul` calls |
| `stream_add_norm(streams, routes, ...)` | `stream_add_norm` with the row an experts block's routes handed over uncombined (`crit_plugins.fused`'s `Routes`): the kernel's `routed_stream_add_norm` makes the row in the same launch, with the bits of the experts' combine and its gated add. Without that kernel, `routes.join()`'s rows; `stream_add` takes a `Routes` the same way |
| `gated_add(x, y, gate=None, activation="none", out_dtype=None)` | `x + activation(gate) * y` in FP32, rounded once to `out_dtype`: two branches' rows `[tokens][dim]`, each in its own dtype, summed with one gate a row (`[tokens]` or `[tokens][1]`; `None`: `x + y`), such as a MoE block's routed rows and its shared expert. With activation `none` or `sigmoid` the bits of torch's `(x.float() + activation(gate.float()) * y.float()).to(out_dtype)` |

With a kernel build that lacks a fused form the plugin composes it from the separate calls or torch's, the same bits
(facts: `kernel_composes`).

Every weight may also be one row per group, `[groups][dim]` for x `[..., groups, dim]`: each head, or each of several
residual streams normalized in one call, its own weight.

**Each row on its own.** A row's bits are independent of the rows beside it and of how many share the call: the
reduction over a row runs in an order fixed by the row's width alone. So a token decoded alone, in a verify window and
in a prompt chunk gives the same bits. torch's own `mean` and `sum` over the last dimension do not keep this on a GPU;
torch's fused `rms_norm` does, so the torch form reduces through it.

A launch's specialization never depends on the row count: dimensions of size 1 keep their strides, and a layout the
kernel cannot read aligned (a base address or a row stride that is not a multiple of 16, as at a width of 4,100 or a
head view with an odd token stride) is copied into aligned buffers first, so every row of a call site is read by one
layout.

**Capture-safe.** Nothing synchronizes with the host or depends on the values, and every allocation (the result unless
`out` is given, whose last dimension is contiguous too, and those aligned copies) comes from torch's caching allocator:
a CUDA graph captures every call on fixed shapes, positions read from a round's fixed-address `positions_t`. Every
tensor of a call is on one device.

**Several streams.** A per-token mix of S streams into S streams (each output stream its own weighted sum of the
inputs) is S `stream_sum` calls, each written into its stream's `out=` view.

**Rows for a quantized projection.** `quantize=form` on `rms_norm`, `gated_rms_norm`, `silu_mul`, `gelu_mul`,
`sigmoid_mul`, `silu_gates`, `stream_sum` and `stream_add_norm` asks the call to write its rows also as the projection
after it multiplies them (`crit_plugins.quantized`; the kernel's `fp8_rows`), so that product launches no quantizing
pre-pass. The plugin's `quantize` attribute (and fact) lists the forms (none on the torch arithmetic). The rows keep
their bits, and the kernel declines where the extra work would cost more than the pre-pass ([the kernel's
README](../../../../kernels/techniques/norms/fused-norms/README.md#quantizing-norms)).

## Which code serves each call

Every call goes to crit's kernel `fused-norms` (Triton, `kernels/techniques/norms/fused-norms`), built for the engine's
device with the engine's tuning table or its default knobs. Where the kernel cannot be built (no Triton or CUDA, crit's
kernels package not installed) the plugin runs `torch_norms.py`, the same operations as chains of torch kernels, and the
engine's facts say so (`kernels`: tuned, built or fallback). The choice is made once, when the plugin is created.
FlashInfer's norms and activation products are the kernel's yardstick, not a path of this plugin.

## What the code supplies

| File | Supplies |
| --- | --- |
| [`rows.py`](code/rows.py) | The host form: `rms_norm_rows`, `gated_rms_norm_rows`, `rope_rows`, `act_mul_rows`, `l2_norm_rows`, `stream_sum_rows`, `stream_add_rows`, `softplus_decay_rows` over rows of numbers in FP64, the oracle of every device form (`crit_plugins.slots.INTERFACES["norms"]`) |
| [`torch_norms.py`](code/torch_norms.py) | The device form in plain torch ops (`crit_plugins.device.DEVICE_INTERFACES["norms"]`): the base plugin `torch-norms`, and this plugin's fallback |
| [`conformance.py`](code/conformance.py) | The checks any norms device form passes: every method against the host form (FP32 out within FP32 rounding, 16-bit out within one rounding), each row's bits in calls of 1 to 8 and of hundreds of rows at three models' widths and at unaligned layouts (a width of 4,100, an odd token stride), strided views and outs as their copies, `out=`, refused layouts and in-place rope on large shapes, CUDA graph replay against eager calls, two plugins against each other, and the fused forms against the separate calls bit for bit (`fused_forms`) |

## What the engine supplies

- Its layer arithmetic: which norm, offset and eps each layer uses, the rotary style, dimension and table, read from
  the checkpoint's config (attention-state's `rope_table` derives scaled inverse frequencies).
- The weights on the device, the residual stream's dtype, and warm calls of each shape before it captures a graph.

## Worked example

Run from `code/`: the host form, the arithmetic every device form is held to.

```python
import math
from rows import rms_norm_rows, rope_rows, stream_add_rows, stream_sum_rows

# A block's output added to the residual stream, then RMSNorm with a zero-centred weight (stored as weight - 1).
(y,), (sums,) = rms_norm_rows([[1.0, 2.0, 3.0, 4.0]], [0.0, 0.0, 0.5, 0.5], 0.0, offset=1.0,
                              residual=[[1.0, 0.0, -1.0, 0.0]])
assert sums == [2.0, 2.0, 2.0, 4.0]
rms = math.sqrt(sum(v * v for v in sums) / 4)
assert all(abs(a - b) < 1e-12 for a, b in zip(y, [2 / rms, 2 / rms, 3 / rms, 6 / rms]))

# Partial rotary positions: the first 2 of 4 values turn by the position's angle, the rest pass through.
(turned,) = rope_rows([[1.0, 0.0, 5.0, 6.0]], [3], [0.5])          # one pair, inverse frequency 0.5
assert abs(turned[0] - math.cos(1.5)) < 1e-6 and abs(turned[1] - math.sin(1.5)) < 1e-6 and turned[2:] == [5.0, 6.0]

# Two residual streams: their mean, and one row added into both with a weight each.
streams = [[[1.0, 2.0], [3.0, 6.0]]]
assert stream_sum_rows(streams, scale=0.5) == [[2.0, 4.0]]
assert stream_add_rows(streams, [[1.0, 1.0]], [[2.0, -1.0]]) == [[[3.0, 4.0], [2.0, 5.0]]]
```

## Measured

One RTX 5090 (torch 2.14.1, Triton 3.8, FlashInfer 0.7.3), the kernel's `benchmarks/shapes.py`: each operation as a
model writes it by hand in torch (the chain), as one call of the kernel (its default knobs), and as FlashInfer's call
where it has the operation (a yardstick), with BF16 rows and an FP32 residual stream. GPU time per call inside a CUDA
graph (what a captured decode round pays; median of 7) and kernels launched per call, at a 5,120-wide hidden row with 24
query and 4 KV heads of 256 (64 rotary values, zero-centred weights), 48 gated-norm heads of 128 and a 17,408-wide MLP.
**Bold**: the path this plugin serves the call on.

| Operation | rows | chain: launches, GPU us | kernel: launches, GPU us | FlashInfer: GPU us |
| --- | --- | --- | --- | --- |
| residual add + RMSNorm (FP32 residual) | 1 / 8 / 1,024 / 8,192 | 9, 11.0 / 14.4 / 62.5 / 1,186 | **1, 2.4 / 5.5 / 14.3 / 340** | (a BF16 residual, the unrounded sum: 1.8 / 2.4 / 9.3 / 226) |
| RMSNorm, BF16 weight, no residual | 1 / 8 / 1,024 / 8,192 | 10, 13.0 / 16.4 / 58.0 / 1,091 | **1, 1.9 / 1.8 / 5.4 / 111** | 1.6 / 2.1 / 6.2 / 109 |
| q and k: head norm + rotary positions | 1 / 8 / 1,024 / 8,192 | 46, 58.0 / 66.5 / 157 / 1,767 | **2, 4.7 / 5.5 / 11.9 / 155** | |
| gated RMSNorm | 1 / 8 / 1,024 / 8,192 | 13, 17.3 / 21.4 / 136 / 2,559 | **1, 1.8 / 1.9 / 7.5 / 191** | |
| attention output gate | 1 / 8 / 1,024 / 8,192 | 3, 4.1 / 5.5 / 19.8 / 457 | **1, 1.7 / 1.4 / 12.6 / 191** | |
| SiLU product (packed halves) | 1 / 8 / 1,024 / 8,192 | 2, 2.4 / 4.0 / 98.2 / 922 | **1, 1.2 / 1.7 / 37.6 / 553** | 1.3 / 1.0 / 35.1 / 562 |

A decode row through 16 full-attention and 48 gated-delta layers of that shape launches about 2,700 kernels for these
operations as torch chains (3.4 ms of GPU time in a graph) and 288 as this plugin's calls (0.6 ms). Four residual
streams of 2,560 mixed around a block take 3 launches and 6.0 us against 11 launches and 14.5 us a decode row, 1.38
against 3.70 ms at 8,192 rows.

**A 27B target pass.** Every norms-slot call one Qwen3.8-27B target pass makes (64 layers) and its gated delta layers'
decay and beta, captured in one CUDA graph, the same bits either way:

| Token rows | Separate calls, the decay and beta in torch (577 launches) | With `rms_norm_rope_pair` and `softplus_decay` (321 launches) |
| --- | --- | --- |
| 1 | 652 us | 439 us |
| 4 | 768 us | 496 us |
| 16 | 819 us | 515 us |
| 36 | 927 us | 617 us |

Uncaptured, a call costs the host its launch path: 25 to 90 us of CPU time through Triton on that machine, about 10 us a
torch kernel. Eager steps gain on the chains of 9 to 46 kernels and break even on the attention gate. Captured rounds
pay none of it.
