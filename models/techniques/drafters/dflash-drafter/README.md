# dflash-drafter

The published DFlash, DFlash 2 and DSpine block drafters as the model's device draft head: a few decoder layers that
fill a whole block of drafts in one pass over their own cache of the target's tapped rows, read through the target's
own embedding and head. DFlash 2 adds two-tap dynamic convolutions around each layer's attention and MLP and a
candidate selector that orders the block's best candidates token by token. DSpine keeps plain DFlash layers, causal
inside the block, and writes a code bridge after each of them that passes each row's predicted code to the row after
it; its drafts refine the last write with the exact token before each.

## How it works

A drafter folder whose config Core's reader describes as format `dflash`, `dflash2` or `dspine`
([crit_core.model.drafters](../../../../inference/core/python/crit_core/model/drafters.py): a `dflash_config`, a
`DFlash2` or a `DSpine` architecture for the others) is a published companion any model plugin drafts from: option `draft_folder`
names it, the selection's drafter is [hidden-state-drafters](../../../../inference/techniques/speculation/hidden-state-drafters/README.md)
(or greedy-head-drafter), and the models core makes this technique's head
([companion.py](../../../core/model-template/code/companion.py): `published`). Its taps are Core's residual-stream
indices (tap k: the hidden state after k layers, the reader's `target_layer_ids` plus one), which the target's verify
and prompt chunks keep as the rows on entry to those layer applications (`taps:hidden-states`).

- **Context.** Every committed position's tapped rows become `c = hidden_norm(fc([taps]))`, and each layer keeps
  `k = rope(k_norm(k_proj(c)))` and `v = v_proj(c)` in the drafter's own cache, a ring for a sliding layer when the
  served context is longer than its window plus a block ([draft_cache.py](../../../core/model-template/code/draft_cache.py)).
- **Block.** The pending token and `block_size - 1` mask tokens (`mask_token_id`), embedded by the target's table as
  stored and scaled by `input_embedding_scale`, run through the layers at positions `P .. P + block_size - 1`. A
  layer attends over the cache and the block's own rows. A `sliding_attention` layer sees the positions within
  `sliding_window` of each query. A layer is causal inside the block where the config's `is_causal` says so;
  without `is_causal`, sliding layers are causal and full layers are not, as the reference implementation reads it.
- **Logits.** The target's head over the block's rows 1 .. block_size - 1, times `output_multiplier`, capped by the
  drafter's own `final_logit_softcapping` where it states one. DFlash drafts each row's best token.
- **DFlash 2.** Each layer's normed input and its attention and MLP outputs pass a grouped causal convolution over the
  block's rows (`conv_kernel_size` taps, a learned base kernel per channel plus a kernel per `conv_group_size`
  channels that `kernel_projection` computes from the layer's normed input). The selector keeps the
  `selector_top_k` best logits of each row and scores candidate j after the token before it as
  `u_j + <predecessor[prev] * hidden_projection(row), successor[c_j]>`. `logits(depth)` gives those scores at the
  candidates and -inf elsewhere, so the drafter's argmax, or the sampler's draft draw, is the selector's choice.

- **DSpine.** After each layer `selected_prefix_feature_layers` names (counted from 1, the last among them), the code
  bridge reads the residual stream x: `rms = sqrt(mean(x^2))`, `codes = sqrt(C) * unit(read(x / (rms + eps)))`, row 0
  the pending token's codebook row times `sqrt(C)` (C the bridge's `code_size`, eps its `eps`; the last layer's read
  `read_weight`, earlier ones `early_read_weights`). `[q | p | v]` are the `gate`, `predecessor_gate` and `prev`
  projections of the codes, and each row t > 0 adds `rms * write(sigmoid(q_t + p_{t-1} + b) * v_{t-1})`. The block's
  rows are the final norm of x. Each draft row's `selected_prefix_last_write_refine` `head_topk` best candidates
  come from those rows' logits. Draft d then redoes the last write with the exact code of the token before it (the
  pending token, then each draft) as the sender, and `logits(depth)` gives the target's head over that refined row at
  the candidates and -inf elsewhere. That is the reference's serial chain over its refinement table: the argmax
  equals its greedy choice, and the row is its sampled table's.

The settings come from the config's `dflash_config` first, else its top level, as the reference reads them. Its
tensors are read under the names in [entry.json](entry.json) (`reads`); a release that spells them otherwise gets the
layout's `companions` names rules (`"companions": {"dflash2": {"names": [[pattern, replacement], ...]}}`).
[code/dflash_drafter.py](code/dflash_drafter.py)'s docstring has the arithmetic in full.

The drafter only proposes. The target verifies every draft, so the drafter's precision (its matrices through the
projections slot's draft encoding, `mtp_encode`; BF16 attention over its cache) changes which drafts are kept, never
what a request emits.

## On the device

`DFlashHead` extends the models core's `FeatureCache`: each verify column's feature rows, written into the drafter's
cache by the next round's catch-up, a prompt's rows as its chunks run (inside a captured chunk's graph: the rows of
its whole bucket, of which the cache keeps the prompt's). `logits(0)` runs the block pass. A layer
whose queries all see the same span (full, non-causal) reads it with crit's kernel
[row-ops](../../../../kernels/techniques/norms/row-ops/README.md) (`span_attention`) on CUDA. Every other layer, and
every layer without the kernel, reads with each query's mask over the slot's columns through two BF16 products and
an FP32 softmax: three launches, where torch's `scaled_dot_product_attention` is one kernel that took 300 us a layer
in a captured round (RTX 5090; a block's few queries over thousands of columns), nine times the three.

The elementwise steps between the products are one launch each where the kernels load: the RMS norms and the head
norms with their rotary positions are the engine's norms slot's (`rms_norm`, `rms_norm_rope`, and a layer's queries
and keys together in `rms_norm_rope_pair` where the slot fuses pairs), and DFlash 2's convolutions are row-ops'
`dynamic_conv` (its operation and FP64 reference: [operations.json](operations.json),
[code/reference.py](code/reference.py)). Each is FP32 arithmetic of the torch form the host reference runs
(`rms`, `rope` of it, `dynamic_conv` in [code/dflash_drafter.py](code/dflash_drafter.py)), which is also what runs
without the kernels: a norm's sum of squares adds in the kernel's order, so a row agrees with the torch form within
FP32 rounding, not bit for bit. In torch a norm is 5 kernels, a head norm with its rotation 13 and a convolution 5 a
tap, in every layer of every round.

A step's small launches are made once where once serves. The attended rows return in the BF16 the next product
multiplies, and rows that several products read (the context's normed rows) are rounded to it once (`Ops.narrow`).
What a block's layers share is made once a pass: its last position, its cache columns with the slots beside them
(an indexed write on CUDA copies an index whose strides are not the others', so the slots are held in the columns'
shape: `draft_cache.beside`), and the positions a query does not read; the selector's successor rows of every depth
come from one gather at depth 0.

## Validation

The engine tests (`tests/test_dflash_drafter.py` of the model plugin that serves them, which its `tests/checkpoints.json` lists; the technique's own tests hold its registration and settings), against the publishers' `dflash` package (z-lab's
DFlashDraftModel and DFlash2DraftModel, the official implementation; the tests that compare with it skip where it
cannot be imported, since it is not one of crit's dependencies), on a tiny random target with a DFlash drafter
(a causal sliding layer and a full one) and a DFlash 2 drafter (non-causal sliding layers, convolutions, the
selector, an input scale, a multiplier, a cap, taps listed out of order):

- the technique's arithmetic over FP32 host products gives the official block rows (within 1e-4), logits and greedy
  drafts, the drafter read as published and respelled under `companions` names;
- DSpine's own implementation runs on SGLang's CUDA kernels alone, so its reference is composed from published parts:
  the official DFlash layers run one at a time with DSpine's plain-torch references between them (its
  `tests/ref_utils.py`: `ref_bridge_forward`, which its fused bridge kernels are tested against, and
  `ref_refine_table`), its greedy drafts the serial chain over that table. The technique gives its block rows,
  candidates, refined logits and drafts, in both layouts;
- on an engine of that model plugin (CPU or GPU): the folder is the draft head, the prompt keeps transformers' hidden
  states at the taps, and the device head drafts the official tokens from the official taps, in both layouts;
- on a GPU: drafted greedy replies are the plain ones (Core's captured rounds).

No speedup is qualified here: that is a measurement on an engine's own model and GPU.
