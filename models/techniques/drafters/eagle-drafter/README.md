# eagle-drafter

The published EAGLE-3 drafter as the model's device draft head: one decoder layer that reads the target's fused
taps beside its own embedding of the next token and drafts one token a step, over a draft vocabulary that its `d2t`
table maps to the target's.

## How it works

A drafter folder whose config Core's reader describes as format `eagle3`
([crit_core.model.drafters](../../../../inference/core/python/crit_core/model/drafters.py): the speculators format,
`speculators_model_type` eagle3, or an `Eagle3` architecture) is a published companion any model plugin drafts from:
option `draft_folder` names it, the selection's drafter is
[hidden-state-drafters](../../../../inference/techniques/speculation/hidden-state-drafters/README.md) (which maps the
drafts through the head's `d2t`), and the models core makes this technique's head
([companion.py](../../../core/model-template/code/companion.py): `published`). Its taps are Core's residual-stream
indices, in the config's order; the target's verify and prompt chunks keep them as the rows on entry to those layer
applications (`taps:hidden-states`).

- **Input.** At position p: `h = fc([taps_p])`, and `e = embed_tokens(the token at p + 1)` from the drafter's own
  table.
- **Layer.** With `norm_before_residual` (the speculators format's flag, default false), the hidden norm comes before
  the residual is kept; else after. `x = [input_layernorm(e), hidden_norm(h)]`, twice the width. Causal attention of
  `rope(q_proj(x))` over the drafter's cache of `rope(k_proj(x))`, `v_proj(x)`, then `o_proj` into the residual, then
  a SiLU MLP after `post_attention_layernorm`.
- **Logits.** `lm_head(norm(h))` over the draft vocabulary; a draft's target id is its draft id plus `d2t` there.
- **Chain.** The next draft is the step at the next position, fed the step's own `h` (no `fc`) and the drafted
  token's embedding.

The layer's settings come from the speculators config's `transformer_layer_config`, else from the config itself, and
its rotary table from the same place (attention-state's table of the rope parameters there). The drafter's cache at
position p holds the layer's k and v of the pair (taps at p, the token at p + 1), which depend on that pair alone,
so the prompt's chunks and each round's catch-up write them without attention. A prompt's last position waits for the
first round's catch-up, which brings the token sampled after it. Its tensors are read under the speculators names in
[entry.json](entry.json) (`reads`); the EAGLE repository's own spelling (`midlayer.`) or any other is mapped back by
the layout's `companions` names (`"companions": {"eagle3": {"names": [["^midlayer\\.", "layers.0."]]}}`).
[code/eagle_drafter.py](code/eagle_drafter.py)'s docstring has the arithmetic in full.

The drafter only proposes. The target verifies every draft, so its precision (its matrices through the projections
slot's draft encoding, `mtp_encode`; BF16 attention over its cache) changes which drafts are kept, never what a
request emits.

## On the device

`EagleHead` extends the models core's `FeatureCache` with `next_token`: a cache row reads the token after its
position (the prompt's, or the round's `catch_up_tokens`). `catch_up` writes the committed positions' rows, then runs
the step at the last of them, whose output starts the chain; `logits(depth)` runs one step a depth. Every step's
query reads one span of the slot's cache (a sliding window's last positions where the config has one), with crit's
kernel [row-ops](../../../../kernels/techniques/norms/row-ops/README.md) (`span_attention`) on CUDA and torch's
attention with the span's mask elsewhere.

## Validation

The engine tests (`tests/test_eagle_drafter.py` of the model plugin that serves them, which its `tests/checkpoints.json` lists; the technique's own tests hold its registration and settings), against the EAGLE authors' reference implementation
(SafeAILab's EAGLE repository, `eagle/model/cnets.py`: `Model`; the tests that compare with it skip where it cannot be
imported, since it is not one of crit's dependencies), on a tiny random target with an EAGLE-3 drafter in the
speculators format (taps listed out of order, a draft vocabulary of half the target's):

- the technique's arithmetic over FP32 host products gives the official logits and greedy chain, the drafter read in
  the speculators spelling and in the EAGLE repository's, mapped back by `companions` names;
- on an engine of that model plugin (CPU or GPU): the folder is the draft head, and the device head (its prompt cache,
  catch-up step and chain) drafts the official tokens from the official taps, in both layouts;
- `norm_before_residual` against a host reference written from the speculators format's published layer;
- on a GPU: drafted greedy replies are the plain ones (Core's captured rounds).

No speedup is qualified here: that is a measurement on an engine's own model and GPU.
