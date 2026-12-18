# solospec-drafter

SoloSpec's self-drafting adapter (NVIDIA, two-pass) as the model's device draft head. The target drafts for itself:
its own trunk, with a LoRA adapter on the attention and linear-attention output projections, fills a whole block of
drafts in one pass over the target's own cache, and the plain target verifies the block.

## How it works

A drafter folder holding a PEFT adapter (`adapter_config.json`: `peft_type` LORA, `target_modules` within `o_proj`
and `out_proj`; no `config.json`) is format `solospec` to Core's reader
([crit_core.model.drafters](../../../../inference/core/python/crit_core/model/drafters.py): `read_adapter`). Option
`draft_folder` names it, the selection's drafter is greedy-head-drafter or hidden-state-drafters, and the models core
makes this technique's head ([companion.py](../../../core/model-template/code/companion.py): `published`).

- **Block.** `[pending, guess x width]` at positions `P .. P + width`, run through every decoder layer of the target
  with `o_proj(x) + (lora_alpha / r) * B(A(x))` (and the same for `out_proj`): the batch's `lora`, which the model
  core's products add ([blocks.py](../../../core/model-template/code/blocks.py): `Context.mm`). Full-attention
  layers read the cache before `P` and the whole block, every column seeing every column (the batch's `visible`:
  attention-state reads each row once to its last position, crit's paged-kv-attention kernel's `visible` flag).
  Gated delta-rule layers run causally from the committed state, as a verify's columns do.
- **Drafts.** Draft `d` is column `d + 1`'s logits through the target's head, the mask token's (`<|fim_pad|>`)
  logit set to -inf.
- **Carry** (the reference rollout's `blocks`). The verify's logits pass through the head (`keep_logits`): each
  position's top 8 tokens without the mask, softmax-weighted. After a round that emitted `n` tokens, column `i >= 1`
  of the next block starts as those weights times the 8 tokens' embedding rows from verify column `n + i - 1` (the
  one that predicted its position) while that column is at most `width - 1`; every other column is the mask token.
  The batch's `soft` carries them into the model core's `_hidden`.

The verify rewrites the block's keys and values and the recurrence's stash, so the draft pass leaves nothing behind
but its logits: the drafter changes which drafts are kept, never what a request emits.

## Cost

A round is two passes of the whole target, a draft pass of `width + 1` rows and a verify of `width + 1` rows, so it
pays where many drafts are accepted a round. On an RTX 5090 with a 27B hybrid target (gated delta-rule and attention
layers, NVFP4 MLPs), width 15 measured 228 tok/s of sampled decode against its checkpoint's MTP layer at width 3's 172
(crit Eval's six speed cases). Widths 11, 19 and 23 were slower than 15 (16 rows is where the projections' decode
products stay one call), and a 32k draft vocabulary lost a quarter of the accepted tokens. Carry gave +7 % over plain
mask blocks, the visible read +7 % over a window row a column.
