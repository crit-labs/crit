# Draft with published drafters that read the target's hidden states

Core reads every published drafter format into one description; this entry supplies the device glue between the target's
verify, the drafter and the round.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## How it works

**One description.** `crit_core.model.drafters.read_drafter(config, target_layers=...)` reads speculators configs
(`speculators_model_type` eagle3, peagle, dflash, dflash2, dspark), native EAGLE-3 (an `Eagle3` architecture, default
taps `(2, L // 2, L - 3)`), native DFlash (`dflash_config`), native DSpark and a self-drafting LoRA adapter
(`read_adapter`: a PEFT `adapter_config.json` on o_proj and out_proj alone, format `solospec`, kind adapter, no taps;
drafted by [solospec-drafter](../../../../models/techniques/drafters/solospec-drafter/README.md)) into a `Drafter`:
kind, taps, widths, draft vocabulary, block size, mask token, anchor sampling, causality, a confidence head and the
publisher's draft width. **Taps** are the page's layer numbering, converted here in one place (native DFlash and
DSpark's `target_layer_ids` plus one). `crit run ... recon --drafter PATH` records each companion drafter's description
in `recon.json` and the drafting plan, checked against the target's depth and width.

**Taps in verify.** The target's verify writes, for every column, the residual stream at
each tap: `[K + 1][taps][target_hidden]`. Column `c` sits at position `base + c` and reads
the round's pending token (`c = 0`) or draft `c`.

**Catch-up.** When the round picks its width per round, the catch-up keeps the widest `K + 1` (Core's round driver keeps
`view.catch_up_tokens` that wide): the previous round may have emitted more tokens than a narrower round's `K + 1`.

**Draft vocabulary.** Greedy drafts map their argmax; a sampled drafter's
law rows scatter to the target vocabulary for
[token-sampling](../../sampling/token-sampling/README.md)'s rejection sampling.

**Confidence.** With a confidence head (DSpark) or the drafter's own top probability, drafts
from the first one below a threshold become `-1`, which no prediction matches, so the round
stops there without a narrower graph. `ConfidenceCut(target)` ([drafting.py](code/drafting.py))
derives the threshold online instead of from a tuned constant: decayed (tested, accepted)
counts per confidence bin, labelled by `observe` from what each verify tested (the kept
drafts up to the first mismatch, and the first cut draft by the target's bonus prediction
when every kept draft was accepted, so low bins keep getting labels), and `threshold()` the
lowest bin edge from which every populated bin accepts at least `target`. Until `burn_in`
labels it keeps every draft.

## On the device inside captured rounds

[device_drafting.py](code/device_drafting.py) runs the drafter rules over device tensors for the plugin's
`draft:device` form: each depth's draft-vocabulary argmax (or the sampler's draft draw) mapped by `d2t` (a head
without `d2t` over the round's whole vocabulary drafts target ids, and nothing is mapped), its softmax
confidence in FP64, `truncate`, and `ConfidenceCut` as `DeviceCut`: bins of decayed (tested, accepted) counts, a
round's labels staged by `commit_round` (overwritten by a truncation's second commit) and folded in at the next
round's draft before its threshold, all on the device, so the cut learns without the host. A round's rows decay in one product where the host decays after each row: the sums differ by FP64 rounding.
Only the cut reads the confidences, so a plugin without one (`cut_target` 0, the default) computes none: a round
then launches no FP64 softmax over the vocabulary at each depth.

## What the code supplies

| File | Supplies |
| --- | --- |
| [crit_core/model/drafters.py](../../../core/python/crit_core/model/drafters.py) | `read_drafter`, `read_drafter_file`, `Drafter` (Core): every published format, one tap convention |
| [drafting.py](code/drafting.py) | Host reference: `eagle_inputs`, `block_input`, `block_drafts`, `map_tokens`, `scatter_law`, `truncate`, `ConfidenceCut` |
| [device_drafting.py](code/device_drafting.py) | The device form's `confidences`, `truncate` and `DeviceCut` |

## What the library supplies, and what the engine supplies

The models core supplies the target's side for any model plugin whose residual gives its running row: the folder its
option `draft_folder` names, when Core's reader describes it, is the model's device draft head, its taps the residual
stream the target's verify and prompt chunks keep (`taps:hidden-states`,
[model-template](../../../../models/core/model-template/README.md)). The drafter's arithmetic as published is a model
technique registered under the drafter's format: [dflash-drafter](../../../../models/techniques/drafters/dflash-drafter/README.md)
(`dflash`, `dflash2`, `dspine`) and [eagle-drafter](../../../../models/techniques/drafters/eagle-drafter/README.md) (`eagle3`),
each engine-tested against its publisher's implementation. A format no technique covers is
refused at load, naming it; an engine may still write its own (EAGLE-3's fc over the fused taps, its decoder layer and
head, the drafter's KV and the argmax over its head, for example
[draft-vocabulary-subset](../draft-vocabulary-subset/README.md)'s gather-argmax). A round with an EAGLE-3 drafter:

```text
draft:  the drafter over the catch-up (view.catch_up_tokens and those columns' taps, masked by view.catch_up_count)
        K drafter steps (own hidden after the first), argmax over its head, d2t -> view.drafts
        optional: truncate(drafts, confidence, threshold)
verify: target over K + 1 columns writing logits and taps; predictions (argmax or token-sampling)
```

With a block drafter, `draft` is one drafter pass over the block (`block_input`), an argmax per
block position and `d2t`.

## Worked example

From `code/`: the catch-up after a round that emitted two of four possible tokens, a
four-token block, and EAGLE-3's offset table.

```python
from drafting import PAD, block_drafts, block_input, eagle_inputs, map_tokens, scatter_law, truncate

# Verify columns 0..3 read the pending token and three drafts; the round emitted e0 = 11, e1 = 12. The drafter
# ingests (taps of column 0, 11) and (taps of column 1, 12): column c's hidden state with the token after it.
assert eagle_inputs([11, 12], width=4) == [(0, 11), (1, 12), (2, PAD), (3, PAD)]

block = block_input(anchor=7, mask_token=99, block_size=4)       # [pending, mask, mask, mask]
assert block == [7, 99, 99, 99]
assert block_drafts([3, 8, 1, 4]) == [8, 1, 4]                   # mask positions draft; the anchor is known
assert block_drafts([3, 8, 1, 4], sample_from_anchor=True) == [3, 8, 1, 4]

d2t = [0, 4, 7]                                                  # draft ids 0, 1, 2 are target ids 0, 5, 9
assert map_tokens([2, 0, PAD], d2t) == [9, 0, PAD]
assert scatter_law([0.5, 0.3, 0.2], d2t, 10)[5] == 0.3
assert truncate([5, 6, 7], confidence=[0.9, 0.3, 0.8], threshold=0.5) == [5, PAD, PAD]
```

## Validation

[test_hidden_drafters.py](../../../../tests/test_hidden_drafters.py) checks Core's reader on
speculators EAGLE-3 / DFlash / DSpark, native EAGLE-3 (default taps), native DFlash and DSpark
(one tap convention across formats), rejected and foreign configs and a drafter directory,
plus the drafting rules. No
drafter arithmetic or speedup is qualified here.
