# dfly-drafter

A model technique of the [hy4-flash-model](../../README.md) package ([a family's own pieces](../../../README.md#a-familys-own-pieces)):
DFly, the drafter Tencent publishes with Hy4 models, as the model's device draft head. A release stores it beside the
target (`model.dfly_layers.*`), a GGUF release in a file of its own (architecture `hy_v4_next_dfly`); crit reads it from
a folder of its own whose config.json has the model_type `hy_v4_dfly`.

| | |
| --- | --- |
| seed | the pending token `t` (position `P`, not yet in the target's cache) and `h`, the target's final-normed row at `P - 1` |
| block | one pass over the rows `embed([t, mask, mask, ...])` at `P, P + 1, ...`, one a draft; `eh_proj([enorm(embed(t)), hnorm(h)])` is gated into the first three |
| layers | five decoder layers of the target's own latent attention (sinks, output gate) and a dense MLP; layer `k` reads the rows the target's layer `target_kv_layers[k]` caches, at the groups that layer's indexer picked for the token at `P - 1`, then the block's own rows |
| logits | the target's head over the block's rows, plus a low-rank correction from each row and the token before its draft, so the drafts are chosen in a chain |

The block's rows are written into the target's cache at the positions the round's verify writes again, so the drafter
keeps no state of its own but the rows and picks of the last verify. After a prompt no verify has picked groups for the last token yet:
that first round reads the latest groups instead. The drafter only proposes: the target verifies every draft, so its
precision (its matrices at the draft encoding, `mtp_encode`) and its picks change which drafts are kept, never what a
request emits.

The layout names it as its draft block with the companion's model_type (`"draft": {"block": "hy4-dfly", "companion":
"hy_v4_dfly"}`), with the names rules and the GGUF entry the companion is read by; the models core finds the folder
(option `draft_folder`, a run's `--drafter`, else one beside the checkpoint that `fits()`). Its config.json is the
target's text config with the release's `dfly_*` keys in place, their prefix dropped, as vLLM derives it:

```python
config = json.load(open(target / "config.json"))
text = {**config["text_config"], **{k[5:]: v for k, v in config.items() if k.startswith("dfly_")}}
text.update(model_type="hy_v4_dfly", architectures=["HYV4DFlyModel"],
            layer_types=["indexed_attention"] * text["num_hidden_layers"])
```

A round drafts at most `logit_correction_num_slots` tokens (7). The release's confidence head is not read.

| File | What it holds |
| --- | --- |
| [entry.json](entry.json) | What it provides and reads |
| [code/dfly_drafter.py](code/dfly_drafter.py) | The drafter technique (`DRAFTERS`), its draft head |

Tested in [tests/test_drafter.py](../../tests/test_drafter.py) against an FP32 transcription of vLLM's published
arithmetic on tiny random checkpoints (transformers has no DFly): every draft's logits and the greedy chain, with the
target's layers reading every position and with picked groups; the release's names and the GGUF read as the same
tensors; on a GPU, drafted greedy replies are the plain ones.
