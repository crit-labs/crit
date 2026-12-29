# Finished model plugins

Model plugins that are already built, one for each architecture, so the next engine for it takes the plugin instead
of building it again. Each folder is a whole plugin, added to an engine like any other library plugin:

```sh
crit plugins list --model MODEL --device cuda      # the model plugin that fits the checkpoint, beside the other slots'
crit plugins add ENGINE/plugins qwen4-exp-model    # the plugin, the models core it extends and its techniques' code
```

| Model plugin | Model types (config.json `model_type`) | Its tests serve, against transformers |
| --- | --- | --- |
| [llama-qwen3-model](llama-qwen3-model/README.md) | llama, qwen2, qwen3, qwen2_moe, qwen3_moe | Llama; Qwen3 with a sliding-window layer; Qwen3-MoE; the Llama checkpoint written as GGUF |
| [qwen3-5-model](qwen3-5-model/README.md) | qwen3_next, qwen3_5, qwen3_5_text, qwen3_5_moe, qwen3_5_moe_text | Qwen3-Next and Qwen3.5-MoE (gated delta, gated attention, a gated shared expert); its MTP layer drafts |
| [qwen4-exp-model](qwen4-exp-model/README.md) | qwen4_exp, qwen4_exp_text, qwen4_moe, qwen4_moe_text | Qwen4Exp: four residual streams, gated delta layers, hashed n-gram rows, gated block-sparse attention, routed experts with a gated shared expert, its draft layer |
| [deepseek-v3-model](deepseek-v3-model/README.md) | deepseek_v3 | DeepSeek V3: latent attention, experts routed by sigmoid scores within the best groups, shared experts |
| [gemma4-model](gemma4-model/README.md) | gemma4, gemma4_text | Gemma 4 with its mixture-of-experts block: blocks between two norms, sliding and full layers of two head shapes, a GELU-gated MLP beside GELU-gated experts; images through its encoder; drafting from its companion drafter |
| [diffusion-gemma-model](diffusion-gemma-model/README.md) | diffusion_gemma | DiffusionGemma: a reply denoised a canvas at a time over the Gemma 4 decoder, every pass against the reference's logits, its acceptance and stop against the reference's rule |
| [glm5-next-model](glm5-next-model/README.md) | glm5_next, glm5_next_text | GLM-5.3-Flash: four residual streams joined by hyper-connections, Kimi delta attention, latent attention whose indexer picks pools of positions, clamped SwiGLU experts; the checkpoint written as GGUF too; its MTP layer drafts |
| [hy4-flash-model](hy4-flash-model/README.md) | hy_v4_flash, hy_v4_flash_text | Hy4.1-flash: four residual streams that keep themselves, gated latent attention with sinks in a sliding window or over the groups an indexer picks, clamped experts of a latent width, a hashed n-gram memory read from disk; the checkpoint written as GGUF too |
| [inkling2-loop-model](inkling2-loop-model/README.md) | inkling2_loop, inkling2_loop_text | Inkling 2 loop: a middle span of layers run several times, attention residuals over blocks of layers, relative attention, capped SwiGLU experts; its layout drafts from the block drafter stored in the checkpoint |
| [nanbeige-model](nanbeige-model/README.md) | nanbeige | Nanbeige 4.2: the whole stack run several times, the final norm between the passes or skipped; against the release's rule over transformers' decoder layers |
| [ouro-model](ouro-model/README.md) | ouro | Ouro: blocks between two norms, the whole stack run several times with the final norm after every pass; against the release's rule over transformers' decoder layers |
| [iquest-loopcoder-model](iquest-loopcoder-model/README.md) | iquestloopcoder | IQuest-Coder Loop: the whole stack run several times, a later pass reading the first pass's keys and values of the whole text and its own last positions, joined by a gate a head; against the release's rule over transformers' decoder layers |
| [glm5-4-model](glm5-4-model/README.md) | glm_loop_text, glm_loop | GLM-5.4's text decoder: latent attention over the positions an indexer picks, the middle layers run twice with a gate that damps each pass, a later pass over the first pass's rows and its own window; against the rule of transformers' glm_loop over its GLM-5 modules |
| [dory-model](dory-model/README.md) | dory | Dory 1.0: nGPT layers on the unit sphere, sliding and full layers of their own rotary tables, the middle layers run several times from the last pass's row and the row before the loop; against transformers' dory |
| [dory2-model](dory2-model/README.md) | dory2 | Dory 2.0: sublayers of one block each (gated DeltaProduct mixers, attention without positions, relu^2 MLPs), the middle ones run several times, each pass with its conditioning folded into matrices of its own and a state updated between the passes; against a port of the release's vLLM implementation |
| [muse-glimmer-model](muse-glimmer-model/README.md) | muse_glimmer, muse_glimmer_text | Muse Glimmer: blocks between zero-centred norms, gated attention with a gate projection of its own, rotary positions on the sliding layers only, logits scaled then capped; under a release's own spelling |
| [nemochonk-model](nemochonk-model/README.md) | nemochonk | NemoChonk: three wide residual streams, gated DeltaProduct mixers, indexer-picked multi-query attention, latent shortcut experts with NVFP4 routed experts, its MTP layer drafting |
| [nemotron-h-model](nemotron-h-model/README.md) | nemotron_h, nemotron_h_omni | Nemotron-H: Mamba-2 mixers, attention without rotary positions, latent relu^2 experts with a shared MLP, in transformers' and the release's names, experts offloaded and on host and CPU tiers; its MTP layer drafts |

| File | What it holds |
| --- | --- |
| `plugin.json` | The plugin's manifest ([Plugins](../../docs/PLUGINS.md)): it fills `model`, serves the config model_types its `needs` names, calls the slots in `requires` and `requires_when` (a mixture of experts' `router` and `experts`, a linear-attention layer's `recurrence`), provides the draft head where its layout has a draft layer, and extends the models core ([model-template](../core/model-template/README.md)), whose options it takes |
| `layout.json` | The architecture (`crit-model-layout-v1`, [compose.py](../core/model-template/code/compose.py)): the model technique each layer kind and FFN runs, the residual, the draft layer, the config values the family's reference assumes where config.json is silent, and the rules that rename a checkpoint's tensors to the names the techniques read |
| `plugin.py` | The plugin's three functions (`resolve`, `memory`, `create`), the core's over this layout |
| `techniques/`, `tools.py` | Where the family has them, [its own pieces](#a-familys-own-pieces): model techniques only its layout composes, its tool-call and reasoning syntax |
| `tests/` | A small random checkpoint of the architecture served by an engine of the plugin, against the reference's log-probabilities and greedy choices ([crit_models.testing](../core/python/crit_models/testing/__init__.py)), in at least two checkpoint layouts that `tests/checkpoints.json` lists with their test classes: transformers' safetensors, the same model as GGUF (`GgufEngines`), or under a release's own tensor names that the layout's `names` map back (`Respelled`) |
| `README.md` | What the architecture is and which techniques compose it |

A model_type is the only place a family's name appears: it is what the checkpoint's config says, used to match it.

## A family's own pieces

A finished model plugin may also hold code only its family uses, so that the next engine of the family starts from
it rather than writing it again ([the rule](../../docs/CONTRIBUTION_CRITERIA.md#a-familys-own-pieces)):

| Piece | Where | How the core finds it |
| --- | --- | --- |
| A model technique (a block, a residual, a drafter) | `techniques/ID/`: `entry.json` (schema `crit-model-technique-v1`, its `reads`), `README.md`, `code/KEY.py`, `tests/` | The manifest mounts `techniques/ID/code` as its source `KEY`; the core's `blocks.library()` finds its `BLOCKS`, `RESIDUALS` or `DRAFTERS` beside the library's ([model-template](../core/model-template/README.md#a-new-model-plugin)), and the layout names them |
| A tool-call or reasoning syntax | `tools.py`: a `crit_core.text.ToolFormat`, a `ReasoningFormat` | The manifest's `tool_format` and `reasoning_format` (`tools.py:NAME`) |

Each piece meets the library's standard: built from crit's interfaces, reading its tensors and config keys through
the layout (`tests/test_technique_reads.py` holds its `reads`), its kernels from crit's templates with their torch
fallback, no constant measured on one GPU, and engine-tested on tiny random checkpoints in the package's two
checkpoint layouts against the official implementation. Its code may name its family; shared code still names none and
imports no family package, and no other family's layout composes a family's technique (`tests/test_model_neutral.py`).
When a second family needs a piece, the change that brings it moves the piece to [models/techniques](../techniques/README.md)
(or `inference/techniques`) under its general name. An engine build that wrote such a piece and got it working proposes
it back to the family's package as toolkit feedback (AGENTS.md).

`crit run ... recon` lists the pieces of the model plugin that serves the run's model.

## Keeping a plugin a run built

A model plugin an engine's agent built ([a new model plugin](../core/model-template/README.md#a-new-model-plugin))
lies in its engine at `ENGINE/plugins/ID`. `crit models cache add ENGINE/plugins/ID` copies it as it is into the
user's cache (`CRIT_CACHE_HOME/models/ID`), and from then on `crit plugins list` shows it and `crit plugins add ID`
puts it into any engine, with the core it extends and the library plugins and code it uses. So an architecture is
built once on a machine. `crit models cache add ENGINE/plugins/ID --library` writes it into this folder of a checkout
instead, its sources pointing at the library: how a plugin becomes one crit ships.
