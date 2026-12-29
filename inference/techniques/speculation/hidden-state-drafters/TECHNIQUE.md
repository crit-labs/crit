# Published drafters that read the model's hidden states

Connect a drafter of the EAGLE-3, DFlash or DSpark kind to your engine: which hidden states it reads, which token goes
with which position, and when to stop drafting.

## The problem

A separate small model drafts from text alone, and most model families have no draft layer of their own. Drafters
trained on a model's hidden states guess better, but connecting one is error-prone. Formats number layers differently,
inputs are shifted by a token, the draft vocabulary may be smaller, and only the GPU knows how many tokens the last
round accepted. An error in any of these does not break the output. It just makes drafts bad.

## When it helps

- Someone has published a drafter trained for exactly your model.
- The model has no draft layer, or its layer is accepted less often.

## When it does not

- There is none for your model. Training one is outside this technique.
- Copying hidden states and running the drafter costs more than the accepted tokens save.

## How it works

**Which hidden states.** Count them as "the residual stream after k decoder layers". EAGLE-3 configurations give k
directly. DFlash and DSpark name the layer whose output is read, so k is that number plus one. Without a setting,
EAGLE-3 uses 2, L / 2 and L - 3 of L layers. The verifying pass stores these for every column.

**EAGLE-3 alignment.** The input at position p is the model's hidden states at p, together with the embedding of the
token at p + 1. The drafter predicts the token at p + 2. After a round that emitted n tokens, column c of the verifying
pass goes with the c-th emitted token. Always process K + 1 columns and mask those from n on. Later draft steps feed the
drafter's own output back.

**Block drafters** (DFlash, DSpark) fill `[pending token, mask, mask, ...]` in a single pass, with attention inside the
block in both directions and the model's hidden states as context. One pass replaces K small ones, which helps when
launches rather than bytes set the time.

**Draft vocabulary.** EAGLE-3 stores offsets: target id = draft id + `d2t[draft id]`.

**Stopping early.** Cut the draft at the first token whose confidence is below a threshold, by replacing the rest with
an id that never matches. The threshold can be learned while running: sort confidences into bins, count what was
accepted in each, and set the cut at the lowest bin from which all bins reach the target rate. Now and then the first
cut token gets checked for free by the bonus prediction, which keeps the low bins up to date.

## Port it to your engine

The engine supplies the drafter's layers as published, the hidden states from prompt and verifying passes, the drafter's
own KV cache, and [a round](../device-speculative-round/TECHNIQUE.md) to run it in.

Preserve:

- one numbering of layers, converted where the configuration is read;
- the shift by one token;
- the accepted count that is final, after any truncation;
- mapping to target ids before verification, and for [sampled drafts](../../sampling/token-sampling/TECHNIQUE.md) their
  probabilities mapped too.

Reference: [drafters.py](../../../core/python/crit_core/model/drafters.py) (reads the published configurations),
[drafting.py](code/drafting.py) (alignment, blocks, mapping and the learned cut in plain Python),
[device_drafting.py](code/device_drafting.py) (torch on the GPU),
[test_hidden_drafters.py](../../../../tests/test_hidden_drafters.py). If acceptance is far below the publisher's figure,
suspect the layer numbering first and the shift second.

## What was measured

Not measured: no drafter's speedup is recorded here. In simulation, the learned cut for a target rate of 0.5 settled
near 0.55 for a drafter with honest confidences and near 0.75 for one that overstates them.

## Sources

- [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840):
  drafting from several of the model's hidden states.
- [DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036): drafting a block in one
  pass.
- [DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation](https://arxiv.org/abs/2607.05147):
  a block drafter with a confidence head.
- crit's own work: one numbering of layers for all formats and the cut learned while running.
