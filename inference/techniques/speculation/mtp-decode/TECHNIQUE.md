# Drafting by copying, and the rule for accepting drafts

Guess the next tokens by finding where the text's last few tokens occurred before and copying what followed, then let
the model verify all of them in one pass.

## The problem

Plain decoding runs the whole model for each token, limited by how fast weights can be read, although one pass can check
several tokens for little more than the price of one. That needs guesses. A draft model costs memory and is not
available for every model. Yet much output repeats: edited files, quoted documents, tool calls, code.

## When it helps

- Editing, summarizing, extraction, code and agents, where output repeats the prompt or earlier turns.
- One or a few sequences at a time, when a pass over several tokens costs about as much as over one.
- Next to a neural drafter: a long copy match overrides its guess.
- The client can say what it expects, such as the file being edited.

## When it does not

- Text that does not repeat. Copies are then rarely proposed or accepted.
- Large batches, where extra positions cost real compute.
- Mixture-of-experts models whose experts stream from system memory: each guessed token brings its own experts along.

## How it works

**Proposing.** Index every window of n tokens in the accepted text. Look up the last n tokens, and copy what followed
their most recent full-length occurrence, or else the longest continuation. Demand a longer match for text the model
itself wrote. Report how long the match is: a long match is good evidence, and a short one in a long context often
occurs by chance.

**More text to copy from.** Put a reply the client predicts after the prompt, and let past requests' texts (from the
same user only) join the search.

**Verifying.** Feed the pending token and K drafts in one pass. The prediction at position i is the model's choice after
the drafts before it. Then:

```text
accept drafts while draft[i] == prediction[i]
emit the accepted drafts, then the first differing prediction
    (after K accepted drafts, the last prediction is a bonus token)
stop after an accepted stop token, or at the output limit
```

Every emitted token is the model's own choice, so a wrong guess costs time and never changes the text, provided a pass
over several tokens gives each one the [same bits as a pass over one](../device-speculative-round/TECHNIQUE.md). For
sampling, use [these acceptance rules](../../sampling/token-sampling/TECHNIQUE.md).

**On the GPU.** Keep each request's tokens in a ring buffer and compute matches there, so that a round needs nothing
from the CPU.

**Models with their own draft layer** (multi-token prediction) use the same verification. A drafter of a single decoder
layer needs only keys and values for the prompt, not its attention or MLP.

## Port it to your engine

The engine supplies a forward pass over K + 1 positions with logits for each, and a way to return the KV cache and any
recurrent state to the accepted length.

Preserve:

- only accepted tokens in the index;
- predictions after a wrong draft thrown away;
- stored texts never shared between users;
- the threshold at which a copy overrides another drafter measured, not guessed.

Reference: [prompt_copy.py](code/prompt_copy.py) and [implementation.py](code/implementation.py) (plain Python: the
index and `verify`), [device_drafts.py](code/device_drafts.py) and [device_verify.py](code/device_verify.py) (torch, for
a batch on the GPU). First test: greedy output with and without drafts must be identical.

## What was measured

No speedup is recorded for a real model. With an artificial target on the CPU, a reply of 26 to 40 tokens took 7 rounds
instead of 34 when it was predicted exactly. Measure accepted tokens per round *and* time per round on your own traffic.

## Sources

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): verifying drafts with
  the model itself.
- [Inference with Reference: Lossless Acceleration of Large Language Models](https://arxiv.org/abs/2304.04487): copying
  spans from a reference text.
- [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding): drafting by looking up the last
  tokens in the prompt.
- [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://arxiv.org/abs/2411.04975): copying
  from earlier outputs.
- [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737): models with
  their own draft layers.
