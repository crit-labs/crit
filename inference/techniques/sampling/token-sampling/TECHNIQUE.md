# Sampling and verifying drafts on the GPU

Give every request its full sampling settings on the GPU, with random numbers computed from the seed and the output
position, so that sampled requests can use speculative decoding and still follow the model's own distribution.

## The problem

Two things keep sampled requests off the fast path. Copying logits to the CPU stalls the GPU at every token. And
accepting drafts by comparing them with the argmax changes the distribution, so engines often fall back to plain
decoding when the temperature is above 0. A random generator with state adds a third: when a round of drafts is rejected
or cut, its state has to be rolled back as well.

## When it helps

- Users sample, and the engine drafts tokens or records its steps as CUDA graphs.
- The same seed should give the same text on every run, whatever else is in the batch.
- Requests ask for log-probabilities.

## When it does not

- Greedy decoding only.
- If matching another sampler's text for a seed matters: draws agree only with an implementation of the same rules.

## How it works

**The law.** From the raw logits: add bias, ban tokens, apply repetition, frequency and presence penalties. Then rank by
value (ties to the lower id), take `exp((v - max) / temperature)`, and keep a prefix of the ranking by top-k, top-p and
min-p. The draw is the first kept token whose cumulative weight exceeds `u` times the kept weight.

**Draws without state.** `u` is a function of (seed, output position, stream, purpose), computed with a counter-based
generator. A rejected or truncated round has nothing to roll back, and a request's draws do not depend on the others.

**Verifying drafts.** Compute the law at each of the K + 1 verified positions, counting the drafts before a position in
its penalties. Then write one *prediction* a position, and accept drafts for as long as they equal the predictions.

- *Drafts chosen by argmax.* The prediction is the target's own draw. A draft stands exactly when it equals it, so the
  text is what plain sampling would have produced with the same seed, provided the logits agree bit for bit.
- *Drafts sampled from the drafter's law q.* Accept draft d if `u * q(d) < p(d)`. Otherwise draw from `max(p - q, 0)`.
  This accepts more often at high temperature. The text differs from undrafted sampling but follows the same
  distribution.
- *Drafts from no law* (copied text, or cut drafts): use the target's own draw.

**Block verification** decides on the whole block of drafts at once and accepts at least as many on average under the
same distribution.

**Race draw.** Instead of walking the cumulative weights, give each token an exponential variable keyed by position and
token and pick the smallest. If drafter and target race with the same keys, they agree often, and drafted text is again
exactly undrafted text.

## Port it to your engine

The engine supplies logits on the GPU, each request's settings and token counts there, and, for sampled drafts, the law
each draft was drawn from (its kept tokens and probabilities are enough).

Preserve:

- one draw a position and purpose, with separate purposes for drafting, accepting and correcting;
- drafts counted as output in the penalties of the positions after them;
- the correction drawn from the residual only if the draft really was drawn from q;
- masks for structured output applied [before the filters](../token-constraints/TECHNIQUE.md).

Reference: [sampling.py](code/sampling.py) (plain Python: `process`, `law`, `select`, `verify`),
[device_rounds.py](code/device_rounds.py) (the same rules in torch, inside a decode round), and
[the GPU kernels](../../../../kernels/techniques/sampling/token-sampling/TECHNIQUE.md). To test the port, draw first
tokens over thousands of seeds and compare their frequencies with the law, with and without drafts:
[token_law_tests.cpp](../../../../tests/inference/token_law_tests.cpp),
[test_token_law.py](../../../../tests/test_token_law.py).

## What was measured

The kernels' times are on
[their page](../../../../kernels/techniques/sampling/token-sampling/TECHNIQUE.md#what-was-measured): about 15 us for a
draw with top-k 20 on an RTX 5090. The effect of the acceptance rules on speed is not measured.

## Sources

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): accepting sampled
  drafts without changing the distribution.
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318): the same
  rule, found independently.
- [Block Verification Accelerates Speculative Decoding](https://arxiv.org/abs/2403.10444): deciding on a block of drafts
  at once.
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): top-p.
- [Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs](https://arxiv.org/abs/2407.01082): min-p.
- [Random123](https://github.com/DEShawResearch/random123): the counter-based Philox generator.
- crit's own work: draws keyed by output position and purpose.
