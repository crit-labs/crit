# Structured output together with speculative decoding

Keep JSON, regex and grammar constraints exact when drafts are verified by sampling: mask first, filter second, and use
the masked laws of both models.

## The problem

A constraint engine says which tokens may come next. Combined with sampling and drafts, there are easy mistakes.
Filtering by top-k before masking can remove every permitted token. Accepting with unmasked probabilities and then
masking the correction gives a distribution that is neither model's. And after a rejection the matcher and the model's
state can end up at different tokens.

## When it helps

- Requests ask for JSON, a schema, a regular expression or a grammar, and the engine speculates or samples on the GPU.

## When it does not

- Ordinary decoding, one token at a time: mask the logits, sample, advance the matcher.
- You need a grammar compiler. This is about using one, not writing one.

## How it works

**The law under a constraint.** Set every forbidden token to minus infinity, *then* apply temperature, top-k, top-p and
min-p. Forbidden tokens have probability 0, and the filters see only what is allowed.

**Drafts.** Compute both laws, target p and drafter q, under the mask of that position. Accept a draft with probability
`min(1, p/q)`; correct from `max(p - q, 0)`, normalized. Both laws are zero outside the language, so the correction
stays inside it.

**One frontier.** Matcher and model state always stand at the same token. Test drafts on a copy of the matcher, and
return both to the accepted prefix after a round.

**In a recorded decode round.** Keep each request's mask as a bitmask in a GPU buffer with a fixed address, and let the
sampling kernel read it with the logits. A new mask is one small copy between rounds. Requests without a constraint have
all bits set, so one graph serves both. The mask for the second token depends on the first, so the simple form lets a
constrained request emit one token a round while the others keep their drafts.

## Port it to your engine

The engine supplies a matcher that gives the allowed set of a prefix and can be copied or rewound, and a vocabulary with
the exact bytes of every token.

Preserve:

- the mask before the filters, for target and drafter alike;
- the end-of-text token allowed only where the output is complete;
- an error for an empty allowed set, never a silent return to unconstrained text.

Reference: [constrained.py](code/constrained.py): the masked law, acceptance and residual in plain Python.
[device_rounds.py](../token-sampling/code/device_rounds.py) shows the bitmask in a decode round.

## What was measured

Not measured: neither the time for computing masks nor the effect on speed or quality.

## Sources

- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702): guiding generation with
  regular expressions and grammars.
- [XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models](https://arxiv.org/abs/2411.15100):
  computing grammar masks quickly.
- [llguidance](https://github.com/guidance-ai/llguidance): another library that computes such masks.
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): the acceptance rule and
  its residual.
- crit's own work: putting the mask before the filters of both laws inside a decode round.
