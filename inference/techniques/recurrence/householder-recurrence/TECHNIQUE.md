# Layers with several state updates a token, on kernels for one

Run a DeltaProduct layer, which applies several gated delta updates for each token, on an ordinary delta-rule kernel by
giving it a longer sequence of sub-tokens.

## The problem

DeltaProduct layers update their state several times a token, a product of reflections instead of one. Kernels for gated
delta layers do one update a token. A new kernel family for each number of updates would repeat the work of prompts,
decode, verification and rollback.

## When it helps

- The model's linear-attention layers take a fixed number of gated delta updates a token.
- You already have, or can take,
  [kernels for the gated delta rule](../../../../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md).

## When it does not

- One update a token: use those kernels directly.
- The updates of a token differ in kind.

## How it works

A token with s updates becomes s rows of the plain recurrence:

- each row has its update's key, value and gate;
- the decay belongs to the first row, the others have log decay 0;
- the query belongs to the last row, the others have a query of zeros;
- the layer reads every s-th output.

The arithmetic is unchanged, so the results are exact. What needs care is counting. The state counts sub-tokens and
everything else counts tokens:

- a window of w + 1 tokens is a row of s * (w + 1) sub-tokens, and accepting n tokens keeps s * n of them;
- a convolution in front of the recurrence reads real tokens, so its window advances by n;
- a padded prompt chunk of n real tokens has s * n valid rows.

## Port it to your engine

The engine supplies a delta-rule recurrence whose accepted length can be set, and the s updates of each token.

Preserve:

- decay on the first update and the query on the last, as the model defines;
- state and convolution window moved together, each in its own unit;
- limits given in tokens (longest window, prompt thresholds) multiplied by s for the recurrence.

Reference: [householder.py](code/householder.py) (the two counters and the rows' tables),
[test_householder.py](tests/test_householder.py) (decode, prompts and partly accepted windows against the plain
recurrence).

## What was measured

Not measured. Expect the plain recurrence's cost for s times the tokens.

## Sources

- [DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products](https://arxiv.org/abs/2502.10297):
  layers with several Householder updates a token.
- [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464): the gated delta rule each
  update follows.
- crit's own work: running them as sub-tokens of an ordinary delta-rule kernel.
