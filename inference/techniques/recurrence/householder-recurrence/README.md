# householder-recurrence

The recurrence slot for gated DeltaProduct layers: each token takes `steps` gated delta-rule updates of its
sequence's state, so its transition is a product of `steps` generalized Householder transforms (the decay on the
first update, the query read on the last). With one step it is the gated delta rule, and the plugin is the plain
pooled recurrence.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## How it runs

The arithmetic is [recurrent-state-recovery](../recurrent-state-recovery/README.md)'s pooled gated-delta recurrence
(its column scan, deferred commit and chunked prefill, on crit's kernel recurrent-scans where it builds and a torch
formula otherwise), run over sub-tokens. The model hands the recurrence `steps` rows a token (each update's key,
value and beta; the decay on the first row and 0 after it; the query on the last row and zeros before it) and reads
every `steps`-th output. What the plugin adds is the bookkeeping that counts tokens where the state counts sub-tokens:

- The state lives in a pool of its own whose rows hold `steps` times the tokens. A verify window of w + 1 tokens is
  a row of steps × (w + 1) sub-tokens, so `accept(sequence, n)` keeps steps × n of them and a round's commit keeps
  steps × n_emitted columns.
- The causal convolution before the recurrence reads real tokens, so its window lives in a second pool (one unit
  state, the convolution's channels) that counts tokens as the model does.
- Each batch a forward reads has a sub-token twin (a step's rows, a captured round's rows × columns, a captured
  prompt chunk's bucket and count, each times `steps`), made once a step and shared by the layers.

The model's block calls `householder(steps)` before its pools are made. A pool made without steps (a model's
declared convolution windows, heads = keys = values = 1) is the plain pool.

## Options

`steps` (the block sets its own), and recurrent-state-recovery's `prompt_rows`, `exact_rows`, `chunk_fp32`,
`prefill`, `scan`, `commit`, `kernels` and `elastic`. `exact_rows` counts sub-tokens: a prompt chunk of n tokens is
steps × n of them.

## Exactness

A token's updates are its sub-token rows run as one row of the plain pool, bit for bit, in decode, in prompt
chunks and across a captured round's commit, so the plugin inherits recurrent-state-recovery's levels. A packed
round (rows of different token counts) is refused: the sub-token twin is made for rectangular rounds.

## Worked example

Run from `code/` with Python 3.11+: a token of two updates is two rows of recurrent-state-recovery's recurrence, the
decay on the first and the query on the last, and the model reads the last row's output. With beta 1 an update is a
projection, so a token that takes the same update twice ends in the state one update gives.

```python
import sys
sys.path.insert(0, "../../recurrent-state-recovery/code")
from chunked_prefill import Geometry, Step, sequential

geometry = Geometry(2, 1)
key, value, query = (0.6, 0.8), (1.5,), (0.3, -0.4)
token = [Step((0.0, 0.0), key, value, -0.1, 1.0),   # the first update: the decay, no read
         Step(query, key, value, 0.0, 1.0)]         # the last: no decay, the query read
outputs, state = sequential((0.2, -0.3), token, geometry)
assert outputs[0] == (0.0,)                         # only every steps-th output is the token's
once, single = sequential((0.2, -0.3), [Step(query, key, value, -0.1, 1.0)], geometry)
assert max(abs(a - b) for a, b in zip(state, single)) < 1e-5     # up to the key norm's epsilon
assert abs(outputs[1][0] - once[0][0]) < 1e-5
```

## Tests

[tests/test_householder.py](tests/test_householder.py) holds the plugin to the plain recurrence it runs over
sub-tokens: decode tokens, prompt chunks then decoding, and a captured round of width 2 committing 1, 2 or 3 tokens
have the bits of the plain pool's sub-token rows and of decoding the accepted tokens one by one. Without steps it
matches the slot's reference (sequential-recurrence, the token-by-token recurrence).
