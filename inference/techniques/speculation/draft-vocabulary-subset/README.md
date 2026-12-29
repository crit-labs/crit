# Draft against a vocabulary subset of the existing output head

The drafter reads an indexed subset of the model's existing output head; verification keeps the full head.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## On the device inside captured rounds

The plugin's `draft:device` form keeps the subset as a device tensor the model's device head reads as `head.rows` (the
head computes only those rows), takes each depth's best subset row (or the sampler's draft draw over them, mapped to
target ids), and counts the emitted tokens on the device: `commit_round` stages the round's tokens (a truncation's
second commit overwrites them) and the next round's draft counts them and, every `refresh` rows' rounds, chooses the
subset again (the `size` most emitted, lower ids first on a tie) in place, with no host between rounds.

## What the code supplies

- [subset.py](code/subset.py): `choose_subset`, `prior_subset`, `SubsetHead`
  (mapping, validation, `ranges()`), first-maximum `argmax`, `target_argmax`,
  `draft_argmax`, `coverage`, `expected_tokens`, `draft_head_cost`
  (`DraftHeadCost`) and `choose_size` (most tokens per millisecond).

## What the engine supplies

The head encoding and decoder, hidden states, frequency statistics, subset size,
and the draft step itself (inside the captured draft step for a GPU
[device round](../device-speculative-round/README.md)). Keep the subset as an
immutable ascending `int32` device array beside the head; recompute it offline or
between requests. Check it on held-out prompts in several languages (crit Eval's held-out set and generality gate)
against the full head. Account for the index and any contiguous row copy in Core
resources.

## Worked example

Run from `code/`. Whenever the target's argmax is inside the subset, the draft
equals it.

```python
from subset import SubsetHead, choose_subset, draft_argmax, draft_head_cost, target_argmax

counts = {0: 1, 1: 40, 2: 3, 3: 25, 4: 30, 5: 2}
subset = SubsetHead(choose_subset(counts, 3), vocabulary=6)
assert subset.rows == (1, 3, 4) and subset.index(3) == 1 and subset.token(2) == 4

head = [[0.0, 1.0], [1.0, 0.0], [0.0, 0.5], [0.9, 0.1], [0.5, 0.5], [0.0, 2.0]]
inside = [1.0, 0.2]                    # target argmax is token 1, in the subset
assert target_argmax(head, inside) == draft_argmax(head, inside, subset) == 1
outside = [0.0, 1.0]                   # target argmax is token 5, outside the subset
assert target_argmax(head, outside) == 5 and draft_argmax(head, outside, subset) == 4

cost = draft_head_cost(vocabulary=6, hidden=2, size=3, draft_tokens=4, bytes_per_weight=2)
assert (cost.full_bytes, cost.subset_bytes) == (96, 96)  # tiny heads do not pay for the index

# Choose the size from measured rounds, not coverage: the largest head wins here despite costing more.
from subset import choose_size
best, rates = choose_size({32768: (2.38, 17.0), 49152: (2.83, 17.4), 98304: (3.54, 18.6)})
assert best == 98304 and rates[98304] > rates[49152]

# No statistics: the lowest IDs plus the control token at the end, read as two runs.
from subset import prior_subset
prior = SubsetHead(prior_subset(6, 3, required=(5,)), vocabulary=6)
assert prior.rows == (0, 1, 5) and prior.ranges() == ((0, 2), (5, 6))
assert draft_argmax(head, outside, prior) == 5  # the control token is draftable
```

## Validation

[Python fixtures](../../../../tests/test_device_rounds.py) cover subset choice, the
prefix prior, mapping, the inside-subset equality including ties, and a
speculative loop that reproduces ordinary greedy output token for token. Acceptance for a real
model must be measured.
