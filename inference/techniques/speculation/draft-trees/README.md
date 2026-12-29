# Verify a tree of drafts in one target pass

A tree round on Core's round driver, once a chain round is correct on the device
([device-speculative-round](../device-speculative-round/README.md)).

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## On the device inside captured rounds

[device_tree.py](code/device_tree.py) is tree.py's drafting and walk over device tensors (the plugin's `draft:device` and
`verify:device`): every row's frontier is expanded at once (`head.logits(depth, tokens, view, parents=...)`, the top
`branch` tokens by (logit desc, id asc) through an exact composite key, log-softmax scores in FP64), the beam and the
kept nodes ranked by (score desc, index asc), nodes ordered by depth then rank, and PAD nodes under the root when there
are fewer candidates than nodes. The walk finds the accepted path at once (a node stands when its token is its
parent's prediction and its parent stands; siblings hold distinct tokens), writes `tree_path` (the rows a KV commit
keeps, and the logits rows each emitted token's log-probability is read from) and rewrites the round's predictions in
path order, so what the driver reads by column afterwards (a truncation, the result block) is the path's. Its buffers
(parents, depths, path) are the plugin's own, reserved once. The verify pass needs ancestor masks in attention (`attention:tree`); in a sampled round each node predicts
the target's own draw at its depth (token-sampling's `predictions_device` over `view.tree_depths`).

## What the code supplies

| File | Supplies |
| --- | --- |
| [tree.py](code/tree.py) | Host reference: `expand`, `draft` (EAGLE-2 candidates and the kept tree), `build`, `chain`, `accept`, `compaction`, `apply`, `draft_rank` and `DraftRanks` |
| [device_tree.py](code/device_tree.py) | The device form: `draft_tree` and `accept_tree` over a round's rows, `TreeBuffers` |

`DraftRanks` counts, from recorded chain rounds and the drafter's logit rows, the rank of the target's token at each
draft position; `DraftRanks.covered(d, w)` is the share a tree of width `w` at depth `d` would have held.

## What the engine supplies

The drafter's forward over the frontier (a device draft head that takes `parents`, with its own
KV and tree mask), the target's verify over all nodes with the masks and depth positions, and
a KV pool that keeps the rows of `tree_path`
([attention-state](../../attention/attention-state/README.md)). One tree round on Core's round
driver (`crit_plugins.rounds`):

```text
draft:   draft_tree(view, head, depth, branch, beam, buffers): head.logits per depth over the frontier
         -> view.drafts (node i's token at column i - 1), view.tree_parents, view.tree_depths
verify:  the target over N nodes at frontier + tree_depths under their ancestor masks (attention:tree)
         predictions: argmax per node, or token-sampling's predictions_device
accept:  accept_tree(view, buffers) -> n_emitted, n_matched, emitted, tree_path
commit:  the KV pool keeps the rows of tree_path (commit_round)
```

A round needs `N` KV rows past its frontier and `branch * (1 + (depth - 1) * beam)` candidates
per request; the path and depth buffers are the plugin's own. With fewer candidates than nodes
the rest are PAD nodes under the root, which no prediction matches.

## Worked example

From `code/`: a toy drafter that prefers `x + 1`, then `x + 2`, after token `x`, and a
target that takes the drafter's second choice after the first token.

```python
from tree import DraftRanks, accept, apply, chain, compaction, draft

def drafter(paths):
    """After token x the drafter prefers x + 1, then x + 2, ... (mod 10)."""
    return [[-1.5 * ((t - (p[-1] if p else 0) - 1) % 10) for t in range(10)] for p in paths]

_, tree = draft(drafter, root=0, depth=3, branch=2, beam=2, nodes=7)
assert tree.tokens == (0, 1, 2, 2, 3, 3, 3) and tree.parents == (-1, 0, 0, 1, 1, 2, 3)
assert tree.masks[6] == 0b1001011 and tree.depths[6] == 3       # node 6: path 0 -> 1 -> 3 -> 6

target = {(): 1, (1,): 3, (1, 3): 7}                          # the target's next token after each path
def predictions(t):
    paths = {0: ()}
    for i in range(1, t.nodes):
        paths[i] = paths[t.parents[i]] + (t.tokens[i],)
    return [target.get(paths[i], -1) for i in range(t.nodes)]

emitted, path = accept(tree, predictions(tree), remaining=8)
assert emitted == [1, 3, 7] and path == [0, 1, 4]
line = chain(0, [1, 2, 3])                                     # the drafter's first choices only
assert accept(line, predictions(line), remaining=8)[0] == [1, 3]
assert compaction(path, len(emitted)) == [(4, 2)]
assert apply(["r%d" % i for i in range(7)], compaction(path, 3))[:3] == ["r0", "r1", "r4"]
ranks = DraftRanks(positions=3, ranks=2)                       # the chain round above: its first draft accepted
ranks.record(drafter([[], [1], [1, 2]]), [1, 3, 7], matched=1, emitted=2)  # the target's 3: drafter's second choice
assert ranks.counts == [[1, 0, 0], [0, 1, 0], [0, 0, 0]] and ranks.covered(1, 2) == 1.0
```

## Costs and validation

The device form is torch: each depth costs a top-`branch` and a log-softmax
in FP64 over the frontier's rows, the walk a few elementwise operations over the nodes.

[test_draft_trees.py](../../../../tests/test_draft_trees.py) checks the reference: kept sets are
ancestor closed, chains walk as greedy speculation does, emitted tokens are always the
target's, compaction places exactly the kept rows, and a draft rank below `w` at the first
position is exactly when a one-level tree of width `w` accepts the target's token. No
end-to-end speedup is claimed.
