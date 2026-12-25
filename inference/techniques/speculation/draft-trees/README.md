# Verify a tree of drafts in one target pass

Draft several continuations at once as a token tree, verify every node in one target pass
with an ancestor-only attention mask, and accept the longest path the target agrees with.
At batch size 1 a pass over a few dozen tokens costs about as much as one token, so a tree
that covers the drafter's second and third choices accepts more tokens per round than a
chain of its first choices. Every emitted token is still the target's own choice (argmax,
or its own draw for sampled requests), so trees change how many tokens a round emits, never
which.

## When to use it

Use it once a chain round is correct on the device
([device-speculative-round](../device-speculative-round/README.md)) and the drafter's
first choice is often wrong while its second or third is right: confidence varies along
the draft, as with MTP heads and EAGLE-style drafters. Size the tree by measured verify
cost: published batch-1 numbers on an 8B model show acceptance length rising from 2.25
(chain) to 2.92 (wide tree) while the per-node acceptance rate falls, so a tree pays only
while its extra verify columns stay cheap.

Not for layers with recurrent state (gated delta, Mamba): their state after a node depends
on its path, so a tree needs one state per node; keep chains for hybrid models. Not for
batched serving where verify is compute bound, and not with drafts sampled from the
drafter's law (multi-draft rejection sampling is not implemented): tree children are
deterministic (top-k).

## How it works

**Tree.** `N <= 64` nodes in topological order. Node 0 is the pending token, node `i > 0`
a draft token with parent `parents[i] < i`; `mask[i]` has bit `j` set for every node `j`
on its root-to-node path, `depth[i] = popcount(mask[i]) - 1`.

**Drafting (EAGLE-2).** Expand the root's `branch` best tokens; for `depth - 1` more
steps run the drafter on the `beam` best candidates of the newest depth (with the tree
mask in the drafter's own attention) and expand each. A candidate's score is its path's
draft log-probability; keep the `N - 1` best of all depths. Children never outscore their
parents and ties go to the earlier candidate, so the kept set contains every kept node's
parent. Nodes are ordered by depth, then score, so parents come first. A NaN logit ranks
as -inf, and a candidate scoring -inf is never kept, so a row of NaN from the drafter
drafts nothing instead of an out-of-range token.

**Verify.** One target pass over the `N` nodes at KV slots `frontier + i` and RoPE
positions `frontier + depth[i]`, with the masks as attention trees (a decode attention kernel that takes a per-row
ancestor mask). Each node's prediction is the target's
argmax, or for a sampled request its own draw at output position `outputs + depth[i]`:
[token-sampling](../../sampling/token-sampling/README.md)'s `predictions_device` over `view.tree_depths`
(its kernel's `Rows::tree`), which also stages the path's tokens for penalties.

**Walk.** From the root, move to the child whose token equals the node's prediction,
emitting it; when no child matches, emit the prediction (a correction, or the bonus at a
leaf); stop after an accepted stop token or at the output allowance. With greedy
predictions this is greedy speculation over the tree; with the target's own draws a node's
emitted token is exactly what plain sampling draws there, so the law is the model's.

**Compaction.** Emitting `m` tokens materializes the root and the first `m - 1` accepted
nodes, whose rows sit at `frontier + path[i]`. Moving `path[i] -> i` in increasing `i`
places them at `frontier + 0 .. m - 1` without overwriting a row a later move reads (path
nodes increase). Afterwards the path is set to the identity, so rerunning commit after a
Core truncation moves nothing.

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

## Choosing widths from data

Measure before building a tree. Run chain rounds and record each one in `DraftRanks` (tree.py)
with the drafter's logit row at each draft position: for every position `d` the round
compared (`d < n_matched`, and `d = n_matched` when a correction was emitted there; a round
cut off by its output budget or ending on an accepted stop compared no further) it counts the rank of the
target's token in the drafter's row, ranked as `expand` ranks children, in a histogram
`[positions][ranks + 1]`. Row `d`'s rank-0 count is the drafts
accepted at `d`; the share of its counts below `w` (`DraftRanks.covered(d, w)` in tree.py)
is how often a tree of width `w` at depth `d` would have held the target's token. Widen a
depth only where that share grows by more than the extra verify columns cost, measured on
the device that runs the engine. The counts come from the chain's context: past the first
widened depth they estimate a tree's acceptance, they do not measure it.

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

## Adapting it

Preserve: parents before children, masks equal to the root-to-node paths, predictions
conditioned on exactly those paths, the walk's rule and control-block writes, compaction in
increasing position, and the identity path after commit. Adaptable: `branch`, `beam`,
`depth` and `N` (measure them together with verify cost), the drafter's tree attention, a
static tree shape instead of dynamic selection, fusing selection into the drafter's head,
and a per-round width from recent acceptance (one graph per width).

## Costs and validation

A tree round costs the drafter's `depth` passes over at most `beam` rows, `N` verify
columns instead of `K + 1`, small selection kernels and the row moves of compaction (at most
`depth` rows per array). The device form is torch: each depth costs a top-`branch` and a log-softmax
in FP64 over the frontier's rows, the walk a few elementwise operations over the nodes.

[test_draft_trees.py](../../../../tests/test_draft_trees.py) checks the reference: kept sets are
ancestor closed, chains walk as greedy speculation does, emitted tokens are always the
target's, compaction places exactly the kept rows, and a draft rank below `w` at the first
position is exactly when a one-level tree of width `w` accepts the target's token. No
end-to-end speedup is claimed.
