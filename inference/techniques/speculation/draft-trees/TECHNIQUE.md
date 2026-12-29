# Verifying a tree of drafts

Draft several alternatives at each step and check them all in one pass, so that a wrong first guess does not end the
round if the second guess was right.

## The problem

A chain of drafts stops at its first wrong token. Often the drafter's second or third choice was the right one. With a
single request, a pass over a few dozen tokens costs little more than over one, so there is room to check alternatives.

## When it helps

- One request or a few, and verifying extra positions is cheap.
- The drafter is often nearly right: the model's token ranks second or third.
- All of the model's state is attention.

## When it does not

- Recurrent layers: the state after a node depends on its path, so every branch would need its own.
- Large batches, where each extra position costs compute.
- Drafts sampled from the drafter's distribution. The rules here take the drafter's best k tokens.

## How it works

**Tree.** Node 0 is the pending token. Each other node is a drafted token with a parent, parents first. A node's mask
lists the nodes on its path from the root.

**Growing it.** Expand the root's best tokens. For each further level, run the drafter on the best few nodes and expand
those. A node's score is the sum of draft log-probabilities on its path. Keep the best N - 1 nodes overall. A child
never scores above its parent, so the kept set is always a tree.

**Verifying.** One pass over the N nodes. Node i is stored at `position + i` in the cache but uses `position + depth(i)`
for its rotary position, and attends to the prompt and its own path only.

**Walking.** Start at the root. If a child holds the token the model predicted, move there. Otherwise emit the
prediction and stop. The model chooses every token, so trees change how many tokens a round emits, not which. For
sampling, the prediction is the model's own draw at that depth.

**Compacting.** Accepted nodes lie scattered in the cache. Move them down in increasing order. Repeating the step moves
nothing.

**Choosing the shape.** First run chains and record at which rank the model's token stood in the drafter's list, by
depth. Widen a level only where that share grows faster than the cost of the extra positions.

## Port it to your engine

The engine supplies a drafter that can score several paths at once, attention with a mask for each node, separate cache
positions and rotary positions, and a cache that can move rows.

Preserve:

- parents before children, and fixed tie rules;
- predictions conditioned on exactly the node's path;
- padding nodes that no prediction can match, so one recorded graph serves smaller trees.

Reference: [tree.py](code/tree.py) (plain Python: `draft`, `accept`, `compaction`, `DraftRanks`),
[device_tree.py](code/device_tree.py) (torch, for a batch of rows on the GPU),
[test_draft_trees.py](../../../../tests/test_draft_trees.py). A tree in which every node has one child must behave
exactly like a chain.

## What was measured

Not measured: no speedup is claimed.

## Sources

- [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781):
  verifying a token tree in one pass.
- [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858): growing the
  tree by the drafter's confidence.
- crit's own work: the compaction rule and the rank counts for choosing a shape.
