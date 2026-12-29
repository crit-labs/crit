# Saving and restoring the state of a prompt prefix

Store everything a model needs to continue after a prefix (KV cache, recurrent states, draft state) under the exact
tokens that made it, and restore the longest usable prefix instead of computing it again.

## The problem

Chats, agents and shared system prompts send the same beginning again and again. Keeping it in GPU memory works until
that memory is needed. Saving it is easy to get wrong: a KV cache restored under other weights, positions or a different
cache format gives fluent wrong answers, and a recurrent state cannot be cut back to a shorter prefix the way a KV cache
can.

## When it helps

- Requests share long beginnings and leave GPU memory between turns.
- Loading the state costs less than the prompt pass: long prompts, fast disks or much host memory.
- The model is a hybrid with recurrent layers, where several kinds of state must be restored to one common position.

## When it does not

- Prompts are unique or short.
- One session at a time: keep the live state while the next request extends it, plus one copy of the recurrent state at
  the end of the prompt, and serialize nothing.

## How it works

**Identity.** A record is `(fingerprint, codec, prefix bytes) -> state bytes`. The fingerprint covers everything that
changes what the state means: weights, cache precision, position rules, images or other inputs beside the tokens. The
prefix is encoded as fixed-width token IDs, so that a byte prefix is a token prefix. Rendered chat text does not have
that property.

**Publication.** Write to a temporary file, flush it, then rename it over the target. A reader sees the old record or
the new one, never half of one.

**Several components at once.** A manifest names every component with its size and digest. Restoring allocates all
destinations privately, copies, and publishes them together after every copy has completed. One missing component means
no restore.

**A position all components accept.** A KV cache can stop at any page boundary; recurrent state exists only at the
positions where it was captured. Taking the shortest of the components' longest hits is wrong. Lower the candidate
position until every component accepts it (least common multiple of the page sizes, intersected with the capture lists);
zero means recompute.

**Whether to restore.** Compare

```text
restore   = sum over copies (bytes / bandwidth + batches * latency) + prefill of the remaining tokens
recompute = prefill of all tokens
prefill of s tokens after b = ceil(s / chunk) * call + s * token + (b*s + s*(s+1)/2) * pair
```

with coefficients measured on your machine. A shorter prefix on the GPU often beats a longer one on disk.

**Raw files.** State that already lies in pinned host memory goes to disk as a small header plus one extent aligned to 4
KiB, written and read with direct I/O where the system allows it. The least recently used files go first when a budget
is full.

**Moves while decoding.** Copies run through a few bounded staging buffers, a limited number of bytes per decode step,
so that saving one session does not stall the others.

## Port it to your engine

Your engine supplies the list of all state a continuation needs, a codec per component, a fingerprint bound to the
weights' content (names and shapes cannot show rewritten values), the device copies with their completion events, and
measured bandwidths.

Preserve:

- only committed state is saved, with speculative tokens rolled back first;
- all components become visible at once, after their copies completed;
- a source is pinned from the moment it is chosen until its last reader is done;
- after a restore, compute only the tokens past the restored position, and at least one, since the logits of the last
  prompt token are not part of the state.

Reference (standard library): [implementation.py](code/implementation.py) store and longest-prefix lookup,
[bundles.py](code/bundles.py) all-or-nothing restore, [coordination.py](code/coordination.py) the common position,
[planning.py](code/planning.py) the cost comparison, [transfers.py](code/transfers.py) paced copies,
[tiers.py](code/tiers.py) memory tiers with pinning, [prefetch.py](code/prefetch.py) loading while a request waits,
[raw_files.py](code/raw_files.py) aligned files. The simple lookup reads and hashes every record: put an index or a trie
in front for more than a few. Copy the tests [bundles](../../../../tests/test_checkpoint_bundles.py),
[transfers](../../../../tests/test_checkpoint_transfers.py) and
[prefetch](../../../../tests/test_prefetch_controller.py), and add your own: a continuation from restored state gives
the tokens of a recomputed one, also after a truncated record and a changed chat rendering.

## What was measured

Speed: not measured. Host tests cover corruption, wrong identities, capacity, all-or-nothing restore, short reads and
races between eviction and readers. GPU transfers, crash recovery and model continuation are not covered.

## Sources

- [Marconi: Prefix Caching for the Era of Hybrid LLMs](https://arxiv.org/abs/2411.19379): prefix caching for models with
  recurrent layers, whose states cannot be cut to a shorter prefix.
- crit's own work: the store, the all-or-nothing restore and the cost comparison.
