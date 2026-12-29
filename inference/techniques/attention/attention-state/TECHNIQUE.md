# Paged KV cache with cheap rollback and forks

Keep keys and values in fixed-size pages with a page table per sequence, so that sequences grow without copies, share
prefixes, and drop rejected speculative tokens by moving a length.

## The problem

One contiguous KV buffer per request wastes memory (it is sized for the longest answer), copies whole caches to fork a
sequence, and turns speculative decoding into bookkeeping: rows written for rejected drafts must never be seen again.

## When it helps

- Several sequences of different lengths, shared system prompts, parallel samples or draft trees.
- Speculative decoding, or any step whose tokens may be taken back.
- Long contexts whose 16-bit KV cache does not fit: pages can hold 8- or 4-bit rows.

## When it does not

- One request at a time with a fixed context: a contiguous buffer is simpler and may be faster. Measure.
- Recurrent layers. Their state cannot be cut back by a length
  ([restoring it](../../recurrence/recurrent-state-recovery/TECHNIQUE.md)).

## How it works

**Pages.** A pool holds `[layers][pages][page size][KV heads][dim]` for keys and values. A sequence owns a list of
pages, and position `p` lies in page `table[p / size]` at row `p % size`. A fork copies the table, not the pages; a page
that two sequences share is copied when one of them writes to it.

**Two lengths.** Rows are written at the end first and count only when they are accepted: `commit(n)` keeps the first
`n` new rows, `rollback()` none. Rejected rows are simply overwritten by the next step. While a block of drafts is being
checked, each query sees positions up to its own, not all that were written.

**On the GPU.** In a captured graph the length lives on the device: a checking pass writes `K + 1` rows from the current
length, adds the accepted count, and the next pass starts there. No pages are allocated inside the graph; they are taken
up to the request's limit before it. Masked-out tokens write to one spare page.

**Sliding windows.** A layer that sees only the last `W` tokens needs a ring of `ceil((W + S) / page) + 1` pages, where
`S` is the longest write of one step. Expand the ring into the ordinary page table and every attention kernel reads it
unchanged.

**Row formats.** Beside 16-bit rows: FP8 (E4M3) with one FP32 scale per row (`max(|row|) / 448`), INT8 with one scale
per row (`max(|row|) / 127`), and NVFP4 (two codes a byte, a scale per 16 values and one per row). A scale per row needs
no calibration.

**Low-precision prompts.** In long prompts most time goes into reading the context again for each chunk. The products
can run in INT8, FP8 or FP4 following SageAttention: groups of 64 positions, keys with their group's mean removed,
probabilities and values in FP8, and the group that holds the row's own position in 16 bits. Fixing the groups by
position keeps a row's bits independent of how the prompt was cut into chunks. This is a lossy method, so check quality.

**An elastic pool** reserves the address range of the longest context and backs only the pages in use (CUDA's virtual
memory API). The rest serves as a cache for something else until the context grows.

## Port it to your engine

Your engine supplies the projections and rotary positions, the acceptance decision, one state per request or branch, and
an identity for shared prefixes that names weights, layer kinds, positions and the row format.

Preserve:

- a query sees exactly its own causal prefix, also among several drafts;
- commit only after every layer has succeeded; roll back on failure and on cancellation;
- a page is not reused while a queued kernel still reads it, so releasing a page and rewinding a length are different
  events;
- a whole-prompt hit still computes its last position, because no logits are stored.

Reference: [implementation.py](code/implementation.py) is the transaction in plain Python, [pages.py](code/pages.py) the
pool in torch (memory calls come from crit's `crit_plugins` package), [low_precision.py](code/low_precision.py) the
low-precision arithmetic in FP64 and FP32, [rope_table.py](code/rope_table.py) rotary frequencies for the common scaling
types. The GPU kernels that read and write these pages are
[paged KV attention](../../../../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md). Copy
[test_pages.py](tests/test_pages.py), [test_sliding_passes.py](tests/test_sliding_passes.py) and
[test_low_precision.py](tests/test_low_precision.py).

## What was measured

All on one RTX 5090:

- NVFP4 rows against FP8 rows: 1.45 times the context, 41% less KV memory, decode equal. Prompts got slower: time to the
  first token +17% at 30K tokens, +27% at 60K and +35% at 100K on a 27B hybrid model, +23% at 30K on a dense 33B model.
- Pages backed by host memory over PCIe 5.0 are read at 28 GB/s, on the GPU at 690 GB/s: 4 GiB of them add about 150 ms
  to every pass that reads them all.
- Attending a chunk's own keys unquantized while later reads see quantized ones moved token log-probabilities by up to
  3.2 nats on a 27B model. Read them quantized from the start.

Paging against a contiguous cache was not measured.

## Sources

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180):
  pages, page tables and sharing them between sequences.
- [SageAttention2: Efficient Attention with Thorough Outlier Smoothing and Per-thread INT4 Quantization](https://arxiv.org/abs/2411.10958):
  low-precision prompt attention with smoothed INT8 keys.
- [SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training](https://arxiv.org/abs/2505.11594):
  its FP4 form.
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864): rotary positions.
- crit's own work: the commit and rollback rules, and quantized rows in the pages.
