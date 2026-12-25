# Transactional KV, shared pages and explicit-prefix attention

Stage attention state provisionally, expose the intended causal prefix to a query,
and commit only the accepted part. A Python host formula makes that behavior
executable without a page layout or kernel. The plugin's device form is a paged
pool in torch: every layer's keys and values in pages, each sequence's page
table, copy-on-write forks and captured rounds.

## When to use it

Use this when request state may be partially accepted, rolled back or
checkpointed, especially during speculative verification, or as a small attention
reference. It does not describe recurrent state or every attention variant. Measure
paging against contiguous state for single-request workloads; it pays off with
variable-length concurrent state, prefix sharing or branches.

## How it works

`KVState` holds ordered `committed` and `pending` rows (key width `K`, value width
`V`). `stage` validates and appends to pending within capacity; `commit(n)` keeps
the first `n` pending rows and drops the rest (no argument commits all; a bad count
changes nothing); `rollback()` drops pending; `attend(query)` reads committed rows,
or all rows with `include_pending=True`:

```text
score_i = dot(query, key_i) * scale       default scale = 1 / sqrt(K)
weight_i = exp(score_i - max(score)) / sum_j exp(score_j - max(score))
output[c] = sum_i weight_i * value_i[c]   for c in 0..V-1
```

`include_pending=True` is not a per-query causal mask: an earlier query in a
verification block must see only its own prefix, or use a backend with an
explicit mask.

`rope_table(rope, head_dim, max_position_embeddings, sequence_length)` ([rope_table.py](code/rope_table.py)) gives the
rotary frequencies from the model's `config.json`: the inverse frequency of each rotated pair (`rotary_dim(rope,
head_dim)` dimensions rotate) and the attention factor that scales cos and sin, as Hugging Face's `ROPE_INIT_FUNCTIONS`
derive them, for `default`, `mrope`, `linear`, dynamic NTK, YaRN (with `mscale`, `attention_factor` and `truncate`),
`llama3`, `longrope` and `proportional` (a table as wide as the head, of which the first `partial_rotary_factor` turns
and the rest keeps its values). `rope` is `crit_core.model`'s `RopeConfig` (`load_model_config(...).rope`, or one layer
type's of `rope_by_layer_type` where the config keys its rope by layer type), `max_position_embeddings` the declared
length dynamic NTK needs and YaRN, Llama 3 and LongRoPE read when the rope object leaves factor or original length out;
`sequence_length` picks dynamic NTK's base and LongRoPE's long factors past the original length. Other types and missing
parameters are refused. `tests/test_rope_tables.py` checks it against Transformers.

## What the code supplies

| File | Supplies |
| --- | --- |
| [implementation.py](code/implementation.py) | `KVState`, its transaction and a stable-softmax formula; optional `backend(query, rows, scale)` |
| [rope_table.py](code/rope_table.py) | `rope_table`, `rotary_dim`, `RopeTable`: rotary frequencies and attention factor from `config.json`'s rope parameters |
| [pages.py](code/pages.py) | `KVPool`: the device form, a paged pool in torch ([below](#on-the-device)) |
| [device_attention.py](code/device_attention.py) | The attention slot's device form over the pool |
| [low_precision.py](code/low_precision.py) | `prompt_attention`: low-precision prompt attention for quality mode speed (SageAttention2's 8-bit method, an MXFP4 Q K^T form), the arithmetic of paged-kv-attention's `low-prefill`, its FP64 host form and its FP32 torch form ([below](#low-precision-prompt-chunks)) |

Device attention over paged KV can also come from a provider
([Kernels' libraries](../../../../kernels/README.md#libraries)): FlashInfer's paged and ragged attention
(BF16 and FP8 KV, prefill, decode and a verify's query block) or FlashAttention's paged KV,
which read a block table like the pool's. Store device pages in a format the provider reads
(BF16 or FP8 rows per head).

**Sliding-window layers as rings (`kv:sliding`).** A pool made with `pool(..., sliding=W, span=S, positions=N)` holds
the layers whose tokens see only their last W positions: each sequence keeps a ring of ceil((W + S) / page) + 1 pages
(S: the most positions a row writes in one step; N: the most positions a sequence reaches, the page tables' width),
logical page p in ring page p mod ring. The tables the attention reads are the ring expanded to the logical pages, so a
position older than the window aliases a newer one's page, which the window never shows: every kernel path of
paged-kv-attention reads it unchanged. A sequence holds at most its ring whatever its length, a fork shares the ring
until either writes, and the plugin's facts count these pools as `kv_sliding_bytes_per_sequence`.

**Lending the pool's unused pages.** The device pool ([pages.py](code/pages.py) `KVPool`) keeps its page tensors in
one allocation, with `spare` bytes after them for a borrower, and takes the lowest free page first, so every page at
or past its `floor` holds no KV. A device expert cache borrows that memory: `lendable()` gives the allocation, each
page tensor's place in it, the spare bytes and the floor, and `on_reserve(callback)` calls the borrower before a page
at or past the bound it returned is handed out (it reclaims the slots under the new floor first) and after the floor
falls (pages freed). Readers see the same tensors as without a borrower.

**An elastic pool.** A pool sized for the longest context holds device memory its sequences rarely use. With the
plugin's `elastic` option the page tensors lie in one reserved address range (`crit_plugins.memory`) of which only the
pages sequences hold are backed, 256 pages (4,096 tokens) of every layer at a time, so every address stays and readers,
writers and captured rounds are unchanged. Taking a page past the backed ones first asks the device's givers for the
bytes (the device memory's `need()`: an expert cache gives up its coldest slots). A device that has no memory left
refuses the page as a pool whose pages are all in use does, after asking what keeps sequences it can do without to close
one. When a closed sequence lowers the floor by more than 256 pages their backing goes back and the givers grow into it.
Such a pool lends nothing. Where the driver has no virtual memory API, or with spare bytes asked for, the pool is one
allocation. `backed_bytes()` says what the pages take.

**Pages in host memory.** With `host_pages_mib`, an elastic pool that finds the device full and nothing left to close
backs its next pages from pinned host memory instead of refusing the request, up to that many MiB a pool and never into
the host's last 2 GiB. The pages keep their addresses, so each row has the bits it has on the device. What it costs is
the link: on an RTX 5090 over PCIe 5.0 kernels read and write such pages at 28 GB/s where pages on the device go at 690,
so 4 GiB of them add about 150 ms to every pass that reads them all (`host_bytes` says how many bytes lie there). They
are given back as soon as the sequences above them close. The mapping works under Linux (WSL) and Windows.

## What the engine supplies

Keep one state image per request or owned branch. Apply position transforms and
key/value construction before staging, and pass the model's own attention scale.
The engine rolls back provisional KV on failure or cancellation and commits only after
all layers succeed. Map acceptance to the session's committed cursor; a produced token need
not have its own KV row yet, so keep the engine's decode convention.

Prefix tokens describe state **already materialized** in KV. A full prompt hit
supplies no next-token logits or other model state: recompute the last position,
look up an earlier prefix, or retain those results under a compatible identity.
The identity must name weights, layer, adapter, positional conventions and KV
representation (including the codec for encoded pages). A prompt cache verifies hits by
tokens, never KV values, so an incomplete identity silently reuses wrong state.

On a GPU, a speculative round can keep the KV frontier on the device: verify
writes K+1 rows at `frontier..frontier+K`, acceptance advances the frontier by
`n_accepted` without a host read, and the next round overwrites rejected rows.
See [device-speculative-round](../../speculation/device-speculative-round/README.md).

## On the device

The plugin's device form is a paged pool in torch ([pages.py](code/pages.py)):
every layer's keys and values in pages of `page` positions, each sequence's
page table, copy-on-write forks, and these page types:

| Page type | A position's row of one KV head |
| --- | --- |
| BF16, FP16, FP32 | The values as they are |
| `fp8` | FP8 E4M3 with the layer's key and value scales |
| `fp8:row` | FP8 E4M3 with an FP32 scale of its own: the row's absolute maximum over 448, the quotient rounded to the nearest E4M3 value |
| `int8` | INT8 with an FP32 scale of its own: the maximum over 127, rounded to the nearest code, ties to even |
| `nvfp4` (quality mode speed's) | E2M1 codes two a byte, an E4M3 scale per 16 values and an FP32 scale of its own: `dim` values, a multiple of 16, in `dim / 2 + dim / 16` bytes, the NVFP4 host codec's block rule at a global scale of the row's own (`crit_plugins.encodings.nvfp4_kv_rows`; `stored_width` gives a row's bytes, `position_bytes` prices it) |

`fp8_rows`, `int8_rows` and `nvfp4_rows` are the encoding rules; crit's kernel
`paged-kv-attention` (built for the engine's device, with the engine's tuned knobs
or its defaults) writes a step's keys and values in one launch with the same
codes and scales, and torch writes them where it does not build.

nvfp4 is a long-context option (model-template's `kv: nvfp4`, opt-in). Measured on
an RTX 5090 against fp8:row:

nvfp4 is a long-context option (model-template's `kv: nvfp4`, opt-in). On an RTX 5090 against fp8:row it gives about
1.45x the context and 41% less KV memory with decode at par, slower prompts from 30K up (a 27B hybrid's TTFT +17% at
30K, +27% at 60K and +35% at 100K; a dense 33B's +23% at 30K), and drift within the speed gate, the dense model's
long-prompt p99 near its limit (4.1 against 4.0).

**Captured decode rounds** bind a sequence to a round slot (`rounds:kv_cache`):

- `bind(slot, sequence, capacity)` takes its pages up to `capacity` positions (prompt, output limit and the widest
  verify window) and puts its page table at a fixed device address (`round_tables`), copying a page a fork still shares.
- `reserve(RoundBatch)` computes every token's slot on the device from those tables and the batch's positions, so a
  captured round never allocates or waits for the host; a round wider than the pool's `round_rows` is refused. A token
  outside every bound capacity goes to the dump page, one page past the sequences'.
- `start_round(view)` notes each slot's length as the round finds it, and `commit_round(view)` sets it to the round's
  frontier where the row emitted, on the device; with a tree verifier's accepted nodes (`view.tree_path`) it first moves
  their keys and values to consecutive positions.
- `unbind(slot)` reads the length back (one wait) and frees the pages past it; `move(source, target)` keeps the decoding
  rows packed at the front.

**Captured prompt chunks** (`prompts:kv_cache`, crit_plugins.prompt_graphs): `stage_prompt(batch)`, outside the graph
before each replay, takes the chunk's pages up to its end and puts its tokens' KV slots and its page table in fixed
buffers (`prompt_slots`, `prompt_table`), the padding's slots at the dump page; `reserve(batch)` inside the graph
returns those slots, and `commit_prompt(batch)` sets the length after. The attention plugins read the prompt table at a
position read on the device, so one graph serves every frontier.

### What reads the pages

[device_attention.py](code/device_attention.py) is the attention slot's device
form over this pool, which softmax-attention and partitioned-attention share. It
reads through crit's paged-kv-attention kernels, built for the engine's device with
tuned or default knobs.

**Window rows and prompt rows.** A row's phase is the batch's
(`StepBatch.prompt_row`), never its length: decode tokens and verify windows are
window rows, a prompt chunk of any length is a prompt row. The pool's `window`
option (16 tokens) bounds the decode rows its step buffers hold.

**`reader`** picks which of the kernel's structures read them:

| `reader` | Window rows | Prompt rows | Their bits |
| --- | --- | --- | --- |
| `auto` (default) | As `cuda` for each pool the CUDA tile takes (64-, 128- or 256-wide heads, keys and values of one width, BF16 queries, compute capability 8.0 or newer), as `split` for the others | As `split` | A prompt token's follow its own position |
| `split` | The split-KV launch: piece i of a row's positions goes to partition i mod P, and the partials merge in partition order (`partitions`, `piece`) | crit's prompt reader, one row a launch | A prompt token's follow its own position |
| `cuda` | The CUDA flash tile (`cuda-window`, `cuda-fused`): contiguous splits of one chunk per pool (`cuda_chunk()`), queries in shared memory, 16 rows a warp | `cuda-prefill`; an `int8_qk` chunk takes `flash`'s | A prompt token's follow the chunk it is read in |
| `flash` | The Triton flash structures: contiguous splits of one chunk per pool (`flash_chunk()`: the engine's tuning or 1,024 positions), a window's columns times a KV head's query heads packed into tensor-core tiles of up to 128 rows | The flash prompt chunk | A prompt token's follow the chunk it is read in |

With each of them a decode column's bits are the same alone, in a verify window, in a
step and in a round. The readers sum in different orders, so an engine keeps one, and
its facts name it (`reader`, and `prompt_rows: not row-invariant` where prompt bits
follow the chunk). Block-sparse lists stay on the split launch whatever the reader,
and an nvfp4 pool reads through `split` under `reader: flash`, whose structures read
byte-wide codes. On an RTX 5090 the CUDA tile took 0.885x the split-KV reader's time
over 92 decode cases (geometric mean; the worst 1.18x) and read exact prompt rows
1.3 to 3.4x faster.

**`prompt_reader`** decides whether prompt rows use a prompt reader at all:

- `prefill`: the prompt rows of the table above, the fastest, in another reduction
  than decode rows'.
- `decode`: prompt rows as window rows of up to 64 columns, so a scored token has the
  bits of the same token served.
- `auto` (default): the fastest that keeps the level the engine asks of its prompt
  rows ([exactness](../../../../docs/PLUGINS.md#exactness)): `prefill` for `repeatable`
  or nothing asked, and for `row-exact` where the prompt reader is `split`'s;
  otherwise `decode`. Without the kernel `row-exact` decode rows take `decode` too.

**Special rows.**

- Tree masks and log-sum-exps come with the window rows.
- A prompt chunk with block-sparse lists runs `prefill_blocks`, whose tiles read the
  blocks their tokens list once for all of them, where the engine asks its prompt rows
  no more than `repeatable` (`shares_prompt_blocks`), at every chunk length.
- In a round whose batch is `visible` (a draft head that runs the target's own trunk
  over a block, solospec-drafter's) every column sees the whole block: the split-KV
  reader's CUDA tile reads each row once with its `visible` flag, else each column is a
  window row of its own reaching the block's end.

**Without the kernel** torch reads the rows: gathered and multiplied by SDPA, a row's
tokens at once (`repeatable`), or by a masked FP32 softmax over the page tables, a token
at a time, which captures in a CUDA graph and which `prompt_reader: decode` takes for
every row. In a capture it reads every position the tables hold, so its cost follows the
pool's capacity; in an eager step only the positions its rows reach.

**FlashInfer** reads nothing by default. The option `flashinfer: auto` puts its paged
prefill on eager prompt rows of 16-bit and FP8 pages, and with softmax-attention's
`decode: flashinfer` its decode on a step's window rows: a yardstick to compare crit's
kernels with in an engine.

**Fresh keys of a quantized pool.** With the pool's option `fresh_mib` (0 by default) a
prompt chunk over FP8 or INT8 pages attends its own keys and values as the projections
gave them, and only earlier positions from the pages. A scored continuation then parts
from the served decode by up to the pages' quantization (3.2 nats on one 27B engine,
past speed's honesty bound of 2.0), so turn it on only where the engine's honesty and
quality measured with it allow.

A gated attention's output gate (each head's output times sigmoid of its gate) is a
fused call ([Fused calls](../../../../docs/PLUGINS.md#fused-calls)): with the fact
`attention:fused` the device form's `fuses("sigmoid_mul", prompt)` is true on decode
rows and rounds where crit's kernel serves with output gates, and `forward(...,
epilogue=("sigmoid_mul", gate))` returns the gated output. A round's split-KV or
block-list launch gates each row in its merge's launch; any other launch gates its
output in one launch of the kernel's own (`sigmoid_gate`). The bits are the norms'
`sigmoid_mul`'s either way, and the attention plugins' option `fusion` (`auto`,
`off`) turns it off for an ablation.

### Low-precision prompt chunks

The attention plugins' option `prompt_precision` (default `16-bit`) reads prompt
chunks in low precision for quality mode speed: `int8` (INT8 queries times smoothed
INT8 keys, P V in 16 bits), `int8-fp8` (and P V in FP8) or `fp4-fp8` (MXFP4 queries
and keys). The arithmetic is [low_precision.py](code/low_precision.py)'s, after
SageAttention2 (Zhang et al., ICML 2025, arXiv 2411.10958) and, for FP4,
SageAttention3 (arXiv 2505.11594):

- positions go in groups of 64 from position 0;
- a group a row sees wholly takes the row's queries at their own scale times the
  group's keys with the group's mean key subtracted (the row's query times the mean
  added back to its scores, which the group-by-group online softmax needs);
- probabilities times 448 and the group's values per channel as E4M3, summed per
  group in FP32;
- the group holding the row's own position stays in 16 bits.

So a prompt row's bits follow its own position only: not where its chunk starts,
the chunk's length or the prompt's (row-exact, as the 16-bit prompt reader).

- **Where it runs:** each pool and call that paged-kv-attention's `low_prompt()`
  feature check serves (INT8 from compute capability 8.0, FP8 P V from 8.9, FP4 from
  10.0), with no sliding window or distance bias (`DeviceAttention._low_form`).
  Captured prompt chunks, a step's prompt rows (one launch a row instead of
  `prefill_rows`'s one launch a step) and the load's warm-up take it alike
  (`_chunk`).
- **Elsewhere:** every other pool or call, and every chunk where crit's kernel does
  not load, reads through the 16-bit prompt reader beside it. An engine then reads
  each row one way in its eager steps and its captured chunks alike. The torch form
  (`prompt_attention` in FP32) is the arithmetic's definition and the kernel's
  oracle, not an engine path.
- **What it refuses:** any precision but `16-bit` outside quality mode speed (no
  stated mode included), and with `prompt_reader: decode`, whose prompt rows are
  decode rows.
- **Facts:** `prompt_precision` (what is asked) and `prompt_precision_pools` (per
  pool kind and head width: `low-prefill`, or why the 16-bit reader reads it).

The plugin's `facts()` report `kv_bytes_per_token`: the device bytes one token's
slot takes in every page tensor of the pools the plugin made (keys, values and an
INT8 or row-scaled pool's scales, every layer), summed over the pools. The engine's
facts carry it to crit serve's `engine_facts` and to Eval, which sizes the KV cache
and prices the KV term of its floors by it.

## Worked example

Run from `code/`. The provisional query is allowed to see both staged rows.

```python
from implementation import KVState

state = KVState(capacity=3, key_width=2, value_width=1)
state.stage((1.0, 0.0), (2.0,))
state.stage((0.0, 1.0), (10.0,))
assert state.attend((0.0, 0.0), include_pending=True) == (6.0,)
state.commit(1)
assert state.attend((0.0, 0.0)) == (2.0,)
assert state.pending == []
state.stage((1.0, 1.0), (99.0,))
state.rollback()
assert len(state.committed) == 1
assert state.attend((0.0, 0.0)) == (2.0,)
```

## Adapting it

Preserve causal indexing, the accepted prefix and the separation of logical
visibility from physical lifetime: a rewind and a completion fence are different
facts. Paged or compressed storage can replace lists and fused attention can
replace the formula, with representation, masks, scaling and arithmetic explicit
and freshly checked. Tie graph bindings to the storage owner and physical address;
a page id alone is insufficient.
[Draft verification](../../speculation/mtp-decode/README.md) supplies an accepted count and
[checkpoint storage](../../memory/checkpoint-storage/README.md) can retain a committed image
once its reads settle.

## Costs and validation

Host work is `O(N * (K + V))` for `N` visible rows.

Host fixtures (`tests/test_techniques.py`) cover the Python transaction, and the
plugin's tests the device pool and its attention. None qualify GPU fences,
complete-model equivalence or throughput. The paged design follows
[PagedAttention](https://arxiv.org/abs/2309.06180).
