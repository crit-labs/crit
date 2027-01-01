# paged-kv-attention

Triton kernels for attention over paged KV caches, used by crit's attention-state KV pool and its attention plugins
(softmax-attention, partitioned-attention). Operations: `paged-attention` (attention-state) and
`partial-attention-merge` (partitioned-attention).

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## Which call reads what

| To read | Call | Structures | A token's bits |
| --- | --- | --- | --- |
| Decode tokens, verify windows, draft trees | `attend` | `split`, `window`, `merge` | its own: the same alone and beside any other rows or columns |
| The same with no workspace, prompt rows as windows of 64 columns | `attend(fused=True)` | `fused` | the split launch's |
| Block-sparse lists | `attend(blocks=)` | `sparse` | its own |
| The same windows on the flash tiles, faster on wide windows and prompts | `attend(flash=True)`, `attend(flash="cuda")` | `flash-window`, `flash-fused`; `cuda-window`, `cuda-fused` | its own, another reduction than the split launch's |
| A causal prompt chunk | `prefill`, `prefill_rows` | `prefill` | its own position's, another reduction than a decode's |
| The fastest prompt chunk | `prefill(flash=True)`, `prefill(flash="cuda")` | `flash-prefill`, `cuda-prefill` | follow the chunk's length |
| A prompt chunk in low precision (quality mode speed) | `prefill_low` | `low-prefill`, `cuda-low-prefill` (FP8 pages) | its own position's |

A cache keeps one reduction for the rows that must agree: an engine whose prompt rows must have their decode bits reads
them through `attend(..., fused=True)`. In an engine, the attention plugins' `reader` and `prompt_reader` options
choose.

## The calls

### `write`: a step's rows into their pages

A step's keys and values into their page slots in one launch, encoded for the page kind: BF16 or FP16, FP8 E4M3 with one
multiplier per layer (`fp8`), FP8 E4M3 with an FP32 scale per position and KV head (`fp8:row`, scale = max |x| / 448,
codes rounded to the nearest E4M3 value) or INT8 with an FP32 scale per position and KV head (`int8`, scale = max |x| /
127, codes rounded to nearest, ties to even), or NVFP4 with an FP32 scale per position and KV head (`nvfp4`: a row of
`dim` values, a multiple of 16, in `dim / 2 + dim / 16` bytes, its E2M1 codes two a byte and an E4M3 scale per 16
values; scale = 1 / g, g = FP32(2688 / max |x|), computed in FP64 as the NVFP4 host codec computes it,
`crit_plugins.encodings.nvfp4_kv_rows`, code for code). Slots below 0 are skipped. The codes and scales equal torch's
encoding of the same rule bit for bit (IEEE divisions).

### `round_slots`: a captured round's slots

A captured round's KV slots in one launch: each position's slot through its round slot's page table (`page * table[s][p
// page] + p % page` where `0 <= p <` the slot's capacity, else the dump page's first slot), the round slot `s` given
per position or, with `rows`, as the slot of each position's row; either may hold one entry a group of consecutive
positions (a row's), which the kernel reads for each of them. Integer bits, the ones attention-state's torch form gives.

### `attend`: decode tokens and verify windows

Decode tokens and speculative-verify windows (up to 64 columns a row, causal inside the window) over the pages through
per-row page tables, split over KV partitions: piece `i` (16 to 128 positions, set by the head width and the page kind)
goes to partition `i mod P`, each partition walks only up to its row's last position (read on the device), and the
partials fold in partition order. The work follows each row's length, not the cache's capacity, and one CUDA graph
replays at every length.

| Argument | Adds |
| --- | --- |
| `parents` | Tree masks: a draft tree's columns see their ancestors and themselves |
| `blocks`, `block_size` | Block-sparse lists: a token sees only its listed KV blocks (-1 for none); the launch stops after a list's last listed block |
| `lse` | Log-sum-exp outputs |
| `offsets` | Partials packed by the rows' tokens, so a launch's workspace follows its tokens |
| `fused` | Each program reads every partition of its columns in turn and folds them as the merge does: the split launch's bits with no workspace, so a prompt chunk read as windows of 64 columns has the bits of its tokens decoded one by one |
| `fresh` | Each row's positions from a first one on are read from 16-bit rows given beside the pages (a prompt chunk's own keys and values), the earlier ones from the pages |

### `prefill`: a causal prompt chunk

A causal prompt chunk of one sequence over its pages (any page kind; `int8_qk` multiplies INT8 queries with INT8 keys on
integer tensor cores); its position an int or a device tensor (one CUDA graph for every position). With `fresh` the
chunk's own keys and values come as the projections gave them (16-bit), the earlier positions from the pages at their
kind's precision, so over FP8 and INT8 pages the chunk does not see its own quantization; a first fresh position (an int
or a device tensor) reads the chunk's positions before it from the pages too. Its reduction is not `attend`'s: its
outputs and a decode's differ by the readers' rounding (up to 1.6e-2 in BF16 outputs over a few dozen positions, 2.4e-4
over 12K). A chunk that must have its tokens' decode bits reads through `attend(..., fused=True)`.

### `prefill_rows`: several prompt chunks in one launch

Several sequences' prompt chunks in one launch of `prefill`'s Triton chunk (a step's prompt rows: row i's tokens
`q[starts[i]:starts[i] + counts[i]]` at positions `positions[i]..` over `tables[i]`): each block of a row's tokens is
the program the row's own launch runs, so a token has the bits `prefill` gives it; its block map and metadata cross to
the device once a set of rows (every layer of a step takes the same).

### `prefill_low`: a prompt chunk in low precision

Structure `low-prefill`, `_low.py`; quality mode speed only, never a default: a causal prompt chunk of one sequence in
low precision, after SageAttention2's 8-bit method (Zhang et al., "SageAttention2: Efficient Attention with Thorough
Outlier Smoothing and Per-thread INT4 Quantization", ICML 2025, arXiv 2411.10958) and, for `qk="fp4"`, SageAttention3's
microscaled FP4 Q K^T (arXiv 2505.11594) with MX scales (a power of two per 32 values, what Triton's `dot_scaled` takes)
in place of its NVFP4 ones. A tile is `BLOCK_M` rows of the chunk's tokens times a KV head's query heads, so a group's
quantized keys and values serve each query head that reads them. Positions go in groups of `group` (32, 64 or 128; the
arithmetic's own, so a call argument and not a knob) from position 0:
- a group a row sees wholly (every position at or below its own): the row's queries at their own INT8 scale (`qk
  "int8"`) or as MXFP4 (`"fp4"`), the group's keys smoothed (the group's mean key subtracted, then quantized as the
  queries) with each row's 16-bit query times the mean added back to its scores; probabilities times 448 and the
  group's values per channel at amax / 448 as E4M3, multiplied per group with FP32 sums (`pv "fp8"`, the two-level
  accumulation), or in 16 bits (`pv "16"`); row sums of the FP32 probabilities;
- the group holding the row's own position: in the queries' 16-bit type, causal.

A row's bits therefore follow its own position only: not the chunk's start or length, the prompt's length or the
tile (`exactness: row-exact`), as the other prompt chunks promise. Fresh rows, a position read on the device,
sinks and log-sum-exps as `prefill` takes them; no sliding window, distance bias or derived keys (`prefill` serves
those). `low_prompt()` is the feature check: INT8 from compute capability 8.0, FP8 P V from 8.9, FP4 Q K^T from
10.0 (block-scaled FP4 tensor cores; elsewhere `dot_scaled` would emulate it in BF16); it names what a GPU lacks,
and the caller keeps the 16-bit chunk beside it. The arithmetic, its FP64 host form and its torch fallback are
attention-state's `code/low_precision.py` (`prompt_attention`); the contract's variants `int8-qk`,
`int8-qk-fp8-pv`, `fp4-qk-fp8-pv` and `fp8-qk-fp8-pv` bound its error against exact attention (crit_kernels.contracts).

`qk="fp8"` (with `pv="fp8"`, groups of 64, or of 32 past 128-wide heads: `low_group()`) is structure `cuda-low-prefill` (`cuda_low.cu`), the fast form over `fp8` and
`fp8:row` pages with 64-, 128- or 256-wide heads and BF16 queries. The tensor cores multiply the E4M3 keys and values as the
pages store them, so nothing is converted or quantized again in a tile. A query takes two E4M3 terms (its value and what
the first rounding leaves), and a group's probabilities are relative to the row's largest score of that group, so a
group far below the maximum keeps its precision. `qk="fp8x1"` takes the first term alone, a third
fewer products, in groups of 64 at every width. It reads every position from the pages: a call with fresh rows is
refused. GPUs with block-scaled FP8 tensor cores (compute capability 10.0 on) multiply through them, at scale one: the
same bits. Past 128-wide heads two warps of an `fp8` tile share a row, each with half of a block's positions and half of
the value columns. A block's keys and values cross the L2 cache once a program, which is most of a deep chunk's time, so
a program there holds as many rows as its registers allow (128; 64 for `fp8` past 128-wide heads). A program reads at most `LOW_RANGE` (32,768) positions, so a deep chunk keeps every SM busy to its end, and a
second launch folds the ranges' states in order; those states take `low_floats()` floats a token from `workspace` (the
caller's, or the module's), and a chunk the workspace does not hold whole runs in several launches with the same bits.
Its times beside `prefill(flash="cuda")`
and `low-prefill`: [the page](TECHNIQUE.md#what-was-measured).

### `flash=True`: the Triton flash structures

`attend(..., flash=True)` and `prefill(..., flash=True)` run the flash structures (`_flash.py`), the mechanisms of
FlashInfer's batch prefill over paged KV (Apache-2.0) in Triton. A program's query tile packs a row's columns times a KV
head's query heads (16 to 128 rows, each key block read once for every head that shares it, the tile's shape one per
cache, `flash_tile()`); a row's positions split into contiguous ranges of `chunk` positions (`flash_chunk()`, one per
cache) walked in blocks of `BLOCK_N`.

- **Windows** (`attend`): each split's state into the partials and a merge in split order, or `fused` (each program
  folds the splits in order itself: the same bits, no partials). Trees, `lse`, `offsets`, `counts` and `fresh` rows as
  the split launch takes them; block lists stay on the split launch.
- **Prompt chunks** (`prefill`): the chunk as one row of its tokens, its positions split on the device over `SPLITS`
  programs a tile (merged) or one (written directly).
- **Bits**: a column's depend on its own keys and query, the chunk, the block, the tile and the page kind, so they are
  the same alone, in any window, packed, fused or split, but not the split launch's. A prompt token's follow its chunk's
  length.

### `flash="cuda"`: the CUDA flash tile

`attend(..., flash="cuda")` and `prefill(..., flash="cuda")` run the CUDA flash tile (`cuda_window.cu`, kernel.json's
`cuda` section): crit's build compiles it for the build's GPU with the build's `crit_tuning.h`, one library a variant
(query dtype, page kind, head widths) on the variant's first call, called through ctypes on the caller's stream, so CUDA
graphs capture it. Head widths 64, 128 and 256; trees, `lse`, `offsets`, `counts`, `fresh` rows, every page kind and
FP16 queries as the flash launch takes them (`int8_qk` chunks stay on the Triton flash prompt chunk).

**The tile.** A row's columns times a KV head's query heads stay in shared memory, in row groups of 16 rows (`WARPS` of
them), whose fragments are loaded a k-step at a time (ldmatrix). A block of `BLOCK_N` positions' keys and values is
staged through a cp.async ring the CTA's warps share, the scores and the output are FP32 mma.sync m16n8k16 accumulators,
and each row group runs its rows' online softmax in registers (the kernel core's `attention_softmax.cuh`). A row group
takes `VWARPS` warps: each computes some of a block's score tiles and holds a part of the value columns, so a decode
token's few query rows spread over four warps. 8-bit pages' codes stay in their stage and each warp converts the ones
its fragments take in registers (`CONVERT` 2, the rule); `CONVERT` 1, and every launch with fresh rows, converts them
once a block into a shared 16-bit buffer: the same operands, the same bits.

**Splits.** A row's positions split into contiguous ranges of `CHUNK` positions (`cuda_chunk()`, one per cache), one
program a split, each split's state written with its output rounded to BF16 and folded in split order. A column's bits
depend on its own query, keys and values, the page kind, `BLOCK_N`, `CHUNK` and `RAMP` only: the same alone, in any
window, packed, fused or split, whatever the rows beside it, the warps or the tile.

| Form | When | How the splits fold |
| --- | --- | --- |
| Window | `attend` | The staged merge (`cw_merge2`): one program a column's query head, its splits' outputs streamed through shared memory in batches of 32 (16 where its programs outnumber the SMs) |
| Fused, ring | `fused=True` | The same programs with no partials: each writes its state into a ring of two groups of slots its tile owns, and the next group's programs fold it. The workspace follows the tiles, not the row's length (`FUSED_GROUP` splits a group at most, fewer past `FUSED_WORKSPACE` bytes) |
| Fused, as a window launch | A fused launch whose partials fit `FUSED_PARTIALS` bytes, with no `offsets` and no caller workspace (0 keeps the ring) | The staged merge, spread over the GPU |
| Fused, serial | A fused launch whose tiles fill the GPU by themselves (`FUSED_SERIAL`, 125 percent of the programs the device holds at once, 100 for a chain; cuda-fused's knob `SERIAL`) | One program a tile walks its row's splits in turn: no partials, ring or sync words, the keys and values read once a tile. Past `SERIAL_SEGMENT` (8,192) positions a chain of programs does, that many positions each, handing the tile's running state on, so the GPU stays full where the tiles are no multiple of the programs it holds. Over 8-bit pages with more than 128 value columns two warps share a row group, so the running outputs stay in registers. A step's prompt rows in the decode's reduction are such launches: the exact prompt path |

Every form gives the same bits.

**Prompt chunks** (`cuda-prefill`): the chunk as one row, its positions split on the device over `SPLITS` programs a
tile (merged) or one. A token's bits follow its chunk's length; with `splits=1` they follow its own positions only
(`cuda_prompt()`). With fresh rows in one range the chunk runs in three passes, each continuing every thread's state the
one before left (`workspace=`, or the package's own buffer): the blocks below the first fresh position's block, that
block, and the blocks past it.

**Workspaces.** The module's own (a split launch's partials where the caller gives none, a fused launch's ring, a prompt
chunk's state between its passes) are one a device and owner ([the kernel
core's](../../../core/README.md#workspace-pythoncrit_kcoreworkspacepy)): launches inside `with owner(key, lasting):`
take workspaces of their own, so two engines of a process may launch, and replay their captured graphs, side by side
(`release(key)` drops them once the owner's graphs are gone). Launches of one owner, and the launches outside any owner,
run one at a time on a device.

## What a read may add

### NVFP4 pages

The split and fused launches (`attend`, block lists and fresh rows included), the Triton prompt chunk (`prefill`,
`prefill_rows`) and the CUDA tile (`flash="cuda"`, its window, fused and prompt structures) read NVFP4 pages: codes and
block scales are decoded to the queries' 16-bit type (e2m1 * e4m3, exact), the row scale multiplying the scores and
probabilities as for `fp8:row` and `int8`, so the products run on the BF16 tensor cores of any GPU from sm_80 on. The
Triton flash structures refuse them (`flash=True`: a ValueError), and `int8_qk` reads INT8 pages only.

A prompt chunk over nvfp4 pages (`prefill(..., flash="cuda")`) first decodes the rows it reads once (`decode_nvfp4`,
into a `DecodeBuffer` an engine keeps where it passes one) and runs the tile over them as kind `nvfp4:decoded`: the same
operands and bits, without decoding every block again in every query tile. Where the decoded rows do not fit the buffer,
under a CUDA graph capture, or with `decoded=False`, the chunk reads the packed rows.

The block-scaled FP4 MMA (sm_120a's `kind::mxf4nvf4`) is not used: it
takes E2M1 on both operands, so the queries and the probabilities would be quantized to 4 bits, a change of arithmetic.

### Visible prompt chunks

`prefill(..., visible=True)`, the Triton chunk or the CUDA tile in one range: tokens computed together that all see each
other, a denoised canvas for one. Every token sees the whole chunk, whose keys and values are `fresh`, and the positions
before it (under a sliding window the same last W - 1 for all of them).

### Sliding windows

`attend(..., sliding=W)`, `prefill(..., sliding=W)`, every structure but block lists: a token at position t sees
positions t - W + 1 .. t, as models with local layers define their window. The pieces, blocks and splits wholly below a
tile's window are skipped, so a decode row over a long cache reads only its window's blocks: on an RTX 5090, 8 query and
2 KV heads of 128 over 60,000 positions, a window of 128 takes 12 us against 49 (split launch), 10 against 38 (flash)
and 10 against 31 (CUDA tile). A fused launch keeps its split launch's bits; a window at least the row's length keeps
every bit except on the flash prompt chunk.

### Sinks

`attend(..., sinks=)`, `prefill(..., sinks=)`, every structure: each query head's sink logit (FP32 `[heads]`, natural
log, in the scaled scores' units; -inf for none) joins every row's softmax as one more position that carries no value,
`out = sum p v / (sum p + e^sink)`, as attention with learned sinks computes it. It is folded into a row's final state
once, after its partials (the kernel core's `sink` / `softmax_sink2`), so a fused launch keeps its split launch's bits;
the log-sum-exp counts it; sinks of -inf keep every bit of a launch without them.

### Output gates

`attend(..., gate=)`, `sigmoid_gate(out, gate)`, `EPILOGUES = ("sigmoid_mul",)`: a gated attention's output times
sigmoid of its gate, `[tokens][heads][value_dim]` (16-bit or FP32, unit stride in a head's row: a view into the q|gate
projection's rows serves). The split launch's merge multiplies each finished row in its store, block lists' merge too,
so the gate costs no launch; the fused launch and the flash structures gate their output after, in a launch of the
module's own (`sigmoid_gate`, on any output). Either way the gated output has the bits of the plain output through
fused-norms' `sigmoid_mul(out, gate, out_dtype=out.dtype)`.

### Distance bias

`attend(..., bias=)` split and fused, `prefill(..., flash="cuda", bias=)`: FP32 `[tokens][heads][extent]`, each token's
additive scores (natural log, after the scale) for the positions `0 .. extent - 1` behind its own, nothing further back:
a relative-position bias the model computes per token. A bias of zeros keeps every bit of the chunk without one. Not on
the flash structures, block lists or trees.

### Derived keys

`attend(..., derive=)` split and fused, `prefill(..., derive=)`: for a layer that caches one row per position and KV
head and uses it as both value and key. The cache holds value pages only (`write(None, values, slots, None, value_pages,
...)`), and each row `r` is read as its value and, on read, as its key `k = rope(rms_norm(r) * w, p)`, with fused-norms'
`rms_norm_rope` arithmetic in FP32 (`freqs` from attention-state's `rope_table`) and the FP32 key multiplied on the
tensor cores as two parts in the queries' dtype (about 16 bits of its mantissa). `derive` is a `Derive(weight, eps,
freqs, rotary_dim)` (`weight` FP32 `[dim]` or None for all ones, `freqs` FP32 `[rotary_dim / 2]`); `derive(weight, eps,
freqs, rotary_dim)` builds one with its tables packed once on the device, so a call allocates nothing.

`key_pages` and `key_scales` are None; `fresh` rows are `(None, values, shift, first)` for attend and `(None, values[,
first])` for prefill. It composes with sliding windows, sinks, trees, `lse`, `offsets` and every page kind, and a
column's bits are the same alone, in any window, fused or split; block lists, `int8_qk` and the flash structures refuse
it. A derived launch reads the value pages about three times where a plain one reads keys and values once each.

### Visible window rows

`attend(..., visible=True)`, the CUDA tile only: a window row read as a block whose columns all reach the row's last
position, every column seeing the whole row (a self-drafting adapter's draft block:
[solospec-drafter](../../../../models/techniques/drafters/solospec-drafter/README.md)). The row's pages are read once a
row instead of once a column. Split and fused; block lists, trees, `fresh` rows, sliding windows, derived keys and bias
refuse it. Its test holds each column to an FP64 reference and to the column read alone at the row's last position, on
BF16, FP8 and INT8 pages.

### Prompt chunks over block lists

`prefill_blocks`, the CUDA tile only: a block-sparse attention's chunk whose neighbouring tokens list mostly the same
blocks. A tile of them (its 64 query rows: 8 tokens of 8 query heads a KV head) walks the union of their lists once and
masks every token's scores to its own blocks and positions. A first launch merges the lists of each tile
(`crit_cw_union`) in a caller's workspace (`prefill_blocks_bytes`), so a captured graph replays both at any position and
length. The same chunk gives the same bits (repeatable); `attend(blocks=)` is the way to keep a prompt row's bits a
decode row's. `shares_blocks` says which pages and heads it takes, whatever the chunk's length. 16 query
and 2 KV heads of 256, lists of 513 blocks of 4 positions, fp8:row pages, position 12,288, RTX 5090 (`attend(blocks=)`
with 4 partitions beside it):

| Tokens | Union of a tile's lists | `prefill_blocks` | `attend(blocks=)` |
| --- | --- | --- | --- |
| 64 | 528 blocks | 291 us | 239 us |
| 1,024 | 528 / 923 / 1,460 blocks | 506 / 802 / 1,193 us | 1,566 us |
| 4,096 | 527 / 955 / 1,507 blocks | 1,509 / 2,656 / 4,055 us | 6,019 us |

## Numerics

Codes convert exactly to BF16 (FP16 for FP16 pages); scores and the softmax in FP32 with BF16 probabilities on the
tensor cores. A column's result depends only on its own keys and query, the partition count, the piece size and the page
kind, so a token decoded alone equals the same token inside a verify window, bit for bit. That holds because every query
tile (`tile_for`) is multiplied with mma.sync: 16 or 32 rows in two warps, and past 32 rows 64 rows in four warps where
the GPU multiplies that with mma.sync too (sm_80 to sm_89, sm_120); on sm_90 (wgmma), sm_100 and sm_110 (tcgen05) such
windows take 32-row two-warp tiles. A launch given another tile or warp count keeps it only where the GPU multiplies it
with mma.sync as well.

| Against float64 attention over the stored values | Within |
| --- | --- |
| Outputs (BF16 queries and probabilities), derived keys included | 8e-3 absolute |
| Log-sum-exps | 1e-3 |

E4M3 codes convert with the hardware conversion from sm_89 on and with integer arithmetic on older GPUs (the same bits).

## Structures and knobs

`kernel.json` lists fifteen structures; their knobs are read at each call from the build's tuning
(`_crit_tuning.knobs()`). An untuned build runs the kernel's rules; a knob of 0 means "the rule". `write` and `prefill`
read their knobs by the tokens of a step or a prompt chunk: a shape's first call compiles the kernel for every knob set
its row counts can read, so a prompt chunk of another length compiles nothing.

| Structure | Key | Rows | Knobs |
| --- | --- | --- | --- |
| `write` | D, DV, HKV, KIND | tokens | `WARPS` (0: one up to 128 values a head, two past) |
| `split` | D, DV, HKV, KIND | decode rows | `PIECE`, `PARTS` (order knobs) |
| `window` | D, DV, HQ, HKV, PAGE, KIND | columns | `WARPS` (0: two, four over a 64-row tile and past 256-wide heads), `STAGES` (0: three, four; one past 256-wide heads) |
| `merge` | D, DV, HQ, HKV, PAGE, KIND | columns | `WARPS` (4), `CHUNK` (16 partitions a turn) |
| `fused` | D, DV, HQ, HKV, PAGE, KIND | columns | `WARPS` (4), `STAGES` (0: three, one past 256-wide heads), `VSPLIT` (0: two past 128 value columns, four past 256) |
| `sparse` | D, DV, HQ, HKV, PAGE, KIND | tokens (tuned at 1, 8 and 64 for decode and verify rounds, 512 and 2,048 for a long prompt's chunks) | `WARPS` (0: two, four past 256-wide heads), `STAGES` (0: three, one past 256-wide heads), `REGS` (FP8 pages: 1 a piece's values converted in registers as loaded, 0 where the dot reads them) |
| `prefill` | D, HQ, HKV, PAGE, KIND, INT8 | chunk tokens | `BLOCK_M` (64), `BLOCK_N` (0: 64 up to 128-wide heads, 32 up to 256, 16 past), `WARPS` (4): order knobs; `STAGES` (0: three with int8_qk, two) |
| `flash-window` | D, DV, HQ, HKV, PAGE, KIND | columns | `CHUNK` (0: 1,024), `BLOCK_N` (0: 32), `ROWS` (0: 32), `WARPS` (0: four): order knobs; `STAGES` (0: one past 128-wide heads, two up to them) |
| `flash-fused` | D, DV, HQ, HKV, PAGE, KIND | columns | `STAGES` as `flash-window`'s, `VSPLIT` (0: two from 128 value columns, else one); the tile, block and chunk `flash-window`'s |
| `flash-prefill` | D, HQ, HKV, PAGE, KIND, INT8 | chunk tokens | `BLOCK_M`, `BLOCK_N` (0: 32), `WARPS` (0: four), `STAGES` (0: one past 128-wide heads, two up to them), `SPLITS` (0: about two programs an SM); `exactness: repeatable` |
| `cuda-window` | D, DV, HQ, HKV, PAGE, KIND | columns | `CHUNK` (0: the GPU's rule, below), `BLOCK_N` (0: 16 over 16-bit pages, 32 over 8-bit pages): order knobs; `WARPS` (row groups of 16 rows; 0: the rule's tile shape, below), `STAGES` (0: one over 16-bit pages and 8-bit pages read in registers, keys and values in buffers of their own; two over 8-bit pages), `VWARPS` (warps a row group; 0: the rule's), `CONVERT` (8-bit pages; 0: in registers, 1: a shared 16-bit block), `RAMP` (1; an order knob, below) |
| `cuda-fused` | D, DV, HQ, HKV, PAGE, KIND | columns | `WARPS`, `STAGES`, `VWARPS`, `CONVERT` as `cuda-window`'s, `VSPLIT` (0: one), `SERIAL` (0: 125, or 100 past 8,192 positions, the percent of the programs the device holds at once from which a launch's tiles take the serial form); the block and chunk `cuda-window`'s |
| `cuda-prefill` | D, HQ, HKV, PAGE, KIND, INT8 | chunk tokens | `BLOCK_N` (0: 32), `WARPS` (0: four), `STAGES` (0: two), `SPLITS` (0: about two programs an SM); `exactness: repeatable` |
| `low-prefill` | D, HQ, HKV, PAGE, KIND, QK, PV, GROUP | chunk tokens | `BLOCK_M` (64 rows: tokens times query heads), `WARPS` (4): order knobs (one value a shape for every chunk length: a group's mean and a row's sums may follow the tile's layout); `STAGES` (0: two) |
| `cuda-low-prefill` | D, HQ, HKV, PAGE, KIND | chunk tokens | `WARPS` (0: four), `STAGES` (0: two): speed only |

KIND is the page kind's number (0 16-bit, 1 `fp8`, 2 `fp8:row`, 3 `int8`, 4 `nvfp4`), INT8 whether the chunk takes
`int8_qk`; QK 8 (INT8) or 4 (MXFP4), PV 8 (FP8) or 16, GROUP the positions a group of `prefill_low`.

**Order knobs** decide a column's bits, so a cache keeps one value of each for every launch over it (decode, verify
windows, fused prompt rows, block lists), and a tuned engine's columns agree in a step, in a round, alone and in a
window:

- `split`: the piece size and the partition count. `partitions(device, kv_heads, kind, head_dim, value_dim)` and
  `piece_size(head_dim, value_dim, kind, kv_heads)` return the tuning's for the cache's geometry (without the geometry,
  the rule's), and `attend` takes them when the caller gives none.
- `sparse`: `REGS`, where the launch converts FP8 values. In registers a prompt tile's dot (64 columns a row) sums in
  another order. On Qwen4's decode read of 513 blocks of 4 positions its best configuration takes 61.4 us with it and
  67.6 without.
- `prefill`: `BLOCK_M`, `BLOCK_N` and `WARPS`: the online softmax's steps set its summation order, and on GPUs with
  warpgroup MMA the query block and warps decide the instruction.
- `flash-window`: `CHUNK`, `BLOCK_N`, `ROWS` and `WARPS`, returned by `flash_chunk(...)`, `flash_block(...)` and
  `flash_tile(...)`. A flash launch's workspace holds `flash_parts(table positions, chunk)` splits a partial row.
- `cuda-window`: `CHUNK`, `BLOCK_N` and `RAMP`, returned by `cuda_chunk(...)`, `cuda_block(...)` and `cuda_ramp()`.

**Speed knobs** change no bit: `window`, `merge` and `fused` whole, and every knob of the other structures that neither
the table nor this list names an order knob. A warps knob never makes a tile of 64 rows or more four warps or more on a
GPU whose tensor cores take that as warpgroup MMA. `flash-prefill` and `cuda-prefill` give up row invariance for speed
(their splits follow the chunk's length), so all their knobs are speed knobs; `flash=False` is the default.

**The CUDA tile's rules.**

- `CHUNK` comes from the GPU: a decode row of 90,112 positions spread over six programs an SM, the KV heads counted by
  their square root, `90,112 x sqrt(KV heads) / (6 x SMs)` to the nearest 128 positions, 128 to 2,048 (on an RTX 5090:
  128 positions for 2 KV heads, 256 for 8). Small splits fill the GPU on short rows, large ones keep long rows' merges
  short.
- `RAMP` splits a row's first positions finer: R bands of `CUDA_RAMP_SPLITS` (16) splits, band b's of `CHUNK / 2^(R -
  b)` positions, then splits of `CHUNK` (`cuda_splits()`; `cuda_parts()` the splits a row of the tables' positions
  takes; a ramp that would not split the chunk into whole blocks is lowered). The rule is 1; 0 makes every split `CHUNK`
  positions.
- `WARPS` and `VWARPS` follow the call's query rows a tile (columns times the query heads a KV head, `crit_cw_plan`): up
  to 16 rows one row group of four warps, up to 32 two of two warps, more four row groups of one warp. A tuning's
  `WARPS` without `VWARPS` takes one warp a row group. A launch keeps fewer stages, then fewer warps, where the GPU's
  shared memory does not hold them.

A caller's own `partitions`, `piece`, `tile`, `num_warps`, `num_stages` and `vsplit` override the tuning (measurements).

## Build, test, sweep

```sh
crit kernels build paged-kv-attention                  # stages the package with its default knobs (no compile step)
python -m pytest kernels/techniques/attention/paged-kv-attention/tests -q
crit kernels sweep paged-kv-attention --model CHECKPOINT --out TUNING_DIR
crit kernels sweep paged-kv-attention --shapes shapes.json --structure window --out TUNING_DIR
```

The tests load the kernel with `crit_kernels.build.load("paged-kv-attention")` (and `load(..., knobs=...)` for the knob
tests) and check against torch's encoding and float64 attention: every page kind at real shapes, row and column
invariance bit for bit, every tile's lowering per GPU, what a read may add, CUDA graph replay at other lengths and over
poisoned positions past the row, prompt chunks, and that speed knobs keep every bit.

| File | Checks |
| --- | --- |
| `tests/test_flash.py`, `tests/test_cuda.py` | The flash structures and the CUDA tile the same way; the kernel core's `attention_tests.cu` its softmax |
| `tests/test_low_prefill.py` | `prefill_low` in each arithmetic the GPU takes against the FP64 host form and within the contract's variant |
| `tests/test_wide_heads.py` | 512-wide heads on the split, fused and sparse launches and the prompt chunks, `head_chunk()` and the structures that refuse them |
| `tests/test_derived_keys.py` | Derived keys against float64 attention over keys derived in float64 |

`bench.py` holds one bench a structure: the model's attention shape (head widths, query and KV heads, 16-position
pages) for BF16, `fp8:row` and INT8 pages (other kinds through `--shapes`, e.g. `{"window": [{"D": 128, "DV": 128,
"HQ": 56, "HKV": 8, "PAGE": 16, "KIND": 1, "kind": "fp8"}]}`); a shape may also set the context `N`, the batch rows `R`
and a chunk's position `P`. Each bench checks a configuration against float64 attention over the stored values (the
write bench: codes and scales equal to the encoding rule) and row 0 against row 0 alone.

## GPUs and shapes

Head dims 16..512 on the split, fused and sparse launches and the Triton prompt chunk (powers of two; keys and values
may differ, the wider within four chunks of the narrower: `head_chunk()`), 16..256 on the flash structures and 64, 128
or 256 on the CUDA tile; any page size, grouped query heads (query heads a multiple of the KV heads), any number of
rows. GPUs: CUDA GPUs Triton supports (sm_80 and newer); tested on an RTX 5090
(sm_120).

On sm_90, sm_100 and sm_110 a window of more than 32 query rows is read by several 32-row tiles, each reading the row's
pages again: about the tile count times a tile's time ([Numerics](#numerics) says why).

A head of 512 (DeepSeek-V4's one K=V head under 64 query heads) is read in four chunks of 128; its rules are pieces of
16 positions over 16-bit pages, one stage, four warps, a fused launch's value columns over four programs and the prompt
chunk's `BLOCK_N` 16. A piece of 32 positions would not fit an SM's shared memory with the tile's own buffers.

## Measured

One RTX 5090, CUDA graph replays, the GPU alone unless said otherwise, FlashInfer 0.7.3 as the
[yardstick](#yardstick). Shapes: Qwen3.8-Flash-Next's 24 query / 2 KV heads x 256, Nanbeige4.3-33B's 56 / 8 x 128, and
32 / 8 x 128.

**Decode rows and windows on the CUDA tile**, after a sweep at 4 rows of 4K positions (a split of 320 positions, no
ramp). FlashInfer's time over crit's (above 1 crit is faster), for 1 / 4 / 16 columns:

| Shape, rows | 4K positions | 32K | 131K |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next BF16, 1 | 0.57 / 0.62 / 0.69 | 0.88 / 0.82 / 0.83 | 0.90 / 0.85 / 0.76 |
| Qwen3.8-Flash-Next BF16, 4 | 1.07 / 1.00 / 0.88 | 0.95 / 0.90 / 0.76 | 0.96 / 0.85 / 0.75 |
| Qwen3.8-Flash-Next FP8, 1 | 0.77 / 0.75 / 1.00 | 0.88 / 0.94 / 0.96 | 0.81 / 0.89 / 0.85 |
| Qwen3.8-Flash-Next FP8, 4 | 1.00 / 1.02 / 1.00 | 0.88 / 0.94 / 0.84 | 0.87 / 0.82 / 0.81 |
| Nanbeige4.3-33B INT8, 1 | 1.00 / 0.92 / 0.93 | 1.42 / 1.36 / 0.69 | 1.47 / 1.36 / 0.66 |
| Nanbeige4.3-33B INT8, 4 | 1.63 / 1.65 / 0.83 | 1.59 / 1.47 / 0.68 | 1.69 / 1.49 / 0.65 |

The library reads Nanbeige4.3-33B's INT8 pages widened to BF16. The sweep tunes at one length (a shape's key holds no
length), so its split serves 4K rows and costs 32K ones: a tuning for long contexts wants the sweep at a long `N`.
Untuned, the CUDA tile takes 0.885x the split launch's decode time over 1 to 32 rows of 1K to 64K positions and four
cache geometries (geometric mean of 92 cases; the worst 1.18x, one row of 1K-4K positions).

**The exact prompt path** (a step's prompt rows in the decode's reduction, through the CUDA tile's fused launch), us:

| Heads, pages | Rows x tokens @ cached | Exact | FlashInfer |
| --- | --- | --- | --- |
| 24 / 2 x 256, BF16 | 1 x 512 @ 0 | 91 (ring) | |
| 24 / 2 x 256, BF16 | 1 x 2,048 @ 1,024 | 1,190 (serial) | 654 |
| 24 / 2 x 256, BF16 | 1 x 8,192 @ 0 | 7,361 (serial) | 4,281 |
| 24 / 2 x 256, FP8 | 1 x 2,048 @ 1,024 | 1,170 (serial) | 767 |
| 24 / 2 x 256, BF16 | 1 x 2,048 @ 100,000 | 36,600 (chain) | |
| 24 / 4 x 256, FP8 | 1 x 512 @ 198,464 | 20,900 (chain) | |
| 24 / 4 x 256, FP8 | 1 x 1,024 @ 197,952 | 41,000 (chain) | |
| 24 / 8 x 128, FP8 | 1 x 1,024 @ 100,000 | 8,370 (chain) | |
| 56 / 8 x 128, INT8 | 1 x 2,048 @ 1,024 | 1,035 (serial) | 707 |
| 32 / 8 x 128, BF16 | 1 x 2,048 @ 1,024 | 687 (serial) | 474 |

Over 56 steps of 64 to 1,024 tokens at 0 to 16,384 cached positions, 125 percent takes the faster of ring and
serial within 2.6% on average (worst 1.34x). About a third of the time is the folds at each split's end, which the
column's bits fix: the same launch at splits of 1,024 takes 816 us at 2,048 tokens against 1,168 at 128.

**The repeatable prompt chunk** (`cuda-prefill`): 24 / 4 heads x 256, a 2,048-token chunk at 32,768 positions over FP8
pages with a scale per layer, 144 TFLOPS without fresh rows and 132 with them; 1.2-1.65x the Triton prompt chunk's
speed.

**512-wide heads**: 64 query heads over one head of BF16 pages, a 128-position sliding window with log-sum-exps, a
512-token prompt chunk at position 8,192: 1.29 ms as fused windows of 64 columns, 0.40 ms through `prefill` (0.19 swept:
`BLOCK_M` 32, `BLOCK_N` 32, 8 warps, 2 stages), and 0.12 ms for one decode token.

**What did not make the CUDA tile faster**, so a new attempt starts elsewhere: two warps a row group at 16 columns (108
us against 66), 2 or 3 stages (1.33-1.36x slower) or 8 warps (1.18x) on the serial form, a chain in place of one
program a tile below 8,192 positions (up to 1.2x slower at 128 value columns), two warps a row group for 256 value
columns of 16-bit pages (1.2-1.4x), reading a block's page a block ahead (FP8 pages 1,654 to 2,868 us), and a band of
32 splits in place of 16 for the ramp. At 16 columns and 131K positions FlashInfer's tensor pipe is busy 90% of the time against crit's 70%, with the same tensor-core instructions;
the overlap of the next block's scores with this block's values is not built.

## Yardstick

Each structure's `yardstick` (kernel.json) is FlashInfer 0.7.3's call on the same pages, page tables and queries,
which `crit kernels sweep` times beside the tuned kernel (`library_us`, `vs_library` = library time / tuned time, above
1 where the template is faster): `append_paged_kv_cache` into the same slots for `write` (16-bit pages only: no library
encodes FP8 or INT8 pages, so those kinds report no library time); `BatchDecodeWithPagedKVCacheWrapper` (tensor-core
kernels) for `split`, and for `sparse` over page lists holding exactly each token's listed blocks;
`BatchPrefillWithPagedKVCacheWrapper`, causal, for `window`, `merge`, `fused` (the merge is timed inside the whole
attend call it closes, FlashInfer's own split and merge inside its call) and `prefill` (BF16 queries: FlashInfer has no
INT8 query path). FlashInfer reads 16-bit pages and FP8 pages with one scale a layer; FP8 and INT8 pages with a scale
per position and head are widened to BF16 once outside the timed call (the same values, twice the bytes). Plans are made
once outside the timed call; the library runs eagerly behind the sweep's GPU spin, the template as graph replays.

One sweep of each structure, `vs_library` (above 1 crit is faster),
Qwen3.8-Flash-Next's attention over BF16 pages unless named:

| Structure | Workload | vs_library |
| --- | --- | --- |
| `write` | tokens into 8,192 shuffled slots | 1.0 at 1, 256 and 4,096 tokens |
| `split` | decode rows at 16K positions | 1 row 1.0, 8 rows 0.92 |
| `split` | the same, Nanbeige4.3-33B over INT8 pages | 1 row 1.47, 8 rows 1.59 |
| `window` | 4 rows of N columns at 4K positions | 1: 1.0, 4: 0.76, 16: 0.42, 64: 0.31 |
| `merge` | the same windows | 1: 0.89, 8: 0.56, 64: 0.31 |
| `fused` | the same windows | 1: 0.15, 16: 0.21, 64: 0.40 |
| `sparse` | Nanbeige4.3-33B's heads, INT8 pages, 16 blocks of 64 | 1: 0.87, 8: 1.39, 64: 1.08 |
| `prefill` | one chunk after 1,024 positions | 16 tokens 0.36, 256: 0.60, 2,048: 0.68 |
| `flash-window` | 4 rows of N columns at 4K positions | 1: 1.07, 4: 1.0, 16: 0.63, 64: 0.60 |
| `flash-window` | the same, Nanbeige4.3-33B over INT8 pages | 1: 2.50, 4: 2.42, 16: 0.99, 64: 0.65 |
| `flash-fused` | the same windows, Qwen3.8-Flash-Next / Nanbeige4.3-33B | 1: 0.17 / 0.34, 16: 0.27 / 0.38, 64: 0.54 / 0.65 |
| `flash-prefill` | one chunk after 1,024 positions, the same two | 16 tokens 1.29 / 1.52, 256: 0.77 / 0.95, 2,048: 0.87 / 0.93 |
| `cuda-prefill` | the same chunks | 16 tokens 1.0 / 1.0, 256: 0.91 / 1.06, 2,048: 0.94 / 0.83 |

The Triton structures match FlashInfer on decode rows over 16-bit pages and beat it over INT8 pages (half the bytes),
and fall behind on wide windows and prompt chunks, because a Triton tile holds its queries in registers, so 32 rows in
four warps is the widest that does not spill at 256-wide heads and every 32 rows read the row's pages again. The CUDA
tile keeps them in shared memory and is the reader for those.
