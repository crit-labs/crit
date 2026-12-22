# Read lookup-table rows from disk without read-ahead

Token embeddings and hashed n-gram embedding tables are read a few rows per token, never whole. They can stay on
disk even when they are larger than the rest of the model, and recon's placement puts them wherever room is left.
What makes them slow is the operating system: a row read through a file the kernel takes for a sequential stream,
or a page fault on a default mapping, pulls in the whole read-ahead window, often megabytes for a row of a few
kilobytes. This entry opens the table for random access, reads only the rows a token needs with positioned reads in
parallel, and keeps an optional cache of hot rows.

## When to use it

Use it when a gathered table (embedding or n-gram rows) stays in a file or a mapping instead of device or host
memory, as recon's placement scenario says for lookup tables on disk. It is unnecessary when the table fits host
memory and is loaded once, or when the device holds it.

## How it works

**Random-access advice.** On the file, `posix_fadvise(POSIX_FADV_RANDOM)` over the table's region; on a mapping,
`madvise(MADV_RANDOM)`. Either stops the kernel from reading ahead, so a cold row costs one small read. Windows has
no file advice: there the reads must be positioned reads of exactly one row, never a sequential stream.

**Exact positioned reads.** A row is `row_bytes` at `offset + row * row_bytes`. Each read is `pread` of exactly that
range (a locked seek and read where `pread` is missing), checked for its full length.

**Parallel cold rows.** One token's rows are independent, and an SSD serves many reads at once, so the rows a
gather misses are read by a small worker pool. Rows asked for twice are read once, and the result keeps request
order.

**Hot rows.** An optional least-recently-used cache holds rows that recur (frequent tokens and n-grams). Its size is
an engine choice charged against host memory.

**Rows of draft tokens, while drafting.** In a speculative round, a draft token's rows are known the moment the token
exists, one draft step before the next and several before verify reads them. `RowPrefetch` starts them right then:
`start(rows)` queues a token's rows and returns a ticket, a service thread gathers every queued request in one batch
(consecutive draft tokens share the disk's parallelism), and `wait(ticket)` blocks only for rows still in flight. Read
after drafting instead, a round's rows (16 a token from an SSD) leave the GPU idle for the whole read. A rejected
draft's rows cost a read and stay in the hot-row cache. `stats()` reports how often a wait found its rows ready and
how long waits blocked, the idle time a round account charges to the table.

**Rows in a block format.** A table a GGUF stores quantized (an n-gram table IQ4_NL, token rows Q8_0 or IQ4_XS) opens
with `format="gguf:<TYPE>"` (the fact `embeddings:gguf`): a row is the file's blocks for its values, read and
gathered as stored, and a lookup decodes the rows it read on the device with crit's kernel gguf-rows' `dequantize`
(the format's own values, one rounding to the table's dtype), which a captured round runs as any other kernel. Where
gguf-rows does not build, Core's host decoders decode them (`round_problems()` then says a captured round cannot).

## How a table is held and where it lives

**Held in BF16, re-encoded only for room.** A lookup reads a few rows a token, so a table's format does not set a
step's speed the way a matrix's does: a row of a few kilobytes costs about the same gathered on the device, over the
link or as one random read of a disk (which reads a whole page of at least 4 KiB), and a quantized row is decoded on
top. What the format changes is capacity: a table a quarter of the size may live in a faster place, leaves the device's
memory to the KV, and in files reads fewer pages and keeps more of itself in the page cache. So the `rows` option
([`table_encoding.py`](code/table_encoding.py)) holds every table in BF16 by default and re-encodes only when asked:

| `rows` | A table stored in 16 or 32 bits | A table stored quantized (NVFP4, FP8, GGUF blocks) |
| --- | --- | --- |
| `bf16` (default) | BF16 (F16 and F32 rounded once; an F32 table is half the bytes) | as stored, decoded on lookup |
| `stored` | as stored | as stored |
| `fp8` | E4M3 codes and one FP32 scale a row (`fp8:row`, about half of BF16) | as stored |
| `nvfp4` | NVFP4: E2M1 codes, an E4M3 scale per 16 values, one global scale (about a quarter) | as stored |

Decoding a quantized table once would give the very values a lookup decodes, in two to four times the bytes, so it
stays as stored. The re-encoders are `crit_plugins.encodings`' (the projections' head and trunk re-encodings, code for
code), run a chunk of rows at a time. A table on the device or in host memory is re-encoded as it is stored or read in;
a table in files is re-encoded once into files of the host's cache (`directory`, else the run's cache folder, within
`crit_plugins.disk_cache`'s cap and free-space floor) and read from there by later loads while its source files are
unchanged; where no cache can take it, its files are read as stored and each lookup's rows rounded to BF16. The model
plugin prices each table at `held_bytes(stored, rows, width, nbytes)`, and the facts list every table under
`embeddings.held` (stored and held form, bytes, and a note where a file table was cached or read as stored).

**Where it lives.** The `place` option names one place for every table, which the model plugin reads: `auto` (the
default) is the placement plugin's plan (device-placement keeps tables on the device unless `off_device` names
`tables.`, then host memory while it holds them, else files; files too where the routed experts are off the
device (`experts:offload`), whose tier the host memory is left to); `device` (VRAM: `store`), `host` (RAM: `open(...,
resident=True)`, the rows read once into registered memory and gathered over the link) or `files` (SSD: `open`, read
where the checkpoint stores it by the native row reader). memory-table-rows takes the same `rows` and `place` options
but `files`.

## What the code supplies

| File | Supplies |
| --- | --- |
| [`table_rows.py`](code/table_rows.py) | `TableRegion`; `advise_random` (file) and `advise_mapping_random` (mapping); `RowTable` with `gather(rows)` in request order, a worker pool for cold rows, an LRU of hot rows, and `reads`, `bytes_read`, `hits` counters; `RowPrefetch` (`start`, `ready`, `wait`) |
| [`table_encoding.py`](code/table_encoding.py) | How a table is held (`held`, `held_bytes`, `row_bytes`) and its rows re-encoded a chunk at a time (`tensor_chunks`, `file_chunks`, `encoded`) |
| [`device_rows.py`](code/device_rows.py) | `HostRows`, the plugin's device form ("embeddings:host", "rounds:embeddings"): `store(rows)` (a device table), `open(source, width, dtype, device, mapped=False)` (a CPU tensor's rows copied once into registered host memory, one file mapped and registered, or files read by the native reader), `prefetch(ids)`, `lookup(ids)`, `stats()` |
| [`row_reader.cpp`](code/row_reader.cpp) / [`row_reader.py`](code/row_reader.py) | The native reader the device form reads files with, built at load (host C++; no device code): files of rows in id order opened with POSIX_FADV_RANDOM, a persistent pool of `readers` threads taking rows off an atomic counter, rows asked for twice read once, one gather or prefetch batch at a time, a hot-row cache `prefetch` fills in the background, and `enqueue`: a gather as a CUDA host function on the stream |

**The device form.** A table on the device is indexed by `index_select`. A table in host memory (a tensor's rows,
or a file with `mapped=True`) lives in memory registered for the device, and `lookup` gathers the step's rows over
the link by `index_select` on a CUDA view of it: no device memory for the table, no copy per step, capture-safe
(memory-table-rows' `host` option is this). The gather loads 16 bytes at a time only from rows at
16-byte addresses, else a byte, and a checkpoint file's rows start where its header ends: such rows are gathered from
the 16-byte address below them and cut on the device (4,096 rows of 4 KiB: 0.66 ms instead of 2.5, RTX 5090). A table in files is read by the native reader: `lookup(ids)` copies the
ids into pinned memory, enqueues the reader's gather as a host function on the stream (a CUDA graph captures it as a
host node), and copies the rows to the device, so a captured round reads its rows with no Python on the way.
`prefetch(ids)` starts reading rows known ahead (the next prompt chunk's, a round's pending tokens') into the hot-row
cache (`prefetch_rows`), and the gather then copies them from memory. Eager lookups use `ring` sets of pinned and
device buffers in turn, sized by powers of two of rows (a lookup uses the first of them), so the prompt lengths a
server meets share a few sets; a lookup's rows stay valid until `ring` later lookups of its size class. A captured
lookup has a set of its own, made as it is captured and kept for its graph. Without the native reader (it did not build, or `native: false`), Python threads read
the rows, which a graph cannot capture.

`store()` and `open()` return a `Table` handle (`lookup`, `prefetch`, `drain`, `stats`, `close`), so one plugin
serves several tables (token rows and per-layer n-gram rows); the plugin's own `lookup` and `prefetch` read the last
one. Rows are of one dtype, or stored NVFP4 (`format="nvfp4"`: the codes rows from `source`, element 2k in the low
nibble of byte k, the E4M3 scale rows from `scales`, the global scale `scale` as a multiplier), decoded on the device
by torch into rows of `dtype` (exact products in FP32, then one rounding by the scale and one to the dtype): a table
of codes and scales read from disk never exists decoded. Inside a captured round a file table's ids are known only on
the device; the copy, host node and copy above are the graph asking the host for its rows, so no mailbox is needed,
but the stream waits for the reads: rows the host knows ahead (the pending tokens, the next prompt chunk) belong in
`prefetch` so the host node only copies them.

**Into the device.** Gather each step's rows into a `StagingRing` slot over pinned host memory, copy the slot to the device on the step's stream, and record an event after
the copy; the ring's `finished(slot)` is `cudaEventQuery` on that event, so a slot is overwritten only after its copy
has read it. Two or three slots let the next step's gather run while the current copy is in flight.

## What the engine supplies

- The table's layout: file, offset, row count and row size, including any per-row scales stored beside the codes.
- The row ids per token (token ids, or hashed n-gram ids from the model's own hashing).
- Where gathered rows go next and their arithmetic: the pinned memory behind the `StagingRing`, the device copy
  and the event its `finished` test reads.
- The worker count and cache size, measured on the target disk.

## Worked example

Run from `code/`. A table of 64 rows of 16 bytes sits after a 32-byte header.

```python
import os, tempfile
from table_rows import RowTable, TableRegion

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "table.bin")
    with open(path, "wb") as f:
        f.write(b"H" * 32 + b"".join(bytes([r]) * 16 for r in range(64)))
    table = RowTable(TableRegion(path, offset=32, rows=64, row_bytes=16), workers=4, cache_rows=8)
    rows = table.gather([5, 9, 5, 63])
    assert rows == [bytes([5]) * 16, bytes([9]) * 16, bytes([5]) * 16, bytes([63]) * 16]
    assert (table.reads, table.bytes_read) == (3, 48)        # row 5 read once, nothing but the rows
    table.gather([9, 63])
    assert (table.reads, table.hits) == (3, 2)               # both from the hot-row cache
    assert table.advice in ("fadvise_random", "none")        # "none" where the OS has no file advice
    table.close()
```

## Adapting it

Preserve: no read-ahead on the table (advice, or reads of exactly one row); reads checked for their full length;
rows returned in request order; a prefetched token's rows written before its wait returns. Free: native reads
(`io_uring`, overlapped I/O on Windows, Core's `ReadOnlyFile` mapping with random advice), batching a whole prompt's
rows, a host cache in pinned memory, and where a token's rows come from (a host drafter's token at once, a device
drafter's from mapped memory it writes, as [device-speculative-round](../../speculation/device-speculative-round/README.md) shows).

## Costs and validation

A cold row costs one disk round trip; a warm one a memory copy. For scale only: one engine for a model with a 51 GB
n-gram table on WSL2 read 16 cold rows per token in 500 to 700 ms through a default mapping (8 MB of read-ahead per
row), and in 2 to 5 ms with random-access advice and parallel positioned reads. The page cache keeps rows that recur,
so a warm table can approach memory speed.

[Python fixtures](../../../../tests/test_techniques.py) check request order, duplicate rows, cache hits and eviction,
counters, rows outside the table, a file shorter than the table and short reads, and prefetched rows per token, each
ticket's rows handed out once, a failed read raised in its wait. The native fixture runs 40 draft tokens of 16 rows
through `RowPrefetch` (they share batches) and checks every row. None measure a disk.
