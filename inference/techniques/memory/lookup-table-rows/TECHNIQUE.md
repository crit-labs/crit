# Embedding and n-gram tables kept on disk

Read only the table rows a token needs, with random-access reads in parallel, so that a large lookup table takes no GPU
memory and little host memory.

## The problem

Token embeddings and hashed n-gram tables are read a few rows per token, yet some are larger than the rest of the model.
Left on disk they look unusably slow, and the operating system is the reason: it takes a row read for the start of a
sequential read, and pulls in megabytes for a row of a few kilobytes.

## When it helps

- A gathered table does not fit GPU or host memory, or that memory is better spent on weights and KV cache.
- Rows are read by ID: embeddings, per-layer embeddings, n-gram tables.

## When it does not

- The table fits the GPU: index it there.
- It fits host memory: load it once and gather the rows over the link.
- Matrices that are multiplied: every row is read for every token.

## How it works

1. **No read-ahead.** `posix_fadvise(POSIX_FADV_RANDOM)` on the file range, or `madvise(MADV_RANDOM)` on a mapping.
   Windows has no such call for files: read each row by itself at its position.
2. **Exact reads.** Row `r` is `row_bytes` bytes at `offset + r * row_bytes`, read with `pread` and checked for its
   length.
3. **In parallel.** The rows of a token are independent and an SSD serves many reads at once. A small pool reads the
   missing rows; a row asked for twice is read once; results come back in request order.
4. **Hot rows** stay in a least-recently-used cache of a size you choose.
5. **Early.** With speculative decoding, start reading a draft token's rows as soon as the token exists. They are needed
   only when the draft is checked, so most reads finish unseen. A rejected draft costs a read. For prompts, start on the
   next chunk.

Inside a captured CUDA graph the IDs exist only on the GPU: copy them to pinned memory, run the gather as a host
function on the stream, and copy the rows back. The stream waits for that read, so rows known earlier should already be
in the cache.

**A table in host memory** can be read by the GPU in place, through memory registered with CUDA. The GPU loads 16 bytes
at a time only from addresses that are multiples of 16, and a checkpoint's rows often start elsewhere: gather from the
16-byte address below and cut the rows on the GPU.

**Precision.** A row costs about the same to read in any format, since a disk reads at least a 4 KiB page. Quantizing a
table saves room, not time.

## Port it to your engine

Your engine supplies the table's file, offset, row count and row size (and per-row scales, if stored beside it), the row
IDs per token, the number of reader threads measured on the disk, and what happens to the rows next.

Preserve:

- no read-ahead, and a check of every read's length;
- rows in request order; a prefetched row complete before it is handed out;
- a pinned buffer that the GPU copies from is not overwritten before an event says the copy is done (use two or three in
  turn).

Reference: [table_rows.py](code/table_rows.py) is the plain form (`RowTable`, `RowPrefetch`); its threads come from
crit's `crit_plugins` package, and a `ThreadPoolExecutor` does the same. [row_reader.cpp](code/row_reader.cpp) is the
native reader with its thread pool, cache and CUDA host function, [device_rows.py](code/device_rows.py) the GPU side
with registered memory, [table_encoding.py](code/table_encoding.py) the re-encoding of rows. Copy the
`LookupTableRowTests` of [test_techniques.py](../../../../tests/test_techniques.py) and the [device tests](tests).

## What was measured

- A 51 GB n-gram table under WSL2, 16 cold rows per token: 500 to 700 ms through a default mapping (about 8 MB of
  read-ahead per row), 2 to 5 ms with random access and parallel reads. One engine on one machine; the GPU is not
  recorded.
- Gathering 4,096 rows of 4 KiB from registered host memory on an RTX 5090: 2.5 ms from unaligned rows, 0.66 ms through
  the 16-byte address below them.

## Sources

- [posix_fadvise(2)](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html): the random-access advice that turns
  read-ahead off.
- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372):
  a model design with large n-gram tables of this kind.
- crit's own work: the row reader and starting rows while drafts are made.
