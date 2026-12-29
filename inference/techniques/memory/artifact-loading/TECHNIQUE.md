# Checked loading of tensor regions

Read exactly the byte ranges of the tensors you need from a weight file, check each against its recorded digest, and
keep source and destination alive until an asynchronous copy to the GPU has finished.

## The problem

A weight file holds many tensors at known offsets. Loaders often compute a tensor's size from its shape, which is wrong
for packed, padded or quantized storage, or trust the file blindly, so a truncated or replaced file loads and gives
wrong output. An upload that runs asynchronously adds a second bug: the host buffer is freed or reused while the GPU
still reads it.

## When it helps

- You load single tensors or components (one expert, one layer, one shard's part), not whole files.
- The weights are quantized or packed, so size and shape do not follow from each other.
- Uploads are asynchronous, or a wrong byte must be caught at load instead of in the output.

## When it does not

- Your engine already reads from an immutable file it verified once. A second hash of every read then only costs time.
- It parses no format: header, dtype and quantization layout come from your loader.

## How it works

A region is `(name, offset, nbytes, shape, encoding, sha256)`. Offset and size describe storage; shape and encoding say
how to interpret it. Neither is derived from the other.

1. At open, check the regions against the file: unique names, integer extents inside the file, positive dimensions, a
   canonical digest. Sort the half-open ranges and refuse overlaps.
2. A read returns exactly `nbytes` and fails on a short read or another digest.
3. To materialize a region: read and check it, allocate the destination, submit the copy, and return destination, source
   bytes and the copy's completion object together. If submitting the copy throws, the copy may still have started, so
   both ends go to a holder that keeps them until the device is known to be idle.

The digest binds the bytes that were returned. It does not make a file that others can write immutable, and the list of
digests must itself come from somewhere you trust.

## Port it to your engine

Your engine supplies the format parser that makes the regions, an allocator, a copy function that returns a completion
object (a CUDA event, a future), and a holder for failed submissions.

Preserve:

- the check before the allocation, and the digest over the bytes that are actually used;
- both ends of a copy alive until it has completed, also when the submission failed;
- publishing a tensor only after its copy succeeded.

Free to change: memory mapping, aligned or batched reads, reading on several threads, and hashing once per file version
instead of at every read. For large files read in chunks of a few MiB with direct I/O (`O_DIRECT`,
`FILE_FLAG_NO_BUFFERING`), so the weights do not evict the page cache, and fall back to buffered reads where the file
system refuses.

Reference: [implementation.py](code/implementation.py) (standard library only). A C++ chunked reader with direct I/O is
in [io](../../../core/src/io/README.md#read-only-files), with [its test](../../../../tests/core/io_tests.cpp). Copy the
`ArtifactReader` cases of [test_techniques.py](../../../../tests/test_techniques.py): bad extents, overlap, changed
bytes, and both ends held after good and failed copies.

## What was measured

Speed: not measured. A region of `B` bytes costs one read, one hash and `B` bytes of host memory beside the destination.
Host tests cover the checks and lifetimes; a real GPU transfer is not covered.

## Sources

- [Safetensors](https://github.com/safetensors/safetensors): a file format whose header gives each tensor's byte range.
- crit's own work: the per-region checks and the rule that keeps both ends of a copy alive.
