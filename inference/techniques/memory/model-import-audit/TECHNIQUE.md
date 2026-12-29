# Checking a checkpoint before loading it

Compare the tensor names, shapes and stored types in a Safetensors checkpoint's headers with exactly what the engine
will use, before any weight is read.

## The problem

A converted, renamed, fused or re-sharded checkpoint can hold hundreds of plausible names and still lack one projection
of its draft head, or pair locally sliced quantized weights with full-size scales. Engines that count tensors or trust a
label such as "BF16" find out late: as a crash after minutes of loading, or as bad output.

## When it helps

- You load converted, quantized or sharded checkpoints that you did not make yourself.
- An optional feature (a multi-token-prediction head, a vision tower) must be known to be complete before it is switched
  on.
- Quantized weights are sliced per GPU, and codes and scales must be cut at the same places.

## When it does not

- An importer you already trust makes the same checks.
- The file is GGUF, a PyTorch pickle, or stores types narrower than a byte: these are not covered.
- It cannot see bad values. NaNs, a wrong codebook or a wrong scale in the payload pass, since the payload is never
  read.

## How it works

**Container.** Read the 8-byte length and the JSON header under fixed limits (1 MiB of header, 8,192 tensors, rank 8 by
default). Duplicate JSON fields and non-integer numbers are errors. Each tensor's bytes follow from its own dtype, shape
and `data_offsets`; the extents must be ordered, must not overlap and must cover the payload exactly.

**Shards.** In an index, the union of all shard headers must equal the index's keys, each tensor in the shard the index
names, and `total_size` must be the sum of the extents. Shard paths are relative and stay inside the folder; symbolic
links are refused.

**Roles.** The engine lists what it will use as `(role, tensor name, shape, dtype)`. Each must match a header exactly.
Two roles may name one tensor (tied embeddings). A feature lists the roles it needs and is reported ready only when all
of them matched.

**Packed matrices.** For 4- or 8-bit codes packed into words, with `P = word_bits / bits` and a local slice of
`K = k_end - k_begin` columns:

```text
codes.shape  = (rows, ceil(K / P))
scales.shape = (rows, ceil(K / group_size))
```

`k_begin` lies on a multiple of both `P` and `group_size`, and so does `k_end` unless it is the matrix's end. This is
what catches full-size scales beside sliced codes.

## Port it to your engine

Your engine supplies the role list, made from the model's configuration: every projection, norm, embedding and head of
the path it will run, under the names the file uses.

Preserve:

- exact matches of name, shape and stored dtype, never of counts or labels;
- the relation of code words, scale groups and slice boundaries;
- a strict JSON reader: Python's default accepts duplicate keys and keeps the last one.

Reference: [implementation.py](code/implementation.py) holds roles, features and the packed geometry;
[example.py](code/example.py) builds a tiny file and audits it. The header reader they import is the
[model package](../../../core/python/crit_core/model/README.md) of crit's `crit_core`, standard library only. Copy the
cases of [test_model_import_audit.py](../../../../tests/test_model_import_audit.py).

The audit is not proof of identity. If the file can change between the check and the load, freeze it or check digests
([checked loading](../artifact-loading/TECHNIQUE.md)).

## What was measured

Speed: not measured. The work is reading the headers and sorting `T` tensors, `O(T log T)`. Host tests cover malformed
headers and indexes, missing and misnamed roles, and slice boundaries; model output is not covered.

## Sources

- [Safetensors](https://github.com/safetensors/safetensors): the header the audit reads: names, stored types, shapes and
  offsets.
- crit's own work: the exact role list and the check of packed slices.
