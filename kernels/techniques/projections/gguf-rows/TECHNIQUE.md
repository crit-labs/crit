# Running GGUF weights in their stored blocks

Matrix products straight from GGUF's block formats, with activations quantized to 8 bits a block and one summation order
for decode, prompts and experts.

## The problem

A GGUF file mixes many block formats, often a different one for each tensor. Widening every matrix to 16 bits loses the
memory saving, and widening on each call reads and writes the matrix once a token. Writing a kernel for each format is a
lot of work for formats that differ only in how a block is decoded.

## When it helps

- The model exists as GGUF, or its size is right only in GGUF's low-bit formats.
- NVIDIA GPUs from compute capability 8.0.
- Experts of a mixture stored in GGUF, read in place from a cache.

## When it does not

- The same model is available in NVFP4 or FP8, which newer GPUs multiply directly.
- 16-bit activations are a requirement: this quantizes them to 8 bits.
- One and two bit formats with lookup grids are the slowest to decode; measure before choosing them for speed.

## How it works

**Activations** become int8 in blocks of 32 values: `d = max|x| / 127`, `q = rint(x / d)`. The sum of each block's `q`
is kept as well, for formats that store a minimum.

**A block's term** is an exact integer dot product of the stored codes and `q`, times the block's scale and `d`, less
the minimum times the sum. Since the integer part is exact, only a few FP32 operations have an order to fix.

**The order**: a row's blocks are dealt to 32 lanes in turn, lanes are added in a tree, and long rows are divided into a
number of parts that depends on the matrix only.

**One kernel, many decoders.** A format supplies codes, scales and minima. Decode, the per-expert form and prompts are
written once.

**Prompts.** Decoding a block inside every tile would repeat it many times, so a prompt first decodes the matrix once
into a compact staging buffer (codes and scales, about 1.25 bytes a weight, 128 MiB at a time). It then multiplies on
the 8-bit matrix units, visiting blocks in the order the lanes are added. Prompt rows have their decode bits.

## Port it to your engine

The engine supplies each tensor's blocks as the file stores them, its format and its width; for experts, the matrices'
base addresses and which row goes to which.

Preserve:

- the format's own scale arithmetic, including where it rounds;
- a NaN in a block making that row's result NaN;
- parts chosen from the shape, not from the rows.

Reference: [gguf_rows.h](gguf_rows_cuda/gguf_rows.h) (the order, stated), [gguf_rows.cu](gguf_rows_cuda/gguf_rows.cu),
[gguf.cuh](../../../core/include/crit_kcore/gguf.cuh) (all decoders), [bench.py](bench.py) (the same order in PyTorch,
as an oracle), [test_gguf_rows.py](tests/test_gguf_rows.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090 (1,487 GB/s measured copy bandwidth), matrices of 14336 x 4096 and 4096 x 14336 for one row and 14336 x 4096
for prompts, default settings:

| Formats | One row, GB/s of weights | Prompt of 512 / 2,048 tokens, TOPS |
| --- | --- | --- |
| Q8_0 | 1,357 to 1,429 | 107 / 128 |
| Q4_K, Q6_K | 1,236 to 1,257 | 92 to 95 / 107 to 110 |
| Q4_0, Q5_0 | 1,355 to 1,400 | 117 to 118 / 131 to 132 |
| Q3_K, Q2_K | 882 to 1,089 | 91 to 97 / 105 to 109 |
| IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS | 1,056 to 1,177 | 111 to 119 / 129 to 131 |

- Four rows run at 742 to 1,348 GB/s, eight at 545 to 1,032.
- Against widening to BF16 and calling cuBLAS: 1.7 to 2.3 times as fast at 512 tokens, 0.86 to 1.08 at 2,048.
- RTX 5060 Ti 16 GB (448 GB/s): IQ2 formats read at 365 to 400 GB/s for one row, the ternary TQ1_0 and TQ2_0 at 105 to
  109 and 207 to 226.

## Sources

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): the file and its block formats.
- crit's own work: the summation order shared by all formats and row counts.
