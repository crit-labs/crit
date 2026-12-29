# Running EXL3 weights at their stored bits

Multiply directly by trellis-coded weights of 1 to 8 bits, decoding each tile once inside the product.

## The problem

EXL3 stores a matrix as trellis codes between two Hadamard rotations with sign vectors. Expanding it to 16 bits gives
back all the memory the format saved, and doing that for each call costs far more than the product itself.

## When it helps

- The checkpoint is in EXL3 (1 to 8 bits, or 1.5, 2.5 and 3.5 with the MUL1 codebook).
- Decode of 1 to 16 rows, and prompts where no expanded copy fits.
- Decode and prompt rows have to agree exactly.

## When it does not

- Memory allows a 16-bit copy and prompts are long: a dense product is 1.7 to 2.8 times faster from 512 rows on.
- Matrices whose sides are not multiples of 128.
- GPUs without fast warp shuffles and byte dot products (before compute capability 8.0).

## How it works

A stored matrix means `diag(su) H Q H diag(sv)`: sign vectors `su` and `sv`, `H` a normalized Hadamard transform on
blocks of 128 values, and `Q` the coded tiles of 16 x 16. A product runs in three launches:

1. **Rotate the input**: multiply by `su`, transform each block of 128 in FP32, store in FP16.
2. **Multiply by Q**: a block of the grid copies tile codes and activations into shared memory, several stages ahead.
   Its warps decode each tile once, straight into the operand layout of the matrix instruction, and multiply up to 16
   rows with it. Sums are FP32.
3. **Rotate the output** and multiply by `sv`.

Each launch may begin while the one before it finishes. For a prompt, step 2 takes 64 rows at a time, so a tile is
decoded once for 64 rows; the sums keep their order, and a prompt row has its decode bits.

## Port it to your engine

The engine supplies the stored codes, both sign vectors (or their bit fields, which must be unpacked) and the codebook
that the checkpoint's marker names.

Preserve:

- the format's decoder exactly, for every codebook and bit width;
- the split of the inputs as a function of the shape, never the row count;
- FP32 inside the rotations.

Reference: [exl3_rows.cu](exl3_rows_cuda/exl3_rows.cu), [exl3.cuh](../../../core/include/crit_kcore/exl3.cuh) (codebooks
and bit layout), [test_exl3_rows.py](tests/test_exl3_rows.py) (decoded tiles against known hashes, products against
FP64). How to build the sources: [the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090, shared with other work at the time, so each figure is the best of 11 runs. MCG codebook, CUDA graphs, weights
from GPU memory, us:

| Matrix, rows | Dense BF16 | 2 bits | 4 bits | 5 bits | The format's own kernel, 2 / 4 / 5 bits |
| --- | --- | --- | --- | --- | --- |
| 5120 x 17408, 1 | 111 | 30 | 37 | 46 | 33 / 37 / 46 |
| 5120 x 17408, 16 | 123 | 37 | 47 | 68 | 37 / 40 / 49 |
| 5120 x 5120, 1 | 35 | 12 | 15 | 28 | 15 / 16 / 32 |

Prompt rows at 4 bits, 5120 x 17408: 142 us for 64 rows, 925 for 512 and 3,479 for 2,048. A dense product on a copy that
is already there takes 178, 550 and 1,788; expanding the matrix first adds about 2.5 ms a call.

## Sources

- [QTIP: Quantization with Trellises and Incoherence Processing](https://arxiv.org/abs/2406.11235): trellis-coded
  weights between random rotations, which EXL3 builds on; the ExLlamaV3 project (github.com/turboderp-org/exllamav3)
  defines the format.
- crit's own work: decoding inside the product and prompt rows with decode's bits.
