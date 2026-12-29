# Running a GGUF checkpoint's matrices as they are stored

Load GGUF tensors without expanding them, multiply decode rows directly on the stored blocks, and choose separately how
prompts are multiplied.

## The problem

GGUF files hold matrices in many block formats. An engine without kernels for them can decode everything to 16 bits at
load. A 4-bit matrix then takes about four times the GPU memory, and each decoded token reads four times the bytes. The
alternative, a reader and a kernel for each of two dozen formats, is a lot of code.

## When it helps

- The model is available, or fits, only as GGUF.
- Decode speed is limited by memory bandwidth.
- Mixture-of-experts files with stacked expert matrices.

## When it does not

- The same weights exist in a GPU-friendly format with tensor-core kernels, and prompts dominate.
- The file uses block types not listed below.

## How it works

- **Read.** Map the file and take each tensor's stored rows as bytes. Do not convert them. The file's converter may have
  reordered some rows (query and key matrices of some architectures), which the model code has to undo or account for.
- **Decode rows** (up to 8 at a time): one kernel family decodes blocks to integers as it reads them and multiplies them
  with the input in 8 bits. See [the kernel](../../../../kernels/techniques/projections/gguf-rows/TECHNIQUE.md).
- **Prompts**, two choices. *Decode the matrix* to 16 bits for each call and use a library's matrix product: fast for
  thousands of rows, with sums in another order than decode's. Or *multiply the stored blocks* in decode's order, for
  identical results in prompt and decode.
- **Experts** stay a stack, `[experts][rows][row bytes]`, and each input row names its expert.
- **Unquantized tensors** (gates, routers) load as BF16.

Formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K to Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL,
IQ4_XS, TQ1_0, TQ2_0, MXFP4, Q1_0 and Q2_0.

## Port it to your engine

The engine supplies tensor names, any row permutation, and which matrices to stack.

Preserve:

- the stored bytes;
- the 8-bit rounding of decode's inputs in mind: it is a small change of the arithmetic, and the decode-the-matrix
  prompt path does not have it;
- one choice of prompt path for work whose results are compared or reused.

Reference: [host.py](code/host.py) (a Q8_0 encoder and exact products, plain Python),
[gguf_blocks.py](../../../core/python/crit_core/model/gguf_blocks.py) (decoders of all formats, and the file's tensors),
[the kernel](../../../../kernels/techniques/projections/gguf-rows/TECHNIQUE.md). Check a port by decoding a few rows of
each format on the CPU and comparing the products.

## What was measured

The kernel's speeds on an RTX 5090 are on
[its page](../../../../kernels/techniques/projections/gguf-rows/TECHNIQUE.md#what-was-measured). In short: decode rows
read the stored bytes at 71 to 96% of the card's measured bandwidth, and exact prompt rows were faster than decoding the
matrix at a few hundred rows and level or a little behind at thousands. Whole-model speeds are not recorded here.

## Sources

- [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): the file format.
- crit's own work: keeping the stored blocks on the GPU and the two ways to run prompts.
