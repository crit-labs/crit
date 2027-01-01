# One launch for each unusual row operation

Single kernels for the operations newer architectures put between their matrix products: head clipping, sink gates,
hashed n-gram rows, attention over depth, low-rank gates and dynamic convolutions.

## The problem

New architectures add small per-token operations that no library covers. The reference code writes them as chains of
casts, squares, sums and sigmoids, every one a launch in every layer of every step. Their row sums may also change with
the batch.

## When it helps

- The model has one of the operations below and decodes few tokens a step.
- A profile shows chains of small kernels that belong to it.

## When it does not

- Ordinary norms, gates and rotary positions: see [fused norms](../fused-norms/TECHNIQUE.md).
- The operation is not in the profile's top entries. These chains are easy to leave alone.

## How it works

Each operation is one kernel (two where a sum spans blocks) that reads its inputs once, computes in FP32 and rounds
where the model's reference rounds. Sums follow an order set by the row's width.

| Operation | Computes |
| --- | --- |
| Head clip | each head's vector shortened to a maximum length, with a learned scale |
| Small product | a few values of a row times a small matrix, such as a bias over the positions behind a token |
| Sink gate | an attention's output times the share of a learned sink and a sigmoid gate |
| Scaled add | one row plus another times a factor |
| N-gram hash | table rows from a token and those before it, in exact integer arithmetic |
| Root gate | a value scaled by the signed square root of a dot product |
| Summary mix, pair norm | softmax attention of learned queries over a token's earlier layer summaries, and the norm before it |
| Gated join, low-rank gates | a row and a message combined through gates of two thin matrices |
| Span attention | a few queries over a span of cached positions, without a causal mask |
| Tap join | a causal convolution whose taps the token computes, joined to the token's own row |
| Gated step | one step of a gated recurrent state over a table's row, and the row its output reads |
| Capped add | two rows and a bias, softly capped |
| Dynamic convolution | a grouped causal convolution whose taps are a base kernel plus values from the row |

## Port it to your engine

The engine supplies the rows and the small learned tensors of the operation. Take only the functions your model needs.

Preserve:

- the reference's rounding points, and the order of a convolution's taps;
- integer hashing bit for bit: one wrong bit reads another table row;
- reductions laid out by width.

Reference: [the Triton kernels](torch-ext/row_ops/__init__.py), whose docstrings define each function;
[test_row_ops.py](tests/test_row_ops.py) (against FP64). Triton compiles them at first use.

## What was measured

Not measured: the repository records no speeds for these kernels. The errors its tests allow against FP64 are FP32
arithmetic plus one rounding for the simple operations, 2e-5 for the summary mix and the dynamic convolution, and 2e-2
of the largest value for joins through low-rank gates.

## Sources

- [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](https://arxiv.org/abs/2601.07372):
  hashed n-gram rows.
- [Triton](https://github.com/triton-lang/triton): the language they are written in.
- crit's own work: fusing each operation into one launch; the operations themselves are their models' designs.
