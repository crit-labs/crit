# GGUF projections

A GGUF checkpoint's quantized matrices at their stored bits, in the projections slot: a model plugin reads each
matrix's stored rows from the file (`crit_core.model.gguf_blocks.GgufTensors`, mapped, never copied) and loads them
here as `gguf:<TYPE>`; decode rows multiply the stored blocks on crit's kernel
[gguf-rows](../../../../kernels/techniques/projections/gguf-rows/README.md), prompt rows on its tensor-core GEMM, each
with the bits it has as a decode row (or, with `prompt` dequantize, on the matrix decoded to BF16 through cuBLAS).

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## Use

The page's block formats are `crit_core.model.gguf_blocks.TYPES`: a matrix's rows as the file stores them, uint8
`[N][row bytes]`, or a stack of experts `[E][N][row bytes]` (`matmul_experts`). A GGUF file's dense tensors (F32, F16,
BF16) load as `bf16`. Other GGUF types are refused.

```text
reader = GgufTensors(inspect_gguf_model(checkpoint))       # crit_core.model, crit_core.model.gguf_blocks
info = reader.info("blk.0.ffn_up.weight")                   # dtype "Q4_K", shape [N][row bytes as stored]
up = projections.load({"weight": reader.rows("blk.0.ffn_up.weight")}, "gguf:" + info.dtype)
y = projections.matmul(x, up)                                # decode rows: gguf-rows' gemv; prompt rows: as `prompt` says
experts = projections.load({"weight": reader.rows("blk.0.ffn_up_exps.weight")}, "gguf:IQ3_S")
y = projections.matmul_experts(x, experts, ids)              # row t times expert ids[t]
```

The host form, runnable on its own:

```python
from host import GgufWeight, dense_rows, encode_q8_0, project_rows

rows = [[(i + j) % 7 - 3.0 for j in range(64)] for i in range(2)]
w = GgufWeight(encode_q8_0(rows), 8, 64)         # Q8_0: 2 blocks a row, 34 bytes each
assert w.blocks.shape == (2, 68)
values = dense_rows(w)                           # the stored values, as the format's decoder gives them
assert all(abs(a - b) <= 3.0 / 127 for r, v in zip(rows, values) for a, b in zip(r, v))
y = project_rows(w, [[1.0] * 64])                # exact sums over the stored values
assert len(y) == 1 and len(y[0]) == 2
print(y)
```

The tensor names, any reordering the file's converter applied (some architectures' query and key rows are permuted)
and which matrices to stack are the model plugin's: this plugin multiplies rows as they are stored.

## Arithmetic

- **Decode rows** (calls of up to 8 rows): gguf-rows' `gemv`. Each row is quantized to int8 per 32 values
  (`d = max |x| / 127`), each stored 32-value sub-block's integer dot is exact (`dp4a`), and the terms add in FP32 in a
  declared order, so a row's bits are its own whatever rows share the call; an expert stack's rows each have the
  plain call's bits on their expert.
- **Prompt rows**, option `prompt`: `exact`, the default in every [exactness
  setting](../../../../docs/PLUGINS.md#exactness), runs gguf-rows' `gemm` in the decode rows' order, every prompt row with
  its decode row's bits in a chunk of any length (the facts' `prompt_exact`), so a prompt read in short pieces, from
  the cache or whole scores the same. `dequantize` decodes the matrix to BF16 on each call (exactly, then one
  rounding) and runs cuBLAS's BF16 GEMM with FP32 sums: activations in 16 bits instead of 8, and bits that follow the
  chunk's length. On an RTX 5090 `exact` is 2 to 8 times faster up to about 256 rows a matrix, level to about 1,000
  and 10 to 35 % behind from 2,000; a whole prompt chunk of 4,096 tokens took 5 % longer (three layers of
  Hy4.1-flash, all experts on the GPU).
- **Captured prompt chunks** (`prompts:projections`): both paths are device work on the chunk's rows alone.
- **Fallback**: where gguf-rows cannot be built, and on a CPU device, the stored values decoded on the host at load
  (Core's exact decoders) run as a BF16 matrix through torch (FP32 sums), one row a call for decode rows.
- **Dense matrices** (the file's F32, F16 and BF16 matrices loaded as `bf16`: routers, small gates, indexers, n-gram
  maps; and the fallback's decoded ones) follow `prompt` too. With `dequantize`, decode rows one row a call through
  torch (`row-exact`) and prompt rows cuBLAS's GEMM (`repeatable`). With `exact`, every row has its decode row's bits
  (`exact`): on crit's kernel
  [mma-rows](../../../../kernels/techniques/projections/mma-rows/README.md) where it builds and K is a multiple of 32, decode
  rows on its BF16 decode tile and prompt rows on its prompt tile with the decode tile's bits (the pair
  quantized-projections' `prompt_gemm` tile runs for a safetensors checkpoint's BF16 matrices), both at the K splits
  mma-rows gives the matrix; else both phases through torch in calls of one row count (on a CPU device a row a call). The
  facts' `dense_paths` say which: `tile`, `rows` or `torch`.

## Host form

`prepare` encodes the slot's dense cases to Q8_0 (`code/host.py`: `encode_q8_0`), `dense` gives the stored values
(Core's decoders, the formats' own decoders bit for bit) and `project` sums over them exactly.

## Checked

`tests/test_plugin.py` on an RTX 5090: every format loaded from seeded stored rows; decode rows equal gguf-rows'
gemv bit for bit and a row alone equals it among others; dequantize-path prompt rows equal cuBLAS on the stored values
in BF16; exact prompt rows have the decode rows' bits; an expert stack's rows equal the plain call on their expert;
the fallback runs the host-decoded values; dense tensors and refusals; a chunk padded into a captured bucket has the
unpadded chunk's rows. On the CPU (`DenseRowTests`): a GGUF file's
F32, F16 and BF16 matrices loaded under preserve mode's exactness keep every row's bits in prompt chunks of any
length, decode calls of one or three rows and `prompt=True` calls, the plugin states `exact` prompt rows (Core's
loader takes it; with `dequantize` it states `repeatable` and is refused), and the tile path's calls reach mma-rows'
`mm_rows` and `mm_prompt` at the matrix's K splits. model-template's
`GgufDenseDecoderTests` loads a GGUF engine with F32 matrices in preserve mode. On CUDA (RTX 5090) the same tests run
the tile path: every row's bits the same in prompt chunks and decode calls.
