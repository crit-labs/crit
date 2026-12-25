# Grouped experts over bundles

Run a layer's routed SwiGLU experts in the format the checkpoint stores them, for decode rows and prompt chunks alike,
from wherever the experts sit: the plugin's own loaded experts or a residency cache's slot store. Each expert is one
contiguous **bundle**; a call names each expert's bundle through a **slot table**, groups the routes by expert on the
device, runs every expert's gate/up and down rows once for all of its routes, and sums each token's routes in route
order. A route's result is one function of the route and its expert: the same bits alone or batched, in any chunk,
in a decode row or a prompt chunk, so batched decoding matches serial decoding and prompts may share passes.

## When to use it

Use it as the experts slot's plugin of a model with routed SwiGLU experts (top-k routing, a [2 * inter][hidden]
gate/up matrix with the gate rows first, a [hidden][inter] down matrix, both multiples of 64) in bf16, fp8 with
channel or 128 x 128 block scales, nvfp4, int4 with an E4M3 scale per 16, mxfp4, or AWQ / GPTQ int4 with a zero
point a group (bundle format `int4_zp:<group>`, loaded as `awq` or `gptq` tensors `qweight`, `qzeros`, `scales`;
act order is refused, since the kernel reads x and h in order). It serves at candidate 1: its
arithmetic is the stored format's, its decode and prompt paths are one kernel, and a call at a fixed token count is
captured in a CUDA graph (rounds:experts).

The gate of the block's product, `act(gate) * up`, is SiLU unless the model plugin says otherwise: `activate(name)`
(the fact `experts:activations`) sets it for every layer, `silu` or `gelu_tanh` (GELU in its tanh form, Gemma's), in
the kernel's tensor arithmetic and in the fallback alike. The declared W4A4 order is SiLU's alone.

Don't use it for experts gated otherwise, or shapes that are not multiples of 64; a provider's grouped GEMM that is
faster on the target is worth measuring against it, but only one that keeps a route's bits independent of the rows
beside it can replace it without changing what batched requests decode.

## How it works

**Bundles** (code/bundles.py). `layout(format, hidden, inter)` gives one expert's components and their offsets, each on
a 16-byte boundary, the matrices row major exactly as stored (so a CPU tier reads a bundle in place); `pack(gate_up,
down, format)` builds a bundle from what `load()` takes: a bfloat16 tensor, or the stored tensors by role (`weight`,
`scale`, `global_scale`, `input_scale`, in crit's divisor convention for the global and input scales). It copies bytes
and casts nothing. Per-row factors and the input scales live in the bundle, so an expert moves between slots, stores and
tiers as one block. `layout()` is the one definition of a bundle: a store builder or a CPU tier calls it through
experts:bundles and keeps no copy.

**The slot table.** `forward(layer, x, ids, weights)` runs the layer's loaded bundles (a load after the layer's first
forward writes into its store in place). `forward_bundles(layer, x, ids, weights, store, slots, format)` runs a store
`[slots][bundle_bytes]` of `format` bundles with `slots [experts]` int32: a slot >= 0 holds the expert, -2 means
another tier computes it (its routes are skipped here), -1 that it is not routed. `route_outputs(layer, x, ids, store,
slots, format)` gives each route's unweighted rows and `combine` sums a token's routes in route order with
`fmaf(weight, row, sum)`: a CPU tier writes its routes' rows into the same rows and the combine gives the bits an
all-device call gives (experts:routes).

**Activations, layer by layer.** `activations` chooses what an NVFP4 layer multiplies:

| `activations` | NVFP4 layers run |
| --- | --- |
| `nvfp4` | As their stored matrices declare: W4A4 where they carry `input_scale`, W4A16 where they do not |
| `bf16` | W4A16, every layer |
| `auto` (the default) | `nvfp4` in quality mode `speed`, `bf16` in `preserve` or with no mode stated ([precision](../../../../docs/PLUGINS.md#precision)) |

A layer's experts declare theirs at `load()`, or at `pack(gate_up, down, format, layer=layer)` for a store; without a
declaration the bundles decide. An expert's two matrices, and a layer's experts, must agree, and a W4A4 layer's bundles
packed without their scales are refused, never run as zeros. The facts name each layer's activations (`experts.layers`).

**Each format on its own tensor cores in speed.** `arithmetic: auto`, the default, runs every layer `tensor` in
`preserve` (or with no mode stated). In `speed` a W4A4 NVFP4 layer runs `fp4` (block-scaled FP4 MMAs, the sm_120 family)
and an FP8 layer `fp8` (E4M3 MMAs, 8.9 on), where hidden and inter are multiples of 128; every other layer runs
`tensor`. Both keep a route's bits at every row count and give a prompt row the bits of the route decoded. The facts
name what each layer ran (`experts.layers.L.arithmetic`).

**The arithmetic.** crit's kernel grouped-experts (`kernels/techniques/experts/grouped-experts`: BF16 tensor cores,
sm_80 and newer), built for the engine's device with the engine's tuning or its default knobs (no knob changes a route's
bits):

- the routes sorted by expert, stable (a one-block sort for decode-sized calls, a stable device sort beyond 1,024
  routes), cut into items of 8 routes (decode) or 32 (prompt chunks), every grid launched at its largest size and
  exiting on the device's item count: no host synchronization;
- each weight decoded exactly to BF16 (E4M3 codes; E2M1 or INT4 times its E4M3 block scale; E2M1 times its E8M0
  scale), activations in BF16; a warp owns 16 rows of one expert and every route of its item, and each output is one
  chain of m16n8k16 MMAs over k in ascending 64-blocks whatever the item size; fp8 block scales multiply each 128-k
  block's sum into the running one; row factors multiply the FP32 sums;
- crit's declared SwiGLU (IEEE operations only), the intermediate in BF16;
- in a W4A4 layer (NVFP4 experts carrying input scales, with `activations: nvfp4`), the inputs and the intermediate
  quantized per route at the expert's input scales by crit's declared quantizer (host-expert-arithmetic's
  quantize_e2m1x2), the operands e2m1 times the decoded block scale;
- the down rows' FP32 outputs per route, then the route-order combine.

Where the kernel is not there (it does not build on the machine, a CPU device) the plugin runs the same operands and
factors in torch (code/fallback.py). It is correct, row invariant and capture-safe, and much slower; the engine's facts
say which one runs (`kernels`, and the plugin's `experts.path`).

**The declared arithmetic** (`arithmetic: declared`) is crit's integer block order (host-expert-arithmetic's
host_int.h) for nvfp4 W4A4 and int4 W4A8 experts: the bits crit's CPU expert tier computes on the same bundles, so a
dispatch that sends some routes to the CPU changes no token. Only the kernel computes it: without the kernel the
plugin refuses the option, naming the kernel and why it is not here.

**FP4 at each route's own scale** (`arithmetic` or `prompt_arithmetic`: `fp4-row`, `fp4-row2`) runs NVFP4 experts on
the block-scaled FP4 tensor cores without input scales: each route's row of inputs, then of the intermediate, is
quantized at g = 6 * 448 / amax of the row by crit's declared NVFP4 quantizer, one FP4 term a value (`fp4-row`, W4A4) or
two (`fp4-row2`: the first term's remainder at the same g, about 8 bits a value). On Inkling-2-Mini's experts (hidden
2,304, inter 1,152, top 8) on an RTX 5090 a layer takes:

| Tokens | `tensor` | `fp4-row` | `fp4-row2` |
| --- | --- | --- | --- |
| 4,096 | 6.55 ms | 3.99 ms | 6.78 ms |
| 1,024 | 2.18 ms | 1.49 ms | 2.24 ms |
| 16 | 0.28 ms | 0.31 ms | |

`prompt_arithmetic` gives prompt rows (the calls a model marks prompt, experts:phases) another arithmetic than decode
rows': `prompt_arithmetic: fp4-row` speeds prompts while decode rows keep `arithmetic`. A prompt row's bits are then its
own (`row-exact`), not the decoded route's. Layers of other formats run the tensor arithmetic.

**Prompt route rows** (`prompt_routes`): a prompt chunk's routes each write a whole row, which the combine reads back
(at 4,096 tokens of 8 routes and 2,048 values, 268 MB in FP32 each way, a layer). `auto` keeps them in BF16 on the fp4
and fp8 arithmetics in quality mode speed, where the engine asks its prompt rows `row-exact` or less: each value is
rounded once before the weighted sum, and the traffic and the buffer halve. Every prompt call does it whatever its
length, so a prompt row's bits are its own (`row-exact`), not the decoded row's. `fp32` keeps the FP32 rows.

**Padded experts**: in quality mode `speed`, W4A4 NVFP4 experts whose inter is no multiple of 128 are stored widened
with zeros to the next one, so their rows run `fp4` and not the BF16 path. The store holds the added rows (704 to 768:
9% more bytes). expert-offload does the same for experts held whole on the device.

**FP4 prompt items** (`prompt_items`): an FP4 prompt call's routes, at 8 an expert or more, run in the kernel's
`fp4-prompt` items of 32 routes, its `fp4-tile` items of 64 or its `fp4-wide` items of 128 (the fp4 arithmetic, hidden
and inter multiples of 256). `auto` (the default) takes the one the engine's sweep report of grouped-experts timed
fastest on this device at the call's tokens; without such a report `fp4-wide` runs from 16 routes an expert and
`fp4-tile` the rest. Every route has the same bits in each; the facts name each shape's choice and why (`prompt_items`).

**Workspaces.** A long prompt chunk runs in parts of the tokens `workspace_mib` holds, which changes no route's bits;
`forward_bundles` combines each part's routes into its tokens' rows as it goes, so a call never holds a row of every
route at once. A shorter prompt-sized call runs in the leading rows of a workspace kept for its shape. A call captured
in a CUDA graph (after one eager call at its token count) replays into its workspace, which the plugin keeps for its
life. Inside a captured prompt chunk (prompts:experts) the model masks the padding's ids to -1, and those routes read no
expert and add nothing, so a padded token's output is 0 and a real token's the unpadded call's.

**Fused calls** (`experts:fused`, option `fusion`), where Core's step program asks (crit_plugins.fused's experts'
epilogues):

- `epilogue=("gated_add", rows, activation, out_dtype)`: the combine finishes the block's rows with the gated add that
  joins them to the shared expert's rows, in its own launch, with fused-norms' gated_add's bits.
- `epilogue=("routes", rows, activation, out_dtype)`, where `fuses(layer, "routes")`: forward returns the routes
  uncombined (crit_plugins.fused's `Routes`), which fused-norms' `stream_add_norm` combines in its own launch with the
  combine's bits. `Routes.join()` is the combine itself, for any other caller.

`fusion: off` gives the combine's rows back and the gated add is launched apart, the same bits (an ablation).

**Kept stores.** `keep(layer, key, facts)` keeps a layer's packed store for the engine's later starts
(`context.prepared`) once the layer's loads are done, and `restore(layer, key)` takes it at a later load, where the
model plugin reads the layer's experts from the same tensors (`key`: model-template's `Checkpoint.identity`, the format
asked, the reading code).

## What the code supplies

- [bundles.py](code/bundles.py): `layout`, `kernel_layout`, `inter_of`, `pack`, `operands`, `matrices`, `inputs`.
- [fallback.py](code/fallback.py): `route_outputs`, `combine`, `quantize`, `swiglu`.
- plugin.py: the experts plugin (host form: expert-streamed-prefill's FP64 block on the expert_source slot's
  weights; device form as above).

## What the engine supplies

The router's ids and weights, each expert's stored tensors at load (or a residency cache's store and slot table, its
bundles made with `pack`, given the layer), the model's shared expert and residual, and the quality mode's choice of
W4A16 everywhere or each layer as its checkpoint declares.

## Worked example

Four NVFP4 experts packed into a store, a call of three tokens through the torch arithmetic (the kernel computes
the same operands on tensor cores), checked against the decoded matrices by hand, then the same experts moved to other
slots of a store and found through a slot table:

```python
import torch
import bundles, fallback

H, I = 64, 64
g = torch.Generator().manual_seed(0)


def stored(rows, cols):
    return {"weight": torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=g),
            "scale": torch.full((rows, cols // 16), 0.125).to(torch.float8_e4m3fn), "global_scale": torch.tensor(4.0)}


store = torch.stack([bundles.pack(stored(2 * I, H), stored(H, I), "nvfp4") for _ in range(4)])
found = bundles.layout("nvfp4", H, I)
print(found["bundle_bytes"], list(found["components"]))
x = torch.randn(3, H, generator=g).bfloat16()
ids = torch.tensor([[0, 2], [1, -1], [3, 0]])
w = torch.tensor([[0.6, 0.4], [1.0, 0.0], [0.5, 0.5]])
out = fallback.combine(fallback.route_outputs(x, ids, store, None, found, False, torch.zeros(6, H)), ids, w)
gate_up, down = bundles.matrices(store, found)
xt = x[0].float()
by_hand = sum(w[0, j] * (down[e] @ (torch.nn.functional.silu(gate_up[e][:I] @ xt) * (gate_up[e][I:] @ xt)))
              for j, e in enumerate(ids[0].tolist()))
assert (out[0] - by_hand).abs().max() <= 1e-2 * by_hand.abs().max()
slots = torch.tensor([2, 3, 0, 1], dtype=torch.int32)   # expert e now in slot slots[e]
moved = torch.zeros_like(store)
moved[slots.long()] = store
again = fallback.combine(fallback.route_outputs(x, ids, moved, slots, found, False, torch.zeros(6, H)), ids, w, slots)
assert torch.equal(again, out)
```

## Costs and validation

tests/test_plugin.py: the host form equals experts-reference on crit's experts cases. tests/test_device.py, through the
kernel (where it builds) and the fallback: every format within 5e-3 of the largest output of an FP64 block over the same
decoded weights (3e-2 for W4A4, where an FP32 intermediate a rounding away from an E2M1 boundary takes the other code);
a route's bits the same alone, batched, in parts and in prompt-sized calls; a permuted slot store and another tier's
rows joined in route order give the all-device bits; captured calls replay; and what the plugin refuses.

Measured on an RTX 5090 with every expert in device memory (the kernel's card has the table): a decode layer of 512
NVFP4 experts (2560 x 640, top 10) takes 42 us for one token and 131 us for four (about 0.66-0.86 TB/s of weights);
128 FP8 experts (4096 x 1536, top 8) move 1.25-1.42 TB/s in decode and run prompt chunks at 96-112 TFLOPS. The torch
fallback takes 20 ms for one token of the NVFP4 shape: a correct path, not a fast one.
