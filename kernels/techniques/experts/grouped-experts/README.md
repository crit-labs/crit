# grouped-experts

Routed SwiGLU experts of mixture-of-experts models over a slot store of expert **bundles**, for decode rows and prompt
chunks alike (operation `grouped-expert-projection`): crit's grouped-experts plugin
(`inference/techniques/experts/grouped-experts`) loads it, built for the engine's device with the engine's tuning or the
default knobs. Each expert is one contiguous bundle in crit's experts:bundles layout (its gate/up and down matrices row
major as stored, their scales and per-row factors); a call names each expert's bundle through a slot table, so an expert
can sit in the plugin's own store, a residency cache's slots or a staging ring.

**The plan.** A call groups its routes by expert on the device (a one-block stable sort for up to 1,024 routes, a stable
counting sort beyond), runs every routed expert's gate/up rows, SwiGLU and down rows once for all of its routes, and
sums each token's routes in route order. No host synchronization: every grid is launched at its largest size and exits
on the device's item count, so a call at a fixed token count is captured in a CUDA graph. The fp4 and fp8 arithmetics'
calls of up to 1,024 routes plan and quantize their inputs in one launch (`plan.cuh`; `CRIT_MERGE=0`, the kernel core's
ablation switch, runs them apart).

**A route's bits never depend on the rows beside it.** A warp owns rows of one expert and every route of its item, and
each output is one chain of MMAs over k in ascending 64-element blocks whatever the item size, the chunk or the other
routes. Decode rows (items of 8 routes, operands read straight from global memory) and prompt chunks (items of 32
routes, 64 on request, operands staged in shared memory by cp.async) compute the same function bit for bit. W4A4 inputs
are quantized once per route (a pre-pass) for both.

**The gate** is the layout's (`Layout.activation`, the module's `ACTIVATIONS`): SiLU, or GELU in its tanh form. The
declared intermediate (W4A4) is defined for SiLU and refuses another gate.

What it is, when it helps, how to port it and what was measured: [TECHNIQUE.md](TECHNIQUE.md). This page is its use
in crit.

## The arithmetics

| Arithmetic | Takes | Multiplies |
| --- | --- | --- |
| `tensor` (the default) | Every format | BF16 tensor cores |
| `declared` | nvfp4 W4A4, int4 W4A8 | crit's integer block order (host-expert-arithmetic's host_int.h): exact int32 block dots (dp4a), the declared SwiGLU and quantizers. A route computed on the CPU tier has the device's bits |
| `fp4` | nvfp4 bundles with input scales, hidden and inter multiples of 128, the sm_120 family | W4A4 on the block-scaled FP4 tensor cores (mma.sync kind::mxf4nvf4 m16n8k64) |
| `fp8` | fp8:channel and fp8:block bundles, hidden and inter multiples of 128, 8.9 on | W8A8 on the E4M3 tensor cores (mma.sync e4m3 m16n8k32; kind::mxf8f6f4 with unit scales on the sm_120 family) |

`fp4` and `fp8` share one mainloop (`mma_experts.cu`). K is cut into k_parts(K) parts at fixed 128-k block boundaries (4
from 2,048 k, 2 from 512, else 1), each output is one chain of MMAs a part, and the parts' sums are added in part order
in FP32, so every structure of an arithmetic gives a route the same bits (another arithmetic than `tensor`'s).

- **`fp4`** quantizes every route's gate/up inputs once by crit's declared NVFP4 quantizer at its expert's input scale,
  and the gate/up epilogue quantizes the intermediate the same way at the down's input scale. A block holding a NaN or
  an infinity gets the format's NaN scale, so its route carries NaN.
- **`fp8`** quantizes inputs and intermediate by crit's declared group quantizer (each 128 values of a row in E4M3 at
  amax / 448, quantized-projections' `fp8_block.h` rule), and folds each 128-k block's sum into its part's by the
  activation's scale times the weight's (fp8:block's grid entry; fp8:channel's row scale multiplies the finished sum).

### The one-launch decode layer

An fp4 call of up to 32 routes in decode items (`LAYER_ROUTES`: a decode round's few tokens) runs its plan, operands,
gate/up and down rows as **one persistent launch** (`fp4_layer`, the kernel core's tasks): the device's resident blocks
take tasks in queue order, and a row tile issues its weights before it waits on its operands, so an expert's down rows
start while other experts' gate/up rows still run. The items, operands and rows are the three launches', bit for bit
(`CRIT_PERSISTENT=0`, the kernel core's switch, runs those).

### FP4 prompt items

| Structure | Items | How the weights reach the MMAs |
| --- | --- | --- |
| `fp4-prompt` | 32 or 64 routes | Each warp reads its rows from global memory into a ring of registers |
| `fp4-tile` | 64 routes (`Workspace(width=64, tile=True)`) | A block tile of WM x WN warps: the block's weight rows are staged with the item's routes a 128-k step at a time, by a cp.async ring or a producer warp (PRODUCER), so a fragment leaves global memory once a block and feeds WN warps |
| `fp4-wide` | 128 routes (`Workspace(width=128)`) | A block takes items one after another; the planner packs each item's operand rows one behind the other (`Items.first`), one thread's TMA copies stage a whole 256-k step, and the warps beside it give their registers to the computing ones (`setmaxnreg`) |

All give a route the same bits. `fp4-wide` takes hidden and inter multiples of 256 and bundles whose scales lie on 16
bytes (`wide_fits`). The grouped-experts plugin picks between them from the engine's sweep report on its device
(`prompt_items`). Persistent blocks fed by one copying thread, wide items and the register hand-over are techniques of
CUTLASS's warp-specialized GEMMs; the code is written here, and its sums
keep one order.

## Applicability

| | |
| --- | --- |
| Weight formats | bf16; fp8 E4M3 with one FP32 scale per row or per 128 x 128 block (gate's and up's block grids apart); nvfp4 (E2M1, E4M3 scale per 16, a 1 / global scale per row); int4 (two's complement, E4M3 scale per 16, optional 1 / global scale per row); mxfp4 (E2M1, E8M0 scale per 32: 2^(byte - 127), byte 0 is 2^-127 and byte 255 NaN); int4_zp (format 6: INT4 with a zero point a group, AWQ and GPTQ in crit's rows as decode-gemv's repack_awq / repack_gptq write them: unsigned codes, FP16 scales in *_scale and uint8 zero points in *_inverse, [rows][K / group] each, the group a 12th layout integer, a multiple of 16 dividing hidden and inter; a value (code - zero) * scale does not fit BF16, so it enters as two BF16 parts, hi + lo exactly, each MMA run twice on them) |
| Activations | BF16 (W4A16 / W8A16 / W16A16); nvfp4 W4A4: inputs and the intermediate quantized per route by crit's declared NVFP4 quantizer at each expert's input scales |
| GPUs | NVIDIA sm_80 and newer (mma.sync m16n8k16 BF16, no architecture-specific instruction; E4M3 conversion in hardware from sm_89) |
| Shapes | hidden and inter multiples of 64; any token count up to 65,535 items a call, any top-k, up to 65,535 experts (MAX_EXPERTS) |
| Numerics | weights decoded exactly to BF16 (every format's code times its block scale is exact in BF16; int4_zp's as two BF16 parts); FP32 MMA sums; per-row factors on the FP32 sums; fp8 block scales fmaf'd per 128-k block; crit's declared SwiGLU (IEEE operations only); the intermediate rounded to BF16 (or quantized, W4A4); the combine sum = fmaf(weight, row, sum) in route order |
| Determinism | the same bits on a repeat, alone or batched, in 8-, 32- and 64-route items, through either plan, and on graph replay (tests); the declared arithmetic equal to an exact oracle of host_int's order (tests) |
| Accuracy | within 5e-3 of the largest output of an FP64 block over the same decoded weights (3e-2 for W4A4) in every format (tests, RTX 5090) |
| Measured speed | see below |

## Interface

```python
from crit_kernels.build import load      # a plugin: crit_plugins.kernels.load_kernel("grouped-experts", folder=...)
gx = load("grouped-experts")
ws = gx.Workspace(tokens, top, experts, hidden, inter, device)     # the buffers of one call shape, made once
# rows=f: its row buffers come from f(name, count, width, dtype), for a caller whose shapes share them
out = gx.forward(x, ids, weights, store, slots, layout, ws, a4)    # [tokens][hidden] FP32
y = gx.route_outputs(x, ids, store, slots, layout, ws, a4)        # unweighted rows [tokens * top][hidden]
y = gx.route_outputs(x, ids, store, slots, layout, ws, arithmetic="declared")   # nvfp4 W4A4 / int4 W4A8, CPU-exact
out = gx.combine(y, ids, weights, slots, experts)                  # route order; negative slots skipped
out = gx.combine(y, ids, weights, slots, experts, add=(rows, gate, "sigmoid"))   # + sigmoid(gate) * rows, one launch
values, scales = gx.quantize_e2m1x2(x, global_scale)               # crit's declared NVFP4 quantizer
```

`Workspace(half=True)` keeps the routes' rows y in BF16, each value rounded once, for arithmetics `fp4` and `fp8`: half
the bytes the down pass writes and `combine` reads.

`layout` is `[format, bundle bytes, gate_up, gate_up_scale, gate_up_inverse, down, down_scale, down_inverse, input,
hidden, inter]` (byte offsets, -1 absent; formats 0 bf16, 1 fp8 channel, 2 fp8 block, 3 nvfp4, 4 int4, 5 mxfp4, 6
int4_zp with its group as a 12th integer), as
crit's `bundles.kernel_layout` gives it. x is BF16 [tokens][hidden], ids int64 or int32 [tokens][top], weights FP32,
store uint8 [slots][bundle bytes] (16-byte aligned), slots int32 [experts] or None (expert e in slot e). A route whose
id is out of range or whose slot is negative is skipped (its rows of y keep what they held). combine's `add=(rows,
gate, activation)` finishes each token's sum in its own launch with the kernel core's gated add (sum + activation(gate)
x rows in FP32, the product rounded before the sum: fused-norms' gated_add's bits; activation `none` or `sigmoid`
(`COMBINE_ADDS`), gate None for the plain sum), its out in rows' dtype: a MoE block's shared expert joined to the
routed rows with no launch of its own.

## Structures and knobs

One structure per item width, each keyed by the format, W4A4 or not, the pass (gate/up or down), hidden and inter, and
the call's token count (defaults in parentheses):

| Structure | Items | Tuned at (tokens) | WARPS | TILES | DEPTH | CHUNK | READ / FETCH |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `decode` | 8 routes, operands from global memory | 1, 2, 4, 8, 32 | 2, 4, 8 (4) | 1, 2, 4 (1) | 0-4, 6, 8 (0) | | 0, 1, 2 (0) |
| `prompt` | 32 routes, operands staged by cp.async | 256, 1,024, 4,096 | 2, 4, 8 (4) | 1, 2, 4 (2) | 0-4 (0) | 64, 128, 256 (256) | |
| `prompt-wide` | 64 routes (`Workspace(width=64)`) | 1,024, 4,096 | 2, 4, 8 (4) | 1, 2, 4 (1) | 0-4 (0) | 64, 128 (128) | |
| `fp4-decode` | 8 routes, FP4 MMA, operands from global memory | 1, 2, 4, 8, 32 | 2, 4, 8 (4) | 1, 2, 4 (1; gate/up 2) | 1-4, 6 (3) | | FETCH 0, 1 (1 at one token, else 0) |
| `fp4-prompt` | 32 or 64 routes, FP4 MMA, staged by cp.async | 256, 1,024, 4,096 | 2, 4, 8 (4) | 1, 2, 4 (2) | 1-4 (2) | 128, 256, 512 (256) | |
| `fp4-tile` | 64 routes a call asks it for (tile), FP4 MMA, weights and routes staged a step at a time, by a block ring or a producer warp (WM, WN, STAGES, PRODUCER below) | 2,048, 4,096, 8,192 | | 2, 4 (2) | | | |
| `fp4-wide` | 128 routes a call asks it for (`Workspace(width=128)`), FP4 MMA, W4A4 at the experts' input scales, operands packed by item and loaded by the TMA (WM, WN, STAGES, BLOCKS below) | 1,024, 2,048, 4,096 | | 2, 4 (2) | | | |
| `fp8-decode` | 8 routes, E4M3 MMA, operands from global memory | 1, 2, 4, 8, 32 | 2, 4, 8 (4) | 1, 2, 4 (1) | 1-4, 6 (4) | | FETCH 0, 1 (1 at one token, else 0) |
| `fp8-prompt` | 32 or 64 routes, E4M3 MMA, staged by cp.async | 256, 1,024, 4,096 | 2, 4, 8 (8) | 1, 2, 4 (4) | 1-4 (1) | 128, 256, 512 (128) | |
| `declared` | the integer block order | | | | | | |
| `plan-combine` | grouping and the route-order sum | | | | | | |

| Knob | Sets |
| --- | --- |
| WARPS | Warps a block (fp4-decode, fp8-decode: WARPS / k_parts(K) row-tile groups, at least one, of k_parts(K) warps each, so a pass of 2,048 k at WARPS 2 runs 4 warps a block) |
| TILES | MMA row tiles a warp owns (gate/up 8 inter rows each, down 16 output rows), sharing each B fragment (fp4 gate/up at least 2). In fp4-tile 0 is 2 for gate/up and 4 for down |
| DEPTH | 64-k blocks of weights in flight a warp (0 is the format's own depth, 2 to 6; fp4: 128-k steps, fp8: 64-k steps) |
| CHUNK | k values of the inputs staged a pass (two halves of shared memory) |
| READ | How a decode warp asks for its weights: 1 a 64-k block at a time, 2 128 bytes of a row at a time, 0 the launch's choice (2 for a pass of 256 k values or more) |
| FETCH | fp4-decode, fp8-decode: 0, a lane loads 16 bytes of a step's row and a quad transpose gives it its fragment words; 1, it loads its four fragment words directly (faster at one token, level or slower from 2) |
| WM, WN | fp4-tile: warps along the block's matrix rows (1, 2, 4; 4) and along the item's routes (1, 2, 4; 2). fp4-wide: 4 and 4 |
| STAGES | fp4-tile: 128-k steps in its ring (2, 3, 4; 3). fp4-wide: 256-k steps ahead (2) |
| PRODUCER | fp4-tile: 1 the block's cp.async ring, 2 a warp that issues a block's copies up to STAGES steps ahead (the codes as TMA boxes, the scales and routes by cp.async, an mbarrier a slot), 0 (the default) 2 for gate/up and 1 for down |
| BLOCKS | fp4-wide: blocks a multiprocessor (1) |

No knob changes a route's MMA chain or any other operation (no order knob), so every configuration gives the same bits;
the sweep keeps one only when every route equals the untuned build's. `declared` and `plan-combine` have no knobs. Which
width a call takes stays the caller's (`width_for`: 32 from 8 routes an expert, else 8; or `Workspace(width=...,
tile=...)`).

## Build, test, tune

```sh
crit kernels build grouped-experts                                # this GPU, default knobs (or --tuning FILE)
python -m pytest kernels/techniques/experts/grouped-experts/tests -q         # every format against the FP64 block, invariance
crit kernels sweep grouped-experts --model CHECKPOINT --out TUNING_DIR [--structure decode]
```

Run the tests on the target first: every format against the FP64 block, bitwise invariance, slot tables, capture, the
quantizer and a build with other knobs. The sweep's benches (`bench.py`) take the experts' format, hidden, inter,
count and top-k from the checkpoint and time each pass on a store of random bundles of that format (at most 2 GB of
them), the routes planned by the untuned build. A sweep build compiles only the structure it tunes.

## Measured speed

RTX 5090 (sm_120), default knobs (torch 2.14.1, CUDA 13.1), every expert in device memory. Decode: a CUDA graph of 48
layer calls, each with its own uniform random routes over one store of every expert (so a layer's experts are mostly not
in L2), time per layer call and the weight bytes it moves. Prompt: one call of a chunk.

| Experts | Decode 1 / 2 / 4 / 8 tokens (us, weight GB/s) | Prompt 2,048 / 8,192 tokens (ms, TFLOPS) |
| --- | --- | --- |
| nvfp4 W4A16, 512 x top 10, 2560 x 640 | 30.4 (916) / 48.9 (1136) / 84.9 (1310) / 152.3 (1460) | 3.84 (52.4) / 10.25 (78.6) |
| nvfp4 W4A4, same | 33.9 (820) / 52.8 (1052) / 90.1 (1234) / 159.6 (1394) | 4.17 (48.3) / 10.60 (75.9) |
| mxfp4, same | 27.8 / 44.7 / 78.1 / 140.2 | |
| int4, same | 30.5 / 48.7 / 84.8 / 152.0 | |
| fp8 channel, 113 x top 8, 4096 x 1536 | 109.1 (1386) / 189.6 / 340.7 / 589.7 | 6.42 (96.3) / 22.16 (111.6) |
| fp8 128 x 128 block, same | 106.7 (1416) / 184.0 / 334.2 / 581.0 | 7.67 (80.6) / 23.97 (103.2) |
| bf16, 128 x top 8, same shape | 196.4 (1538) / 369.8 (1585) / 668.2 (1642) / 1183.2 (1658) | 6.58 (94.0) / 22.91 (108.0) |

(The FP8 store holds 113 experts in the bench's 2 GB, so calls of 2 tokens and more reuse some and their GB/s is not
given.)

What bounds a decode pass is the bytes a weight request brings: 32 bytes of a row a request move the weights at 0.6 to
0.9 TB/s, 64 at 1.25 to 1.4 and 128 (READ 2) at 1.4 to 1.7. 192 and 256 bytes are no faster, and neither are more blocks
in flight (DEPTH), a prefetch instruction or copies ahead through shared memory.

**The one-launch layer** (Qwen4-35B-A3B's experts: 256 x top 8 at 2048 x 512, a decode round of 3 rows): a captured
round takes 5,359 us against 5,635 with the three launches. The weights stream at about 1.1 TB/s of the card's 1.7, so a
faster row tile is where more would come from.

**The `fp4` and `fp8` arithmetics** in decode (a layer, gate/up and down, CUDA graph replays after a 256 MB L2 flush,
us; 128 x top 8 at 2048 x 768 and 64 x top 8 at 4096 x 1536):

| Shape, tokens | BF16 path, nvfp4 W4A4 | `fp4` | BF16 path, fp8 W8A16 | `fp8` |
| --- | --- | --- | --- | --- |
| 2048 x 768, 1 | 33.6 | 33.9 | 39.7 | 48.4 |
| 2048 x 768, 16 | 189.0 | 195.7 | 292.2 | 302.5 |
| 4096 x 1536, 1 | 84.1 | 97.5 | 113.8 | 147.2 |
| 4096 x 1536, 16 | 455.8 | 449.1 | 708.9 | 814.3 |

FP4 prompts run at 1.8-2.0x the BF16 path's speed.

**FP4 prompt layers** (`fp4-tile`, a CUDA graph replay after a 256 MB L2 flush, median; a layer is `route_outputs`: the
plan, the quantizers and both passes) beside FlashInfer 0.7.3's NVFP4 fused MoE (`cutlass_fused_moe`, W4A4 on its
CUTLASS grouped GEMMs; another order, so not these bits):

| Experts, tokens | Layer, us | FlashInfer fused MoE, us |
| --- | --- | --- |
| 512 x top 10, 2560 x 640, 512 | 1,121.0 | 1,098.4 |
| same, 2,048 | 1,317.4 | 1,329.8 |
| same, 8,192 | 3,161.7 | 2,715.2 |
| 128 x top 8, 2048 x 768, 512 | 346.5 | 299.7 |
| same, 2,048 | 741.1 | 440.5 |
| same, 8,192 | 2,217.6 | 1,425.7 |

On decode layers of 1 to 64 tokens crit is 1.03-1.52x faster than it (the 512-expert layer at 1 token 43.7 us against
66.2). `fp4-wide` beside `fp4-tile` (2,048 x 512, 256 experts, top 8, us a layer over both passes, routes spread
evenly):

| Tokens | `fp4-tile` (tuned) | `fp4-wide` |
| --- | --- | --- |
| 512 | 384 | 426 |
| 2,048 | 579 | 522 |
| 4,096 | 915 | 662 |

**What did not make `fp4-tile` faster**: a producer warp for the down pass (0.83-1.16x the ring's time at its best), the
producer issuing the codes by cp.async too (1.0-1.7x slower than the ring), STAGES 4 (0.94-1.01x of 3), WN 4
(0.97-1.03x) and TILES 4 for gate/up (0.79-0.92x). Large prompts are bound by the consumers.

## Against the library

`decode`, `prompt` and `prompt-wide` name their yardstick in `kernel.json`, which the sweep times on the same shapes
(`library_us`, `vs_library` = library time / tuned time, above 1 the kernel is faster): FlashInfer's grouped GEMM
(`flashinfer.grouped_mm.grouped_mm_bf16`, its cuDNN MoE backend, faster here than `torch.nn.functional.grouped_mm`)
on the pass's weights widened to BF16 once, the routes' inputs gathered in expert order and, for gate/up, the SwiGLU
in torch, the outputs left in expert order. No library takes every stored format against BF16 inputs one pass at a
time (FlashInfer's fused MoE runners run whole layers, most with quantized activations), so for a 4-bit format the
library reads four times the weight bytes. `declared` and `plan-combine` are not tuned and have no yardstick.

RTX 5090, torch 2.14.1, FlashInfer 0.7.3, a sweep on the nvfp4 W4A16 experts of a 512-expert, top-10 model (hidden
2,560, inter 640), random bundles, one pass a call, tuned kernel against library (us, vs_library):

| Structure | Pass | Tokens: tuned / library (vs_library) |
| --- | --- | --- |
| `decode` | gate/up | 1: 25.2 / 60.7 (2.4), 2: 45.1 / 91.5 (2.0), 4: 100.4 / 171.4 (1.7), 8: 180.2 / 325.0 (1.8), 32: 538.0 / 1,032.6 (1.9) |
| `decode` | down | 1: 12.3 / 50.1 (4.1), 2: 16.4 / 50.5 (3.1), 4: 30.7 / 159.1 (5.2), 8: 55.3 / 165.2 (3.0), 32: 155.6 / 542.9 (3.5) |
| `prompt` | gate/up | 256: 1,291.6 / 2,265.8 (1.8), 1,024: 1,390.0 / 5,355.8 (3.9), 4,096: 2,544.7 / 11,053.7 (4.3) |
| `prompt` | down | 256: 358.4 / 1,033.6 (2.9), 1,024: 466.4 / 1,123.7 (2.4), 4,096: 1,308.1 / 1,692.6 (1.3) |
| `prompt-wide` | gate/up | 1,024: 1,396.8 / 5,339.5 (3.8), 4,096: 2,391.0 / 11,073.1 (4.6) |
| `prompt-wide` | down | 1,024: 518.2 / 1,174.3 (2.3), 4,096: 1,206.3 / 1,699.0 (1.4) |

The margin is mostly bytes: the kernel decodes 4-bit weights in registers where the library streams them widened. The
down pass at 4,096 tokens, the most compute-bound case, is where the library comes closest (1.3x).
