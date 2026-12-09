# moe

A mixture of experts over the router and experts slots (any experts plugin, expert-offload included), a shared expert and its gate; parallel-moe: a dense MLP and the experts side by side.

## How it works

A dense gated MLP and a mixture of experts side by side, each normed, summed:

    dense   = norm_1(mlp(h))                              h: the layer's normed input, as any FFN's
    r       = the residual the layer adds into            (Context.residual: a sandwich residual gives it)
    routes  = top-k of softmax(proj(rms_norm(r) * scale / sqrt(hidden))), renormalized by the router slot,
              each weight times its expert's scale
    routed  = norm_3(experts(norm_2(r), routes))
    out     = dense + routed

The block sits at its layer's prefix: the MLP under `mlp.`, the router's `proj`, `scale` and `per_expert_scale`
under `router.`, the experts fused under `experts.`, the three norms `post_feedforward_layernorm_1`,
`pre_feedforward_layernorm_2` and `post_feedforward_layernorm_2` (the spec's `dense`, `router`, `experts` and
`norms` rename them). The MLP's and the experts' gate is the model's activation.

## Launches

A MoE block with a shared expert (`MoE`) launches no torch operation between its products:

| Launch | What |
| --- | --- |
| router product | the router's rows in the hidden dtype |
| route | `router.select` reads those rows as they are and rounds the weights to the hidden dtype in its launch (a router plugin with `typed`); else torch's three casts around it, the same bits |
| the experts | the experts slot's launches (plan, inputs, the grouped products, combine) |
| the shared expert | its gate/up product, its gated product (in the form the down product reads) and the down product |
| the gate | the gate's product; its logits go to the sum as they are |
| the sum | handed to the norm after the block where the call that adds the block's rows to the residual takes an experts block's routes (`Context.takes_routes`: a streams residual's `stream_add_norm` on fused-norms) and the experts plugin hands them over (`fuses(slot, "routes")`, a decode call): the experts return their routes uncombined (`crit_plugins.fused`'s `Routes`) and the norm makes the row in its own launch, the combine's and gated add's bits, so the combine runs no launch. Else in the experts' combine where the experts plugin takes the `gated_add` epilogue (experts:fused, model-template's `Context.experts_fuse`) and the step's rows go to it in one call (an experts:phases plugin's decode rounds and whole prompt steps included; a step of decode rows and a prompt chunk is two calls): no launch of its own, the same bits. Else `norms.gated_add` with activation `sigmoid`: `routed + sigmoid(logits) * shared` in FP32, rounded once, torch's bits (the kernel's sigmoid there is the CUDA math library's exp and an IEEE division, torch's own on every one of the 65,536 BF16 values, where a sigmoid on Triton's exp differs at 1,321). Without the fused form: torch's widening, sigmoid, product, sum and rounding, the same bits in six launches |

In a decode step the shared expert and its gate run as a branch (model-template's `Context.beside`,
[branches](../../../../docs/PLUGINS.md#branches)): on a second stream from the layer's input on, beside the router,
the route and the experts, joined before the sum. The same launches on the same inputs, so the same bits; on
Qwen4-35B-A3B this branch and gated-delta's take 2.5 to 7 % off a decode round. Prompt steps, and models whose projections or norms plugin lacks the
lanes facts, run them in line.

## Use it

A layout names it as a mixer, an FFN or a `before` block (`moe, parallel-moe`); the model plugin mounts [code/moe.py](code/moe.py) as its source `moe`, beside the sources it imports (swiglu). What it reads is in [entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
