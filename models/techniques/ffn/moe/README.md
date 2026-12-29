# moe

A mixture of experts over the router and experts slots (any experts plugin, expert-offload included), a shared expert and its gate; parallel-moe: a dense MLP and the experts side by side.

## How it works

Two blocks. `moe` routes each token to its experts and adds the shared expert where the checkpoint stores one:

    routes  = the router slot's choice over gate(h)       by the config's rule: softmax or sigmoid scores, groups, a
                                                          correction bias, renormalized or scaled weights
    routed  = experts(h, routes)                          the experts slot's, wherever its plugin holds them
    out     = routed + sigmoid(shared_expert_gate(h)) * shared_expert(h)       ungated where no gate is stored

Experts of a latent width (the layout's `expert_hidden`) read `pre_expert_proj(h)` and their weighted sum returns
through `post_expert_proj`, where the layer stores the two. The router and the shared expert read `h` itself.

The router plugin's options must state the config's rule: the block refuses one that does not. `parallel-moe` runs a
dense gated MLP and a mixture of experts side by side, each normed, and sums them:

    dense   = norm_1(mlp(h))                              h: the layer's normed input, as any FFN's
    r       = the residual the layer adds into            (Context.residual: a sandwich residual gives it)
    routes  = top-k of softmax(proj(rms_norm(r) * scale / sqrt(hidden))), renormalized by the router slot,
              each weight times its expert's scale
    routed  = norm_3(experts(norm_2(r), routes))
    out     = dense + routed

`parallel-moe` sits at its layer's prefix: the MLP under `mlp.`, the router's `proj`, `scale` and `per_expert_scale`
under `router.`, the experts fused under `experts.`, the three norms `post_feedforward_layernorm_1`,
`pre_feedforward_layernorm_2` and `post_feedforward_layernorm_2` (the spec's `dense`, `router`, `experts` and
`norms` rename them). The MLP's and the experts' gate is the model's activation.

## Launches

What a MoE block with a shared expert (`MoE`) launches, its calls joined by [the step
program](../../../../docs/PLUGINS.md#the-step-program):

| Launch | What |
| --- | --- |
| router product | the router's rows in the hidden dtype |
| route | `router.select` reads those rows as they are and rounds the weights to the hidden dtype in its launch (a router plugin with `typed`); else torch's three casts around it, the same bits |
| the experts | the experts slot's launches (plan, inputs, the grouped products, combine) |
| the shared expert | its gate/up product, its gated product (in the form the down product reads) and the down product |
| the gate | the gate's product; its logits go to the sum as they are |
| the sum | `norms.gated_add` with activation `sigmoid`: `routed + sigmoid(logits) * shared` in FP32, rounded once, torch's bits. No launch of its own where one experts call takes the step's rows and the experts plugin adds them in its combine (`gated_add` of `experts:fused`), nor in a decode step of a streams residual on fused-norms, whose `stream_add_norm` combines the experts' routes itself |

An experts:phases plugin or an expert cache takes a step of decode rows and a prompt chunk in two calls, whose rows the
shared expert's join after both.

In a decode step the shared expert and its gate run as a [branch](../../../../docs/PLUGINS.md#branches) (`ctx.beside`):
on a second stream from the layer's input on, beside the router, the route and the experts, joined before the sum. The
same launches on the same inputs, so the same bits; on Qwen4-35B-A3B this branch and gated-delta's take 2.5 to 7 % off a
decode round. Prompt steps, and models whose projections or norms plugin lacks the lanes facts, run them in line.

## Use it

A layout names it as a mixer, an FFN or a `before` block (`moe, parallel-moe`); the model plugin mounts [code/moe.py](code/moe.py) as its source `moe`, beside the sources it imports (swiglu). What it reads is in [entry.json](entry.json) (`reads`): the tensors after the block's prefix and the config keys, as its code names them.
