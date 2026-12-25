# entropy-canvas

A canvas of output tokens denoised together over several passes, accepted by an entropy bound and conditioned on the
pass before.

## How it works

A canvas rule: a layout names it under `canvas`, and the models core then decodes a request a canvas at a time
([canvas.py](../../../core/model-template/code/canvas.py)). A canvas of L tokens stands after the prompt and every
finished canvas, which the decoder read token after token into its KV pools. Its own tokens all see each other and the
whole sequence before them (`attention:span`), and it leaves the pools as they are.

It starts as L tokens drawn uniformly from the vocabulary. Pass k of N runs it through the decoder and reads every
position's logits l:

    T      = t_min + (t_max - t_min) (N - k + 1) / N
    p      = softmax(l / T)                      in FP32; H its entropy, best its most likely token
    drawn  ~ p                                   by the request's sampler: its temperature multiplies T
    keep   = the positions of lowest H, while the entropies before a position sum to at most entropy_bound
    next   = drawn where kept, else a fresh uniform token

The canvas settles once `best` is that of the `stability_threshold` passes before and the mean of H is below
`confidence_threshold`, or at pass N. Its output is `best`, which the next canvas then finds in the sequence.

The next pass is conditioned on this one: with E the embedding rows as the decoder reads them,

    s = p E                                      the expected embedding row of each position (zero before the first pass)
    x = rms(E[next] + W_down (act(W_gate n) * W_up n)),   n = pre_norm(s)

are the rows the decoder reads, `rms` a norm without a weight.

`s` leaves out the tokens whose probability is below 2^-24 of the most likely one's at every position. DiffusionGemma's
passes keep up to 33,000 of its 262,144 tokens, about 10,000 on average, and drop less than 2e-4 of any position's
law. A canvas that settles makes no `s`.

The law, its entropy and the conditioning keep the logits in FP32. The reference rounds the logits it conditions on to
the embeddings' type first, half a unit at a logit of 75 in BF16; the engine does not.

Every draw is Core's (`crit_core.draws`), keyed by the request's seed, the output position and the pass (the noise
under a purpose of its own), so a request's canvases are the same whatever canvases share its steps, and a greedy
request (temperature 0: `drawn` is `best`) still starts from its seed's noise. `top_k`, `top_p` and `min_p` cut the
law `drawn` comes from, and leave H, `best` and the conditioning alone.

## Use it

    "canvas": {"block": "entropy-canvas", "prefix": "self_conditioning.", "length": "canvas_length"}

`prefix` is the conditioning's tensors beside the decoder's layers and `length` the config key of L. The rest is the
checkpoint's generation_config.json: `max_denoising_steps` (N), `t_min`, `t_max`, `stability_threshold`,
`confidence_threshold` and `sampler_config.entropy_bound`, with the reference's defaults (48, 0.4, 0.8, 1, 0.005 and
0.1) where it is silent. The model plugin mounts [code/entropy_canvas.py](code/entropy_canvas.py) as its source
`entropy_canvas`, beside [swiglu](../../ffn/swiglu/README.md), whose gated MLP the conditioning is. What it reads is in
[entry.json](entry.json) (`reads`).

It states its decode rows `row-exact`: its sums run over one canvas a call, always L rows.

A pass runs on the device alone, from buffers staged before it to buffers read after it, so the models core replays it
from one captured graph. The head is read once a pass, for the whole canvas; crit's kernel token-sampling (`laws`)
reads the laws, and a torch form of the same serves where it is not here. The expected embeddings are made after the
graph, from as many rows of the table as its laws need. The next pass is staged while this one runs, but for them.
