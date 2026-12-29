# glm5next

GLM-5.3-Flash's own model techniques, composed only by [glm5-next-model](../../README.md)'s layout. Each is described
in full in [code/glm5next.py](code/glm5next.py)'s docstring.

| Technique | Kind | What it does |
| --- | --- | --- |
| `kimi-delta` | block | KDA: q, k, v through causal depthwise convolutions, a lower-bounded decay a key channel, beta, the delta rule over the recurrence slot with L2-normed queries and keys, a sigmoid-gated per-head RMSNorm |
| `glm5-latent-attention` | block | Latent attention without positions run as multi-query attention over the cached latent (absorbed queries), over the pools of four positions its indexer picks (indexed attention at blocks of four, each block's key the gated-softmax pooled key) |

Tested as whole engines by the plugin's [tests](../../tests/test_device.py).
