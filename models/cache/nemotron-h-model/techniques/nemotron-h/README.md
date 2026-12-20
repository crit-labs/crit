# nemotron-h

Nemotron-H's own model techniques, composed only by [nemotron-h-model](../../README.md)'s layout. Each is described in
full in [code/nemotron_h.py](code/nemotron_h.py)'s docstring.

| Technique | Kind | What it does |
| --- | --- | --- |
| `nemotron-h` | residual | Each layer's norm, its one block, its output added to the stream, and a final norm (norm_f). Its draft layer is one attention sublayer then one experts sublayer, fed eh_proj of the normed embedding and feature |
| `mamba2` | block | Mamba-2's mixer: in_proj to the gate, the convolved x, B, C and dt; the causal depthwise convolution through the recurrence slot's windows; the state-space scan as the slot's linear rule plus D x; the gated group RMSNorm; out_proj |
| `nope-attention` | block | Grouped-query softmax attention without rotary positions |
| `latent-moe` | block | Sigmoid routing with a correction bias, the ungated relu^2 experts in a latent width (the hidden width where the checkpoint stores no latent projections) through the experts slot, plus the shared relu^2 MLP |
| `none` | block | The part a layer kind does not have; never run |

The reference is transformers' NemotronH (`models/nemotron_h/modeling_nemotron_h.py`). Tested as whole engines by the
plugin's [tests](../../tests/test_device.py); its `reads` in [entry.json](entry.json) are checked against its code by
tests/test_technique_reads.py.
