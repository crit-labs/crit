# image-rows

An image's patches through the checkpoint's patch encoder, pooled and projected into rows of the token stream at the
image's placeholders.

## How it works

An input block: a layout names it under `images`, and the models core then takes a request's images (it provides
Core's `inputs:images`, so crit serve carries `image_url` parts to it). It has two halves.

**On the host, as the request arrives** (`prepare`, [code/pixels.py](code/pixels.py)): each image is decoded to RGB
bytes, resized as the checkpoint's processor config says (its aspect ratio kept, at most `max_soft_tokens` rows,
each side a whole number of pooled patches; torch's antialiased interpolation of the bytes themselves), rescaled and
normalised by the same config, and cut into patches with each patch's place (x, y). The image's placeholder token in
the prompt becomes the begin token, one placeholder a row the image takes, and the end token. Nothing here is a
family's constant: the patch size, the most rows, the filter, the rescale factor and the normalisation are the
processor config's (`preprocessor_config.json`, else `processor_config.json`'s `image_processor`).

Images are decoded by Pillow where it is installed (every format it reads). Without it a PNG of 8 bits a channel
without interlacing is decoded by the format's own rules (zlib and the five row filters), and any other image is
refused with that reason, so an engine serves PNG images with no dependency beyond torch.

**On the device, as the prompt's first chunk runs** (`rows`): with p a patch's pixels in [0, 1] and (x, y) its place

    h = W_in (2 p - 1) + X[x] + Y[y]                        a learned table a coordinate
    a layer:  h += norm(attention(norm(h)));  h += norm(mlp(norm(h)))        four RMSNorms a layer
    attention:  q, k = rope(norm(W_q h)), rope(norm(W_k h)) a head; v = rms(W_v h); softmax(q k^T) v; W_o
                rope turns the first half of a head by x and the second by y (one frequency table); every patch
                attends every patch
    mlp:  W_down (act(W_gate h) * W_up h)
    pooled = mean over each kernel x kernel square of patches, times sqrt(width)
    rows = W_out rms((pooled - bias) * scale)               bias and scale where the checkpoint stores them

Each projection clamps its input and its output to the bounds the checkpoint stores beside it, where it stores any.
The rows replace the embedding rows of the image's placeholders after the family's embedding scale, and the decoder
reads them as it reads any prompt row.

Every image is computed alone, its real patches only (no padding to a batch), in FP32 whatever the checkpoint
stores: an image's rows are the same whatever else the engine serves, and the block states its prompt rows `exact`.
Its weights are planned with the model's other tensors (FP32: four bytes a stored value).

A prompt with images is neither answered from the prompt cache nor kept in it (the placeholders say nothing of the
image), and runs as plain prompt chunks: no captured prompt graph and no layer-by-layer pass.

## What it reads

Config, inside the config entry the spec's `section` names (`vision_config`): `num_hidden_layers`,
`num_attention_heads`, `num_key_value_heads`, `head_dim`, `rms_norm_eps`, `hidden_activation` (tanh-GELU, GELU or
SiLU), `pooling_kernel_size` and `rope_parameters.rope_theta`. At the config's root the three token ids (the spec's
`tokens` renames them): `image_token_id`, `boi_token_id`, `eoi_token_id`; a checkpoint without begin or end tokens
names a key its config leaves null.

Spec: `tower` (`vision_tower.`) and `projector` (`embed_vision.`), the tensors' prefixes beside the decoder (under a
leading part of the decoder's prefix). The models core reads the spec's `requires` ({config key: value}): the images
are served only where the decoder's config holds those values (a family whose larger checkpoints let an image's rows
attend each other both ways in the decoder, which no block here computes, names that key).

A checkpoint that stores no encoder, has no config entry of it, or has no processor config beside it takes no
images: the model then states `images: false`, Core declares no `chat-images-v1` for it, and the model's facts give
the reason (`images_refused`).

## Limits

- One encoder design: linear patch embedding with a learned table a coordinate, layers of four RMSNorms with 2D
  rotary attention, mean pooling, an RMS norm and one projection. An encoder built otherwise (a convolutional patch
  embedding with learned absolute positions, LayerNorm with biases, a pixel-shuffle or MLP projector, images cut
  into several crops) is another input block, written like this one and registered under `INPUTS`.
- Images only: no video frames and no audio.
- The decoder reads the rows causally. A checkpoint whose config asks for attention both ways among an image's rows
  is not served images (`requires` above).
- The encoder runs eagerly in torch on the engine's device, outside Core's step arena, an image at a time; its
  attention holds heads x patches x patches FP32 values while it runs.

## Tests

[tests/test_image_rows.py](tests/test_image_rows.py): the PNG decoder under every row filter and colour type
(against Pillow where it is installed), the fitted sizes, and the encoder's rows against the formulas above written
out a patch and a head at a time in FP64, over a random checkpoint with and without the stored bounds, bias and
scale, under the default names and a layout's own. Against transformers (the patches bit for bit against its image
processor, the rows against its image features, and the whole engine in two checkpoint layouts): the tests of the
model plugins whose layouts compose it ([models/cache](../../../cache/README.md)).
