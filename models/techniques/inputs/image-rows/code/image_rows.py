"""An image's patches through the checkpoint's patch encoder, pooled and projected into rows of the token stream.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `image_rows` and
composes the input block image-rows a layout names under `images` (README.md)."""
from crit_plugins.arithmetic import ALONE, kept

from ..template.blocks import _tensor
from .pixels import prepared, processor_config

TOKENS = {"image": "image_token_id", "begin": "boi_token_id", "end": "eoi_token_id"}
PATCHES = "patch_embedder.input_proj.weight"   # the tensor a checkpoint that carries the encoder stores
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")


def _activation(torch, name):
    """The gate of the encoder's MLPs as the config names it."""
    functional = torch.nn.functional
    if name in ("gelu_pytorch_tanh", "gelu_tanh"):
        return lambda x: functional.gelu(x, approximate="tanh")
    if name == "gelu":
        return functional.gelu
    if name in ("silu", "swish"):
        return functional.silu
    raise ValueError(f"model-template: the image encoder's MLPs are gated by {name}; gelu_pytorch_tanh, gelu and silu "
                     "are computed")


class ImageRows:
    """The rows an image takes in the prompt (the layout's `images` block): made once a model, where the checkpoint
    carries the encoder (serves()).

    prepare(ids, images, cancelled), on the caller's thread and the host: each image decoded, resized and cut into
    patches as the checkpoint's processor config says (pixels.py), and the image's placeholder token in the prompt
    replaced by the begin token, one placeholder a row the image takes, and the end token. rows(image), on the
    model's device as the prompt's first chunk runs: with p a patch's pixels in [0, 1] and (x, y) its place

        h = W_in (2 p - 1) + X[x] + Y[y]                        a learned table a coordinate
        a layer:  h += norm(attention(norm(h)));  h += norm(mlp(norm(h)))        four RMSNorms a layer
        attention:  q, k = rope(norm(W_q h)), rope(norm(W_k h)) a head; v = rms(W_v h); softmax(q k^T) v; W_o
                    rope turns the first half of a head by x and the second by y (one frequency table, every
                    patch attends every patch)
        mlp:  W_down (act(W_gate h) * W_up h)
        pooled = mean over each kernel x kernel square of patches, times sqrt(width)
        rows = W_out rms((pooled - bias) * scale)               bias and scale where the checkpoint stores them

    Each projection clamps its input and its output to the bounds the checkpoint stores beside it, where it stores
    any. Every image is computed alone, its real patches only, in FP32 whatever the checkpoint stores: an image's
    rows are the same whatever else the engine serves.

    Config, inside the config entry the spec's `section` names (vision_config): num_hidden_layers,
    num_attention_heads, num_key_value_heads, head_dim, rms_norm_eps, hidden_activation, pooling_kernel_size and
    rope_parameters.rope_theta; at the config's root the three token ids (the spec's `tokens` renames them:
    image_token_id, boi_token_id, eoi_token_id; a checkpoint without begin or end tokens sets theirs to null there).
    Spec: tower (vision_tower.) and projector (embed_vision.), the tensors' prefixes beside the decoder."""

    @classmethod
    def base(cls, model, spec):
        """The prefix the encoder's tensors lie under (a leading part of the decoder's: they lie beside it), or None
        where the checkpoint stores none."""
        tower = spec.get("tower", "vision_tower.")
        parts = [part for part in model.prefix.split(".") if part]
        for count in range(len(parts), -1, -1):
            base = "".join(part + "." for part in parts[:count])
            if base + tower + PATCHES in model.ck:
                return base
        return None

    @classmethod
    def serves(cls, model, spec):
        """None where this checkpoint takes images, else why not: no encoder among its tensors, no config entry of
        it, or no processor config beside it."""
        if cls.base(model, spec) is None:
            return "the checkpoint stores no image encoder"
        if not isinstance(model.whole.config.get(spec.get("section", "vision_config")), dict):
            return "the checkpoint's config has no entry of its image encoder"
        if processor_config(model.whole) is None:
            return "the checkpoint has no image processor config (preprocessor_config.json)"
        return None

    @classmethod
    def device_bytes(cls, model, spec):
        """The device bytes of the encoder's weights as it holds them (FP32)."""
        base = cls.base(model, spec)
        at = (base + spec.get("tower", "vision_tower."), base + spec.get("projector", "embed_vision."))
        total = 0
        for name in model.ck.names():
            if name.startswith(at):
                count = 1
                for size in model.ck.shape(name):
                    count *= int(size)
                total += 4 * count
        return total

    def __init__(self, model, spec):
        torch = self.torch = model.torch
        self.device = model.device
        whole = model.whole
        section = whole.config.get(spec.get("section", "vision_config")) or {}
        names = {**TOKENS, **(spec.get("tokens") or {})}
        self.tokens = {key: whole.config.get(name) for key, name in names.items()}
        if not isinstance(self.tokens["image"], int):
            raise ValueError(f"model-template: image rows take the config's {names['image']}, the placeholder "
                             "token an image's rows stand at")
        self.settings = processor_config(whole)
        base = self.base(model, spec)
        tower, projector = base + spec.get("tower", "vision_tower."), base + spec.get("projector", "embed_vision.")

        def weight(name, required=True):
            found = _tensor(model, name, required)
            return None if found is None else found.to(self.device, torch.float32)

        def linear(at):
            bounds = [weight(at + part, False) for part in ("input_min", "input_max", "output_min", "output_max")]
            return (weight(at + "linear.weight"), *bounds)

        self.heads = int(section.get("num_attention_heads"))
        self.kv_heads = int(section.get("num_key_value_heads") or self.heads)
        self.eps = float(section.get("rms_norm_eps"))
        self.kernel = int(section.get("pooling_kernel_size"))
        self.act = _activation(torch, section.get("hidden_activation"))
        self.patch = weight(tower + PATCHES)
        self.width = int(self.patch.shape[0])
        self.head_dim = int(section.get("head_dim") or self.width // self.heads)
        theta = (section.get("rope_parameters") or {}).get("rope_theta")
        if theta is None or self.head_dim % 4:
            raise ValueError("model-template: image rows turn each head's halves by a patch's x and y: the encoder's "
                             "config gives rope_parameters.rope_theta and a head width that is a multiple of 4")
        if self.patch.shape[1] != 3 * int(self.settings["patch_size"]) ** 2:
            raise ValueError(f"model-template: the image encoder reads patches of {self.patch.shape[1]} values, and "
                             f"the processor config cuts patches of {self.settings['patch_size']} pixels a side")
        self.table = weight(tower + "patch_embedder.position_embedding_table")
        half = self.head_dim // 2
        self.inv_freq = 1.0 / (float(theta) ** (torch.arange(0, half, 2, dtype=torch.float32, device=self.device)
                                                / half))
        self.layers = []
        for i in range(int(section.get("num_hidden_layers"))):
            at = f"{tower}encoder.layers.{i}."
            self.layers.append({
                **{part: linear(f"{at}self_attn.{part}.") for part in PROJECTIONS},
                **{part: linear(f"{at}mlp.{part}.") for part in MLP},
                **{part: weight(f"{at}{part}.weight") for part in NORMS},
                "q_norm": weight(at + "self_attn.q_norm.weight"), "k_norm": weight(at + "self_attn.k_norm.weight")})
        self.std_bias = weight(tower + "std_bias", False)
        self.std_scale = weight(tower + "std_scale", False)
        self.projection = weight(projector + "embedding_projection.weight")
        if self.projection.shape[0] != model.hidden:
            raise ValueError(f"model-template: the image rows are {self.projection.shape[0]} wide and the decoder's "
                             f"{model.hidden}")
        self.most = int(self.settings["max_soft_tokens"])

    def exactness(self):
        """The level of the rows it computes itself (crit_plugins.exactness): prompt rows only, each image alone in
        one way whatever the prompt's chunks or the rows beside it, so an image's rows have the bits of any other
        computation of them."""
        return {**kept(ALONE, ALONE), "decode": None}

    def facts(self):
        return {"rows": self.most, "patch": int(self.settings["patch_size"]), "kernel": self.kernel,
                "layers": len(self.layers), "width": self.width}

    # -- the host's half ---------------------------------------------------------------------------------------------
    def prepare(self, ids, images, cancelled):
        """(ids, inputs): the prompt with each image's placeholder replaced by its begin token, a placeholder a row
        and its end token, and each image's patches with the place of its first row in those ids."""
        image, begin, end = self.tokens["image"], self.tokens["begin"], self.tokens["end"]
        out, inputs = [], []
        for token in ids:
            if token != image:
                out.append(token)
                continue
            if len(inputs) == len(images):
                raise ValueError("the prompt holds more image placeholders than the request has images")
            if cancelled():
                return list(ids), []
            given = images[len(inputs)]
            found = prepared(given.data, getattr(given, "media_type", ""), self.settings, self.kernel)
            if int(found["places"].max()) >= self.table.shape[1]:
                raise ValueError(f"the image is cut into more patches a side than the encoder places "
                                 f"({self.table.shape[1]})")
            out += [begin] if begin is not None else []
            found["at"] = len(out)
            out += [image] * found["rows"]
            out += [end] if end is not None else []
            inputs.append(found)
        if len(inputs) != len(images):
            raise ValueError("an image without its placeholder in the prompt (the chat template writes none for it)")
        return out, inputs

    # -- the device's half -------------------------------------------------------------------------------------------
    def _norm(self, x, weight=None):
        y = x * self.torch.pow(x.pow(2).mean(-1, keepdim=True) + self.eps, -0.5)
        return y if weight is None else y * weight

    def _linear(self, x, matrix):
        weight, in_min, in_max, out_min, out_max = matrix
        if in_min is not None or in_max is not None:
            x = self.torch.clamp(x, in_min, in_max)
        y = x @ weight.T
        if out_min is not None or out_max is not None:
            y = self.torch.clamp(y, out_min, out_max)
        return y

    def _turned(self, x, cos, sin):
        """x [patches][heads][head_dim] turned by each patch's place: its first half by x, its second by y."""
        half = x.shape[-1] // 2
        parts = []
        for k in range(2):
            part = x[..., k * half:(k + 1) * half]
            c, s = cos[..., k * half:(k + 1) * half], sin[..., k * half:(k + 1) * half]
            quarter = half // 2
            rotated = self.torch.cat((-part[..., quarter:], part[..., :quarter]), dim=-1)
            parts.append(part * c + rotated * s)
        return self.torch.cat(parts, dim=-1)

    def _attention(self, h, layer, cos, sin):
        torch, count = self.torch, h.shape[0]
        q = self._norm(self._linear(h, layer["q_proj"]).view(count, self.heads, self.head_dim), layer["q_norm"])
        k = self._norm(self._linear(h, layer["k_proj"]).view(count, self.kv_heads, self.head_dim), layer["k_norm"])
        v = self._norm(self._linear(h, layer["v_proj"]).view(count, self.kv_heads, self.head_dim))
        q, k = self._turned(q, cos, sin).transpose(0, 1), self._turned(k, cos, sin).transpose(0, 1)
        v = v.transpose(0, 1)
        groups = self.heads // self.kv_heads
        if groups > 1:
            k, v = k.repeat_interleave(groups, dim=0), v.repeat_interleave(groups, dim=0)
        mixed = torch.softmax(q @ k.transpose(1, 2), dim=-1) @ v
        return self._linear(mixed.transpose(0, 1).reshape(count, -1), layer["o_proj"])

    def _pooled(self, h, places):
        """The mean of each kernel x kernel square of patches, the squares row by row. Each square's patches are
        gathered beside each other and summed in one order: a sum by index_add_ adds them by atomics on a GPU, in an
        order that changes from run to run, and so did an image's rows and the replies that follow them."""
        k = self.kernel
        if k == 1:
            return h
        wide = int(places[:, 0].max()) + 1
        square = places[:, 0] // k + (wide // k) * (places[:, 1] // k)
        order = self.torch.argsort(square, stable=True)
        return h[order].view(h.shape[0] // (k * k), k * k, h.shape[1]).sum(1) / (k * k)

    def rows(self, image):
        """The image's rows in the token stream, [rows][the decoder's hidden width] FP32."""
        torch = self.torch
        with torch.no_grad():
            pixels, places = image["pixels"].to(self.device), image["places"].to(self.device)
            h = (2 * (pixels - 0.5)) @ self.patch.T + self.table[0][places[:, 0]] + self.table[1][places[:, 1]]
            angles = places[:, :, None].float() * self.inv_freq
            turn = torch.cat((angles[:, 0], angles[:, 0], angles[:, 1], angles[:, 1]), dim=-1)[:, None]
            cos, sin = turn.cos(), turn.sin()
            for layer in self.layers:
                mixed = self._attention(self._norm(h, layer["input_layernorm"]), layer, cos, sin)
                h = h + self._norm(mixed, layer["post_attention_layernorm"])
                x = self._norm(h, layer["pre_feedforward_layernorm"])
                x = self._linear(self.act(self._linear(x, layer["gate_proj"])) * self._linear(x, layer["up_proj"]),
                                 layer["down_proj"])
                h = h + self._norm(x, layer["post_feedforward_layernorm"])
            pooled = self._pooled(h, places) * self.width ** 0.5
            if self.std_bias is not None:
                pooled = (pooled - self.std_bias) * self.std_scale
            return self._norm(pooled) @ self.projection.T

    def soft(self, inputs):
        """(places [n] int64, rows [n][hidden] FP32): every image's rows and the prompt positions they stand at."""
        torch = self.torch
        places, rows = [], []
        for image in inputs:
            found = self.rows(image)
            places.append(torch.arange(image["at"], image["at"] + found.shape[0], device=self.device))
            rows.append(found)
        return torch.cat(places), torch.cat(rows)


INPUTS = {"image-rows": ImageRows}
