"""A checkpoint's conventions read once: its text config whatever the nesting, its layers and their kinds, its draft
layers, and the names its tensors are stored under (the decoder's prefix, the output head, the draft layer's prefix).

Readers of a checkpoint read these through a CheckpointView instead of parsing config.json or the tensor names
themselves, so a checkpoint that nests its text model's config under llm_config, lists its layer kinds instead of
num_hidden_layers, or keeps its weights under a prefix of its own is read the same way everywhere.

    view = open_view(model, layout=None)   # a folder or a weight file: its config by Core's rules, its tensor names
    view = CheckpointView(config, names=(), rules=None, draft_prefixes=())

The config half is crit_core.model.config (the text section over the root, the typed fields) and crit_models.config
(the mechanisms: layer kinds, routed layers, ...), which the view gives as `config`; the keys a field may be spelled
with are data in config_keys.json. The names half is the layout's names rules (crit_models.names) and the rules
below. A GGUF's config is read by Core's rules like any other; its tensors keep the GGUF's own names (blk.N), which
a model plugin's GGUF reader maps, so open_view gives a GGUF no names.
"""
from collections.abc import Mapping
import json
from pathlib import Path

from crit_core.model.config import TEXT_SECTION_KEYS

from .config import architecture
from .names import renamed

_KEYS = json.loads((Path(__file__).with_name("config_keys.json")).read_text(encoding="utf-8"))
DRAFT_LAYER_KEYS = tuple(_KEYS["draft_layers"])
ACTIVATION_KEYS = tuple(_KEYS["activation"])
EXPERT_HIDDEN_KEYS = tuple(_KEYS["expert_hidden"])
LAYER_ZERO = "layers.0."
# The tensor a pre-norm decoder layer always stores: the anchor a decoder's prefix is found by where a caller gives
# none (a model plugin gives its residual's own anchor).
ANCHOR = "input_layernorm.weight"
HEAD = "lm_head"


class CheckpointView:
    """A checkpoint's config and tensor names as every reader reads them. config: a ModelConfig, an Architecture or a
    config.json mapping; names: the checkpoint's tensor names (none: the name rules have nothing to read); rules: a
    model plugin's layout names rules, applied to the names first; draft_prefixes: the prefixes a draft layer's
    tensors may lie under (a layout's draft prefix), whose own layers.0 is not the decoder's."""

    def __init__(self, config, names=(), rules=None, draft_prefixes=()):
        self._given, self._config = config, None
        self.stored = renamed(names, rules)   # {the blocks' name: the checkpoint's}
        self.draft_prefixes = tuple(p for p in draft_prefixes if p)

    @property
    def config(self):
        """The config by Core's rules and the mechanisms' (crit_models.config.Architecture), parsed when first read:
        a reader that needs only where the text section is (text_key) reads no rule."""
        if self._config is None:
            self._config = architecture(self._given)
        return self._config

    # -- the config ---------------------------------------------------------------------------------------------------
    @property
    def text_key(self):
        """The root key the text section is nested under ("text_config", "llm_config"), or None where the root is it:
        where a writer (the preflight's cut) finds the section to rewrite. As crit_core.model.config reads it, a
        null section is absent."""
        raw = self._given if isinstance(self._given, Mapping) else self._given.raw
        return next((key for key in TEXT_SECTION_KEYS if isinstance(raw.get(key), Mapping)), None)

    @property
    def layers(self):
        """The decoder's layers: num_hidden_layers, else the length of the config's per-layer kinds."""
        return self.config.num_hidden_layers

    @property
    def layer_types(self):
        """The config's own name of each layer's type (layer_types, layers_block_type), () where it lists none."""
        return tuple(self.config.layer_types)

    @property
    def layer_kinds(self):
        """Core's kind of each layer (crit_models.config.layer_kinds)."""
        return self.config.layer_kinds()

    @property
    def routed_layers(self):
        """The layers whose FFN routes experts (crit_models.config.routed_layers)."""
        return self.config.routed_layers()

    @property
    def draft_layers(self):
        """The draft (MTP, next-n) layers the config declares, 0 where none (config_keys.json draft_layers)."""
        for key in DRAFT_LAYER_KEYS:
            section, _, name = key.rpartition(".")
            found = (self.config.get(section) or {}).get(name) if section else self.config.get(name)
            if found:
                return int(found)
        return 0

    @property
    def activation(self):
        """The blocks' activation as the config names it (config_keys.json activation), None where it names none."""
        return next((self.config.get(k) for k in ACTIVATION_KEYS if self.config.get(k)), None)

    @property
    def expert_hidden(self):
        """The routed experts' input width: a latent width they run in (config_keys.json expert_hidden), else the
        hidden size."""
        return next((self.config.get(k) for k in EXPERT_HIDDEN_KEYS if self.config.get(k)), None) \
            or self.config.hidden_size

    @property
    def experts_per_token(self):
        """The experts a token routes to (crit_models.config's MoeConfig), None where the config routes none."""
        moe = self.config.moe
        return (moe.experts_per_token if moe is not None else 0) or None

    @property
    def expert_width(self):
        """An expert's MLP width (crit_models.config's Architecture), None where the config routes none."""
        return self.config.expert_width()

    # -- the names ----------------------------------------------------------------------------------------------------
    @property
    def names(self):
        """The tensor names as the blocks read them (after the rules)."""
        return self.stored.keys()

    def __contains__(self, name):
        return name in self.stored

    def _drafted(self, name):
        return any(name.startswith(prefix) for prefix in self.draft_prefixes)

    def decoder_prefix(self, anchor=ANCHOR):
        """The decoder's tensor prefix ("model.", "model.language_model.", "backbone.", ""): of the prefixes under
        which layer 0's `anchor` tensor is stored, outside the draft prefixes, the one whose layers are as many as the
        config's decoder layers (a vision tower's encoder layers are as many as its own config says), else the one
        with the most layers, the shortest among equals. The highest layer index stored counts them: a hybrid's layers
        of another kind need not hold `anchor`, nor any tensor under the prefix. ValueError where none is."""
        tail = LAYER_ZERO + anchor
        found = {name[:-len(tail)] for name in self.stored if name.endswith(tail) and not self._drafted(name)}
        if not found:
            raise ValueError(f"no decoder layer 0 in the checkpoint: no tensor ends with {tail} outside the draft "
                             f"prefixes {list(self.draft_prefixes)}")
        if len(found) == 1:
            return found.pop()
        held = {prefix: set() for prefix in found}
        for name in self.stored:
            for prefix in found:
                index = name[len(prefix) + len("layers."):].split(".", 1)[0] if name.startswith(prefix + "layers.") else ""
                if index.isdigit():
                    held[prefix].add(int(index))
        counts = {prefix: max(at) + 1 for prefix, at in held.items()}
        layers = self.layers
        return min(found, key=lambda prefix: (counts[prefix] != layers, -counts[prefix], len(prefix), prefix))

    def head_key(self, anchor=ANCHOR):
        """The output head's stored name: lm_head.weight at the root, else under a leading part of the decoder's
        prefix (a multimodal release's language_model.lm_head beside language_model.model.), the deepest first; None
        where no head is stored (a head tied to the embeddings)."""
        base = self.head_matrix(anchor)
        return None if base is None else base + ".weight"

    def head_matrix(self, anchor=ANCHOR, has=None):
        """The output head's matrix name (lm_head, language_model.lm_head) by head_key's rule, or None. has: a
        reader's own test of whether a matrix is stored at a name (a quantized head stores parts beside or instead of
        .weight); by default its .weight is stored."""
        has = has or (lambda base: base + ".weight" in self.stored)
        parts = self.decoder_prefix(anchor).split(".")[:-1]
        for cut in range(len(parts), -1, -1):
            base = "".join(part + "." for part in parts[:cut]) + HEAD
            if has(base):
                return base
        return None

    @property
    def draft_prefix(self):
        """The first of the draft prefixes the names hold a tensor under, or None."""
        return next((p for p in self.draft_prefixes if any(name.startswith(p) for name in self.stored)), None)


def open_view(model, layout=None):
    """The CheckpointView of the model at `model` (a folder or a weight file, crit_core.model.open_model): its config
    by Core's rules, and for a checkpoint of safetensors its tensor names, draft files included, under a model
    plugin's `layout` (its names rules and draft prefix) where one is given."""
    from crit_core.model import open_model
    source, layout = open_model(model), layout or {}
    names = source.tensors if source.format == "safetensors" else ()
    draft = (layout.get("draft") or {}).get("prefix")
    return CheckpointView(source.config(), names, layout.get("names"), (draft,) if draft else ())


__all__ = ["CheckpointView", "open_view"]
