"""Layer-cut checkpoints: a real checkpoint with only a few of its decoder layers, every kept tensor byte for byte.
The preflight (crit run ... preflight) serves the run's own checkpoint cut this way, the release-time stress test
(tests/stress.py) the checkpoints it targets.

A cut keeps the decoder layers that cover every kind of layer the model has, and everything outside the decoder
layers a text model reads: embeddings, head, final norms, the draft (MTP) layer, lookup tables (hashed n-gram rows)
and the residual's own mixers. Vision and audio towers are left out. Its config.json (and its text_config), its
quantization configs (config.json's quantization_config, hf_quant_config.json) and its index are rewritten to the
kept layers: num_hidden_layers, every per-layer list (layer_types and any list as long as the layers) and layer-type
pattern string (a letter a layer), the layer ids
lists (ple_layer_ids, numbered from 1; mlp_only_layers, from 0) and every module name or pattern naming a decoder
layer (renumbered, or dropped with its layer).

The files are those of Core's description of the checkpoint (crit_core.model.open_model), wherever they lie: the cut
keeps their places. A shard all of whose tensors are kept under their own names is hard-linked into the cut (no bytes
copied, the same file); any other shard is written again with its kept tensors only, their bytes copied as stored. So
a cut of a checkpoint whose large lookup table sits in shards of its own costs the disk only its kept layers.

    python -m crit.preflight.cut SOURCE TARGET [--layers 0,1,2,3] [--copy]

Without --layers the cut keeps the decoder's first layers up to the first of every layer kind (layer_types), of
every layer a `before` table joins (ple_layer_ids) and of a dense and a routed layer where both exist, so periodic
patterns (one full-attention layer in four) keep their period. A looped decoder keeps such first layers of each of its
parts (before, in and after the loop), and its config the counts or bounds of what is kept.
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

from crit_core.model import CONFIG_NAME, open_model
from crit_core.model.safetensors import INDEX_NAME, header
from crit_core.model.source import MODELOPT_CONFIG

LAYER = re.compile(r"(?<![a-z_])layers\.(\d+)(?=\.|\*|$)")
SKIP_TENSORS = re.compile(r"(^|\.)(visual|vision_tower|vision_model|audio_tower|multi_modal_projector|embed_vision|"
                          r"embed_audio)\.")
DRAFT = ("mtp.",)


def checkpoint(model):
    """Core's description of the checkpoint at `model` (crit_core.model.open_model); ValueError where it cannot be cut:
    the cut takes a folder of safetensors weights with a config.json."""
    source = open_model(model)
    if source.format != "safetensors" or source.folder is None or source.json(CONFIG_NAME) is None:
        raise ValueError(f"{model} is no folder of safetensors weights with a config.json: the preflight cuts the "
                         "checkpoint's decoder layers, which a single weight file or a GGUF does not give it")
    return source


def text_config(config):
    """The config's text model's section, the dict itself (the cut rewrites it in place): where the checkpoint's view
    finds it nested (text_config, a multimodal release's llm_config: crit_models.checkpoint), else the root."""
    key = _view(config).text_key
    return config[key] if key else config


def _view(config):
    from crit_models.checkpoint import CheckpointView
    return CheckpointView(config)


def default_layers(config):
    """The decoder's first layers up to the first of every kind of layer (see the module's docstring)."""
    view = _view(config)
    count, kinds, get = view.layers, list(view.layer_types), view.config.get
    if not count:
        raise ValueError("the config states neither num_hidden_layers nor its layers' kinds")
    wanted = set()
    for kind in dict.fromkeys(kinds):
        wanted.add(kinds.index(kind))
    for one_based in get("ple_layer_ids") or []:
        wanted.add(int(one_based) - 1)
    dense = set(get("mlp_only_layers") or [])
    if dense and len(dense) < count:
        wanted.add(min(dense))
        wanted.add(min(set(range(count)) - dense))
    if get("first_k_dense_replace"):
        wanted.add(int(get("first_k_dense_replace")))   # the first routed layer
    last = max(wanted) if wanted else 0
    kept = set(range(last + 1))
    for start, end in _parts(config, count):   # a looped decoder: each part's own first layers of every kind
        part = kinds[start:end]
        kept.update(range(start, start + 1 + max((part.index(kind) for kind in set(part)), default=0)))
    return sorted(kept)


def _loops(config):
    """[(the dict holding it, its config_keys.json layer_passes entry)] of the loops whose layers the config counts or
    bounds; none for a config that counts its layers in halves, whose lists are not a layer an entry."""
    from crit_models.config import LAYER_PASS_KEYS
    text, found = text_config(config), []
    if len(text.get("layer_types") or ()) > (_view(config).layers or 0):
        return found
    for spec in LAYER_PASS_KEYS:
        holder = text.get(spec["object"]) if spec["object"] else text
        if isinstance(holder, dict) and any(spec.get(key) in holder for key in ("start", "layers") if spec.get(key)):
            found.append((holder, spec))
    return found


def _parts(config, count):
    """[(start, end)] of the layers before, in and after each loop of the config, empty ones left out."""
    bounds = {0, count}
    for holder, spec in _loops(config):
        first = holder[spec["before"] if spec.get("layers") else spec["start"]]
        bounds |= {first, first + holder[spec["layers"]] if spec.get("layers") else holder[spec["end"]]}
    edges = sorted(bounds)
    return list(zip(edges, edges[1:])) if len(edges) > 2 else []


class Cut:
    """The renumbering of a cut: kept layer ids (in order) -> their new ids."""

    def __init__(self, layers, count, draft_prefixes=DRAFT):
        self.layers = sorted(set(int(i) for i in layers))
        if not self.layers or self.layers[-1] >= count:
            raise ValueError(f"layers {self.layers} of a decoder of {count}")
        self.new = {old: new for new, old in enumerate(self.layers)}
        self.count, self.draft = count, tuple(draft_prefixes)

    def name(self, name):
        """A tensor or module name under the cut: renamed, or None where it names a layer that goes."""
        if name.startswith(self.draft) or any("." + d in name for d in self.draft):
            return name   # the draft layer's own layers.0 is not the decoder's
        found = LAYER.search(name)
        if found is None:
            return name
        old = int(found.group(1))
        if old not in self.new:
            return None
        return name[:found.start(1)] + str(self.new[old]) + name[found.end(1):]

    def strings(self, value):
        """Every module name or pattern inside a quantization config renamed, those of cut layers dropped."""
        if isinstance(value, str):
            return self.name(value)
        if isinstance(value, list):
            out = [self.strings(v) for v in value]
            return [v for v, raw in zip(out, value) if not (isinstance(raw, str) and v is None)]
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                renamed = self.name(key) if LAYER.search(key) else key
                if renamed is not None:
                    out[renamed] = self.strings(item)
            return out
        return value

    def config(self, config):
        """config.json under the cut."""
        config = json.loads(json.dumps(config))
        view = _view(config)
        text, count = text_config(config), view.layers
        for holder, spec in _loops(config):   # the kept layers before, in and after a loop
            first = holder[spec["before"] if spec.get("layers") else spec["start"]]
            end = first + holder[spec["layers"]] if spec.get("layers") else holder[spec["end"]]
            before, inside = (sum(low <= i < high for i in self.layers) for low, high in ((0, first), (first, end)))
            if spec.get("layers"):
                holder.update({spec["before"]: before, spec["layers"]: inside,
                               spec["after"]: len(self.layers) - before - inside})
            else:
                holder.update({spec["start"]: before, spec["end"]: before + inside})
        for key, value in list(text.items()):
            if isinstance(value, list) and len(value) == count and key not in ("ple_layer_ids", "mlp_only_layers"):
                text[key] = [value[i] for i in self.layers]
        from crit_models.config import LAYER_TYPE_PATTERNS   # a letter a layer: the kept layers' letters
        for key, _ in LAYER_TYPE_PATTERNS:
            if isinstance(text.get(key), str) and len(text[key]) == count:
                text[key] = "".join(text[key][i] for i in self.layers)
        if "num_hidden_layers" in text or not view.layer_types:   # a config that lists its layers' kinds: their count
            text["num_hidden_layers"] = len(self.layers)
        if "ple_layer_ids" in text:
            text["ple_layer_ids"] = [self.new[i - 1] + 1 for i in text["ple_layer_ids"] if i - 1 in self.new]
        if "mlp_only_layers" in text:
            text["mlp_only_layers"] = [self.new[i] for i in text["mlp_only_layers"] if i in self.new]
        for holder in ((config, text) if text is not config else (config,)):
            if isinstance(holder.get("quantization_config"), dict):
                holder["quantization_config"] = self.strings(holder["quantization_config"])
        return config


def _write_shard(shard, target, renames):
    """A file of the kept tensors of `shard` ({old name: new name}), their bytes copied as stored."""
    kept = sorted((tensor for tensor in shard.tensors if tensor.name in renames), key=lambda t: t.data_begin)
    with open(shard.path, "rb") as src, open(target, "wb") as dst:
        dst.write(header([(renames[tensor.name], tensor.dtype, tensor.shape, tensor.nbytes) for tensor in kept],
                         shard.metadata))
        for tensor in kept:
            src.seek(tensor.data_begin)
            left = tensor.nbytes
            while left:
                chunk = src.read(min(left, 64 << 20))
                dst.write(chunk)
                left -= len(chunk)


def cut(source, target, layers=None, link=True, draft_prefixes=DRAFT):
    """Write the cut of checkpoint `source` into `target` (a new folder); returns a summary dict. draft_prefixes: the
    prefixes of the draft layer's tensors, whose own layers.N are not the decoder's (a model plugin's layout names its
    draft prefix)."""
    source, target = checkpoint(source), Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"{target} is not empty")
    target.mkdir(parents=True, exist_ok=True)
    config = source.json(CONFIG_NAME)
    count = _view(config).layers
    if not count:
        raise ValueError("the config states neither num_hidden_layers nor its layers' kinds")
    plan = Cut(default_layers(config) if layers is None else layers, count, draft_prefixes)
    weight_map, linked, written, copied = {}, [], [], 0
    for shard in source.weight_files(drafts=True):
        renames = {}
        for tensor in shard.tensors:
            new = None if SKIP_TENSORS.search(tensor.name) else plan.name(tensor.name)
            if new is not None:
                renames[tensor.name] = new
        if not renames:
            continue
        place = shard.path.relative_to(source.folder).as_posix()
        made = target / place
        made.parent.mkdir(parents=True, exist_ok=True)
        if len(renames) == len(shard.tensors) and all(k == v for k, v in renames.items()):
            if link:
                try:
                    os.link(shard.path, made)
                    linked.append(place)
                except OSError:
                    shutil.copyfile(shard.path, made)
                    written.append(place)
            else:
                shutil.copyfile(shard.path, made)
                written.append(place)
        else:
            _write_shard(shard, made, renames)
            written.append(place)
        copied += made.stat().st_size if place in written else 0
        weight_map.update({new: place for new in renames.values()})
    total = sum((target / s).stat().st_size for s in set(weight_map.values()))
    (target / INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(
        weight_map.items()))}, indent=2), encoding="utf-8")
    (target / CONFIG_NAME).write_text(json.dumps(plan.config(config), indent=2), encoding="utf-8")
    for path in source.folder.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name not in (INDEX_NAME, CONFIG_NAME):
            if path.name == MODELOPT_CONFIG:
                (target / path.name).write_text(json.dumps(plan.strings(source.json(path.name)), indent=2),
                                                encoding="utf-8")
            elif path.stat().st_size < (256 << 20):
                shutil.copyfile(path, target / path.name)
    summary = {"source": str(source.path), "layers": plan.layers, "tensors": len(weight_map), "linked": linked,
               "written": written, "bytes": total, "bytes_written": copied}
    (target / "layer_cut.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write a layer-cut copy of a safetensors checkpoint")
    parser.add_argument("source")
    parser.add_argument("target")
    parser.add_argument("--layers", help="decoder layer ids to keep, comma-separated (default: see the docstring)")
    parser.add_argument("--copy", action="store_true", help="copy whole shards instead of hard-linking them")
    args = parser.parse_args(argv)
    layers = [int(x) for x in args.layers.split(",")] if args.layers else None
    summary = cut(args.source, args.target, layers, link=not args.copy)
    print(json.dumps({**summary, "linked": len(summary["linked"]), "written": len(summary["written"]),
                      "gib": round(summary["bytes"] / 2 ** 30, 1),
                      "gib_written": round(summary["bytes_written"] / 2 ** 30, 1)}))


if __name__ == "__main__":
    raise SystemExit(main())
