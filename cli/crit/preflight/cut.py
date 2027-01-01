"""Layer-cut checkpoints: a real checkpoint with only a few of its decoder layers, every kept tensor byte for byte.
The preflight (crit run ... preflight) serves the run's own checkpoint cut this way, the release-time stress test
(tests/stress.py) the checkpoints it targets.

A cut keeps the decoder layers that cover every kind of layer the model has, and everything outside the decoder
layers a text model reads: embeddings, head, final norms, the draft (MTP) layer, lookup tables (hashed n-gram rows)
and the residual's own mixers. Vision and audio towers are left out. Its config.json (and its text_config), its
quantization configs (config.json's quantization_config, hf_quant_config.json) and its index are rewritten to the
kept layers: num_hidden_layers, every per-layer list (layer_types and any list as long as the layers) and layer-type
pattern string (a letter a layer), the layer ids
lists (ple_layer_ids, numbered from 1; mlp_only_layers and the sliding layers' ids, from 0), the layer applications a
checkpoint's own drafter reads (the model plugin's layout names their key: tap_key) and every module name or pattern naming a decoder
layer (renumbered, or dropped with its layer). A tensor whose name the plugin's `names` rules read as a layer's goes or
is renumbered with that layer, and one that holds rows a looped layer (entry.json's loop_rows of the model techniques)
keeps the kept layers' rows (tensor_plan).

A GGUF is cut the same way: its blocks (blk.N) and their draft blocks renumbered, and in its metadata the block count,
the arrays with an entry a block, the dense blocks' count and the n-gram layers with their hashes' numbers.

The files are those of Core's description of the checkpoint (crit_core.model.open_model), wherever they lie: the cut
keeps their places. A shard all of whose tensors are kept under their own names is hard-linked into the cut (no bytes
copied, the same file); any other shard is written again with its kept tensors only, their bytes copied as stored. So
a cut of a checkpoint whose large lookup table sits in shards of its own costs the disk only its kept layers.

    python -m crit.preflight.cut SOURCE TARGET [--layers 0,1,2,3] [--copy]

Without --layers the cut keeps the decoder's first layers up to the first of every layer kind (layer_types), of the
layers a `before` table joins (ple_layer_ids, or the key the model plugin's layout names: table_keys) and of a dense and a routed layer where both exist, so periodic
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
from crit_core.model import gguf
from crit_core.model.safetensors import INDEX_NAME, header
from crit_core.model.source import MODELOPT_CONFIG

LAYER = re.compile(r"(?<![a-z_])layers\.(\d+)(?=\.|\*|$)")
SKIP_TENSORS = re.compile(r"(^|\.)(visual|vision_tower|vision_model|audio_tower|multi_modal_projector|embed_vision|"
                          r"embed_audio)\.")
BLOCK = re.compile(r"^blk\.(\d+)(?=\.)")   # a GGUF's layers
DRAFT = ("mtp.",)
FORM = 2   # what cut() writes: a cut of another form is made again (layer_cut.json's form)
TABLE_KEYS = ("ple_layer_ids",)   # the config keys that list the layers a table joins, from 1


def checkpoint(model):
    """Core's description of the checkpoint at `model` (crit_core.model.open_model); ValueError where it cannot be cut:
    the cut takes a folder of safetensors weights with a config.json, or a GGUF whose config.json lies beside it or
    follows from its metadata."""
    source = open_model(model)
    folder = source.format == "safetensors" and source.folder is not None
    if not (folder or source.format == "gguf") or source.json(CONFIG_NAME) is None:
        raise ValueError(f"{model} is no folder of safetensors weights with a config.json, and no GGUF: the preflight "
                         "cuts the checkpoint's decoder layers, which only those give it")
    return source


def table_keys(plugin):
    """The config keys that list the layers a table joins (numbered from 1): TABLE_KEYS, and those the layout of the
    model plugin `plugin` (a crit.models.model_plugins() row, or None) names for its `before` blocks."""
    before = ((plugin or {}).get("layout") or {}).get("before") or ()
    named = [entry["layers"] for entry in before if isinstance(entry.get("layers"), str)]
    return tuple(dict.fromkeys((*TABLE_KEYS, *named)))


def tap_key(plugin):
    """(the config section, its key) of the layer applications the model plugin `plugin`'s stored drafter reads, or
    None: its layout's draft block's `config` and its `tap_layers` key."""
    draft = ((plugin or {}).get("layout") or {}).get("draft") or {}
    key = (draft.get("keys") or {}).get("tap_layers")
    return (draft["config"], key) if key and draft.get("config") else None


def loop_rows():
    """The suffixes of the tensors that hold rows a looped layer, one layer's after another's (loop_rows of the model
    techniques' entry.json), under the names the techniques read."""
    from ..models import techniques
    return tuple(name for entry in techniques() for name in entry.get("loop_rows") or ())


def tensor_plan(names, config, plan, rules=None, suffixes=()):
    """What becomes of the tensors `names` ({stored name: shape}) under the Cut `plan` of `config` beyond their stored
    names' own layer numbers: ({stored name: its new stored name, or None where it goes}, {stored name: the ranges of
    rows of its first dimension it keeps}). rules: the layout's `names`, which may read a tensor as a layer's that the
    checkpoint numbers otherwise; its new name is the one the checkpoint gives the new layer's. suffixes: loop_rows."""
    from crit_models.config import architecture
    from crit_models.names import renamed
    read = renamed(names, rules)
    moved, kept = {}, {}
    spans = [(start, end) for start, end, _ in architecture(config).layer_passes]
    for name, stored in read.items():
        if plan.drafted(stored) or plan.drafted(name):
            continue
        if LAYER.search(name) and not LAYER.search(stored):
            new = plan.name(name)
            if new is not None and new not in read:
                raise ValueError(f"{stored} is a layer's ({name}), and the checkpoint has no name for it as {new}")
            moved[stored] = None if new is None else read[new]
        elif spans and any(name.endswith("." + suffix) or name == suffix for suffix in suffixes):
            (start, end), rows = spans[0], names[stored][0]
            if len(spans) > 1 or rows % (end - start):
                raise ValueError(f"{stored} has {rows} rows, no whole count for each layer of the loops {spans}")
            each = rows // (end - start)
            kept[stored] = [((i - start) * each, (i - start + 1) * each) for i in plan.layers if start <= i < end]
    return moved, kept


def _applications(config):
    """[(layer, pass)] of a token's run through the decoder, in order: a looped span's layers once a pass."""
    from crit_models.config import architecture
    count, out, at = _view(config).layers, [], 0
    for start, end, passes in architecture(config).layer_passes:
        out += [(layer, 0) for layer in range(at, start)]
        out += [(layer, turn) for turn in range(passes) for layer in range(start, end)]
        at = end
    return out + [(layer, 0) for layer in range(at, count)]


def text_config(config):
    """The config's text model's section, the dict itself (the cut rewrites it in place): where the checkpoint's view
    finds it nested (text_config, a multimodal release's llm_config: crit_models.checkpoint), else the root."""
    key = _view(config).text_key
    return config[key] if key else config


def _view(config):
    from crit_models.checkpoint import CheckpointView
    return CheckpointView(config)


def default_layers(config, tables=TABLE_KEYS):
    """The decoder's first layers up to the first of every kind of layer (see the module's docstring). tables:
    table_keys(the model plugin)."""
    view = _view(config)
    count, kinds, get = view.layers, list(view.layer_types), view.config.get
    if not count:
        raise ValueError("the config states neither num_hidden_layers nor its layers' kinds")
    wanted = set()
    for kind in dict.fromkeys(kinds):
        wanted.add(kinds.index(kind))
    for key in tables:
        if get(key):
            wanted.add(min(map(int, get(key))) - 1)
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

    def __init__(self, layers, count, draft_prefixes=DRAFT, tables=TABLE_KEYS, taps=None):
        self.layers = sorted(set(int(i) for i in layers))
        if not self.layers or self.layers[-1] >= count:
            raise ValueError(f"layers {self.layers} of a decoder of {count}")
        self.new = {old: new for new, old in enumerate(self.layers)}
        self.count, self.draft, self.tables = count, tuple(draft_prefixes), tuple(tables)
        self.taps = taps

    def drafted(self, name):
        return name.startswith(self.draft) or any("." + d in name for d in self.draft)

    def name(self, name):
        """A tensor or module name under the cut: renamed, or None where it names a layer that goes."""
        if self.drafted(name):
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
        config, whole = json.loads(json.dumps(config)), config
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
            if isinstance(value, list) and len(value) == count and key not in (*self.tables, "mlp_only_layers"):
                text[key] = [value[i] for i in self.layers]
        from crit_models.config import LAYER_TYPE_PATTERNS   # a letter a layer: the kept layers' letters
        for key, _ in LAYER_TYPE_PATTERNS:
            if isinstance(text.get(key), str) and len(text[key]) == count:
                text[key] = "".join(text[key][i] for i in self.layers)
        if "num_hidden_layers" in text or not view.layer_types:   # a config that lists its layers' kinds: their count
            text["num_hidden_layers"] = len(self.layers)
        for key in self.tables:
            if text.get(key):
                text[key] = [self.new[i - 1] + 1 for i in text[key] if i - 1 in self.new]
        if "mlp_only_layers" in text:
            text["mlp_only_layers"] = [self.new[i] for i in text["mlp_only_layers"] if i in self.new]
        from crit_models.config import SLIDING_LAYER_ID_KEYS
        for key in SLIDING_LAYER_ID_KEYS:
            if isinstance(text.get(key), list):
                text[key] = [self.new[i] for i in text[key] if i in self.new]
        section, key = self.taps or (None, None)
        if isinstance((config.get(section) or {}).get(key), list):
            config[section][key] = self._taps(config[section][key], _applications(whole), _applications(config))
        for holder in ((config, text) if text is not config else (config,)):
            if isinstance(holder.get("quantization_config"), dict):
                holder["quantization_config"] = self.strings(holder["quantization_config"])
        return config


    def _taps(self, ids, before, after):
        """The layer applications `ids` of the whole decoder's (`before`, _applications) among the cut's (`after`): each
        the same pass of the same layer, or of the nearest kept layer (the drafter's weights take as many taps as
        ever), and the id past the last application, its final row, the cut's."""
        found = {(self.layers[layer], turn): at for at, (layer, turn) in enumerate(after)}

        def place(at):
            layer, turn = before[at]
            return found[min(found, key=lambda kept: (kept[1] != turn, abs(kept[0] - layer), kept[0]))]
        return [len(after) if at == len(before) else place(at) for at in ids]


class BlockCut:
    """The renumbering of a GGUF's cut (module docstring): `plan`, a Cut of its layers, and its draft blocks, kept after
    them."""

    def __init__(self, plan, model, drafts=()):
        self.model, self.arch = model, f"{model.architecture}."
        self.blocks = plan.count + len(drafts)
        self.new = {**plan.new, **{old: len(plan.layers) + i for i, old in enumerate(sorted(drafts))}}

    def name(self, name):
        """A tensor's name under the cut, or None where its block goes."""
        found = BLOCK.match(name)
        if found is None:
            return name
        new = self.new.get(int(found[1]))
        return None if new is None else f"blk.{new}{name[found.end():]}"

    def metadata(self, metadata):
        """A file's metadata under the cut."""
        out, old = dict(metadata), sorted(self.new)
        for key, value in metadata.items():
            if key.startswith(self.arch) and isinstance(value, tuple) and len(value) == self.blocks:
                out[key] = tuple(value[i] for i in old)
        count, dense = self.arch + "block_count", self.arch + "leading_dense_block_count"
        if count in out:
            out[count] = len(old)
        if dense in out:
            out[dense] = sum(i < out[dense] for i in old)
        tables = metadata.get(self.arch + "ple.layers")   # the blocks the n-gram table joins, from 0
        if tables:
            for key, value in metadata.items():   # the hashes' numbers: as many a block, in their order
                if key.startswith(self.arch + "ple.") and isinstance(value, tuple) and len(value) % len(tables) == 0:
                    each = len(value) // len(tables)
                    out[key] = tuple(v for at, block in enumerate(tables) if block in self.new
                                     for v in value[at * each:(at + 1) * each])
            out[self.arch + "ple.layers"] = tuple(self.new[block] for block in tables if block in self.new)
        if "split.tensors.count" in out:
            out["split.tensors.count"] = sum(self.name(tensor.name) is not None for file in self.model.files
                                             if "split.count" in file.metadata for tensor in file.tensors)
        return out


def _write_shard(shard, target, renames, metadata=None, ranges=None):
    """A file of the kept tensors of `shard` ({old name: new name}), their bytes copied as stored; a GGUF's with
    `metadata`. ranges: {old name: the ranges of rows of its first dimension that are kept}."""
    ranges = ranges or {}

    def parts(tensor):
        """(shape, [(first byte, bytes)] in the shard) of what is kept of a tensor."""
        if tensor.name not in ranges:
            return tensor.shape, [(tensor.data_begin, tensor.nbytes)]
        row = tensor.nbytes // tensor.shape[0]
        found = ranges[tensor.name]
        return (sum(b - a for a, b in found), *tensor.shape[1:]), \
            [(tensor.data_begin + a * row, (b - a) * row) for a, b in found]
    kept = sorted((tensor for tensor in shard.tensors if tensor.name in renames), key=lambda t: t.data_begin)
    rows = [(renames[tensor.name], tensor.dtype, shape, sum(size for _, size in pieces))
            for tensor in kept for shape, pieces in [parts(tensor)]]
    if metadata is None:
        begin, offsets = header(rows, shard.metadata), None
    else:
        begin, offsets = gguf.header(rows, metadata, shard.value_types, shard.alignment, shard.version)
    with open(shard.path, "rb") as src, open(target, "wb") as dst:
        dst.write(begin)
        for i, tensor in enumerate(kept):
            if offsets is not None:
                dst.write(bytes(len(begin) + offsets[i] - dst.tell()))   # the padding before it
            for begin_at, left in parts(tensor)[1]:
                src.seek(begin_at)
                while left:
                    chunk = src.read(min(left, 64 << 20))
                    dst.write(chunk)
                    left -= len(chunk)


def cut(source, target, layers=None, link=True, draft_prefixes=DRAFT, tables=TABLE_KEYS, taps=None, names=None):
    """Write the cut of checkpoint `source` into `target` (a new folder); returns a summary dict. draft_prefixes: the
    prefixes of the draft layer's tensors, whose own layers.N are not the decoder's (a model plugin's layout names its
    draft prefix); tables, taps: table_keys and tap_key of it; names: its layout's `names` rules (tensor_plan)."""
    source, target = checkpoint(source), Path(target)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"{target} is not empty")
    target.mkdir(parents=True, exist_ok=True)
    config = source.json(CONFIG_NAME)
    count = _view(config).layers
    if not count:
        raise ValueError("the config states neither num_hidden_layers nor its layers' kinds")
    plan = Cut(default_layers(config, tables) if layers is None else layers, count, draft_prefixes, tables, taps)
    blocks = BlockCut(plan, source.weights, source.draft_blocks) if source.format == "gguf" else None
    root = source.folder or source.path.parent
    moved, ranges = ({}, {}) if blocks else tensor_plan(
        {tensor.name: tensor.shape for shard in source.weight_files(drafts=True) for tensor in shard.tensors
         if not SKIP_TENSORS.search(tensor.name)}, config, plan, names, loop_rows())
    weight_map, linked, written, copied = {}, [], [], 0
    for shard in source.weight_files(drafts=True):
        renames = {}
        for tensor in shard.tensors:
            new = None if SKIP_TENSORS.search(tensor.name) else moved[tensor.name] if tensor.name in moved else \
                (blocks or plan).name(tensor.name)
            if new is not None:
                renames[tensor.name] = new
        metadata = blocks.metadata(shard.metadata) if blocks else None
        if not renames and "split.count" not in (metadata or {}):   # a split GGUF needs every one of its parts
            continue
        place = shard.path.relative_to(root).as_posix()
        made = target / place
        made.parent.mkdir(parents=True, exist_ok=True)
        if len(renames) == len(shard.tensors) and all(k == v and k not in ranges for k, v in renames.items()) and (
                metadata is None or metadata == dict(shard.metadata)):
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
            _write_shard(shard, made, renames, metadata, ranges)
            written.append(place)
        copied += made.stat().st_size if place in written else 0
        weight_map.update({new: place for new in renames.values()})
    total = sum((target / s).stat().st_size for s in set(weight_map.values()))
    if blocks is None:
        (target / INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(
            weight_map.items()))}, indent=2), encoding="utf-8")
    if CONFIG_NAME not in source.derived:   # what a GGUF's metadata says, the cut's says too
        (target / CONFIG_NAME).write_text(json.dumps(plan.config(config), indent=2), encoding="utf-8")
    for path in source.folder.iterdir() if source.folder is not None else ():
        if path.is_file() and path.suffix not in (".safetensors", gguf.SUFFIX) and path.name not in (
                INDEX_NAME, CONFIG_NAME):
            if path.name == MODELOPT_CONFIG:
                (target / path.name).write_text(json.dumps(plan.strings(source.json(path.name)), indent=2),
                                                encoding="utf-8")
            elif path.stat().st_size < (256 << 20):
                shutil.copyfile(path, target / path.name)
    summary = {"form": FORM, "source": str(source.path), "layers": plan.layers, "tensors": len(weight_map), "linked": linked,
               "written": written, "bytes": total, "bytes_written": copied}
    (target / "layer_cut.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write a layer-cut copy of a checkpoint")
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
