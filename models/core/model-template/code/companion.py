"""A companion drafter: a draft model published in a folder of its own beside the checkpoint (its config.json names its
own model_type), which a model plugin's layout names as its draft block's source instead of a draft layer stored in
the checkpoint.

    "draft": {"block": DRAFTER, "companion": MODEL_TYPE, "names": [[pattern, replacement], ...]}

DRAFTER is a drafter technique (a model technique's DRAFTERS, the library's or the plugin's own); MODEL_TYPE the
companion's config.json `model_type`; `names` the rules that rename the companion's tensors to the names the drafter
reads, as a layout's `names` do the checkpoint's, and an entry `gguf` maps a companion's GGUF as the layout's own does
the checkpoint's (its config.json beside it). The folder is the plugin's option `draft_folder` where it names one
(a run's `--drafter`), else the one folder near the checkpoint that holds such a companion and that the drafter
technique says fits the model (its `fits(config, shape)`): a folder beside the checkpoint's own (a sibling, or a
sibling's subfolder: the snapshot folders a download keeps), looked for first beside the checkpoint, then one level
up. Two that fit at the same level are refused, naming them: the option names the one meant.

The drafter technique reads the companion through `model.draft_companion` (Companion: its folder, Core's description of
it, its config, its tensors' headers and reads under the names' rules) and states which of the target's state it reads
(its taps, and in its own words the KV it reads), as any drafter technique does; the models core loads it as the
model's device draft head through the same facts as a draft layer stored in the checkpoint (draft:head-device,
drafter_kind, draft_bytes_per_step, draft_width).

A published hidden-state drafter (EAGLE-3, DFlash and the other formats Core's reader describes:
crit_core.model.drafters.read_drafter) is a companion any model plugin drafts from, whatever its layout's draft names:
the folder the option draft_folder names, whose config Core's reader describes, drafts through the drafter technique
registered under its published format (`Drafter.format`: DRAFTERS["dflash"], ...). Its tensors are read under the
layout's `companions` names for that format (`"companions": {FORMAT: {"names": [[pattern, replacement], ...]}}`: a
release's own spelling mapped back). Its taps are Core's residual-stream indices (tap k: the hidden state after k
decoder layers), which the models core reads as the row on entry to layer application k (entry_taps), so the
target's verify writes the residual stream at the drafter's taps (taps:hidden-states)."""
from pathlib import Path


def _config(folder):
    """The config of a folder near the checkpoint, None where it holds none Core reads. Read by itself: of a library of
    models only the one chosen is opened."""
    from crit_core.model.config import load_model_config
    try:
        return load_model_config(Path(folder)).to_dict()
    except (OSError, ValueError):
        return None


class Companion:
    """A companion drafter's folder: Core's description of it (`source`: crit_core.model.open_model), its config
    (`config`, and `text`: its text section over the root's keys), its tensors (`ck`: a Checkpoint of its safetensors
    under the layout's draft `names`, or of its GGUF under its draft `gguf` entry) and their stored bytes."""

    def __init__(self, folder, names=None, gguf=None):
        from crit_core.model import open_model
        from crit_core.model.config import text_section
        self.folder = Path(folder)
        self.source = open_model(self.folder)
        self.config = self.source.json("config.json") or {}
        self.text = text_section(self.config)
        self.names, self.gguf = names, gguf
        self._ck = None

    @property
    def ck(self):
        """The companion's tensors (opened at the first read: a dry resolve reads the config alone)."""
        if self._ck is None:
            from .checkpoint import open_checkpoint
            self._ck, _ = open_checkpoint(self.folder, self.config, {"names": self.names, "gguf": self.gguf})
        return self._ck

    def stored_bytes(self):
        """Every tensor's stored bytes."""
        return sum(self.ck.nbytes(name) for name in self.ck.names())

    def close(self):
        if self._ck is not None:
            self._ck.close()
            self._ck = None


def published(folder, names=None, target_layers=None):
    """The Companion of the published hidden-state drafter or self-drafting adapter in `folder` (Core's read_drafter
    describes its config, read_adapter its adapter_config.json), its
    description as `drafter`; None where the folder's config is no such drafter. ValueError where Core's reader
    refuses the config (a hidden-state drafter's config that misses what its format needs)."""
    from crit_core.model.config import ConfigError
    from crit_core.model.drafters import read_drafter_file
    folder = Path(folder).expanduser()
    if not (folder / "config.json").is_file() and not (folder / "adapter_config.json").is_file():
        return None   # neither a drafter's config nor a self-drafting adapter's (Core's read_adapter)
    try:
        found = read_drafter_file(folder, target_layers)
    except ConfigError as error:
        raise ValueError(f"model-template: the draft folder {folder}: {error}") from None
    if found is None:
        return None
    companion = Companion(folder, names)
    companion.drafter = found
    return companion


def entry_taps(drafter, applications):
    """The layer applications whose entry rows are a published drafter's taps (Core's residual-stream indices: tap k
    is the hidden state after k decoder layers, the row on entry to application k). A tap at the last layer's output
    (k == applications) is refused: the models core's last row is the final-normed one, which transformers' last
    hidden state is in some families and not in others."""
    taps = tuple(int(k) for k in drafter.taps)
    if any(not 0 <= k < applications for k in taps):
        raise ValueError(f"model-template: the drafter's taps {list(taps)} are the hidden states after 0 .. "
                         f"{applications - 1} of the target's {applications} layers (a tap at the last layer's "
                         "output reads no row the models core keeps)")
    return taps


def _folders(base):
    try:
        return sorted(p for p in Path(base).iterdir() if p.is_dir())
    except OSError:
        return []


def _near(checkpoint):
    """The folders to look in, nearest first: [[folders]] beside the checkpoint's folder (its siblings and their
    subfolders), then one level up; never the checkpoint's own folder or one inside it."""
    checkpoint = Path(checkpoint).resolve()
    levels = []
    for base in (checkpoint.parent, checkpoint.parent.parent):
        found = [folder for sibling in _folders(base) for folder in [sibling] + _folders(sibling)
                 if not folder.resolve().is_relative_to(checkpoint)]
        levels.append(found)
    return levels


def find(spec, checkpoint, given, drafter, shape):
    """The Companion the layout's draft names (`spec`: its draft entry), or None where none is found: the folder
    `given` (the option draft_folder; ValueError where it holds no companion of the model type, or one the drafter
    technique says does not fit), else the one near `checkpoint` (the model's folder, None where the load has none)
    that holds one and fits. drafter: the drafter technique's class, whose `fits(config, shape)` gives a problem (a
    line of text) or None."""
    model_type = spec["companion"]
    fits = getattr(drafter, "fits", None)

    def problem(config):
        if config.get("model_type") != model_type:
            return f"holds no {model_type} checkpoint (config.json model_type)"
        return fits(config, shape) if callable(fits) else None

    if given:
        folder = Path(given).expanduser()
        try:
            companion = Companion(folder, spec.get("names"), spec.get("gguf"))
        except ValueError as error:
            raise ValueError(f"model-template: the draft folder {folder}: {error}") from None
        wrong = problem(companion.config)
        if wrong:
            raise ValueError(f"model-template: the draft folder {folder} {wrong}")
        return companion
    if checkpoint is None:
        return None
    for folders in _near(checkpoint):
        fit = [folder for folder in folders if not problem(_config(folder) or {})]
        if len(fit) > 1:
            raise ValueError(f"model-template: {len(fit)} {model_type} drafters fit the model beside its checkpoint "
                             f"({', '.join(str(f) for f in fit)}): option draft_folder names the one to draft from")
        if fit:
            return Companion(fit[0], spec.get("names"), spec.get("gguf"))
    return None
