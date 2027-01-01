"""Core's engine loader: the one way crit runs an engine (docs/PLUGINS.md "Every engine is plugins").

Core knows no model and no device, so it is never an engine on its own: an engine is Core plus a plugin selection. A
package is a folder holding `plugins/` (its plugins, library copies at `plugins/CATEGORY/ID`) and `configuration.json`:
its `plugins` selection fills every slot an engine fills (crit_plugins.REQUIRED_SLOTS) with plugins that run on the
engine's device. load() takes what the checkpoint's config.json says of its architecture as facts
(`model_type:<type>`, `architecture:<class>`), assembles the selection as a whole engine, and runs the model plugin's
object, its batched step model, on Core's concurrent runtime (crit_core.native.StepEngine over crit_core_steps).

crit serve reaches an engine only through resident() (chat-resident-v1, docs/SERVING.md), crit-eval only through
eval_v1() (eval-v1, crit-eval's docs/ADAPTER.md; crit_core/eval_adapter.py is the adapter file crit eval loads). A
package has no entry of its own, and crit serve and crit-eval run no code of a package but its plugins.

Every engine serves the same contract: concurrent requests (chat-concurrent-v1), token log-probabilities with 20
alternatives (chat-logprobs-v1), fixed-text scores (chat-score-v1), Core's sampling fields (temperature, top_p, top_k,
min_p, seed, and the ones its sampler plugin provides), structured output and forced tool calls where the tokenizer's
bytes are known (chat-constraints-v1, chat-constraints-grammar-v1, chat-tool-choice-v1: Core's matchers mask each token
and the sampler applies the mask), images where the model plugin takes them (chat-images-v1: it provides
crit_plugins.IMAGES and prepares them) and, when the selection drafts, plain decoding on request (chat-plain-v1). A model
plugin whose info declares less is refused (serving_problems), and so is one whose rows do not keep to Core's masks
(slot_problems).
"""
import base64
import binascii
from contextlib import contextmanager
import copy
import functools
import json
import os
import re
import sys
import threading
import weakref
from pathlib import Path

from crit_core import clock
from crit_core.native import NativeError, StepEngine
from crit_core.start import Start, slowed
from crit_core.start_record import load_files, load_sizes, start_record
from crit_core.serving import (DRY_FIELDS, ENGINE_FACTS, EXPERT_FACTS, REQUEST_FACTS, SAMPLING, TOP_LOGPROBS,
                               PreparedPrompt, RequestRejected, ResidentChat, ScoreRows, image_parts)
from crit_core.serving import capabilities as serving_capabilities
from crit_plugins import CANVAS, IMAGES, Image, PluginError, Registry, assemble, check, model_problems
from crit_plugins.assemble import exactness_shortfalls, normalize, resolution_problems, resolve as resolve_selection
from crit_plugins import lifetime
from crit_plugins.host import current as host_of
from crit_plugins.memory import device_bytes, device_memory, of as memory_of, release_cached
from crit_plugins.manifest import HOST
from crit_plugins.observe import Calls, unwrap

FOLDER = "plugins"                     # a package's plugins, as crit_plugins.Registry finds them
CONFIGURATION = "configuration.json"   # a package's configuration, its `plugins` the selection
DEVICE = "cuda"                        # the device an engine serves on unless told otherwise
# The sampling fields every engine applies, Core's sampling law over the sampler slot; a sampler plugin providing a
# fact of SAMPLER_FIELDS adds its fields.
CORE_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed")
PENALTY, PENALTIES = "penalties", ("presence_penalty", "frequency_penalty", "repetition_penalty")
SAMPLER_FIELDS = {"sampling:penalties": PENALTIES, "sampling:logit_bias": ("logit_bias",),
                  "sampling:min_tokens": ("min_tokens",), "sampling:dry": DRY_FIELDS}
# The slots a selection drafts with; Eval's plain engine (speculative False) leaves them empty.
SPECULATIVE_SLOTS = ("drafter", "verifier")
# The penalties at the values that change nothing, for requests that must not take an engine's defaults (Eval's).
NEUTRAL_PENALTIES = {"presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}
# Engine info facts the eval-v1 adapter passes on (crit-eval's docs/ADAPTER.md): crit serve's engine facts
# (crit_core.serving.ENGINE_FACTS) but speculative and plain, which the adapter states itself, and decode_via_prompt
# and prefill_continuation, a served score's debug options, and what only an in-process adapter reports: kernel classes and the configuration
# overrides of --attribute-drift and of a wider-draft probe.
FACTS = tuple(key for key in ENGINE_FACTS if key not in ("speculative", "plain", "decode_via_prompt",
                                                         "prefill_continuation")) + (
    "kernel_work", "exact_variants", "wider_draft")


def support_flag(field):
    """The flag of a model's info "sampling" (Core's SamplingSupport) that says it applies request field `field`:
    penalties for the three penalties, dry for every DRY field, else the field's own name."""
    return PENALTY if field in PENALTIES else "dry" if field in DRY_FIELDS else field


def read_configuration(package):
    """A package's configuration.json."""
    path = Path(package) / CONFIGURATION
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PluginError(f"{package} holds no {CONFIGURATION}: a package is its plugins/ and the configuration whose "
                          "plugins selection names them") from None
    if not isinstance(value, dict):
        raise PluginError(f"{path} is a JSON object")
    return value


def tuning_of(package, configuration):
    """The kernel tuning a package carries: configuration "kernel_tuning", a folder of crit kernels sweep's tables
    inside the package (relative to it), which the kernels the engine's plugins build use (its policy's tuning,
    crit_plugins.policy), so the package served is the package Eval measured; without it CRIT_KERNEL_TUNING, else
    the kernels' default knobs. Returns the folder or None; PluginError for a folder that is not one inside it."""
    name = configuration.get("kernel_tuning")
    if name is None:
        return None
    folder = (Path(package) / str(name)).resolve()
    if not isinstance(name, str) or not folder.is_dir() or not folder.is_relative_to(Path(package).resolve()):
        raise PluginError(f"kernel_tuning {name!r} is a folder of tuning tables inside the package (crit kernels sweep "
                          "--out), relative to it")
    return folder


DECISIONS_FILE = "decisions.json"   # the record a package carries where its configuration names none


def decisions_of(package, configuration):
    """The decisions record a package carries: configuration "decisions", a file inside the package (relative to
    it) that `crit plugins decisions` wrote, from which the engine's plugins settle the choices they would otherwise
    time at load (its policy's record, crit_plugins.decisions), so every process of the package decides alike;
    a configuration that names none takes the package's DECISIONS_FILE where it has one (a sealed configuration
    stays as its Eval measured it, and its record joins it), and "decisions": null none at all, so every load
    measures; without a record CRIT_DECISIONS, else what the engine's earlier starts measured (crit_core.start_record).
    Returns the file or None; PluginError for a file that is not one inside
    it."""
    if "decisions" not in configuration:
        found = Path(package) / DECISIONS_FILE
        return found.resolve() if found.is_file() else None
    name = configuration["decisions"]
    if name is None:
        return None
    path = (Path(package) / str(name)).resolve()
    if not isinstance(name, str) or not path.is_file() or not path.is_relative_to(Path(package).resolve()):
        raise PluginError(f"decisions {name!r} is a decisions record inside the package (crit plugins decisions "
                          "writes it), relative to it")
    return path


# What crit run writes into a candidate's configuration that only records it, no input its plugins measure with: the
# model recon's sampling, chat template and stop tokens, and where a value came from.
_RECORDS_ONLY = ("recon", "provenance")


def measured_configuration(configuration):
    """A configuration as its engine's measurements see it: Core's resolution of what it asks (the exactness, the
    prompt activations, the quality mode, the VRAM headroom), stated or left to Core's default alike, without what
    only records it (_RECORDS_ONLY). A candidate's package, whose configuration crit run completes with those values,
    and the source its decisions were recorded in, which leaves them to the defaults, then load one engine."""
    kept = {key: value for key, value in configuration.items() if key not in _RECORDS_ONLY}
    return {**kept, "exactness": exactness_levels(configuration), "prompt_activations": activations_of(configuration),
            "quality_mode": quality_mode_of(configuration), "vram_headroom_bytes": headroom_of(configuration)}


def engine_identity_of(package, configuration):
    """The engine a package's decisions record answers for (crit_plugins.decisions.engine_identity), from the
    configuration the package carries as its measurements see it (measured_configuration): what a caller loads it
    with besides (a drafter folder on this machine, the context) changes no measurement the record holds. A folder
    that carries none (a record named for a bare folder) answers for the configuration given."""
    from crit_plugins.decisions import engine_identity
    carried = Path(package) / CONFIGURATION
    found = read_configuration(package) if carried.is_file() else configuration
    return engine_identity(package, measured_configuration(found))


def policy_of(package, configuration, cache=None):
    """The engine's policy (crit_plugins.policy.Policy): what its configuration asks of its plugins (the kernel
    tuning, the decisions record, the exactness, the quality mode, the prompt activations) and the folder for files
    its plugins can build again (`cache`, else the PLUGIN_CACHE environment variable's). Core's loader makes one for
    every engine and activates it around every call into the engine's plugins, so two engines in one process never
    see each other's. PluginError for a configuration that asks what does not exist."""
    from crit_plugins.policy import Policy
    if cache is None and os.environ.get(PLUGIN_CACHE):
        cache = os.environ[PLUGIN_CACHE]
    record = decisions_of(package, configuration)
    return Policy(tuning=tuning_of(package, configuration), exactness=exactness_levels(configuration),
                  quality_mode=quality_mode_of(configuration), activations=activations_of(configuration),
                  decisions=record, cache=cache,
                  identity=engine_identity_of(package, configuration) if record is not None else None)


def package_tuning(package, configuration):
    """tuning_of(), told to the active engine's (else the process's) policy (crit_plugins.kernels.use_tuning).
    Returns the folder or None."""
    from crit_plugins.kernels import use_tuning
    folder = tuning_of(package, configuration)
    use_tuning(folder)
    return folder


def package_decisions(package, configuration):
    """decisions_of(), told to the active engine's (else the process's) policy (crit_plugins.decisions.use_record).
    Returns the file or None."""
    from crit_plugins.decisions import use_record
    path = decisions_of(package, configuration)
    use_record(path, engine_identity_of(package, configuration) if path is not None else None)
    return path


def exactness_levels(configuration):
    """The exactness a configuration asks of its engine's rows, {"decode": level, "prompt": level}: configuration
    "exactness", a setting (strict, relaxed: crit_plugins.exactness.SETTING_LEVELS), one of Core's levels (declared,
    exact, row-exact, repeatable) for both phases, or a level for each, and for a phase it leaves out, or a
    configuration that states none, the default setting's (relaxed: repeatable rows in both phases). The quality mode
    gives no level. This is the one resolution of the levels: crit run completes a candidate's configuration with it, and
    Core's loader asks what it gives, so an engine loaded anywhere (crit serve, Eval, a package made outside a run)
    asks relaxed unless its configuration says otherwise. PluginError for anything else."""
    value = configuration.get("exactness")
    if value is not None and not isinstance(value, (str, dict)):
        raise PluginError('configuration "exactness" is a setting (strict, relaxed), a level (declared, exact, '
                          'row-exact, repeatable) or {"decode": level, "prompt": level}')
    from crit_plugins.exactness import setting
    try:
        return setting(value)
    except ValueError as error:
        raise PluginError(f'configuration "exactness": {error}') from None


def package_exactness(configuration):
    """The exactness a package asks of its rows (exactness_levels: its own, else relaxed's), told to the active
    engine's (else the process's) policy (crit_plugins.kernels.use_exactness): a plugin that can compute a phase's rows
    in more than one way takes its fastest that keeps the level asked (asks), and the loader refuses the engine where
    one keeps less. Returns the levels asked."""
    from crit_plugins.kernels import use_exactness
    return use_exactness(exactness_levels(configuration))


def activations_of(configuration):
    """The prompt activations a configuration asks its engine to serve (configuration "prompt_activations": what
    the build plan declared, crit_core.serving.prompt_activations' form), or None where it asks none. PluginError for
    another value."""
    value = configuration.get("prompt_activations")
    if value is None:
        return None
    from .serving import PROMPT_ACTIVATIONS, prompt_activations
    if not prompt_activations(value):
        raise PluginError(f'configuration "prompt_activations" is one of {", ".join(PROMPT_ACTIVATIONS)} for every '
                          'quantized format, or one per stored format ({"nvfp4": "stored", "fp8": "fp8"}), not '
                          f"{value!r}")
    return value


def headroom_of(configuration):
    """The device memory an engine's givers leave free at every moment (crit_plugins.memory's headroom): the
    configuration's vram_headroom_bytes, the run's VRAM headroom, which crit run writes into every candidate; Core's
    default (crit_plugins.memory.HEADROOM, which crit run and crit Eval take too) where it names none. PluginError for another
    value."""
    from crit_plugins.memory import HEADROOM
    value = configuration.get("vram_headroom_bytes")
    if value is None:
        return HEADROOM
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PluginError(f'configuration "vram_headroom_bytes" is the device memory left free at every moment, in '
                          f"bytes (an integer, 0 or more), not {value!r}")
    return value


def package_activations(configuration):
    """The prompt activations a package asks (activations_of), told to the active engine's (else the process's)
    policy (crit_plugins.kernels.use_activations): a projections plugin whose activation option for a format is left to
    choose takes the one asked, and the loader refuses the engine where its facts serve others
    (activation_problems). Returns the value or None."""
    from crit_plugins.kernels import use_activations
    return use_activations(activations_of(configuration))


def activation_problems(asked, facts):
    """Why an engine does not serve the prompt activations its configuration asks, or []: `facts` are the engine's
    (its model's info over its plugins' facts), whose prompt_activations say per stored format what its prompt rows
    multiply (an engine that states none multiplies no quantized format's rows)."""
    from .serving import activations_served
    served = facts.get("prompt_activations")
    if asked is None or activations_served(asked, served):
        return []
    chosen = facts.get("chosen") or {}
    why = f" ({'; '.join(f'{k}: {v}' for k, v in chosen.items())})" if chosen else ""
    return [f"its prompt rows multiply {json.dumps(served, sort_keys=True)}{why} where the configuration asks "
            f"{json.dumps(asked, sort_keys=True)} (prompt_activations: what the build plan declared): set the "
            "projections plugin's activation options to what is asked, or plan the activations it serves"]


def quality_mode_of(configuration):
    """The quality mode a configuration states, "speed" or "preserve" (configuration "quality_mode": the mode of the
    run that built the engine, which crit run writes into every candidate), or None where it states none.
    PluginError for anything else."""
    from crit_plugins.exactness import QUALITY_MODES
    mode = configuration.get("quality_mode")
    if mode is not None and mode not in QUALITY_MODES:
        raise PluginError(f'configuration "quality_mode" is one of {", ".join(QUALITY_MODES)}, not {mode!r}')
    return mode


def package_quality_mode(configuration):
    """The quality mode a package states (quality_mode_of), told to the active engine's (else the process's) policy
    (crit_plugins.kernels.use_quality_mode): a plugin whose precision option is left to choose takes the lower
    precision the speed mode starts from (an output head in FP8), and the stored precision in preserve. Without it
    every such option keeps the stored precision. Returns the mode or None."""
    from crit_plugins.kernels import use_quality_mode
    return use_quality_mode(quality_mode_of(configuration))


def selection(configuration, speculative=True):
    """The configuration's plugin selection in its full form (crit_plugins.assemble.normalize); speculative False
    empties the drafting slots, for an engine that decodes one token per target pass."""
    plugins = (configuration or {}).get("plugins")
    if plugins is None:
        raise PluginError("the configuration names no plugins: an engine is Core plus the plugins its plugins.use "
                          "names in every slot an engine fills (docs/PLUGINS.md)")
    chosen = normalize(plugins)
    if not speculative:
        dropped = {chosen["use"][slot] for slot in SPECULATIVE_SLOTS if chosen["use"].get(slot)}
        for slot in SPECULATIVE_SLOTS:
            if slot in chosen["use"]:
                chosen["use"][slot] = chosen["base"][slot] = None
        kept = set(chosen["use"].values()) | set(chosen["base"].values())
        chosen["options"] = {k: v for k, v in chosen["options"].items() if k not in dropped - kept}
    return chosen


def _described(model):
    """Core's description of the checkpoint (crit_core.model.open_model), None for a path that does not exist."""
    from .model import open_model
    return open_model(model) if Path(model).exists() else None


def model_config(model):
    """The checkpoint's config.json as a dict: the folder's, else the one Core derives from a GGUF's metadata
    (crit_core.model.open_model: a lone .gguf, or a folder holding one, is a whole model), else {}."""
    source = _described(model)
    return (source.json("config.json") if source is not None else None) or {}


def architecture_facts(model):
    """What the checkpoint's config.json (model_config: a GGUF's derived one) says of it, as facts plugins need:
    model_type:<type> (top level and the text section: text_config, else llm_config), architecture:<class> for each
    of its architectures, section:<key> for each section its config holds (an object at its root: text_config, an
    image encoder's vision_config), and the formats its matrices are stored in (stored_facts of its quantization
    config, wherever the checkpoint keeps that; stored:gguf for a GGUF's block formats)."""
    source, config = _described(model), model_config(model)
    if not config:
        return []
    facts = ["stored:gguf"] if source.format == "gguf" else stored_facts(source.quantization)
    from crit_core.model.config import ConfigError, text_section
    try:   # the text section by Core's rules: text_config, else a multimodal release's llm_config, over the root
        text = text_section(config)
    except ConfigError:
        text = {}
    for section in (config, text):
        if isinstance(section.get("model_type"), str) and section["model_type"]:
            facts.append("model_type:" + section["model_type"])
    for name in config.get("architectures") or []:
        if isinstance(name, str) and name:
            facts.append("architecture:" + name)
    from crit_plugins.manifest import FACT
    facts += ["section:" + key for key, value in config.items()
              if isinstance(value, dict) and value and FACT.fullmatch("section:" + str(key))]
    return list(dict.fromkeys(facts))


def takes_images(manifest, facts):
    """Whether a model plugin takes the images of a checkpoint with these facts (architecture_facts): it provides
    crit_plugins.IMAGES, and where its manifest narrows that to some checkpoints (images_when), one of those facts
    holds."""
    when = manifest.get("images_when") or []
    return IMAGES in manifest["provides"] and (not when or any(fact in facts for fact in when))


def stored_facts(quantization):
    """The formats a checkpoint's quantization config (crit_core.model.open_model's `quantization`) says its matrices
    are stored in, as facts: stored:nvfp4 (ModelOpt's NVFP4 and W4A16_NVFP4, compressed-tensors' nvfp4-pack-quantized,
    MLX's nvfp4), stored:fp8 (ModelOpt's and compressed-tensors' FP8, quant_method fp8), stored:mxfp8 and stored:mxfp4
    (microscaled blocks), stored:<method> for another quantization method (awq, gptq, bitsandbytes, ...), and
    stored:plain without one ({}). A checkpoint of mixed formats (ModelOpt's MIXED_PRECISION with its
    quantized_layers, compressed-tensors' config groups) has the fact of each format its layers use."""
    if not isinstance(quantization, dict) or not quantization:
        return ["stored:plain"]
    method = str(quantization.get("quant_method") or "").lower()
    names = {str(quantization.get(key) or "").lower() for key in ("quant_algo", "format", "mode")}
    for group in (quantization.get("config_groups") or {}).values():
        if isinstance(group, dict):
            names.add(str(group.get("format") or "").lower())
            names.add(str((group.get("weights") or {}).get("type") or "").lower())
    layers = quantization.get("quantized_layers")
    for layer in (layers.values() if isinstance(layers, dict) else ()):
        if isinstance(layer, dict):
            names.add(str(layer.get("quant_algo") or "").lower())
    found = []
    if any("nvfp4" in name for name in names):
        found.append("stored:nvfp4")
    if method == "fp8" or any(name.startswith("fp8") or name == "float-quantized" for name in names):
        found.append("stored:fp8")
    for block in ("mxfp8", "mxfp4"):
        if any(block in name for name in names):
            found.append("stored:" + block)
    if not found and method:
        found.append("stored:" + re.sub(r"[^a-z0-9_-]", "-", method))
    return found or ["stored:plain"]


# The tensor-core formats a CUDA compute capability brings, as facts plugins need: BF16 from 8.0, FP8 from 8.9 and
# block-scaled FP4 (NVFP4) from 10.0.
CUDA_FEATURES = (("cuda:bf16", 80), ("cuda:fp8", 89), ("cuda:fp4", 100))
_PROBED = {}


def cuda_capability(probe=None):
    """The compute capability (120 for 12.0) of the engine's GPU: from `probe`, a crit eval probe device file (its
    compute_capability, or its first device's), else by nvidia-smi of the GPU the engine runs on, the first that
    CUDA_VISIBLE_DEVICES names (an index or a UUID) or GPU 0 without it; None when unknown."""
    if probe is not None:
        found = probe.get("compute_capability") or next(
            (d.get("compute_capability") for d in probe.get("devices") or [] if isinstance(d, dict)), None)
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        gpu = visible.split(",")[0].strip() if visible and visible.strip() else "0"
        if ("nvidia-smi", gpu) not in _PROBED:
            import subprocess
            try:
                done = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", gpu],
                                      capture_output=True, text=True, timeout=20)
                lines = done.stdout.strip().splitlines() if done.returncode == 0 else []
                _PROBED[("nvidia-smi", gpu)] = lines[0].strip() if lines else None
            except (OSError, subprocess.SubprocessError):
                _PROBED[("nvidia-smi", gpu)] = None
        found = _PROBED[("nvidia-smi", gpu)]
    try:
        major, minor = (int(part) for part in str(found).split("."))
    except (TypeError, ValueError):
        return None
    return major * 10 + minor


def machine_facts(device, probe=None):
    """The device an engine serves on, as facts plugins need: device:<kind> and, for CUDA, its compute capability
    (cuda:sm_120) and the formats its tensor cores have (CUDA_FEATURES), from `probe` (a crit eval probe device file)
    or the machine. A feature Core cannot read is left out, so a plugin that needs it does not fit."""
    facts = ["device:" + device]
    if device == "cuda":
        capability = cuda_capability(probe)
        if capability:
            facts += [f"cuda:sm_{capability}"] + [fact for fact, least in CUDA_FEATURES if capability >= least]
    return facts


def registry_of(package):
    folder = Path(package) / FOLDER
    if not folder.is_dir():
        raise PluginError(f"{package} has no {FOLDER}/ folder: an engine package is its plugins and the "
                          f"{CONFIGURATION} whose plugins selection names them")
    return Registry.discover(folder)


def engine_device(registry, use, configuration):
    """The device an engine serves on: the configuration's "device", else the first of the model plugin's devices
    that every other computing plugin of the selection runs on (a model plugin lists its devices in the order it
    prefers them)."""
    if (configuration or {}).get("device"):
        return configuration["device"]
    model = use.get("model")
    if model is None or model not in registry:
        return DEVICE
    others = [registry[p]["devices"] for p in set(use.values()) if p and p != model and p in registry
              and HOST not in registry[p]["devices"] and registry[p]["devices"]]
    for device in registry[model]["devices"]:
        if all(device in devices for devices in others):
            return device
    return (registry[model]["devices"] or [DEVICE])[0]


def check_package(package, model, configuration=None, device=None, probe=None):
    """Check, without running any plugin code, that a package is an engine for `model` on `device` (engine_device
    when not given): its plugins and its configuration's selection fill every slot an engine fills, every need met,
    the device's facts from `probe` (a crit eval probe device file: a run's) or the machine, and its plugins call
    Core as this Core is called (crit_plugins.interface): an engine built for an earlier crit may not. Returns (use,
    order, options)."""
    configuration = read_configuration(package) if configuration is None else configuration
    exactness_levels(configuration)
    quality_mode_of(configuration)
    activations_of(configuration)
    headroom_of(configuration)
    chosen, registry = selection(configuration), registry_of(package)
    device = device or engine_device(registry, chosen["use"], configuration)
    checked = check(chosen, registry, architecture_facts(model) + machine_facts(device, probe), device=device)
    _refuse_outdated(package, registry, checked[1])
    return checked


def check_interface(package, configuration=None):
    """The part of check_package that needs neither the checkpoint nor the device: that the plugins a package's
    configuration selects call Core as this Core is called (crit_plugins.interface). crit pull asks it before it
    downloads a checkpoint. A plugin the package lacks is check_package's to refuse."""
    configuration = read_configuration(package) if configuration is None else configuration
    use, registry = selection(configuration)["use"], registry_of(package)
    _refuse_outdated(package, registry, {plugin for plugin in use.values() if plugin and plugin in registry})


def _refuse_outdated(package, registry, plugins):
    from crit_plugins.interface import problems
    outdated = problems([registry[plugin] for plugin in plugins], package)
    if outdated:
        raise PluginError("its plugins were written for another version of crit and would fail as they serve: "
                          + "; ".join(outdated[:4]) + (f"; and {len(outdated) - 4} more" if len(outdated) > 4 else "")
                          + ". Bring them up to this crit in a new candidate (crit plugins update), or serve the "
                          "engine with the crit it was built with")


# The folder crit serve --one-process names to its hosts for the files kept stores write themselves to, so the next
# engine's host reopens them (LoadContext.kept_file).
KEPT_FILES = "CRIT_KEPT_FILES"


class DryContext:
    """What a plugin's resolve() gets as `context` outside a load (resolve_package): LoadContext's description of
    the engine (package, model, config, configuration, context_tokens, device, speculative, model_file) without its
    services: no device memory, scratch, graphs or host, since nothing is made."""

    serving = cache = None

    def __init__(self, package, model, configuration, context_tokens=None, device=DEVICE, speculative=True):
        self.package, self.model = Path(package), Path(model)
        self.config = model_config(self.model)
        self.configuration = dict(configuration)
        self.policy = policy_of(self.package, self.configuration)   # what the engine's plugins would be given
        self.context_tokens = int(context_tokens) if context_tokens else None
        self.device, self.speculative = device, bool(speculative)

    def model_file(self, name):
        return self.model / name

    def working(self, what, done=None, total=None):
        pass


def resolve_package(package, model, configuration=None, *, context_tokens=None, speculative=True, device=None,
                    probe=None):
    """What a package's engine for `model` will state of itself, before any load: check_package's checks, then each
    selected plugin's resolve() (crit_plugins.assemble.resolve) over a DryContext, the checkpoint's headers read and
    no weight, no device touched. Returns {"facts": {key: value}, "by": {key: plugin}}: the loader holds the loaded
    engine to it, and crit run checks a candidate's plan against it before any load (kv_bytes_per_token)."""
    configuration = read_configuration(package) if configuration is None else configuration
    chosen, registry = selection(configuration, speculative), registry_of(package)
    device = device or engine_device(registry, chosen["use"], configuration)
    use, order, options = check(chosen, registry, architecture_facts(model) + machine_facts(device, probe),
                                device=device)
    context = DryContext(package, model, configuration, context_tokens, device, speculative)
    with context.policy.active():
        return resolve_selection(registry, use, order, options, context)


def sampling_fields(registry, use):
    """The sampling fields the engine applies: Core's, and the ones its sampler plugin provides."""
    sampler = use.get("sampler")
    provided = set(registry[sampler]["provides"]) if sampler else set()
    extra = [field for fact, fields in SAMPLER_FIELDS.items() if fact in provided for field in fields]
    return tuple(field for field in SAMPLING if field in CORE_SAMPLING or field in extra)


def capabilities(package, model, configuration=None):
    """The serving capabilities of a package's engine for `model` (crit_core.serving.capabilities): the contract
    every engine serves, the sampling fields its sampler adds, plain decoding when it drafts, structured output and
    forced calls where Core can match the tokenizer's bytes (constrains), and what the model's chat templates teach
    (tools, reasoning, template variables)."""
    from crit_core.model import open_model
    from crit_core.text import load_model_text
    configuration = read_configuration(package) if configuration is None else configuration
    chosen = selection(configuration)
    text = load_model_text(open_model(Path(model)).files, clock=None)
    speculative = any(chosen["use"].get(slot) for slot in SPECULATIVE_SLOTS)
    registry = registry_of(package)
    kept = CANVAS not in registry[chosen["use"]["model"]]["provides"] and \
        constrains(text, text.generation.stop_token_ids)
    images = takes_images(registry[chosen["use"]["model"]], architecture_facts(model))
    # a model plugin's own tool-call and reasoning syntax, declared in its manifest: read, never imported, here
    declared = registry[chosen["use"]["model"]].get("tool_format")
    reasoning = registry[chosen["use"]["model"]].get("reasoning_format")
    return serving_capabilities(text, sampling_fields(registry, chosen["use"]), concurrent=True, logprobs=True,
                                score=True, plain=speculative, grammars=kept, constraints=kept, images=images,
                                completion=True, prompt_cache=True,
                                tool_format=":".join(declared) if declared else None,
                                reasoning_format=":".join(reasoning) if reasoning else None)


def _text_format(package, configuration, key, kind):
    from crit_plugins.assemble import load_module
    configuration = read_configuration(package) if configuration is None else configuration
    manifest = registry_of(package)[selection(configuration)["use"]["model"]]
    if not manifest.get(key):
        return None
    file, name = manifest[key]
    found = getattr(load_module(manifest, file), name, None)
    if not isinstance(found, kind):
        raise PluginError(f"{manifest['id']}: {key} {file}:{name} is no crit_core.text.{kind.__name__}")
    return found


def tool_format(package, configuration=None):
    """The crit_core.text.ToolFormat the package's model plugin names as its `tool_format` (FILE.py:NAME in its
    manifest), imported from the plugin, or None when it names none: the calls crit serve parses for a model whose
    chat template writes a syntax crit_core.text.tools does not register."""
    from crit_core.text.tools import ToolFormat
    return _text_format(package, configuration, "tool_format", ToolFormat)


def reasoning_format(package, configuration=None):
    """The crit_core.text.ReasoningFormat the package's model plugin names as its `reasoning_format` (FILE.py:NAME),
    imported from the plugin, or None when it names none: the markers crit serve splits reasoning from the reply by,
    for a model whose chat template uses markers crit_core.text.reasoning does not register."""
    from crit_core.text.reasoning import ReasoningFormat
    return _text_format(package, configuration, "reasoning_format", ReasoningFormat)


def constrains(text, stop_tokens):
    """Whether Core keeps the model's replies to constraints: its matchers need every token's exact bytes
    (crit_core.constraints.constrainable) and a stop token to end a constrained reply."""
    from crit_core.constraints import constrainable
    return bool(stop_tokens) and constrainable(text.tokenizer)


DATA_URL = re.compile(r"data:(image/[A-Za-z0-9.+-]+);base64,(.*)", re.S)


def request_images(request):
    """The images of a request's messages in order (crit_plugins.Image), decoded from their base64 data: URLs: Core
    fetches no URL, so any other source is refused (RequestRejected)."""
    found = []
    for message in request["messages"]:
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            if part.get("type") != "image_url":
                continue
            source = part.get("image_url") or {}
            url = source.get("url") if isinstance(source, dict) else source
            match = DATA_URL.fullmatch(url) if isinstance(url, str) else None
            if not match:
                raise RequestRejected("Core's adapter takes images as base64 data: URLs: it fetches no URL")
            try:
                data = base64.b64decode(match[2], validate=True)
            except binascii.Error:
                raise RequestRejected("an image's data: URL does not hold base64") from None
            found.append(Image(data, match[1], (source.get("detail") if isinstance(source, dict) else None) or "auto"))
    return found


def reply_end(tokenizer, stop_tokens):
    """The stop token that ends a constrained reply: the tokenizer's EOS when it is one, else the lowest."""
    return tokenizer.eos_token_id if tokenizer.eos_token_id in stop_tokens else min(stop_tokens)


def serving_problems(info, speculative, fields):
    """Why the model's info falls short of the contract every engine serves, or []."""
    problems = []
    if not info.get("token_logprobs") or int(info.get("max_top_logprobs") or 0) < TOP_LOGPROBS:
        problems.append(f"info() reports token_logprobs with max_top_logprobs of at least {TOP_LOGPROBS} "
                        "(chat-logprobs-v1)")
    lacking = [key for key in ("scoring", "query_scoring", "replay") if not info.get(key)]
    if lacking:
        problems.append(f"info() declares no {', '.join(lacking)}: every engine scores fixed text (chat-score-v1)")
    support = info.get("sampling") or {}
    unapplied = [field for field in fields if not support.get(support_flag(field))]
    if unapplied:
        problems.append(f"info()'s sampling does not apply {', '.join(unapplied)}")
    if bool(info.get("speculative")) != speculative:
        problems.append(f"info() declares speculative {bool(info.get('speculative'))}, but the selection "
                        f"{'drafts' if speculative else 'drafts nothing'}")
    if speculative and not info.get("plain"):
        problems.append("info() declares no plain: an engine that drafts also decodes one token per target pass on "
                        "request (chat-plain-v1)")
    return problems


# A folder for files plugins can build again (LoadContext.cache): an engine's server names it
# (crit_api.residency.host_environment), crit run a folder of the run.
PLUGIN_CACHE = "CRIT_PLUGIN_CACHE"


class LoadContext:
    """What every plugin's factory and memory() get as `context`: the package, the checkpoint (`model`, its config.json
    as `config`), the configuration, the context the engine serves (`context_tokens`, None for the model's own), the
    device and its memory (`memory`: crit_plugins.memory's object for the device, the one every plugin reads and moves
    device memory through), the engine's scratch on it (`scratch`: crit_plugins.memory's Scratch, the bytes every
    plugin's calls compute in, one after another), its graph pool (`graphs`: the one memory pool Core's round driver and
    prompt graphs capture the engine's graphs into), the host (`host`: crit_plugins.host's object, the process's cores,
    worker pool and in-stream handoffs), what the load takes from files (`reads`: crit_plugins.load_reads' LoadReads,
    which reads ahead of the load; the model plugin ends it with finish() once every weight is loaded, before it
    measures or captures), a folder for files a plugin can build again from the checkpoint and reopen at the next load
    (`cache`: the policy's, the PLUGIN_CACHE environment variable's unless the load names one, which crit run sets to a
    folder of the run; None where none is given, and a plugin then keeps nothing between loads), the tensors plugins
    made from the checkpoint and keep there (`prepared`: crit_plugins.prepared's Prepared, find() and keep()), the
    engine's policy (`policy`, crit_plugins.policy: what its configuration asks of its plugins, which the module
    functions they call answer from), whether it drafts (`speculative`) and, under crit serve, crit serve's model
    context (`serving`: verified model files, device leases that stay loaded when the engine is built again; None in
    process). A plugin says what a long step of its load is doing with `working(what, done=None, total=None)`, and keeps
    a host-side store it builds from the checkpoint for the next engine built for the model with `keep(name, key, build,
    close=None, nbytes=None)` (crit_core.kept). kept: the in-process keeper the stores go to where crit serve's model
    pool does not take them (crit eval's engines, eval_v1); without either, a kept store is closed with the engine."""

    def __init__(self, package, model, configuration, context_tokens=None, device=DEVICE, speculative=True,
                 serving=None, kept=None, policy=None, max_concurrent_requests=None):
        self.package, self.model = Path(package), Path(model)
        self.config = model_config(self.model)
        self.configuration = dict(configuration)
        self.policy = policy if policy is not None else policy_of(self.package, self.configuration)
        self.context_tokens = int(context_tokens) if context_tokens else None
        self.device, self.speculative, self.serving = device, bool(speculative), serving
        self.kept, self._own_kept, self._held = kept, kept is None, []
        self.memory = memory_of(device)
        self.scratch = self.memory.scratch()
        self.host = host_of()
        self.cache = self.policy.cache
        self.settled = False   # the load is over, the captures and warm requests it leaves for after it too
        self._graphs = None
        from crit_plugins.load_reads import LoadReads
        from crit_plugins.prepared import Prepared
        from crit_plugins.steps import Steps
        self.reads = LoadReads(device, self.memory)
        self.prepared = Prepared(self.cache, self.reads)
        # The engine's step plan: what Core decides of its steps (lanes, waiting places, spans, the release threshold)
        # and its prompt-step budgets, which Core's step engine tells each step's time.
        self.steps = Steps(max_concurrent_requests, release_override(self.configuration), self.memory, device)

    def fingerprint(self):
        """The engine fingerprint (crit_plugins.fingerprint.engine_fingerprint over this load's checkpoint and
        configuration, its kernels and decisions as they stand when asked): the one copy every reader of state kept
        beyond the process uses. None until the engine has settled: captures left for after the load still choose
        kernels and time decisions, so an earlier answer would depend on when the first request came."""
        from crit_plugins.fingerprint import engine_fingerprint
        return engine_fingerprint(self.model, self.configuration, self.device) if self.settled else None

    @property
    def graphs(self):
        """The engine's memory pool for captured graphs (torch's handle; made at its first use, None where the
        device has none): its graphs never run at once, so every round and prompt chunk captured into it reuses
        the temporaries' bytes of the others, and the pool holds the largest graph's instead of their sum."""
        if self._graphs is None:
            self._graphs = self.memory.pool("core", "graphs")
        return self._graphs

    def model_file(self, name):
        """A file of the checkpoint: crit serve's verified copy when served, else the model folder's."""
        return Path(self.serving.model_file(name)) if self.serving is not None else self.model / name

    def kept_file(self, name, key):
        """The file a kept store may write itself to and reopen from in a later process, or None: under crit serve
        --one-process each engine's host ends with it (crit_api.residency), so a store kept for the next engine
        outlasts its process as a file (KEPT_FILES, the folder the server names; a store that reopens a complete file
        instead of building it again, an expert source's bundle store); elsewhere None and keep() holds it in the
        process."""
        folder = os.environ.get(KEPT_FILES)
        if not folder:
            return None
        from .kept import key_digest
        safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in str(name))
        return Path(folder) / f"{safe}-{key_digest(key)[:16]}.store"

    def keep(self, name, key, build, close=None, nbytes=None):
        """A host-side store the plugin builds from the checkpoint, kept for the next engine built for the same model
        in this host (crit_core.kept.Kept.keep): `key` names everything its bytes depend on (any JSON value; the
        model's identity is the keeper's), build() makes it, close(value) frees it once the keeper lets it go. The
        store kept under the name with that key comes back as it was left, so the plugin must not change or close
        it; under crit serve it is crit serve's model pool's (crit_api.models.ModelPool), in crit eval's engines
        (eval_v1) the process's until eval_release(), else the engine's, closed with it."""
        keep = getattr(self.serving, "keep", None)
        if callable(keep):
            return keep(name, key, build, close, nbytes)
        if self.kept is None:
            from .kept import Kept
            self.kept = Kept()
        value = self.kept.keep(name, key, build, close, nbytes)
        self._held.append(str(name))
        return value

    def keeping(self, name):
        """The host bytes of the store kept as `name` that no engine holds: host memory a plugin choosing where its
        store goes counts as free, since its keep() gets that store back or frees it first."""
        keeping = getattr(self.serving, "keeping", None)
        if callable(keeping):
            return keeping(name)
        return self.kept.nbytes(name) if self.kept is not None else 0

    def drop_kept(self, name):
        """Close the store kept as `name` where no engine holds it: a plugin that will not ask for it (its store
        goes elsewhere this time) frees that memory before it plans its own."""
        drop = getattr(self.serving, "drop_kept", None)
        if callable(drop):
            drop(name)
        elif self.kept is not None:
            self.kept.drop(name)

    def close(self):
        """The engine is closed, or its load failed: no file is read any more, the prepared tensors that wait are
        written, and the scratch and the kept stores go."""
        self.reads.finish()
        self.prepared.close()
        self.scratch.close()
        self.release_kept()

    def release_kept(self):
        """The engine's kept stores go back to their keeper, and the ones only it kept are closed."""
        held, self._held = self._held, []
        if self.kept is not None:
            for name in held:
                self.kept.release(name)
            if self._own_kept:
                self.kept.close()

    def working(self, what, done=None, total=None):
        """A plugin's word on a long step of the load (a store of tens of gigabytes built from the checkpoint,
        kernels compiled): what it is doing and, where it counts, how far it is. Under crit serve the host passes it
        on: crit serve prints where the load stands, and a load that keeps reporting is not timed out while its work
        advances. In process it does nothing. Cheap to call often: the host sends at most one a second."""
        report = getattr(self.serving, "working", None)
        if callable(report):
            report(what, done, total)


def load(package, model, configuration=None, *, context_tokens=None, speculative=True, device=None, serving=None,
         library=None, kept=None, cache=None, max_concurrent_requests=None, pending_timeout=None):
    """The package's engine for `model`: its selection assembled as a whole engine on `device` (crit_plugins.assemble;
    engine_device when not given; every plugin on a device speaks its slot's device form, crit_plugins.device) and its
    model plugin run on Core's concurrent runtime (StepEngine; `library` is crit_core_steps, else
    CRIT_CORE_STEP_LIBRARY). configuration: the package's configuration.json unless given (a run's candidate, an
    ablation's variant). A model plugin that cannot batch or falls short of the serving contract is refused, its
    plugins closed again, and so is one that does not use its slots: it must ask the placement plugin where its
    tensors live, and every computing slot of the selection must take part in a first request (slot_problems), and
    on CUDA it may hold no more device memory than its placement plans put there (plan_problems). Once every factory
    has run, the memory torch's allocator holds cached for nothing (the load's temporaries) goes back to the device
    (release_cached), before the engine opens (its native rounds capture) and before the plan check measures; the
    engine's telemetry carries the device memory at both points ("load"). The device's memory (crit_plugins.memory)
    is told when the load starts and when it is over: once the warm requests ran, its givers take what the load
    left (serve()), and a census says which plugin holds what of torch's bytes; the engine's telemetry carries the
    device as it stands ("memory") and the host ("host": crit_plugins.host's cores, pool and handoffs). The
    engine's facts carry the plugins it runs. kept: the in-process keeper of the plugins' host-side stores
    (LoadContext.keep), which outlives the engine.

    The engine's close proves the device got its memory back (crit_plugins.lifetime): once the engine dropped every
    reference it held, every elastic range, giver and captured graph its load made is gone and torch's bytes are at
    their level before the load (what the process keeps for every engine named apart). A close that did not return
    it warns (raises under CRIT_CLOSE_CHECK=raise), its report is the closed engine's telemetry's "close", and the
    next load on the device refuses to start beside it (LeakingClose, the report its message), as does a load that
    failed and kept what it made.

    The engine's policy (policy_of: what its configuration asks of its plugins; cache: the folder for files they can
    build again, else PLUGIN_CACHE's) is its own: it is active while the engine loads and around every call Core
    makes into its plugins after (StepEngine's scope), and the engine carries it (`engine.policy`), so two engines in
    one process never see each other's.

    Core schedules the engine's requests (crit_core.native.StepEngine): max_concurrent_requests caps the requests its
    runtime holds at once, running and waiting for a lane (crit serve's --max-concurrency; None: as many as the model
    plugin takes), pending_timeout bounds how long one waits for a lane (None: no deadline), and waiting requests are
    admitted by their priority (generate's priority)."""
    package = Path(package)
    configuration = read_configuration(package) if configuration is None else dict(configuration)
    policy = policy_of(package, configuration, cache)
    # The start's clock and its caches' entries (crit_core.start): the engine's telemetry carries it as load.start.
    start = Start(policy.cache)
    full_speed()   # every process that loads an engine keeps its speed behind another window (crit_core.machine)
    with policy.active():
        return _load(package, model, configuration, policy, context_tokens=context_tokens, speculative=speculative,
                     device=device, serving=serving, library=library, kept=kept,
                     max_concurrent_requests=max_concurrent_requests, pending_timeout=pending_timeout, start=start)


_FULL_SPEED = {}   # the process's answer, asked once: whether Windows took the opt-out from power throttling


def full_speed():
    """Opt the process out of Windows' power throttling once (crit_core.machine.keep_full_speed), before its first
    engine loads: Core's load does it for every caller (crit serve's host, crit run, crit eval in process, the
    tools that load an engine), so no engine slows while its window is in the background. Returns whether it held."""
    if "held" not in _FULL_SPEED:
        from .machine import keep_full_speed
        _FULL_SPEED["held"] = keep_full_speed()
        if not _FULL_SPEED["held"]:
            print("crit_core: Windows refused full-speed scheduling; the engine slows while its window is in the "
                  "background", file=sys.stderr, flush=True)
    return _FULL_SPEED["held"]


def _load(package, model, configuration, policy, *, context_tokens, speculative, device, serving, library, kept,
          max_concurrent_requests=None, pending_timeout=None, start=None):
    """load()'s body, with the engine's policy active. start: the load's clock (crit_core.start.Start), each step
    timed as one of its phases."""
    start = start or Start(policy.cache)
    asked_activations = policy.activations
    chosen = selection(configuration, speculative)
    registry = registry_of(package)
    device = device or engine_device(registry, chosen["use"], configuration)
    from crit_plugins import compiles
    context = LoadContext(package, model, configuration, context_tokens, device, speculative, serving, kept, policy,
                          max_concurrent_requests)
    # what the model plugin declares it can take of Core's step settings (its manifest's steps): Core decides within
    if chosen["use"].get("model") in registry:
        context.steps.capable(registry[chosen["use"]["model"]].get("steps"))
    memory = context.memory
    # The device's level before the load, which the engine's close is measured against; refused beside an earlier
    # close that did not return its memory (crit_plugins.lifetime), before anything is made.
    opened = lifetime.open(memory)
    # The device memory the givers leave free at every moment is the run's headroom, the device's to keep: no plugin
    # sizes or tunes it (crit_plugins.memory's step frames).
    memory.headroom = headroom_of(configuration)
    memory.load()
    before = device_bytes(device)
    record = start_record(package, model, configuration, context)   # what the engine's earlier starts found out
    settles = configuration.get("decisions", "") is not None   # null: every load measures every decision
    if settles:
        policy.decisions.follow(record.decisions)
    calls = Calls()
    known = architecture_facts(model) + machine_facts(device)
    # What the plugins say the engine will be before any of them is made (their resolve()): the loaded engine is held
    # to it below, so the answer crit run checks a plan against before any load is the one every load gives.
    # every compile from here to the engine's close: one after load says what changed since the load's (Watch)
    recording = compiles.record()
    try:
        context.reads.follow(record.reads(load_files(context)))   # what such a start read last, from here on
        start.lap("setup")   # the context, the device's memory and the facts
        resolved = resolve_selection(registry, *check(chosen, registry, known, device=device), context)
        start.lap("resolve")
        assembly = assemble(chosen, registry, context, known, device=device, observe=calls,
                            measure=lambda: context.reads.allocated(lambda: device_bytes(device)))
        context.reads.finish()
        start.lap("plugins")
        for plugin_id, seconds in assembly.seconds.items():
            start.plugin(plugin_id, seconds)
    except BaseException as failure:   # what the plugins made is closed (assemble): the device has it back
        recording.stop()
        try:
            context.close()
        finally:
            _returned_after(opened, failure)
        raise
    # The engine's plugins, followed to the close: one still alive then is named with what holds it.
    opened.watch({**assembly.instances, "model": assembly["model"]})
    engine = None
    try:
        step_model = assembly["model"]
        problems = model_problems(step_model)
        if not problems:
            drafts = any(assembly.get(slot) is not None for slot in SPECULATIVE_SLOTS)
            problems = serving_problems(step_model.info(), drafts, sampling_fields(registry, assembly.use))
        if not problems and not calls["placement"]:
            problems = ["it never asked the placement plugin where its tensors live"]
        # The plugins' own facts (prompt_activations, ...), where the model's info states none of its own.
        stated = step_model.info()
        facts = {key: value for key, value in assembly.facts().items() if key == "plugins" or key not in stated}
        from crit_plugins.kernels import record_shapes   # the shapes the next build of its kernels compiles for
        record_shapes({**assembly.facts(), **stated}.get("matrices"))
        # The model's own word counts last: a checkpoint its plugin takes images of by its facts, and this one
        # lacks what the plugin reads (its info states images false), serves none.
        if takes_images(registry[assembly.use["model"]], known) and stated.get("images") is not False:
            facts["images"] = True
            if not callable(getattr(step_model, "prepare", None)):
                problems.append(f"it provides {IMAGES} but has no prepare(ids, images, cancelled)")
        if (CANVAS in registry[assembly.use["model"]]["provides"]) != (stated.get("constraints") is False):
            problems.append(f"a model plugin provides {CANVAS} exactly where its info() states constraints false")
        if problems:
            raise PluginError(f"{assembly.use['model']}: Core cannot serve it: " + "; ".join(problems))
        short = exactness_shortfalls(assembly.exactness())
        if short:
            raise PluginError("the engine keeps less than it asks: " + "; ".join(short) + ". Set the plugin's option "
                              "to a way that keeps the level, have a plugin that states no level state the one its "
                              "rows keep, or ask for the level the engine keeps (docs/PLUGINS.md#exactness)")
        wrong = activation_problems(asked_activations, {**facts, **stated})
        if wrong:
            raise PluginError("the engine is not what it is asked: " + "; ".join(wrong))
        unresolved = resolution_problems(resolved, {**assembly.facts(), **stated})
        if unresolved:
            raise PluginError("the engine is not what its plugins resolved it to be before the load: "
                              + "; ".join(unresolved) + ". A plugin's resolve() and its load disagree: fix the one "
                              "that is wrong")
        def held():
            """torch's bytes now and `other`: what neither torch nor an elastic range holds and is not free (the
            process's CUDA context, modules and graphs, other processes), so the load says which stage took it."""
            found, now = device_memory(device), memory.report()
            return found if found is None or now is None else {**found, "other": now["other"]}
        load = {"made": held(), "released_cached": release_cached(device), "resolved": dict(resolved["facts"])}
        # The engine's description with every value's source (crit_core.spec), the one the load was held to
        from .spec import spec_of
        load["spec"] = spec_of(package, model, configuration, resolved, context_tokens=context.context_tokens,
                               speculative=speculative)
        from crit_plugins.assemble import PRICES
        prices = {name: item["value"] for name, item in load["spec"]["values"].items() if name in PRICES}
        if prices:   # what crit Eval sizes the engine by (crit_core.serving.engine_facts: spec_prices)
            facts["spec_prices"] = prices
        # The engine is its spec: every resolved value as resolved, the context it is asked for at least
        from .spec import differences
        unlike = differences(load["spec"], {**assembly.facts(), **stated})
        if unlike:
            raise PluginError("the engine is not its spec (crit_core.spec, telemetry load.spec): " + "; ".join(unlike))
        load["opened"] = held()
        # The plugin objects themselves, past the loader's counting proxies: a frame is Core's call, not the
        # model's use of a slot. One object in two slots is told once.
        frames = list({id(part): part for part in (
            unwrap(assembly.get(slot)) for slot, chosen in assembly.use.items()
            if chosen is not None and slot != "model") if part is not None}.values())
        frames.append(context.steps)   # (last: its clock starts beside the model's step)
        watched = {}   # the compile watch Core keeps once the engine serves (crit_plugins.compiles)

        def telemetry():
            found = {**assembly.telemetry(), "load": dict(load)}
            if "start" in load:   # a file is written after the load, or could not be
                found["load"]["start"] = {**load["start"], "prepared": context.prepared.report()}
            if watched.get("compiles") is not None:   # what the engine compiled since its load was over
                found["core"] = {**(found.get("core") or {}),
                                 "compiles_after_load": watched["compiles"].report()}
            device_now = memory.report()
            if device_now is not None:
                found["memory"] = device_now
            found["host"] = context.host.report()
            found["decisions"] = policy.decisions.report()
            return found
        kernel_record = []   # record_kernels' engine, recorded again at the close (a kernel first used serving)

        def close():   # the watches of the device's memory and of compiles, the engine's plugins, then the scratch
            if kernel_record and kernel_record[0]:
                from crit_plugins.kernels import record_kernels
                record_kernels(*kernel_record[0], triton=getattr(recording, "triton", ()))
            memory.unwatch()
            if watched.get("compiles") is not None:
                watched.pop("compiles").stop()
            recording.stop()
            try:
                assembly.close()
            finally:
                context.close()
                memory.retire_pool()   # the step pool's segments go back with it: the next load's steps take a new one
        def health():   # a host handoff that failed (its job threw, or ran past the job budget) ends the engine
            failed = context.host.failures()
            return "; ".join(f"the host handoff {label} failed: {why}" for label, why in failed.items()) or None
        start.lap("checks")
        engine = StepEngine(step_model, library, facts=facts, close=close, telemetry=telemetry, frames=frames,
                            relieve=memory.relieve, health=health, memory=memory, timed=context.steps.observe,
                            scope=policy.active, max_concurrent_requests=max_concurrent_requests,
                            pending_timeout=pending_timeout, returned=opened.close)
        start.lap("open")   # Core's runtime over the model: its native rounds capture
        engine.policy, engine.steps = policy, context.steps
        # An engine dropped without close() leaves the device (crit_plugins.lifetime: measured at the next load),
        # instead of staying open beside every later engine, whose closes would then go unjudged.
        weakref.finalize(engine, opened.dropped)
        weakref.finalize(engine, recording.stop)   # and its compile recording ends with it
        # Round captures left for after the load (crit_plugins.rounds.captures "background"): the warm requests
        # that size the step arena (the largest prompt and score steps) run now, the others once the captures are
        # done, on their thread (start_later's after), so the load runs no eager rounds it need not
        later = getattr(getattr(engine, "rounds", None), "later", None) is not None
        # A load that captures later (crit serve's) takes the answers of an earlier start that passed its first
        # request's checks (crit_core.start_record): the checks are the same code on the same files, and the steps the
        # sizing requests took size the arena as they did then. Every warm request then runs after the captures.
        known = record.most(load_sizes(context)) if later else None
        if known is None:
            problems = slot_problems(engine, assembly.use, calls, contracts=registry.contracts)
            if problems:
                raise PluginError(f"{assembly.use['model']}: the engine is not its plugins: " + "; ".join(problems))
            load["warmed"] = warm_requests(engine, largest=context.steps.largest(), only="sizing" if later else None)
            if later:
                record.keep_most(load_sizes(context), memory.most)
                start.load_checks = 1
        else:
            for kind, took in known.items():
                memory.most[kind] = max(memory.most.get(kind, 0), took)
            load["warmed"], load["checks"] = [], "kept"
        start.lap("warm")
        def fallbacks():
            """The fallbacks the engine took once it opened (its round driver's plain steps, a kernel its warm requests
            first asked for) join the facts it serves, beside the ones its load recorded."""
            took = assembly.facts()
            engine.facts.update({key: took[key] for key in ("kernels", "plain_steps")
                                 if took.get(key) and key not in stated})
        fallbacks()
        from crit_plugins.kernels import record_kernels   # the kernels' order, CUDA variants and Triton compiles
        kernel_record.append(record_kernels(triton=getattr(recording, "triton", ())))   # for the next start
        load["warm"] = held()
        # The step arena: what the warm requests' steps took from Core's allocator (the largest prompt and score
        # steps among them), or the model's word for its deepest step (info's step_bytes, a step at a position no
        # warm request reaches), whichever is more. The givers keep it free whenever no step holds it.
        load["arena"] = memory.size_arena(step_model.info().get("step_bytes"))
        # What the warm requests left in torch's cache (their intermediates, a long prompt chunk's workspaces) goes back
        # to the device too: Core reads the device's free memory, and the engine keeps only what it plans.
        load["released_after_warm"] = release_cached(device)
        # The load is over. The memory it left is the plan's remainder: the device's givers (an elastic expert cache)
        # take it now, sized on the device's live free memory and not on a guess made before the model ran.
        load["settled"] = memory.serve()
        # Another program takes device memory, or a host handoff fails: the engine's next step is its own, where
        # the memory goes back or the engine ends, also while Core launches its rounds without it.
        memory.watch(engine.ask_step, also=lambda: bool(context.host.failures()))
        engine.plugins = {plugin: assembly.instances[plugin] for plugin in assembly.order}
        memory.census(engine.plugins)
        after = device_bytes(device)
        load["checked"] = held()
        problems = plan_problems(calls.plans, None if after is None else after - (before or 0),
                                 assembly.declared_device(), assembly.unmeasured())
        if problems:
            raise PluginError(f"{assembly.use['model']}: the engine is not where its plan put it: " + "; ".join(problems))
        # The checks passed: the counting proxies leave the hot path, each plugin calling the others' objects directly.
        assembly.unobserve()
        # The load is over: from here on a kernel compile or extension build is a request's (its first token waits
        # for it), which every plugin should have done at load. Core watches for them while the engine lives and its
        # telemetry says what compiled (core.compiles_after_load), which crit run serve --check fails.
        ahead = getattr(assembly, "ahead", None)
        if ahead is not None:   # the Triton compiles made ahead end with the load, before the watch
            load["triton_ahead"] = ahead.finish()
        from crit_plugins.compiles import Watch
        watched["compiles"] = Watch()
        # an engine dropped without its close stops watching compiles once it is collected, as its close would
        weakref.finalize(engine, _stop_watch, watched)
        start.lap("settle")   # the arena, the givers, the census and the plan's check
        load["start"] = {**start.report(), "reads": dict(context.reads.counts)}
        record.keep_reads(load_files(context), context.reads.order())

        def keep_decisions():   # for the later starts; a start that built something measured a slower engine
            if settles and not slowed(load["start"]):
                record.keep_decisions(policy.decisions.known())
        keep_decisions()
        # Round captures left for after the load (crit_plugins.rounds.captures "background") start now: the engine
        # serves meanwhile, its decode steps through step()
        def warm_later():
            try:
                fallbacks()   # captures that failed
                load["warmed"] = load["warmed"] + warm_requests(engine, largest=context.steps.largest(),
                                                                only="rest" if known is None else None)
                fallbacks()
                keep_decisions()   # with those the captured rounds were timed for
                # what those requests compiled was the load's: the watch starts anew after them
                if watched.get("compiles") is not None:
                    watched.pop("compiles").stop()
                    watched["compiles"] = Watch()
            finally:
                load["warming"], context.settled = False, True
        # load.warming: the captures and warm requests left for after the load still run (crit run serve --check
        # waits for them before its requests, as a served engine's first requests come after them)
        load["warming"] = True
        load["captures_later"] = bool(later and engine.start_later(warm_later))
        if not load["captures_later"]:
            load["warming"], context.settled = False, True
        return engine
    except BaseException as failure:
        if engine is not None:
            # Measured quietly: the failure's traceback still holds this frame and the plugins it refers to, so a
            # leak is only recorded, and the next load measures it again once the traceback is gone (refuse()).
            engine._returned = lambda: opened.close(quiet=True)
            engine.close()
        else:
            recording.stop()
            try:
                assembly.close()
            finally:
                try:
                    context.close()
                    memory.retire_pool()
                finally:
                    _returned_after(opened, failure)
        raise


def _stop_watch(watched):
    """The compile watch of an engine collected without its close (a weakref finalizer: it holds no engine)."""
    found = watched.pop("compiles", None)
    if found is not None:
        found.stop()


def _returned_after(opened, failure):
    """A load that failed before its engine was made closed what it made: measured as a close is, quietly (the
    failure's traceback still holds the loader's frame and what it refers to), so a leak is recorded and the next
    load measures it again once the traceback is gone and refuses beside it if it holds (crit_plugins.lifetime's
    refuse). The load's own failure is the one raised."""
    opened.close(quiet=True)


# What a placement plan need not list: the small tensors (norms, tables) and the workspace a model keeps, as a share of
# the plan's device bytes plus a fixed amount.
PLAN_SLACK = (0.05, 64 << 20)


def plan_problems(plans, held, declared=0, unmeasured=()):
    """Why the model's device memory breaks its placement plans, or []: `held` is what the engine allocated on the
    device while it loaded and served its first requests, the plans' device bytes what its plugins asked to put
    there, `declared` the device bytes the plugins' own memory counts (Assembly.declared_device: each declaration at
    most what its factory was measured to take; `unmeasured` the plugins counted at their declaration); a model may
    hold PLAN_SLACK more."""
    if held is None:
        return []
    planned = sum(size for tensors, places in plans for name, size in tensors.items() if places.get(name) == "device")
    planned += int(declared or 0)
    if held <= planned * (1 + PLAN_SLACK[0]) + PLAN_SLACK[1]:
        return []
    counted = f"; unmeasured, counted at their declarations: {', '.join(unmeasured)}" if unmeasured else ""
    return [f"it holds {held / 2**30:.2f} GiB on the device, and its placement plans put {planned / 2**30:.2f} GiB "
            f"there (its plugins' own memory included, each declaration at most what its factory took{counted}): "
            "every tensor the engine keeps on the device (weights, KV, state) goes through the placement plugin's "
            "plan, and a plugin's own workspaces through its memory()"]


# The slots a first request must reach: every filled slot that computes. Policy slots decide, and may stay idle in a
# request (the placement plugin is asked at load).
def used_slots(use, contracts):
    return [slot for slot, plugin in use.items() if plugin and slot != "model" and not contracts.is_policy(slot)]


def slot_problems(engine, use, calls, prompt_tokens=8, output_tokens=2, contracts=None):
    """Why the engine is not its plugins, or []: one short greedy request (token ids 1 to prompt_tokens) runs, and
    every computing slot of the selection must have been called during it (crit_plugins.observe): a call through its
    proxy, or a replay of a graph whose capture called it (a prompt chunk's, a decode round's, a native round's). Then the same
    prompt is kept to one token its greedy choice is not ({"type": "tokens"}, Core's mask on the row): the model plugin
    must hand each row's allowed set to its sampler, or no constrained reply keeps to its language (a model that takes
    no constraint, its info's constraints false, is asked none: Core refuses such a request before any row)."""
    vocabulary = int(engine.info().get("vocabulary") or 2)
    prompt = [1 + i % (vocabulary - 1) for i in range(prompt_tokens)]
    native = getattr(engine, "rounds", None)
    ran = native.runs[0] if native is not None else 0
    calls.reset()
    first, _ = engine.generate(prompt, output_tokens, stop_tokens=[], sampling={"temperature": 0.0})
    if native is not None and native.runs[0] > ran:
        calls.replayed(native.captured_slots)   # Core's native rounds replayed the captures of those slots' calls
    if contracts is None:
        from crit_plugins.contracts import Contracts
        contracts = Contracts()
    idle = [slot for slot in used_slots(use, contracts) if not calls[slot]]
    problems = [f"its model plugin never called the {slot} plugin ({use[slot]}) during a request: the plugin of a "
                "slot is the code that does the slot's work" for slot in idle]
    if engine.info().get("constraints") is False:
        return problems
    other = (first[0] + 1) % vocabulary if first else 0
    try:
        kept, _ = engine.generate(prompt, 1, stop_tokens=[], sampling={"temperature": 0.0},
                                  constraint={"type": "tokens", "tokens": [other]})
    except NativeError as error:
        kept = str(error)
    if kept != [other]:
        problems.append(f"its rows do not keep to Core's masks: a request allowed only token {other} gave {kept} (the "
                        "model plugin hands each row's StepRow.allowed to the sampler as params['allowed'])")
    return problems


# Prompt lengths the warm-up serves beside its short prompt: past an attention window and the default prompt buckets
# (eager prompt rows, longer chunks of the recurrence and the projections), none a multiple of 16.
WARM_PROMPTS = (37, 601)


def warm_requests(engine, prompt_tokens=8, output_tokens=4, largest=0, only=None):
    """Serve at load every kind of request the first one (slot_problems) is not, so the kernels their paths launch
    compile here and none on a request (crit_plugins.testing.compiles): a sampled request, one with
    log-probabilities, a plain one (an engine that drafts), a replay of the greedy reply with log-probabilities and
    the prompt scored with alternatives (Eval's scored continuation, chat-score-v1), longer prompts (WARM_PROMPTS,
    within the engine's context: rows past an attention window and the prompt buckets run the eager prompt paths),
    and two greedy requests of other prompts together (a step of two rows), a prompt that goes on from one the model's
    prompt cache kept (a conversation's next turn: the model's step from a place it resumes at; where its info does not
    say prompt_cache false), and a prompt of each length the model's info states in warm_prompts (the lengths past which
    its paths change: a sparse attention's budget). Each path's first request through a model's step(), its eager
    rounds and its prompt rows then runs at load.

    The largest step of each kind runs here too, since Core's step arena is what these steps took (DeviceMemory
    size_arena): a prompt of the longest chunk a prompt-step budget gives (`largest`, LoadContext.steps) and a
    fixed text of as many tokens scored with the most alternatives a request asks for (TOP_LOGPROBS), so a score's
    logits, their log-softmax and their ranking at a full slice of rows are measured (an 8-token score at load left
    a 32,768-token score's 1.1 GiB of them to the model's estimate, and the arena at 0.7 GiB). Returns the kinds
    run, which the engine's load telemetry records.

    only "sizing": those largest steps alone (what the arena is sized from); "rest": every other kind, run later
    (the engine's round captures after its load); None: all of them."""
    from concurrent.futures import ThreadPoolExecutor
    info = engine.info()
    vocabulary = int(info.get("vocabulary") or 2)
    context = int(info.get("context") or 0)

    def prompt_of(count, seed=0):   # token ids 1 .. vocabulary - 1, other ids for another seed
        return [1 + (seed * 104729 + i * 7919) % (vocabulary - 1) for i in range(count)]
    prompt = [1 + i % (vocabulary - 1) for i in range(prompt_tokens)]
    greedy = {"temperature": 0.0}
    paths = info.get("score_paths") or []
    path = "prefill" if "prefill" in paths else ""
    widest = max(int(largest or 0), WARM_PROMPTS[-1])   # the largest score step: a full chunk, every row scored
    widest = min(widest, context - 1) if context else widest
    # Past an attention window and the default buckets, and past every length the model says its paths switch at
    # (info's warm_prompts: a sparse attention's budget, past which a prompt's rows select their blocks), so the
    # kernels of a long prompt's paths compile here and not on the first long request.
    stated = [int(n) for n in info.get("warm_prompts") or () if isinstance(n, int) and not isinstance(n, bool) and n > 0]
    chunk = [int(largest)] if largest else []   # the largest prompt step: the longest chunk a budget gives
    lengths = []
    for length in list(WARM_PROMPTS) + sorted(set(stated) | set(chunk)):
        length = min(length, context - output_tokens - 1) if context else length
        if length > prompt_tokens and length not in lengths:
            lengths.append(length)
    sizing = {f"score:{widest}", f"prompt:{max(lengths)}" if lengths else None}

    def wanted(kind):
        return only is None or (kind in sizing) == (only == "sizing")
    ran = []

    def run(kind, call):
        if wanted(kind):
            call()
            ran.append(kind)
    first = []
    if only != "sizing":
        first, _ = engine.generate(prompt, output_tokens, stop_tokens=[], sampling=greedy)
    run("sampled", lambda: engine.generate(prompt, output_tokens, stop_tokens=[], sampling={"temperature": 1.0}))
    run("logprobs", lambda: engine.generate(prompt, output_tokens, stop_tokens=[], sampling=greedy,
                                            logprobs=TOP_LOGPROBS))
    if info.get("speculative") and info.get("plain"):
        run("plain", lambda: engine.generate(prompt, output_tokens, stop_tokens=[], sampling=greedy, plain=True))
    if first:
        run("replay", lambda: engine.generate(prompt, len(first), stop_tokens=[], sampling=greedy,
                                              replay=list(first), logprobs=TOP_LOGPROBS))
    run("score", lambda: engine.score(prompt, 1, path, top_k=TOP_LOGPROBS))
    if widest > prompt_tokens:
        run(f"score:{widest}", lambda: engine.score(prompt_of(widest, 99), 1, path, top_k=TOP_LOGPROBS))
    for seed, length in enumerate(lengths, 1):
        run(f"prompt:{length}", lambda: engine.generate(prompt_of(length, seed), output_tokens, stop_tokens=[],
                                                        sampling=greedy))

    def together():
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda seed: engine.generate(prompt_of(prompt_tokens + seed, 10 + seed), output_tokens,
                                                       stop_tokens=[], sampling=greedy), range(2)))
    run("together", together)

    def resumed():
        turn = prompt_of(prompt_tokens, 20)
        for ids in (turn, turn + prompt_of(prompt_tokens, 21)):
            engine.generate(ids, output_tokens, stop_tokens=[], sampling=greedy, prompt_cache=True)
    if info.get("prompt_cache") is not False and (not context or 2 * prompt_tokens + output_tokens < context):
        run("resumed", resumed)
    return ran


def engine_times(result):
    """The engine's own prefill and first-token milliseconds from a generation's timing (Core's prefill_ms and
    first_token_ms), for crit-eval's time-to-first-token breakdown; the ones it does not report are left out."""
    timing = (result or {}).get("timing") or {}
    return {key: float(timing[key]) for key in ("prefill_ms", "first_token_ms")
            if isinstance(timing.get(key), (int, float)) and not isinstance(timing[key], bool)}


def request_facts(result, plain=False):
    """The facts a generation's result reports beside its timing (crit_core.serving.REQUEST_FACTS), as crit serve's
    telemetry and Eval read them: without the drafting ones when it decoded plainly, which drafts nothing."""
    return {key: result[key] for key in (EXPERT_FACTS if plain else REQUEST_FACTS) if key in result}


def decode_rounds(tokens, result, speculative):
    """Target passes after prefill: the passes over a canvas model's canvases, the engine's own count, else one per
    accepted entry, else Core's decode steps (which also count steps that run no target pass, such as seeding a
    drafter); one per token after the first without drafting."""
    if "passes" in result:
        return sum(result["passes"])
    if "rounds" in result:
        return result["rounds"]
    if "accepted" in result:
        return len(result["accepted"])
    return result["timing"]["decode_steps"] if speculative else max(0, len(tokens) - 1)


class EvalEngine:
    """eval-v1 (crit-eval's docs/ADAPTER.md) over a package's engine: greedy generation with stop tokens disabled,
    replay, plain decoding when it drafts, fixed-text scores (`score`, for `crit eval run --only quality` in process,
    development evidence), the engine's own prefill and first-token times with every generation, and its headroom
    facts. context: crit-eval's, its config the configuration over the package's, with `package` naming the
    package. The plugins' host-side stores (LoadContext.keep) stay in the process for the next engine crit-eval opens
    for the model (eval_kept), as crit serve's model pool keeps them: `crit eval ab --package` builds its two engines
    again every round without building those again."""

    def __init__(self, context):
        given = dict(context.get("config") or {})
        package = given.pop("package", None)
        if not package:
            raise PluginError("Core's eval-v1 adapter serves a package: name it as config.package (crit eval run "
                              "--package DIR)")
        configuration = {**read_configuration(package), **given}
        # Eval's speculative=False (plain one-token decoding on a second engine) empties the drafting slots.
        speculative = bool(context.get("speculative", True))
        self.configuration, self._source = configuration, (package, context["model"])
        self.native = load(package, context["model"], configuration, context_tokens=context.get("context_tokens"),
                           speculative=speculative, kept=eval_kept(context["model"]))
        self.facts = self.native.info()
        self.speculative = bool(self.facts.get("speculative"))
        # Eval decodes greedily: temperature zero and neutral penalties where the engine applies them.
        support = self.facts.get("sampling") or {}
        self.sampling = {"temperature": 0.0, **(NEUTRAL_PENALTIES if support.get(PENALTY) else {})}
        self.replay = self._replay
        if self.speculative:
            self.generate_plain = self._generate_plain
        # Eval's sampled suite (crit-eval-v7): the engine samples at the settings Eval names, applying these fields.
        self.sampling_fields = {key for key in SAMPLING if support.get(support_flag(key))}
        self.generate_sampled = self._generate_sampled
        self.score = self._score

    def info(self):
        info = {"name": self.facts.get("name") or self.facts["implementation"], "configuration": self.configuration,
                "max_context": self.facts["context"], "speculative": self.speculative,
                "native_libraries": list(self.facts.get("native_libraries") or []), "replay": True,
                "plain": self.speculative, "plugins": self.facts.get("plugins")}
        info.update({key: self.facts[key] for key in FACTS if key in self.facts})
        # The engine's spec, every value with its source (crit_core.spec), so Eval's result tells a user's choice
        # from a default
        spec = ((self.native.telemetry() or {}).get("load") or {}).get("spec")
        if spec:
            info["spec"] = spec["values"]
        return info

    def _result(self, tokens, result):
        out = {"tokens": tokens, "rounds": decode_rounds(tokens, result, self.speculative), **request_facts(result)}
        return {**out, **engine_times(result)}

    def generate(self, prompt_ids, max_new_tokens, on_tokens, thinking_tokens=None):
        """thinking_tokens: the reasoning ends at that many tokens, as crit serve ends it (chat-thinking-budget-v1),
        and the result names the reply without it (answer_tokens); a reply that does not reason is generated as
        without one."""
        if thinking_tokens and self.thinking_budget:
            return self._generate_thinking(list(prompt_ids), int(max_new_tokens), on_tokens, int(thinking_tokens))
        tokens, result = self.native.generate(list(prompt_ids), int(max_new_tokens), stop_tokens=[],
                                              sampling=self.sampling, on_tokens=on_tokens)
        return self._result(tokens, result)

    @property
    def thinking_budget(self):
        """Whether generate() ends reasoning at a budget: the package or the model's chat template names its markers."""
        return self._thinking is not None

    @functools.cached_property
    def _thinking(self):
        """(the model's text, its ReasoningFormat, the special tokens the reply text leaves out), None without one."""
        from crit_core.model import open_model
        from crit_core.serving import spelled_special_ids, template_reasoning
        from crit_core.text import TextError, load_model_text
        from crit_core.text.reasoning import reasoning_format as registered
        package, model = self._source
        try:
            text = load_model_text(open_model(model).files, clock=None)
        except (TextError, ValueError):   # a checkpoint without its text files: Eval's token ids need none
            return None
        found = reasoning_format(package, self.configuration) or template_reasoning(text)
        if found is None:
            return None
        found = registered(found)
        kept = spelled_special_ids(text, (found.opening, found.closing, *found.headers))
        return text, found, set(text.tokenizer.special_ids) - kept

    def _generate_thinking(self, ids, count, on_tokens, budget):
        """A reply whose reasoning ends after `budget` tokens: the format's closing marker is written there and the
        engine goes on from the prompt and everything so far. A reply that opens its reasoning itself, instead of its
        prompt, shows that only in its first tokens: it is generated again, up to the budget."""
        from crit_core.serving import continued_timing
        from crit_core.text import MarkerDecoder, ReasoningSplitter
        from crit_core.text.markers import prompt_ends_with
        from crit_plugins.prompt_cache import KEEP
        text, thinking, dropped = self._thinking
        tokenizer, generate = text.tokenizer, functools.partial(self.native.generate, stop_tokens=[],
                                                                sampling=self.sampling)

        def reader():
            """The splitter of a reply to `ids`, and what gives it a token."""
            splitter = ReasoningSplitter(thinking, tokenizer=tokenizer)
            stream = MarkerDecoder(tokenizer, markers={v: k for k, v in splitter.token_ids.items()},
                                   stream=text.text_stream(ids, skip_special_tokens=False))

            def push(token):
                if token not in dropped:
                    for part in stream.push([token]):
                        splitter.push(part)
            return splitter, push
        splitter, push = reader()
        if prompt_ends_with(tokenizer, ids, thinking.opening, splitter.token_ids):
            splitter.state = "reasoning"
        else:
            held = []

            def watch(new):   # delivered once they are known to be no reasoning
                held.extend(new)
                for token in new:
                    if splitter.state == "start":
                        push(token)
                if splitter.state not in ("start", "reasoning"):
                    on_tokens(list(held))
                    held.clear()
            tokens, result = generate(ids, count, on_tokens=watch, cancelled=lambda: splitter.state == "reasoning")
            if splitter.state != "reasoning":
                if held:
                    on_tokens(held)
                return self._result(tokens, result)
            splitter, push = reader()
        stops, tokens, answer, results, reasoned = set(self.facts.get("stop_tokens") or ()), [], [], [], 0
        ended = False   # a stop token inside the reasoning ends the reply: it gave no answer

        def take(new):
            nonlocal reasoned, ended
            for token in new:
                before = splitter.state
                reasoned += before == "reasoning"
                ended = ended or (before == "reasoning" and token in stops)
                push(token)
                if before != "reasoning" and splitter.state in ("after", "text") and not ended:
                    answer.append(token)
            tokens.extend(new)
            on_tokens(list(new))
        while len(tokens) < count:
            inside = splitter.state in ("start", "reasoning")
            if inside and reasoned >= budget:
                closing = splitter.token_ids.get(thinking.closing)
                take(([closing] if closing is not None else tokenizer.encode(
                    thinking.closing, add_special_tokens=False))[:count - len(tokens)])
                if splitter.state in ("start", "reasoning"):   # no room for the marker
                    break
                continue
            left = count - len(tokens)
            results.append(generate(ids + tokens, min(left, budget - reasoned) if inside else left, on_tokens=take,
                                    prompt_cache=True if results else KEEP)[1])
        timing = results[0]["timing"] if len(results) == 1 else continued_timing([r["timing"] for r in results],
                                                                                 len(tokens))
        rounds = sum(int(r["timing"].get("decode_steps") or 0) for r in results)
        return {"tokens": tokens, "answer_tokens": answer, "rounds": rounds, **engine_times({"timing": timing})}

    def _generate_sampled(self, prompt_ids, max_new_tokens, on_tokens, sampling, logprobs=None):
        """A sampled request; with logprobs n, the emitted token's log-probability and n alternatives per token.
        Fields the engine does not apply (sampling_fields) are left out; Eval sends such fields only at their neutral
        values."""
        sampling = {key: value for key, value in sampling.items() if key in self.sampling_fields}
        rows = []

        def deliver(tokens, found=None):
            on_tokens(tokens)
            if found:
                rows.extend(zip(tokens, found))
        tokens, result = self.native.generate(list(prompt_ids), int(max_new_tokens), stop_tokens=[],
                                              sampling=dict(sampling), logprobs=logprobs, on_tokens=deliver)
        out = self._result(tokens, result)
        if logprobs:
            out["logprobs"] = [{"token": token, "logprob": logprob, "top": [list(pair) for pair in top]}
                               for token, (logprob, top) in rows]
        return out

    def _generate_plain(self, prompt_ids, max_new_tokens, on_tokens):
        # One target pass per token after the first, and no drafting facts.
        tokens, result = self.native.generate(list(prompt_ids), int(max_new_tokens), stop_tokens=[],
                                              sampling=self.sampling, plain=True, on_tokens=on_tokens)
        return {"tokens": tokens, "rounds": max(0, len(tokens) - 1), **request_facts(result, plain=True),
                **engine_times(result)}

    def _score(self, prompt_ids, continuation_ids, top_k, prompt_rows=True):
        """Fixed text as crit serve scores it: every prompt token after the first by query scoring on the engine's
        "prefill" score path (its default path when it names none), every continuation token from a greedy replay
        forced to it with log-probabilities, greedy with neutral penalties as Eval's requests are. Rows {"logprob",
        "top": [[token, logprob], ...top_k]} (crit-eval's ADAPTER.md)."""
        ids, continuation, rows = list(prompt_ids), list(continuation_ids), {"prompt": [], "continuation": []}
        if prompt_rows and len(ids) > 1:
            paths = self.facts.get("score_paths") or []
            scored = self.native.score(ids, 1, "prefill" if "prefill" in paths else "", top_k=top_k)
            rows["prompt"] = [{"logprob": float(logprob), "top": [[int(t), float(v)] for t, v in top or []]}
                              for logprob, top in zip(scored.target, scored.top or [[] for _ in scored.target])]
        if continuation:
            found = []
            tokens, _ = self.native.generate(ids, len(continuation), stop_tokens=[], replay=continuation,
                                             sampling=self.sampling, logprobs=top_k,
                                             on_tokens=lambda _tokens, values: found.extend(values))
            if list(tokens) != continuation:
                raise NativeError("replay emitted other tokens than the continuation")
            rows["continuation"] = [{"logprob": float(logprob), "top": [[int(t), float(v)] for t, v in top]}
                                    for logprob, top in found]
        return rows

    def _replay(self, prompt_ids, continuation, on_tokens):
        tokens, result = self.native.generate(list(prompt_ids), len(continuation), stop_tokens=[],
                                              sampling=self.sampling, replay=list(continuation),
                                              on_tokens=on_tokens)
        return self._result(tokens, result)

    def telemetry(self):
        """The engine's work so far (crit_core.native.StepEngine.telemetry: its plugins' telemetry, such as the device
        expert cache's {slots, resident, lent, reads, hits, fills, fill_bytes} and the drafter's accepted drafts by
        depth, and Core's step counters), which Eval prices its limits with."""
        return self.native.telemetry()

    def capacity(self):
        """The requests Core's runtime runs at once on the engine (its max_concurrent_requests)."""
        value = self.facts.get("max_concurrent_requests")
        return value if type(value) is int and value >= 1 else None

    def cohort(self, clients, max_new_tokens, sampling=None):
        """One closed-loop level of crit-eval's concurrency part, in process: clients[c] is client c's prompts, each
        generated (stop tokens off) once the client's previous one ended, every client starting at once on its own
        thread: greedily, or with sampling (sampling[c][r] the sampling fields of client c's r-th request, those the
        engine applies kept, as generate_sampled keeps them) sampled; max_new_tokens every request's output tokens, or
        each one's (max_new_tokens[c][r], crit-eval's case requests at their own lengths). {"seconds": the level's
        wall interval, "requests": per request its client,
        index, prompt_tokens, the seconds from the level's start when it was sent, its first and last tokens came and
        it ended (started, first, last, finished), completion_tokens, finish_reason, cached_tokens (0: no prompt
        cache in process), errors (none: no stream to validate), its tokens and, where the engine reports them, its
        expert_reads and expert_hits}, as a served engine's cohort reports it."""
        return self._clients(clients, max_new_tokens, sampling, None)

    def arrivals(self, prompts, max_new_tokens, offsets, sampling=None):
        """One open-loop rate of crit-eval's concurrency part, in process: request i (prompts[i], max_new_tokens or
        max_new_tokens[i] output tokens, sampling[i] or the engine's own sampling) starts offsets[i] seconds after
        the start on a thread of its own, whatever the earlier requests are doing. cohort's rows, client i's one
        request."""
        lengths = [[int(n)] for n in max_new_tokens] if isinstance(max_new_tokens, (list, tuple)) else max_new_tokens
        return self._clients([[prompt] for prompt in prompts], lengths,
                             [[fields] for fields in sampling] if sampling else None, [float(o) for o in offsets])

    def _clients(self, clients, max_new_tokens, sampling, offsets):
        """cohort's and arrivals' clients, one thread each: client c starts offsets[c] seconds after the start (at
        once without offsets) and generates its requests one after another. A request past the ones Core holds at
        once (capacity()) waits for one of them to end, as crit serve's queue keeps it, and its wait counts."""
        start, rows, failures, epoch = threading.Event(), [], [], [0.0]
        places = threading.Semaphore(self.capacity() or len(clients))

        def client(index, prompts):
            start.wait()
            if offsets:
                clock.sleep_until(epoch[0] + offsets[index])
            for position, prompt in enumerate(prompts):
                stamps = []
                started = clock.now() - epoch[0]
                chosen = (self.sampling if not sampling else
                          {key: value for key, value in sampling[index][position].items()
                           if key in self.sampling_fields})
                length = (max_new_tokens[index][position] if isinstance(max_new_tokens, (list, tuple))
                          else max_new_tokens)
                try:
                    with places:
                        tokens, result = self.native.generate(
                            list(prompt), int(length), stop_tokens=[], sampling=dict(chosen),
                            on_tokens=lambda found, *rest: stamps.append(clock.now() - epoch[0]))
                except BaseException as error:  # noqa: BLE001 - the level stops with it
                    failures.append(error)
                    return
                rows.append({"client": index, "index": position, "prompt_tokens": len(prompt), "started": started,
                             "first": stamps[0] if stamps else None, "last": stamps[-1] if stamps else None,
                             "finished": clock.now() - epoch[0], "completion_tokens": len(tokens),
                             "finish_reason": result.get("finish"), "cached_tokens": 0, "errors": [],
                             "tokens": list(tokens),
                             # The request's routed expert reads and cache hits, as a served cohort's telemetry has
                             # them, which Eval prices the level's speedup at.
                             **{key: result[key] for key in EXPERT_FACTS if type(result.get(key)) is int}})
        threads = [threading.Thread(target=client, args=(c, prompts), name=f"crit-eval-client-{c}", daemon=True)
                   for c, prompts in enumerate(clients)]
        for thread in threads:
            thread.start()
        epoch[0] = clock.now()
        start.set()
        for thread in threads:
            thread.join()
        seconds = clock.now() - epoch[0]
        if failures:
            raise failures[0]
        rows.sort(key=lambda row: (row["client"], row["index"]))
        return {"seconds": seconds, "requests": rows}

    def close(self):
        """Close the engine; returns its close's report (crit_plugins.lifetime: "returned", "message", what still
        holds memory), which crit-eval records where it opens an engine again (eval-v1's optional close report)."""
        self.native.close()
        return self.native.close_report


def release_override(configuration):
    """The configuration's release_below_mib in bytes (0: never release), or None where it names none and Core's
    threshold holds (crit_plugins.steps.Steps.threshold: the device's headroom and the step arena, what the next step
    needs free). PluginError for another value."""
    value = configuration.get("release_below_mib")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PluginError(f'configuration "release_below_mib" is the free device memory in MiB below which an ended '
                          f"request hands back what torch's allocator caches (an integer, 0: never), not {value!r}")
    return value << 20


def _release_after_request(engine):
    """Core's release at a request's end (the engine's step plan: Steps.release)."""
    steps = getattr(engine, "steps", None)
    if steps is not None:
        steps.release()


def _text_modules():
    """The modules ResidentChat reads a model's text with, imported on the calling thread."""
    import importlib
    for name in ("typing", "crit_core.model", "crit_core.text", "crit_core.text.model", "crit_core.text.prompt_cache",
                 "jinja2", "jinja2.sandbox", "tokenizers"):
        try:
            importlib.import_module(name)
        except ImportError:   # the thread meets it and says so
            pass


class ResidentEngine(ResidentChat):
    """chat-resident-v1 (docs/SERVING.md) over a package's engine, for crit serve: crit_core.serving.ResidentChat with
    the engine's stop tokens, context and sampling fields, token log-probabilities (chat-logprobs-v1), fixed-text
    scores (chat-score-v1: the prompt by query scoring with the engine's own top-k on its "prefill" score path, the
    default path when it names none, the continuation by replay with log-probabilities), concurrent requests
    (chat-concurrent-v1), replies kept to a response_format or to forced calls where Core can match the tokenizer's
    bytes (constrains: Core's matchers over the model's byte vocabulary, built on the first such request, mask each
    token, a constrained reply ending at reply_end), images where the model plugin takes them (chat-images-v1: the
    request's data: URLs decoded, request_images, and laid out by the model plugin's prepare() on the request's
    thread; its inputs reach the model's open() with the request) and, when it drafts, plain decoding on request
    (chat-plain-v1). Its info is the resident
    engine's `facts` (crit_core.serving.engine_facts). Configuration "chat_template_kwargs" passes variables to the
    chat template."""

    priorities = True   # a request's priority orders it in Core's runtime (generate_tokens' priority)

    def __init__(self, context, package):
        configuration = {**read_configuration(package), **(context.configuration or {})}
        # the served checkpoint's folder (a lone GGUF has no config.json file: Core derives it)
        folder = getattr(context, "model_folder", None)
        model = Path(folder()) if folder is not None else Path(context.model_file("config.json")).parent
        # The model's text (its tokenizer, templates and generation defaults: ResidentChat) is read on a thread of its
        # own while the engine loads, instead of before it: the second its tokenizer takes is off the start.
        # Its modules are imported here first: two threads importing the same modules at once can meet one half
        # made (to break a wait on each other's import locks, Python hands one of them the module as it stands).
        _text_modules()

        reading = host_of().background("crit", "model-text").once(ResidentChat.__init__, self, context, model,
                                                                  configuration=configuration)
        limits = getattr(context, "limits", {}) or {}
        # crit serve's cap on the requests run at once (--max-concurrency) is Core's runtime's to apply.
        try:
            self.native = load(package, model, dict(configuration), context_tokens=limits.get("kv_tokens"),
                               serving=context, max_concurrent_requests=limits.get("max_concurrent_requests"))
        finally:
            failure = reading.exception()   # waits for it
        if failure is not None:
            self.native.close()
            raise failure
        self.facts = self.native.info()
        self.max_concurrent_requests = int(self.facts["max_concurrent_requests"])
        self._owns_native = True
        self.capacity = min(int(self.facts["context"]), int(limits.get("kv_tokens") or self.facts["context"]))
        self.stop_ids = set(self.facts.get("stop_tokens") or [])
        support = self.facts.get("sampling") or {}
        self.sampling = tuple(key for key in SAMPLING if support.get(support_flag(key)))
        self.logprobs = self.scores = True
        self.plain = bool(self.facts.get("speculative"))
        self.prompt_cache = True   # a request may turn the model plugin's prompt cache off (chat-prompt-cache-v1)
        # The model plugin's drafter drafts from a request's predicted reply (its info's predicts: StepRequest.prediction).
        self.predicts = self.facts.get("predicts") is True
        # A score may decode its continuation through the model's prompt arithmetic where the model plugin says it
        # does (its info's decode_via_prompt): crit smoke tells a decode gap's rounding from a fault by it.
        self.decode_via_prompt = self.facts.get("decode_via_prompt") is True
        # And take its continuation rows from one prefill chunked as that decode runs (score path "decode").
        self.prefill_continuation = (self.facts.get("prefill_continuation") is True
                                     and "decode" in (self.facts.get("score_paths") or []))
        self.grammars = self.constraints = (self.facts.get("constraints") is not False
                                            and constrains(self.text, self.stop_ids))
        self.images = bool(self.facts.get("images"))
        self.tool_format = tool_format(package, self.configuration)   # None: the template's registered syntax
        found = reasoning_format(package, self.configuration)
        if found is not None:
            self.reasoning_format = found   # else ResidentChat's: the templates' registered markers
        self._vocabulary = {"lock": threading.Lock(), "ready": False}   # the requests' copies share it

    def create_request(self, request):
        # Share only the immutable tokenizer/configuration and the synchronized native
        # engine. ResidentChat's parser discovery caches belong to this wrapper.
        child = copy.copy(self)
        child._owns_native = False
        child.configuration = dict(self.configuration)
        child.template_variables = dict(self.template_variables)
        child.stop_ids = set(self.stop_ids)
        child.kept_special = child.calls_format = None
        child.__dict__.pop("_kept_cache", None)
        child.__dict__.pop("_thinking", None)
        return child

    def _constrain(self):
        """Gives Core the model's byte vocabulary, once, before the first constrained request."""
        from crit_core.constraints import byte_vocabulary
        state = self._vocabulary
        with state["lock"]:
            if not state["ready"]:
                tokenizer = self.text.tokenizer
                self.native.constrain(byte_vocabulary(tokenizer, reply_end(tokenizer, self.stop_ids)))
                state["ready"] = True

    @contextmanager
    def prepare_prompt(self, request, cancellation):
        if not image_parts(request):
            yield PreparedPrompt(self.prompt_ids(request))
            return
        if not self.images:
            raise RequestRejected("This engine's model plugin takes no images")
        images = request_images(request)
        ids, inputs = self.native.prepare(self.prompt_ids(request), images, cancellation.is_set)
        yield PreparedPrompt(ids, inputs, len(ids))

    def generate_prepared(self, prompt, max_new_tokens, sampling, on_tokens, cancelled, **options):
        return self.generate_tokens(prompt.ids, max_new_tokens, sampling, on_tokens, cancelled, inputs=prompt.inputs,
                                    **options)

    def generate_tokens(self, ids, max_new_tokens, sampling, on_tokens, cancelled, logprobs=None, plain=False,
                        constraint=None, inputs=None, prompt_cache=True, priority=0, prediction=None):
        # A served request may be answered from the model plugin's prompt cache (crit_plugins.prompt_cache) unless
        # it says otherwise (crit.prompt_cache false: Eval's timed requests). Its priority orders it among the
        # requests waiting for a lane in Core's runtime.
        if constraint is not None:
            self._constrain()
        try:
            tokens, result = self.native.generate(ids, max_new_tokens, on_tokens=on_tokens, sampling=sampling,
                                                  logprobs=logprobs, plain=plain, cancelled=cancelled,
                                                  constraint=constraint, inputs=inputs, prompt_cache=prompt_cache,
                                                  priority=priority, prediction=prediction)
        finally:
            _release_after_request(self.native)
        if tokens is None:
            return None, {}
        timing = result["timing"]
        out = {"prefill_tokens": timing["prefill_tokens"] - timing["reused_prompt_tokens"],
               "prefill_ms": timing["prefill_ms"], "decode_ms": timing["decode_ms"],
               "first_token_ms": timing["first_token_ms"],
               "rounds": decode_rounds(tokens, result, bool(self.facts.get("speculative")) and not plain),
               **request_facts(result, plain)}
        return tokens, out

    def score_tokens(self, ids, continuation, top_k, cancelled, prompt_rows, decode_via_prompt=False,
                     prefill_continuation=False):
        started = clock.now()
        paths = self.facts.get("score_paths") or []
        # The engine's own arrays as ScoreRows (top_k > 0), which ResidentChat.score packs without a row loop.
        scored = (self.native.score(ids, 1, "prefill" if "prefill" in paths else "", top_k=top_k, packed=True)
                  if prompt_rows and len(ids) > 1 else None)
        _release_after_request(self.native)
        prefill_ms = (clock.now() - started) * 1000
        rows = []
        if continuation and prefill_continuation:
            # One prefill of the text on the model's "decode" score path, chunked as a decode through the prompt path
            # runs it: no decode step (prefill time, no decode_ms), the continuation's rows from its one-token chunks.
            started = clock.now()
            scored_on = self.native.score(list(ids) + list(continuation), len(ids), "decode", top_k=top_k)
            _release_after_request(self.native)
            if cancelled():
                return None, None, {}
            rows = list(zip(scored_on.target, scored_on.top if top_k else [[] for _ in scored_on.target]))
            prefill_ms += (clock.now() - started) * 1000
            decode_ms = None
        elif continuation:
            # Greedy, with neutral penalties: a sampled replay would accept drafts by the sampling rule instead of by
            # equality, and the engine's default penalties would move the scores.
            greedy = {"temperature": 0.0, **{key: value for key, value in NEUTRAL_PENALTIES.items()
                                             if key in self.sampling}}
            tokens, result = self.native.generate(list(ids), len(continuation), stop_tokens=[], replay=list(continuation),
                                                  sampling=greedy, logprobs=top_k,
                                                  on_tokens=lambda _tokens, found: rows.extend(found),
                                                  cancelled=cancelled, decode_via_prompt=decode_via_prompt)
            if tokens is None:
                return None, None, {}
            if list(tokens) != list(continuation):
                raise NativeError("replay emitted other tokens than the continuation")
            decode_ms = result["timing"]["decode_ms"]
            # The replay prefills the prompt again before its first row: engine time like the score's prefill.
            prefill_ms += result["timing"].get("prefill_ms") or 0.0
        else:
            decode_ms = None
        if scored is None:
            found = []
        elif isinstance(scored.top, ScoreRows):
            found = scored.top
        else:
            found = list(zip(scored.target, scored.top if top_k else [[] for _ in scored.target]))
        return found, rows, {"prefill_ms": prefill_ms, "decode_ms": decode_ms}

    def telemetry(self):
        """The engine's work so far (crit_core.native.StepEngine.telemetry), which crit serve's /health reports as
        engine_telemetry."""
        return self.native.telemetry()

    def close(self):
        """Close the engine (a request's copy closes nothing); returns its close's report (crit_plugins.lifetime),
        which crit serve's host reports as the last close (crit_api.host)."""
        if self._owns_native:
            self.native.close()
            return self.native.close_report
        return None


def resident(context, package):
    """crit serve's engine for a package (crit_api.host): ResidentEngine over load()."""
    return ResidentEngine(context, package)


def eval_v1(context):
    """crit-eval's engine for a package (eval-v1): EvalEngine over load()."""
    return EvalEngine(context)


# The host-side stores crit-eval's engines keep in this process (EvalEngine), for one model at a time.
_EVAL_KEPT = {}


def eval_kept(model):
    """The keeper of the plugins' host-side stores for crit-eval's engines of `model` (crit_core.kept.Kept): one
    model's at a time, another model's closed first (its engines are closed: crit-eval opens one engine at a time)."""
    from .kept import Kept
    model = str(Path(model).resolve())
    for other in [name for name in _EVAL_KEPT if name != model]:
        _EVAL_KEPT.pop(other).close()
    return _EVAL_KEPT.setdefault(model, Kept())


def eval_release():
    """Close the host-side stores crit-eval's engines kept in this process (eval-v1's optional release(), which
    crit-eval calls once its last engine closed). Refused while an engine holds one."""
    while _EVAL_KEPT:
        _EVAL_KEPT.popitem()[1].close()


__all__ = ["CONFIGURATION", "FOLDER", "EvalEngine", "LoadContext", "ResidentEngine", "capabilities",
           "check_interface", "check_package", "constrains", "eval_kept", "eval_release", "eval_v1", "load", "machine_facts", "read_configuration",
           "reply_end", "request_images", "resident", "selection", "serving_problems", "stored_facts"]
