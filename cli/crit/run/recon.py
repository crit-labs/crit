"""Model reconnaissance: the machine-readable facts a candidate freezes, gathered with their sources.

`crit run --id RUN recon` reads the run's model (crit_core.model.open_model: a folder, or a weight file such as a
lone .gguf whose metadata derives the description files) through Core's text layer and writes work/recon.json (the
facts, the files they came from and the `frozen` block every later candidate takes into configuration["recon"])
and scaffolds work/recon.md, whose model-card, reference-code, drafting-plan and prefill-arithmetic-plan sections the
agent writes (crit refuses a candidate while either plan is unfinished: recon.unfinished). With
`--drafter PATH` (repeatable) it also reads each companion drafter's config.json through crit_core.model.drafters
(EAGLE-3, DFlash and DSpark) and records what the engine wires: kind, taps
into the target, draft vocabulary, block size and mask token, checked against the target's depth. With `--data DATA`
(crit Eval's prepared data for the run's model, holding the reference's scores) it records smoke's reference
(smoke_reference): a few quality texts and the reference's log-probability of each written-answer token, which crit
smoke's quality limits are relative to; on an existing recon.json it records only that.

The sampling is not the agent's to choose. recon.json records the sampling crit Eval's sampled suite measures (the
model's generation_config.json, else the protocol default, else the user's eval_sampling override from run create),
and the served default (`frozen.sampling`) is the model's sampling with that override applied; a candidate refuses a
frozen block whose sampling differs from it.
"""
import hashlib
from pathlib import Path

from .records import file_sha, keys, now, read_json, record, safe_path, text, write_json

RECON_JSON = "work/recon.json"
RECON_MD = "work/recon.md"


def described(model_path):
    """Whether the model has description files (tokenizer, templates, config) for recon to read: a folder, or a weight
    file whose metadata derives them (a GGUF, crit_core.model.open_model)."""
    from crit_core.model import ModelSourceError, open_model
    try:
        source = open_model(model_path)
    except ModelSourceError:   # no such path, or a folder of two formats: a folder is one by its files
        return Path(model_path).is_dir()
    return source.folder is not None or bool(source.derived)


# The recon.md sections a run needs written before its first candidate: decode's and prefill's plans, and the
# placement plan where recon.json records the placement scenario.
PLANS = ("Drafting plan for both decode modes", "Prefill arithmetic plan")
PLACEMENT_PLAN = "Placement plan"
# Where candidate 1 starts in each placement scenario (crit_eval.limits.context.SCENARIOS): the design a proof of concept
# of that scenario already has, so the first Eval measures the strategy and not a placeholder for it.
STARTING_DESIGNS = {
    "fits_device": "Keep every weight in device memory. Decode is bound by device bandwidth: the levers are "
                   "speculation with the checkpoint's drafter and GEMV kernels near the bandwidth floor.",
    "sparse_device_host": "Candidate 1 already has (1) the routed experts through expert-offload in the experts slot "
                          "(expert_source: expert-tensors): the model plugin calls begin(), load() per expert, open() "
                          "after its pools and forward() per routed layer, exactly as for experts that fit, and the "
                          "plugin places them by itself: a mapped bundle store in host memory, a device expert cache "
                          "that takes every byte the device has free past the run's VRAM headroom while the engine "
                          "serves (it gives a prompt step its measured room and grows back: no reserve of the engine's "
                          "own), the experts routed last "
                          "resident (a miss is computed by the CPU tier in the device's bits and copied in beside the "
                          "round, else copied over the link), prompt chunks staged through the cache's ring. With "
                          "their `elastic` option the pools hold only what their open sequences use "
                          "(attention-state's KV pages in the kv_cache slot, the recurrence plugin's states), and "
                          "the expert cache the rest. Its "
                          "facts say what it decided and why, its telemetry's diagnosis names the hit rate and the next "
                          "lever. Start from `crit plugins offload --model MODEL --device-file DEVICE --context TOKENS` "
                          "for the options; (2) the checkpoint's drafter, so a pass emits several tokens (mtp-decode, "
                          "device-speculative-round); (3) the cache judged on real routing: record_routes over a few "
                          "requests of a general corpus (never Eval's prompts), then `crit plugins offload ... --trace` "
                          "replays sizes and copy budgets in seconds and writes the settings file the plugin reads, "
                          "and expert-offload's bench.py times the plugin alone on the engine's store in minutes. Its "
                          "decode telemetry reports expert_reads and expert_hits, so Eval prices its floors at the "
                          "cache's own hit rate. An engine that copies every expert over the link on every pass, "
                          "without a cache or a drafter, is not a proof of concept of this scenario: its Eval measures "
                          "neither lever.",
    "sparse_device_host_disk": "As sparse_device_host: expert-offload decides the disk tier by itself when host memory "
                               "does not hold the experts (a store file under its store_dir read on the host, misses "
                               "decoded through step(), not captured rounds). Misses beyond host memory are bound by "
                               "the disk's rate: measure it before choosing cache sizes.",
    "dense_device_host": "The weights read on every pass do not fit device memory, so every token streams or computes "
                         "the rest from host memory and decode is a few tokens per second at best (dense-layer-offload "
                         "measures the plans). Tell the user before building and build only if they want it.",
    "beyond_host": "The weights read on every pass exceed device and host memory together. Tell the user and stop: the "
                   "model needs a smaller encoding or a larger machine.",
}
LOOKUP_TABLES = ("Lookup tables (gathered embedding and n-gram rows) go to {tier} memory: a pass reads a few rows of them "
                 "per token, so they never need device memory a weight read on every pass could use. On disk, read only "
                 "the rows a token needs, with random access and no read-ahead (Inference: lookup-table-rows); a cold "
                 "row costs milliseconds, not the hundreds a read-ahead window costs.")
FROZEN = ("sampling", "chat_template", "template_variables", "stop_token_ids", "stop_strings")
# config.json fields that shape the engine, read as Core reads them: the text section's (text_config, else llm_config)
# over the root's.
ARCHITECTURE_KEYS = (
    "architectures", "model_type", "torch_dtype", "dtype", "vocab_size", "hidden_size", "intermediate_size",
    "moe_intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
    "max_position_embeddings", "rope_theta", "rope_scaling", "rope_parameters", "partial_rotary_factor",
    "rms_norm_eps", "layer_norm_eps", "sliding_window", "layer_types", "full_attention_interval",
    "attention_bias", "tie_word_embeddings", "num_experts", "num_local_experts", "n_routed_experts",
    "num_experts_per_tok", "n_shared_experts", "kv_lora_rank", "q_lora_rank", "num_nextn_predict_layers",
    "mtp_num_hidden_layers", "quantization_config", "layers_block_type", "mtp_layers_block_type",
    "mamba_num_heads", "mamba_head_dim", "ssm_state_size", "n_groups", "conv_kernel", "chunk_size",
    "moe_latent_size", "moe_shared_expert_intermediate_size", "routed_scaling_factor", "norm_topk_prob",
    "layer_norm_epsilon")
# Variables every chat template receives; the rest are the model's own switches (enable_thinking, ...).
STANDARD_VARIABLES = {"messages", "tools", "documents", "add_generation_prompt", "continue_final_message",
                      "raise_exception", "strftime_now", "bos_token", "eos_token", "unk_token", "sep_token",
                      "pad_token", "cls_token", "mask_token", "namespace", "range", "dict", "loop_messages"}
MODEL_CARD = "README.md"
# smoke's reference (crit_smoke.reference): the first quality texts of the conversations set, each at most
# SMOKE_TEXT_TOKENS long, SMOKE_TEXTS of them; each a prefill in smoke's fluent test.
SMOKE_SET, SMOKE_TEXTS, SMOKE_TEXT_TOKENS = "conversations", 4, 1024


# Per-module lists in quantization_config (ModelOpt lists every quantized and ignored module) are summarized by
# their length and first entries so recon.json stays small; the rest of the block is kept as written.
QUANT_LISTS_KEPT = 8


def _quantization(value):
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if isinstance(item, list) and len(item) > QUANT_LISTS_KEPT:
            out[key] = {"count": len(item), "first": item[:QUANT_LISTS_KEPT]}
        elif isinstance(item, dict) and len(item) > 4 * QUANT_LISTS_KEPT:
            out[key] = {"count": len(item), "first": dict(list(item.items())[:QUANT_LISTS_KEPT])}
        elif isinstance(item, dict):
            out[key] = _quantization(item)
        else:
            out[key] = item
    return out


def _architecture(config):
    """ARCHITECTURE_KEYS as Core reads the config (crit_core.model.config.text_section: the text section's keys over
    the root's), null values left out."""
    from crit_core.model.config import text_section
    merged = text_section(config)
    return {key: _quantization(merged[key]) if key == "quantization_config" else merged[key]
            for key in ARCHITECTURE_KEYS if merged.get(key) is not None}


# Keys a config sets that describe no architecture (ids, bookkeeping, runtime switches) and that _config_other leaves
# out; nested configs (a key ending in _config) are their own sections.
NOT_ARCHITECTURE = {"transformers_version", "auto_map", "use_cache", "initializer_range", "_name_or_path", "name_or_path",
                    "output_attentions", "output_hidden_states", "return_dict", "torchscript", "is_encoder_decoder",
                    "tie_encoder_decoder", "problem_type", "id2label", "label2id", "task_specific_params"}


def _config_other(config):
    """The keys of the text section (as _architecture reads it) outside ARCHITECTURE_KEYS and NOT_ARCHITECTURE: what an
    architecture of its own sets beyond the keys every family shares (a compressed attention's ratios, a residual's
    stream count, an indexer's heads), for recon.md to show. Not in the fingerprint; long lists shortened as
    quantization_config's are."""
    from crit_core.model.config import text_section
    merged = text_section(config)
    out = {}
    for key in sorted(merged):
        value = merged[key]
        if key in ARCHITECTURE_KEYS or key in NOT_ARCHITECTURE or value is None or key.endswith(("_token_id", "_config")):
            continue
        if isinstance(value, list) and len(value) > QUANT_LISTS_KEPT:
            value = {"count": len(value), "first": value[:QUANT_LISTS_KEPT]}
        out[key] = value
    return out


def _template_variables(source):
    from jinja2 import meta
    from crit_core.text import environment
    from jinja2 import TemplateError
    try:
        names = meta.find_undeclared_variables(environment(None).parse(source))
    except TemplateError:  # a template Core cannot parse still gets recorded; rendering reports the error
        return []
    return sorted(names - STANDARD_VARIABLES)


SAMPLED_KEYS = ("temperature", "top_p", "top_k", "min_p")


def served_sampling(model_sampling, override=None):
    """The served default sampling: the model's own, or with the user's eval_sampling settings in place of its
    temperature and filters."""
    if not override:
        return dict(model_sampling)
    kept = {key: value for key, value in model_sampling.items() if key not in SAMPLED_KEYS}
    return {**kept, "do_sample": True, **override}


def eval_sampling(generation, run):
    """{settings, source} of crit Eval's sampled suite for this run (crit_eval.quality.prepare.sampled_settings, or the run's
    eval_sampling override)."""
    override = run["spec"].get("eval_sampling")
    if override:
        return {"settings": override["settings"], "source": "override", "approved_by": override["approved_by"]}
    from crit_eval.quality.prepare import sampled_settings, sampling_source
    return {"settings": sampled_settings(generation), "source": sampling_source(generation)}


def _target(config):
    """(decoder layers, hidden size) of the model a drafter drafts for, through the checkpoint's view
    (crit_models.checkpoint): its text section whatever the nesting, the layer count where only the layers' kinds
    give it. (None, None) where the config does not give them."""
    from crit_core.model.config import ConfigError
    from crit_models.checkpoint import CheckpointView
    try:
        view = CheckpointView(config)
        return view.layers, view.config.hidden_size
    except ConfigError:
        return None, None


def _drafters(paths, target, model=None):
    """Each companion drafter as Core's reader describes it, with its config.json's digest and what it costs beside
    the model (crit-eval's companion_drafter_bytes: weight_bytes held, pass_bytes one drafter pass reads; None where
    Eval or the weight headers are missing). target: the model's (decoder layers, hidden size), _target's."""
    from crit_core.model.config import ConfigError
    from crit_core.model.drafters import read_drafter_file
    out = []
    layers, hidden = target
    for path in paths:
        path = Path(path).expanduser().resolve()
        config = path / "config.json" if path.is_dir() else path
        if path.is_dir() and not config.is_file() and (path / "adapter_config.json").is_file():
            config = path / "adapter_config.json"   # a self-drafting adapter's folder (SoloSpec)
        try:
            drafter = read_drafter_file(path, target_layers=layers if isinstance(layers, int) and layers > 0 else None)
        except ConfigError as error:
            raise ValueError(f"Drafter {path}: {error}") from None
        if drafter is None:
            draft = _companion_draft(path, model)
            if draft is None:
                raise ValueError(f"Drafter {path}: not a hidden-state drafter crit reads (EAGLE-3, DFlash or DSpark), "
                                 "nor a companion drafter the model's model plugin reads (its layout's draft "
                                 "companion)")
            out.append({"path": str(path), "config_sha256": file_sha(config), "kind": "companion draft block",
                        "format": draft["companion"], "block": draft["block"], "read_by": draft["plugin"],
                        "taps": [], "drafts_per_pass": 1, "draft_vocab_size": None, "block_size": None,
                        "speculative_tokens": None, **_drafter_bytes(path, model)})
            continue
        if drafter.target_hidden_size and isinstance(hidden, int) and drafter.target_hidden_size != hidden:
            raise ValueError(f"Drafter {path}: its taps are {drafter.target_hidden_size} wide; the target's hidden size is {hidden}")
        out.append({"path": str(path), "config_sha256": file_sha(config), "kind": drafter.kind, "taps": list(drafter.taps),
                    "drafts_per_pass": drafter.drafts_per_pass, "hidden_size": drafter.hidden_size,
                    "target_hidden_size": drafter.target_hidden_size, "draft_vocab_size": drafter.draft_vocab_size,
                    "layers": drafter.layers, "block_size": drafter.block_size, "mask_token_id": drafter.mask_token_id,
                    "sample_from_anchor": drafter.sample_from_anchor, "causal": drafter.causal,
                    "confidence_head": drafter.confidence_head, "speculative_tokens": drafter.speculative_tokens,
                    "verifier": drafter.verifier, "format": drafter.source, **_drafter_bytes(path, model)})
    return out


def _companion_draft(path, model):
    """The draft entry of the model's finished model plugin where its layout reads the drafter folder `path` as its
    draft block (the models core's companion drafter), with the plugin's id; else None."""
    if model is None:
        return None
    from ..models import _types, companion_draft, plugin_for
    plugin = plugin_for(_types(model))   # a config crit cannot read stops recon with its cause
    draft = companion_draft(plugin, path)
    return {**draft, "plugin": plugin["id"]} if draft else None


def family(model):
    """The pieces the finished model plugin that serves the model holds of its own (crit.models.family_pieces:
    its techniques, its tool-call and reasoning syntax): {plugin, pieces}, or None where no finished plugin serves it
    or it holds none."""
    from ..models import _types, plugin_for
    plugin = plugin_for(_types(model))   # a config crit cannot read stops recon with its cause
    if not plugin or not plugin["pieces"]:
        return None
    return {"plugin": plugin["id"], "pieces": [{k: v for k, v in piece.items() if k != "folder"}
                                               for piece in plugin["pieces"]]}


def _drafter_bytes(path, model):
    try:
        from crit_eval.limits.context import companion_drafter_bytes
    except ImportError:  # no Eval installed: unknown, as the record says (None)
        return {"weight_bytes": None, "pass_bytes": None}
    found = companion_drafter_bytes(path, model) if model is not None else None
    return found or {"weight_bytes": None, "pass_bytes": None}


def placement(run):
    """The run's placement scenario (crit_eval.limits.context.placement) from the device file its context was derived
    from, at its required context; {"scenario": None, "reason": ...} when the run names no device or Eval cannot size
    the model."""
    hardware = run["spec"]["hardware_constraints"]
    basis = hardware.get("context") or {}
    device = basis.get("device_file")
    if not device or not Path(device).is_file():
        return {"scenario": None, "reason": "the run names no device file: create it with the request's device "
                                            "(a crit eval probe result) to record the placement scenario"}
    try:
        import crit_eval.limits.context  # noqa: F401 - whether Eval is here
        from .records import eval_context
        settings = eval_context(basis.get("reserve_bytes"))
    except (ImportError, OSError, KeyError, ValueError):
        return {"scenario": None, "reason": "crit Eval is not installed beside crit"}
    drafters = [row["path"] for row in basis.get("companion_drafters") or []]
    from crit.spec import placement as where   # the engine a build starts from, sized as Core resolves it
    try:
        found = where(run["spec"]["model_path"], read_json(Path(device)), hardware["vram_headroom_bytes"],
                      hardware["ram_headroom_bytes"], settings, hardware["kv_tokens"], drafters,
                      quality_mode=run["spec"]["correctness"].get("quality_mode"))
    except (OSError, ValueError, KeyError) as error:
        return {"scenario": None, "reason": f"Eval cannot size the model on the run's device: {error}"}
    return found or {"scenario": None, "reason": "Eval cannot size the model on the run's device"}


def gather(model, run=None, drafters=()):
    """Facts from a model's description files: sampling defaults, stop tokens, chat templates and config.json
    fields, plus {path, bytes, sha256} for every file read, and each companion drafter in `drafters`. A weight file
    without description files (a lone .safetensors) yields no facts."""
    from crit_core.jsonfile import MAX_CONFIG_BYTES
    from crit_core.model import open_model
    from crit_core.text import GenerationConfig, Tokenizer, template_sources
    from crit_core.text.errors import read_json_object
    source = open_model(model)
    if source.folder is None and not source.derived:
        raise ValueError(f"Recon reads a model's description files; {model} has none")
    files = source.files
    tokenizer_config = read_json_object(files, "tokenizer_config.json") or {}
    tokenizer = (Tokenizer.from_files(files, tokenizer_config=tokenizer_config)
                 if files.read("tokenizer.json") is not None else None)
    generation = GenerationConfig.from_files(files, tokenizer)
    templates = template_sources(files, tokenizer_config)
    config = read_json_object(files, "config.json", max_bytes=MAX_CONFIG_BYTES, allow_nonfinite=True) or {}
    card = files.read(MODEL_CARD)
    tokens = {}
    if tokenizer is not None:
        for token_id in generation.stop_token_ids:
            tokens[str(token_id)] = tokenizer.id_to_token(token_id)
    chat = {name: {"sha256": _sha_text(template), "variables": _template_variables(template)}
            for name, template in sorted(templates.items())}
    default = "default" if "default" in chat else (next(iter(chat)) if len(chat) == 1 else None)
    architecture = _architecture(config)
    print_ = fingerprint(source, files, architecture, chat, generation, tokenizer)
    rows = [row.row() for row in sorted(files.records, key=lambda r: r.path)]
    gathered = {
        "generation": {key: value for key, value in (
            ("sampling", generation.sampling_defaults()), ("max_new_tokens", generation.max_new_tokens),
            ("bos_token_id", generation.bos_token_id), ("pad_token_id", generation.pad_token_id)) if value is not None},
        "eos_token_ids": list(generation.eos_token_ids),
        "stop_token_ids": list(generation.stop_token_ids),
        "stop_token_text": tokens,
        "stop_strings": list(generation.stop_strings),
        "special_tokens": dict(tokenizer.special_tokens) if tokenizer is not None else {},
        "chat_templates": chat,
        "architecture": architecture,
        "architecture_other": _config_other(config),
        "fingerprint": print_,
        "model_card": MODEL_CARD if card is not None else None,
        # Files the weights' own metadata supplied (a GGUF without the base model's files beside it).
        "derived_files": list(source.derived_names),
        "activation_calibration": activation_calibration(source),
        "drafters": _drafters(drafters, _target(config), model),
        "family": family(model),   # the model plugin's own pieces (models/cache/README.md)
    }
    if run is not None:
        gathered["eval_sampling"] = eval_sampling(generation, run)
        gathered["placement"] = placement(run)
    override = (run or {}).get("spec", {}).get("eval_sampling")
    frozen = {
        "sampling": served_sampling(generation.sampling_defaults(), override and override["settings"]),
        "chat_template": {"name": default, "sha256": chat[default]["sha256"]} if default else None,
        "template_variables": eval_template_variables(templates.get(default)),
        "stop_token_ids": list(generation.stop_token_ids),
        "stop_strings": list(generation.stop_strings),
    }
    return rows, gathered, frozen


def eval_template_variables(source):
    """The template variables a candidate is served with by default, for its chat template's source (None without one):
    crit Eval renders every prompt with thinking off (crit_core.text.thinking_off) and requires the server to render each
    to its prepared token count, so a template that can turn thinking off is served with it off; a request still turns
    it on."""
    from crit_core.text import thinking_off
    from jinja2 import TemplateError
    try:
        return thinking_off(source) if source else {}
    except TemplateError:  # a template Core cannot parse still gets recorded; rendering reports the error
        return {}


def _sha_text(source):
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


FINGERPRINT_VERSION = "crit-fingerprint-v2"   # v2: the architecture read text section over root
# config.json keys about how the weights are stored rather than what the model computes; they belong to the
# fingerprint's weights section, read from the weight headers themselves.
STORAGE_KEYS = ("torch_dtype", "dtype", "quantization_config")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "tokenizer.model",
                   "special_tokens_map.json")
FINGERPRINT_SECTIONS = ("architecture", "weights", "tokenizer", "template")


def _pattern(name):
    """A tensor name with its layer and expert numbers replaced by *, so one pattern covers every layer."""
    return ".".join("*" if part.isdigit() else part for part in name.split("."))


def weight_layout(source):
    """{tensor pattern: [{dtype, shape, count}]} over every weight file, draft layers included: the stored types
    and shapes an engine's loading and arithmetic are written for."""
    layout = {}
    if source.format is None:
        return layout
    for shard in source.weight_files(drafts=True):
        for tensor in shard.tensors:
            variants = layout.setdefault(_pattern(tensor.name), {})
            key = (str(tensor.dtype), tuple(int(d) for d in tensor.shape))
            variants[key] = variants.get(key, 0) + 1
    return {pattern: [{"dtype": dtype, "shape": list(shape), "count": count}
                      for (dtype, shape), count in sorted(variants.items())]
            for pattern, variants in sorted(layout.items())}


# An NVFP4 matrix's global factor, whose tensor every way of storing one has, and the static input scale beside it (None:
# that way stores none), as crit_core.model.schemes.matrix_parts reads them.
NVFP4_GLOBALS = {"weight_scale_2": "input_scale", "weight_global_scale": "input_global_scale", "weight_amax": None}


def activation_calibration(source):
    """{"calibrated": {matrix pattern: count}, "weight_only": {matrix pattern: count}} of the checkpoint's NVFP4
    matrices: those it stores an input scale for, calibrated for 4-bit activations, and those it does not."""
    found = {"calibrated": {}, "weight_only": {}}
    if source.format is None:
        return found
    names = {tensor.name for shard in source.weight_files(drafts=True) for tensor in shard.tensors}
    for name in sorted(names):
        base, _, suffix = name.rpartition(".")
        if suffix in NVFP4_GLOBALS:
            scale = NVFP4_GLOBALS[suffix]
            kind = found["calibrated" if scale and f"{base}.{scale}" in names else "weight_only"]
            kind[_pattern(base)] = kind.get(_pattern(base), 0) + 1
    return found


def _calibration(found):
    """recon.md's word on the activations the NVFP4 matrices were calibrated for; "" where all of them were."""
    if not (found or {}).get("weight_only"):
        return ""
    rows = "".join(f"- `{pattern}`: {count:,}\n" for pattern, count in found["weight_only"].items())
    return ("## Matrices not calibrated for 4-bit activations\n\nThe checkpoint stores these NVFP4 matrices without an "
            "input scale: their weights are 4 bits, and nothing fitted 4-bit activations to them.\n\n" + rows
            + "\nQuality mode speed keeps routed experts among them on 16-bit activations. Four-bit ones at each route's "
            "own scale read prompts faster (`prompt_arithmetic: fp4-row` of grouped-experts and expert-offload) and can "
            "take the drift past the budget: a change of its own, judged by quality.\n\n")


def fingerprint(source, files, architecture, chat, generation, tokenizer):
    """What an engine is written against, in four sections, each hashed so two checkpoints compare by section:
    architecture (config.json's model shape), weights (format, quantization and the stored tensor layout),
    tokenizer (its files, special tokens and stops) and template (the chat templates). Two checkpoints with the
    same fingerprint differ in weight values only, such as a finetune or a re-upload."""
    tokenizer_files = {}
    for name in TOKENIZER_FILES:
        data = files.read(name)
        if data is not None:
            tokenizer_files[name] = hashlib.sha256(data).hexdigest()
    sections = {
        "architecture": {key: value for key, value in architecture.items() if key not in STORAGE_KEYS},
        "weights": {"format": source.format, "dtype": architecture.get("torch_dtype", architecture.get("dtype")),
                    "quantization": architecture.get("quantization_config"), "layout": weight_layout(source)},
        "tokenizer": {"files": tokenizer_files, "special_tokens": dict(tokenizer.special_tokens) if tokenizer is not None else {},
                      "eos_token_ids": list(generation.eos_token_ids), "stop_token_ids": list(generation.stop_token_ids),
                      "vocabulary": tokenizer.vocab_size if tokenizer is not None and hasattr(tokenizer, "vocab_size") else None},
        "template": {name: entry["sha256"] for name, entry in chat.items()},
    }
    from .records import digest
    return {"version": FINGERPRINT_VERSION, **sections,
            "hashes": {name: digest(sections[name]) for name in FINGERPRINT_SECTIONS}, "sha256": digest(sections)}


def _diff(section, a, b, prefix=""):
    rows = []
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            if key not in a or key not in b or a[key] != b[key]:
                if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                    rows.extend(_diff(section, a[key], b[key], prefix + key + "."))
                else:
                    rows.append({"section": section, "key": prefix + key, "a": a.get(key), "b": b.get(key)})
    elif a != b:
        rows.append({"section": section, "key": prefix.rstrip("."), "a": a, "b": b})
    return rows


def compare(a, b):
    """Compare two fingerprints: which sections differ, every differing key with both values, and what each
    difference means for an engine built against `a`."""
    if a.get("version") != FINGERPRINT_VERSION or b.get("version") != FINGERPRINT_VERSION:
        raise ValueError(f"Both fingerprints must be {FINGERPRINT_VERSION}; run recon again with --force")
    sections, differences = {}, []
    for name in FINGERPRINT_SECTIONS:
        same = a["hashes"][name] == b["hashes"][name]
        sections[name] = "same" if same else "differs"
        if not same:
            differences.extend(_diff(name, a[name], b[name]))
    notes = []
    if all(state == "same" for state in sections.values()):
        notes.append("Same architecture, weight layout, tokenizer and chat template: the checkpoints differ in weight "
                     "values only (a finetune or a re-upload). An engine built for one loads the other unchanged; "
                     "its speed should match and its quality needs Eval against the new checkpoint's reference.")
    if sections["architecture"] == "differs":
        keys = sorted({row["key"] for row in differences if row["section"] == "architecture"})
        notes.append("Architecture differs in " + ", ".join(keys) + ": model code, kernels and state layouts depend "
                     "on these, so the engine needs changes before it runs the other checkpoint.")
    if sections["weights"] == "differs":
        rows = [row for row in differences if row["section"] == "weights"]
        patterns = sorted({row["key"].split("layout.", 1)[1] for row in rows if row["key"].startswith("layout.")})
        other = sorted({row["key"] for row in rows if not row["key"].startswith("layout.")})
        parts = []
        if other:
            parts.append("storage differs in " + ", ".join(other))
        if patterns:
            parts.append(f"{len(patterns)} tensor patterns differ in dtype or shape (first: {', '.join(patterns[:4])})")
        notes.append("Weights: " + "; ".join(parts) + ". Loading and the arithmetic paths for those tensors change; "
                     "model code does not.")
    if sections["tokenizer"] == "differs":
        keys = sorted({row["key"] for row in differences if row["section"] == "tokenizer"})
        notes.append("Tokenizer differs in " + ", ".join(keys) + ": Core's text layer reads the new files; the "
                     "embedding and output-head rows follow the vocabulary, and the stop tokens follow the files.")
    if sections["template"] == "differs":
        notes.append("Chat template differs: Core renders it, so no engine code depends on it, but the tool-call and "
                     "reasoning formats the engine declares may change.")
    return {"same": all(state == "same" for state in sections.values()), "sections": sections,
            "differences": differences, "assessment": notes}


def compare_models(a, b):
    """Gather both models and compare their fingerprints: {a, b, comparison}."""
    prints = []
    for model in (a, b):
        _, gathered, _ = gather(model)
        prints.append(gathered["fingerprint"])
    return {"a": {"model": str(a), "fingerprint_sha256": prints[0]["sha256"]},
            "b": {"model": str(b), "fingerprint_sha256": prints[1]["sha256"]}, "comparison": compare(*prints)}


def validate_frozen(value):
    """The block candidates freeze: sampling {name: number or bool}, chat_template {name, sha256} or null,
    template_variables {name: JSON value}, stop_token_ids [int], stop_strings [str]."""
    keys(value, set(FROZEN))
    if not isinstance(value["sampling"], dict) or not all(
            isinstance(k, str) and isinstance(v, (int, float, bool)) for k, v in value["sampling"].items()):
        raise ValueError("recon frozen.sampling must map names to numbers or booleans")
    template = value["chat_template"]
    if template is not None:
        keys(template, {"name", "sha256"})
        text(template["name"], "chat template name", 200)
    if not isinstance(value["template_variables"], dict):
        raise ValueError("recon frozen.template_variables must be an object")
    if not isinstance(value["stop_token_ids"], list) or not all(
            type(i) is int and 0 <= i < 2 ** 31 for i in value["stop_token_ids"]):
        raise ValueError("recon frozen.stop_token_ids must be a list of token ids")
    if not isinstance(value["stop_strings"], list) or not all(isinstance(s, str) and s for s in value["stop_strings"]):
        raise ValueError("recon frozen.stop_strings must be a list of non-empty strings")
    return value


def load(root, run):
    """(frozen block, {path, sha256}) of the run's work/recon.json, or (None, None) when recon has not run."""
    path = safe_path(root, RECON_JSON)
    if not path.is_file():
        return None, None
    value = read_json(path)
    keys(value, {"schema_version", "record_kind", "run_id", "created_at", "model_path", "sources", "gathered", "frozen"})
    if value["record_kind"] != "model_recon" or value["run_id"] != run["run_id"]:
        raise ValueError(f"{RECON_JSON} belongs to another run")
    if value["model_path"] != run["spec"]["model_path"]:
        raise ValueError(f"{RECON_JSON} describes another model; run recon again with --force")
    frozen = validate_frozen(value["frozen"])
    override = run["spec"].get("eval_sampling")
    expected = served_sampling(value["gathered"].get("generation", {}).get("sampling", {}), override and override["settings"])
    if frozen["sampling"] != expected:
        raise ValueError(f"{RECON_JSON} frozen.sampling {frozen['sampling']} is not the model's sampling {expected}: the "
                         "sampling is not the engine builder's to change. Only the user overrides it, with eval_sampling "
                         "at run create; put frozen.sampling back")
    reference = {"path": RECON_JSON, "sha256": file_sha(path)}
    print_ = value["gathered"].get("fingerprint")
    if isinstance(print_, dict) and isinstance(print_.get("sha256"), str):
        # The checkpoint's fingerprint travels with the candidate, so a sealed engine says what it was built against.
        reference["fingerprint_sha256"] = print_["sha256"]
    return frozen, reference


def smoke_reference_of(root):
    """The smoke reference the run's recon.json records (crit_smoke.reference), or None."""
    path = safe_path(root, RECON_JSON)
    if not path.is_file():
        return None
    return (read_json(path).get("gathered") or {}).get("smoke_reference")


def compare_with_run(root, run, other):
    """Compare the run's model (its recon.json fingerprint) with another checkpoint, without writing anything."""
    path = safe_path(root, RECON_JSON)
    if not path.is_file():
        raise ValueError(f"Run recon first: {RECON_JSON} holds the run's model fingerprint")
    mine = read_json(path)["gathered"].get("fingerprint")
    if not isinstance(mine, dict):
        raise ValueError(f"{RECON_JSON} predates fingerprints; run recon again with --force")
    _, gathered, _ = gather(other)
    theirs = gathered["fingerprint"]
    return {"run_model": {"model": run["spec"]["model_path"], "fingerprint_sha256": mine["sha256"]},
            "other": {"model": str(other), "fingerprint_sha256": theirs["sha256"]}, "comparison": compare(mine, theirs)}


def smoke_reference(model, data):
    """smoke's reference from crit Eval's prepared data for `model` (crit_smoke.reference): up to SMOKE_TEXTS texts of
    SMOKE_SET with their token ids, and the reference's log-probability of each written-answer token, read from the
    scores `crit eval reference` stored under the data; with the reference's perplexity of those tokens and where they
    came from. ValueError when the data is another model's or holds no reference scores."""
    import math
    try:
        from crit_eval import EVAL_DIR, load_json
        from crit_eval.quality import fixed
        from crit_eval.quality.prepare import PREPARED, model_identity, prepared_template
        from crit_eval.quality.reference import REFERENCE_VERSION
    except ImportError:
        raise ValueError("recon --data reads crit Eval's reference scores: crit Eval is not installed beside crit") from None
    data = Path(data).absolute()
    if not (data / PREPARED).is_file():
        raise ValueError(f"{data} holds no {PREPARED}: prepare it from the run's model first "
                         f"(crit eval prepare --model {model} --data {data})")
    prepared = load_json(data / PREPARED)
    if prepared["model"]["sha256"] != model_identity(model, prepared_template(prepared))["sha256"]:
        raise ValueError(f"{data} was prepared from another model than the run's")
    protocol = load_json(EVAL_DIR / "protocol.json")
    identity = {"model_sha256": prepared["model"]["sha256"], "reference": REFERENCE_VERSION,
                **fixed.identity(fixed.texts(prepared), protocol["quality"]["top_k"], prepared["valid_vocab"])}
    scores = fixed.load(data, identity)
    if scores is None:
        raise ValueError(f"{data} holds no reference scores of its quality texts: crit eval reference --model {model} "
                         f"--data {data} scores them (a run's first Eval does too)")
    texts = []
    for row in prepared["quality"]:
        ids = list(row["prompt_ids"]) + list(row["continuation_ids"])
        if row.get("set") != SMOKE_SET or not row["continuation_ids"] or len(ids) > SMOKE_TEXT_TOKENS:
            continue
        prompt = len(row["prompt_ids"])
        texts.append({"id": row["id"], "set": row["set"], "prompt_tokens": prompt, "ids": ids,
                      "target": [round(p["logprob"], 6) for p in scores[row["id"]][prompt - 1:]]})
        if len(texts) == SMOKE_TEXTS:
            break
    if not texts:
        raise ValueError(f"{data} holds no {SMOKE_SET} text of at most {SMOKE_TEXT_TOKENS} tokens for smoke")
    target = [v for t in texts for v in t["target"]]
    return {"source": {"data": str(data), "model_sha256": prepared["model"]["sha256"],
                       "reference_version": REFERENCE_VERSION,
                       "index_sha256": file_sha(data / fixed.STORE / "index.json")},
            "perplexity": round(math.exp(-sum(target) / len(target)), 4), "tokens": len(target), "texts": texts}


def write(root, run, force=False, drafters=(), data=None):
    """Gather the run's model (and companion drafters), write work/recon.json and scaffold work/recon.md (kept when
    it exists). `data`: crit Eval's prepared data, whose reference scores give smoke's reference (smoke_reference); on
    an existing recon.json without `force` only that is recorded. Gathering again keeps a smoke reference recorded
    for the same checkpoint (an equal fingerprint)."""
    path = safe_path(root, RECON_JSON)
    model = run["spec"]["model_path"]
    earlier = read_json(path) if path.is_file() else None
    if earlier is not None and not force:
        if data is None:
            raise ValueError(f"{RECON_JSON} exists; edit its frozen block, or pass --force to gather again")
        if earlier.get("model_path") != model:
            raise ValueError(f"{RECON_JSON} describes another model; run recon again with --force")
        earlier["gathered"]["smoke_reference"] = smoke_reference(model, data)
        write_json(path, earlier)
        return earlier
    rows, gathered, frozen = gather(model, run, drafters)
    if data is not None:
        gathered["smoke_reference"] = smoke_reference(model, data)
    elif (earlier is not None and (earlier.get("gathered") or {}).get("smoke_reference")
          and (earlier["gathered"].get("fingerprint") or {}).get("sha256") == gathered["fingerprint"]["sha256"]):
        gathered["smoke_reference"] = earlier["gathered"]["smoke_reference"]
    value = record("model_recon", run["run_id"], created_at=now(), model_path=model, sources=rows,
                   gathered=gathered, frozen=frozen)
    write_json(path, value)
    notes = safe_path(root, RECON_MD)
    if not notes.exists():
        notes.write_text(scaffold({**value, "context": required_context(run)}), encoding="utf-8")
    return value


def _items(mapping):
    return "".join(f"- `{k}`: `{v}`\n" for k, v in mapping.items()) or "- none set\n"


def required_context(run):
    """The run's required context (kv_tokens) with how it came about and the KV cache it takes at the protocol's
    precision, for recon.md."""
    constraints = run["spec"]["hardware_constraints"]
    basis = constraints.get("context") or {}
    per_token = basis.get("kv_bytes_per_token")
    return {"tokens": constraints["kv_tokens"], **{key: basis.get(key) for key in (
        "requested", "bound", "note", "model_limit", "device_limit", "kv_precision")},
            "kv_bytes": per_token * constraints["kv_tokens"] if per_token else None}


def _context(found):
    if not found.get("tokens"):
        return "- not recorded\n"
    if found.get("bound"):
        why = {"requested": "the context the user wants (settings.toml context_tokens)",
               "model": f"the model's {found['model_limit']:,} positions" if found.get("model_limit") else "the model's positions",
               "device": "the KV cache that fits the device next to the weights, headroom and reserve",
               "crit": "crit's largest supported context"}.get(found["bound"], found["bound"])
        source = f"bounded by {why}" + (f" (requested {found['requested']:,})" if found.get("requested") else "")
    else:
        source = "given explicitly as kv_tokens at run create"
    lines = f"Every candidate must serve {found['tokens']:,} tokens of prompt plus output, {source}.\n"
    if found.get("note"):
        lines += f"Note: {found['note']}.\n"
    if found.get("kv_bytes"):
        lines += (f"Eval's capacity prices its KV cache at {found['kv_bytes'] / (1 << 30):.2f} GiB, at "
                  f"{found.get('kv_precision') or 'the protocol'} precision: that is the protocol's price for the "
                  "context, not an engine's. What an engine's KV takes is its plugins' resolution of its KV options "
                  "(an auto precision follows the checkpoint: FP8 only where it stores static k_scale and v_scale; "
                  "indexer keys and a draft layer's pool come on top), which they give before any load: crit plugins "
                  f"resolve PACKAGE --model M --context {found['tokens']} (kv_bytes_per_token). Budget the device from "
                  "that, and state it in the plan (kv_bytes_per_token): creating the candidate refuses a plan its "
                  "engine does not match, and serve --check holds the loaded engine to it (plan_kv).\n")
    return lines + ("You cannot change it: only the user does (context_tokens in settings.toml, or kv_tokens at run "
                    "create). Eval's capacity gate fails a candidate that cannot serve it.\n\nTODO. Plan the KV cache "
                    "for it: precision, layout and paging, where it lives next to the weights, drafter state and "
                    "workspaces, and how decode and time to first token hold up at this context.\n")


def _eval_sampling(found):
    if not found:
        return "- not recorded (recon from before crit-eval-v7): run recon again with --force\n"
    source = {"generation_config": "the model's generation_config.json",
              "protocol_default": "the protocol default (the model does not sample by default)",
              "override": f"the user's eval_sampling override (approved by {found.get('approved_by')})"}[found["source"]]
    return (f"crit Eval's sampled speed suite and sampling check run at `{found['settings']}`, from {source}. You cannot "
            "change them: they are the model's, or the user's alone. Only the user overrides them, with `eval_sampling` "
            "at run create (and the data prepared with `crit eval prepare --sampling`). Plan the drafting for them "
            "(below), and keep every other temperature correct: requests choose their own sampling.\n")


def _placement(found):
    if not found:
        return "- not recorded (recon from before placement scenarios): run recon again with --force\n"
    if not found.get("scenario"):
        return f"- not recorded: {found.get('reason')}\n"
    from crit_eval.limits.context import render_placement
    lines = "```text\n" + render_placement(found) + "\n```\n\n"
    lines += f"Starting design: {STARTING_DESIGNS[found['scenario']]}\n"
    if found.get("lookup_tables"):
        lines += "\n" + LOOKUP_TABLES.format(tier=found["lookup_tables"]["tier"]) + "\n"
    floors = found.get("plain_pass_ceiling_tps") or {}
    if "link" in floors or "cpu" in floors:
        lines += ("\nThe plain-pass bounds assume routing spread evenly over the experts and one token per pass: a "
                  "cache that holds the routes' hot experts and a drafter's tokens per pass both raise them. Even "
                  "routing is the pessimistic case, so the cache's hit rate under real routing is the main lever. "
                  "Misses copied over the link and misses computed on the CPU both read host memory: together they "
                  "come at most at its read rate, not the sum of the two. Measure each path's rate alone and both "
                  "together on this machine, and set the split from those.\n")
    return lines


def unfinished(root):
    """The PLANS sections of the run's recon.md that are missing or still start with TODO, and the placement plan where
    recon.json records a placement scenario; [] without a recon.md."""
    notes = safe_path(root, RECON_MD)
    if not notes.is_file():
        return []
    text_ = notes.read_text(encoding="utf-8")
    found, titles = [], PLANS
    facts = safe_path(root, RECON_JSON)
    if facts.is_file() and ((read_json(facts).get("gathered") or {}).get("placement") or {}).get("scenario"):
        titles = PLANS + (PLACEMENT_PLAN,)
    for title in titles:
        head = f"## {title}"
        if head not in text_:
            found.append(title)
            continue
        body = text_.split(head, 1)[1].split("\n## ", 1)[0].strip()
        if not body or body.startswith("TODO"):
            found.append(title)
    return found


def scaffold(value):
    g, f = value["gathered"], value["frozen"]
    thinking = ("Thinking is off by default (template variables): crit Eval renders every prompt with thinking off and "
                "requires the server to render it so; requests turn it on with chat_template_kwargs.\n"
                if f["template_variables"] else "")
    sources = "".join(f"| {r['path']} | {r['bytes']} | `{r['sha256'][:16]}` |\n" for r in value["sources"])
    stops = ", ".join(f"{i}" + (f" `{g['stop_token_text'][str(i)]}`" if str(i) in g["stop_token_text"] else "")
                      for i in g["stop_token_ids"]) or "none"
    templates = "".join(f"- `{name}` (sha256 `{t['sha256'][:16]}`), model variables: "
                        f"{', '.join(t['variables']) or 'none'}\n" for name, t in g["chat_templates"].items()) or "- none\n"
    card = (f"Read `{g['model_card']}` in the model folder (or the model's Hugging Face page)"
            if g["model_card"] else "No README.md in the model folder: read the model's Hugging Face page")
    found = g.get("drafters") or []
    drafters = "".join((f"- `{d['path']}`: {d['kind']} ({d['format']}), read by {d['read_by']} as its draft block "
                        f"{d['block']} (its device draft head: the selection's drafter, option mtp, option "
                        f"draft_folder where it is not beside the checkpoint), 1 draft per pass\n") if d.get("read_by") else
                       (f"- `{d['path']}`: self-drafting adapter ({d['format']}): the target with the adapter on drafts "
                        "a block of the round's width in one pass of the whole model, so a round is two target passes "
                        "(the draft and the verify; the library's drafter technique of its format, option "
                        "draft_folder)\n") if d["kind"] == "adapter" else
                       f"- `{d['path']}`: {d['kind']} ({d['format']}), taps {d['taps']}, {d['drafts_per_pass']} draft(s) per "
                       f"pass" + (f", block {d['block_size']}, mask token {d['mask_token_id']}" if d["block_size"] else "")
                       + (f", draft vocabulary {d['draft_vocab_size']} (map through d2t)" if d["draft_vocab_size"] else "")
                       + (f", publisher width {d['speculative_tokens']}" if d["speculative_tokens"] else "")
                       + " (any model plugin drafts from it through the library's drafter technique of its format: "
                       "the selection's drafter hidden-state-drafters, option draft_folder)\n"
                       for d in found) or ("- none given: `crit run ... recon --force --drafter PATH` records a published "
                                         "EAGLE-3, DFlash or DSpark drafter, or a companion drafter the model plugin's "
                                         "layout reads\n")
    own = g.get("family")
    pieces = "".join(f"- {p['kind']} `{p['id']}`: {p['summary']}\n" for p in own["pieces"]) if own else ""
    family = (f"`{own['plugin']}` holds pieces of its own for this model family (models/cache/README.md, a family's "
              f"own pieces), which its layout and manifest use by themselves:\n\n{pieces}" if own else
              "The model plugin holds library techniques only.\n")
    if g.get("derived_files"):
        card += (f". {', '.join(f'`{n}`' for n in g['derived_files'])} came from the weights' own metadata (crit "
                 "derives them from a GGUF); check them against the base model's repository")
    return f"""# Model recon

Model: `{value['model_path']}`, gathered {value['created_at']} by `crit run ... recon`.
`recon.json` holds the facts below with the files they came from. Every candidate created after it freezes its
`frozen` block into `configuration["recon"]`. Change `frozen` only with a reason under Decisions, before the next
candidate; its sampling is not yours to change.

## Sources

| File | Bytes | SHA-256 |
| --- | --- | --- |
{sources}
## Sampling (generation_config.json, else config.json)

{_items(g['generation'].get('sampling', {}))}
## Eval sampling

{_eval_sampling(g.get('eval_sampling'))}
## Required context

{_context(value.get('context') or {})}
## Stop tokens

- eos_token_ids: {g['eos_token_ids']}
- stop_token_ids: {stops}
- stop_strings: {g['stop_strings']}
- special tokens: {g['special_tokens'] or 'none read'}

## Chat templates

{templates}
## Architecture (config.json)

{_items(g['architecture'])}
Other keys the config sets (the family's own, not in the fingerprint; the reference implementation says what each
does):

{_items(g.get('architecture_other') or {})}
{_calibration(g.get('activation_calibration'))}## Fingerprint

`{g['fingerprint']['sha256']}` ({g['fingerprint']['version']}): architecture `{g['fingerprint']['hashes']['architecture'][:16]}`,
weights `{g['fingerprint']['hashes']['weights'][:16]}`, tokenizer `{g['fingerprint']['hashes']['tokenizer'][:16]}`,
template `{g['fingerprint']['hashes']['template'][:16]}`. Every candidate records it. To see what another checkpoint
(a finetune, a re-quantization, a related model) changes for this engine, run
`crit run ... recon --compare OTHER_MODEL`: same fingerprint means weight values differ only.

## Model card

TODO. {card}: recommended sampling per mode (thinking and non-thinking), known issues, context limits. Cite the
source and its revision.

## Reference implementation

TODO. The transformers modeling file and its revision: rope scaling, MTP or draft heads, norm and
attention quirks. Cite file and line. Its configuration class too: the defaults it gives the keys
config.json leaves out (a router's `norm_topk_prob` or scoring function, say). crit reads a key the
file leaves out as unset, never as the reference's default.

## Placement scenario

{_placement(g.get('placement'))}
## {PLACEMENT_PLAN}

TODO. Name the scenario this engine is built for and candidate 1's design in it: where each weight group lives
(device, host memory, disk), the device expert cache and its size, how misses are served (host link or CPU, and how
the split is measured), the drafter, and where the lookup tables go. Start from the scenario's starting design above;
say why wherever candidate 1 leaves part of it out.

## Drafting plan for both decode modes

TODO. How the engine decodes fast in both modes Eval scores. Greedy (temperature 0): speculative output must stay
token-exact against plain greedy decoding. Sampled, at the Eval sampling above: the headline decode and its goal;
verify drafts by rejection sampling (accept a draft with probability min(1, p/q) under the processed target
distribution p, sample from max(p - q, 0) on the first rejection; a greedy draft is q one-hot) so the output keeps
the model's distribution and passes the `sampling` gate, and sample on the device inside the decode graph. Say which
drafter, draft width and acceptance you expect at these settings, and what a request at other settings gets.

Companion drafters read (Inference's hidden-state-drafters entry wires a hidden-state drafter; a drafter the model
plugin's layout names is its own draft block):

{drafters}
## The model family's own pieces

{family}
A piece this engine writes for this family alone and gets working (a tool format, a drafter, a technique only its
layout composes) is proposed back to the family's model plugin as toolkit feedback (AGENTS.md).

## Prefill arithmetic plan

TODO. How the engine prefills fast inside the drift budget, as the drafting plan says for decode. For each matrix
group of the checkpoint (attention projections, MLP, recurrent projections, ...) by its stored format: the activation
format its prompt GEMMs take (bf16, fp16_acc, fp8 or stored, as crit-eval prices them) and, in a preserve run, the
quality measurement that allows it:
`crit eval run --package P --only quality --quality-mode preserve --attribute-drift`, the engine declaring
`prompt_activations` and one `exact_variants` entry per group, each group's share of the budget read against the
quality spread (`budget_spread`). Name the prefill ceiling crit-eval prices for this plan next to the stored-format
one. In a speed run candidate 1 already reads prompts at
the stored format's activations for every quantized group (stored, or fp8 / fp16_acc), and each plan declares them
in prompt_activations; groups the checkpoint stores in 16 bits start at bf16 or fp16_acc, and where the run allows
transformed weights, re-encoding them (FP8 per channel) is their lever to measure.

## Decisions

Frozen for candidates: sampling `{f['sampling']}`, chat template `{(f['chat_template'] or {}).get('name')}`, template
variables `{f['template_variables']}`, stop token ids `{f['stop_token_ids']}`, stop strings `{f['stop_strings']}`.
{thinking}TODO: say why wherever this differs from generation_config.json.
"""
