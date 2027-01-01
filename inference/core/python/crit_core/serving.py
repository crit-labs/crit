"""The body of Core's resident adapter (chat-resident-v1, docs/SERVING.md): crit_core.engine.ResidentEngine is a
ResidentChat over a package's engine, so every engine crit serve runs gets one chat layer and supplies only decoding.

It renders the conversation with the model's chat template (tools and tool history included), validates and forwards
per-request sampling, streams text without the model's stop tokens, honors cancellation and reports Core's phase
telemetry; its subclass implements generate_tokens over the engine's token generator:

    class ResidentEngine(ResidentChat):
        def generate_tokens(self, ids, max_new_tokens, sampling, on_tokens, cancelled, **options):
            ...   # Core's runtime: tokens None when cancelled; timing: prefill_ms, decode_ms, first_token_ms

What it serves is declared by capabilities() (crit_core.engine.capabilities calls it for a package; a package
declares nothing). ResidentChat is the one place calls are parsed: in the format the model's chat template teaches when
crit_core.text.tools registers it, else in the package's own `tool_format` (a crit_core.text.ToolFormat; crit
carries no model-specific syntax). Either way the adapter returns parsed calls (chat-tools-v1, streamed with
chat-tool-stream-v1). Reasoning in the template's markers (<think>...</think>) is returned apart from the reply in
the same way, as `reasoning`, which crit serve gives clients as reasoning_content. The thinking switches the
templates read (TEMPLATE_KWARGS: enable_thinking, thinking, reasoning_effort) are declared with
chat-template-kwargs-v1, and a request's template_kwargs set them for that request. An engine that reports token
log-probabilities sets `logprobs = True` and declares capabilities(..., logprobs=True) (chat-logprobs-v1): a request
then carries "logprobs": n, ResidentChat passes logprobs=n to generate_tokens, and the decoder calls
on_tokens(tokens, rows) with one (logprob, [(token, logprob), ...n alternatives]) row per token. An engine that
scores fixed text through its serving paths sets `scores = True`, implements score_tokens() and declares
capabilities(..., score=True) (chat-score-v1): crit serve's POST /v1/crit/score then returns, for given prompt and
continuation ids, every prompt position's row from its prefill and every continuation token's from its decode,
forced to the continuation (score_tokens returns rows as a list or, from flat arrays, as ScoreRows). A speculative
engine that also decodes one token per target pass, without drafting, sets `plain = True` and declares
capabilities(..., plain=True) (chat-plain-v1): a request carrying "decode": "plain" then reaches generate_tokens as
plain=True (Eval's exactness check on the served engine). An engine whose decoder keeps a reply to a
constraint sets `grammars = True` and declares capabilities(..., grammars=True), which adds chat-tool-choice-v1 where
ResidentChat can write the call syntax (forces_calls): tool_choice "required" or a named function then reaches
generate_tokens as constraint={"type": "grammar", "grammar": artifact}, the crit-byte-grammar-v1 grammar of a reply
that makes the forced calls (crit_core.text.tools.call_grammar). One that also keeps it to a request's response_format
sets `constraints = True` and declares capabilities(..., constraints=True) (chat-constraints-v1 and
chat-constraints-grammar-v1): the response_format reaches generate_tokens as constraint, json_object or a compiled
grammar (docs/SERVING.md). An engine keeps the facts Eval's
headroom reads in `facts` (engine_facts), and generate_tokens' timing may add accepted (drafts accepted per round),
verify_ms and draft_ms, and expert_reads and expert_hits (its device expert cache's) for crit serve's telemetry. Every ResidentChat fits a request's output to the context
(chat-fit-output-v1): with limits.fit_output it decodes at most the room the prompt leaves and names that cap in the
response as max_output_tokens. A request carrying "continue_final_message" (chat-continue-v1, which capabilities()
declares) ends with an assistant message: ResidentChat renders it left open with the chat template, and the reply is
what the model writes after it. A ResidentChat also continues a raw prompt (completion-v1, crit serve's
/v1/completions; an images engine declares it with capabilities(..., completion=True)): a request carrying "prompt",
its text or token ids, in place of "messages" is encoded with completion_ids() and reaches generate_prepared as
PreparedPrompt(ids), without the chat template or prepare_prompt. Every ResidentChat tokenizes text, renders a
conversation to the ids a reply prefills (its template_kwargs and continue_final_message included) and detokenizes
ids (chat-tokenize-v1, which capabilities() declares): crit serve's /tokenize, /detokenize, /apply-template and
/v1/messages/count_tokens call tokenize(), render() and detokenize() on their own thread, beside generation, so they
read only the tokenizer and the chat template. A request may carry its own chat template ("chat_template", a Jinja
source; chat-request-template-v1, which capabilities() declares): its prompt renders with that template in place of the
model's, and its reply's calls and reasoning are parsed in the formats that template teaches, so a client that fixes
the template (crit Eval sends the one its data was prepared with) gets the same prompts whatever template the server
renders other requests with. A ResidentChat whose replies reason (a reasoning format, from
reasoning_format or the chat templates) ends the reasoning at a budget (chat-thinking-budget-v1, which capabilities()
declares where the templates teach a format): with limits.thinking_tokens a generation stops where the reasoning
would pass it, the reply gets the format's closing marker and generate_prepared continues from the prompt plus the
reply so far, within the same output cap.
"""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
import array
import base64
import sys
import threading

from crit_core.text.reasoning import NO_THINK

# DRY's request fields (Core's sampling rules, inference/core/src/sampling/README.md#dry): its breakers come as pieces
# of text, which ResidentChat turns into the token ids Core's law takes (dry_breaker_ids).
DRY_FIELDS = ("dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers")
DRY_SEQUENCE_BREAKERS = ("\n", ":", "\"", "*")   # the breakers of a request that names none, other servers' default
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "logit_bias", "min_tokens") + DRY_FIELDS
# The package capabilities a resident package declares and crit serve reads (docs/SERVING.md), each named once here;
# a request's sampling field `name` has its own, sampling_capability(name).
JSON_CAPABILITY = "chat-json-v1"
RESIDENT_CAPABILITY = "chat-resident-v1"
STREAM_CAPABILITY = "chat-stream-v1"
CONFIG_CAPABILITY = "chat-config-v1"
IMAGES_CAPABILITY = "chat-images-v1"
CONCURRENT_CAPABILITY = "chat-concurrent-v1"
TOOLS_CAPABILITY = "chat-tools-v1"
STRICT_TOOLS_CAPABILITY = "chat-tools-strict-v1"
TOOL_STREAM_CAPABILITY = "chat-tool-stream-v1"
TOOL_CHOICE_CAPABILITY = "chat-tool-choice-v1"   # tool_choice required or a named function: the adapter forces a call
# Declared by packages sealed before crit 0.2.2 with the interim template tools. Their adapters are ResidentChats, which
# now parse calls themselves, so it reads as chat-tools-v1 (and chat-tool-stream-v1 when the package streams), with
# tool_choice auto or none.
TOOL_TEMPLATE_CAPABILITY = "chat-tool-template-v1"
# The adapter applies a request's response_format (crit_core.constraints / crit/constraints.h); see docs/SERVING.md.
CONSTRAINTS_CAPABILITY = "chat-constraints-v1"
# With it, also a response_format of type grammar: any compiled grammar (structured_outputs regex, choice, grammar).
GRAMMAR_CAPABILITY = "chat-constraints-grammar-v1"
LOGPROBS_CAPABILITY = "chat-logprobs-v1"
SCORE_CAPABILITY = "chat-score-v1"
PLAIN_CAPABILITY = "chat-plain-v1"
# A request may turn the engine's prompt cache off (crit serve's crit.prompt_cache false): it then prefills every
# prompt token, as a measured request must. Without the request's word the cache serves it.
PROMPT_CACHE_CAPABILITY = "chat-prompt-cache-v1"
# A request with limits.fit_output cuts its output cap to the room the prompt leaves in the context.
FIT_OUTPUT_CAPABILITY = "chat-fit-output-v1"
# A request may carry the reply its client predicts (OpenAI's `prediction`, as "prediction": its text). An engine
# whose drafter drafts from it (ResidentChat.predicts) verifies those drafts like any other, so the reply's tokens are
# those of the request without it; any other engine leaves it unread.
PREDICTION_CAPABILITY = "chat-prediction-v1"
CONTINUE_CAPABILITY = "chat-continue-v1"
COMPLETION_CAPABILITY = "completion-v1"
TOKENIZE_CAPABILITY = "chat-tokenize-v1"
# A request's own chat template ("chat_template", a Jinja source of at most MAX_TEMPLATE_BYTES) renders its prompt in
# place of the model's, and its reply is parsed in the formats that template teaches. A ResidentChat keeps the last
# REQUEST_TEMPLATES of them compiled.
REQUEST_TEMPLATE_CAPABILITY = "chat-request-template-v1"
MAX_TEMPLATE_BYTES = 1 << 20
REQUEST_TEMPLATES = 8
# A request with limits.thinking_tokens ends the reply's reasoning there with the format's closing marker.
THINKING_BUDGET_CAPABILITY = "chat-thinking-budget-v1"
# The tokens a step of a repeated reasoning format's reply past its thinking budget, where the sampler cannot bias the
# opening marker out: reasoning opened again is closed within that many tokens.
REOPEN_STEP = 16
# What a resident engine reports for Eval (crit serve's /v1/models engine_facts): whether it speculates and can decode
# plainly, its draft width, the bytes one model pass and one draft step read, the drafts a draft step yields (drafts_per_pass: 1
# where it says none, a block drafter's whole block), the activation format of its quantized matrices' prompt GEMMs (crit-eval's prefill ceilings by activation format), and prompt_cache false when it
# keeps no prompt cache (crit-eval then sends it no follow-up turns). plugins: the plugin filling each slot of an
# engine built from plugins (crit_plugins.Assembly.facts), so a client sees which ones the loaded engine runs.
# decode_via_prompt: a score may decode its continuation through the model's prompt arithmetic (crit smoke tells a
# decode gap's rounding from a fault by it); prefill_continuation: a score may take its continuation rows from one
# prefill chunked as that decode runs (crit smoke compares the two). plain_steps: the paths (rounds, prompts, canvases) the
# model runs through step() instead of a captured graph, each with the driver's reasons (a fallback, as a kernel's).
ENGINE_FACTS = ("speculative", "plain", "draft_width", "bytes_per_pass", "host_bytes_per_pass", "draft_bytes_per_step",
                "drafts_per_pass", "draft_ms", "kv_bytes_per_token", "prompt_activations", "prompt_cache", "plugins",
                "kernels", "matrices", "exactness", "approximations", "decode_via_prompt", "prefill_continuation", "spec_prices",
                "plain_steps")
# What a generation's timing may report beside its phases, for crit serve's telemetry and an Eval adapter's results:
# the drafting facts (drafts accepted and made per round, device time in verify passes and draft steps), which plain
# decoding has none of, and the device expert cache's routed reads and hits, which every decode has.
DRAFT_FACTS = ("accepted", "drafted", "verify_ms", "draft_ms")
EXPERT_FACTS = ("expert_reads", "expert_hits")
# and, of a request that carried a predicted reply, the drafts that came from it and those the target accepted.
PREDICTION_FACTS = ("prediction_drafted", "prediction_accepted")
# and, of a model that writes canvases, the passes each canvas took.
PASS_FACTS = ("passes",)
REQUEST_FACTS = DRAFT_FACTS + EXPERT_FACTS + PREDICTION_FACTS + PASS_FACTS
# The activation formats crit-eval prices a quantized matrix group's prompt GEMMs at (its ceiling.ACTIVATIONS); pair:
# each row as the sum of two in the stored format.
PROMPT_ACTIVATIONS = ("bf16", "fp16_acc", "fp8", "stored", "pair")
TOP_LOGPROBS = 20  # the most alternatives per token a request asks for (OpenAI's top_logprobs range)
MIN_LOGPROB = -9999.0  # what a zero probability reads as, as OpenAI reports it (JSON has no infinity)
TEMPLATE_KWARGS_CAPABILITY = "chat-template-kwargs-v1"
# The chat-template variables a request may set (chat-template-kwargs-v1) and the values each takes: the thinking
# switches chat templates read (enable_thinking or thinking) and a reasoning effort (reasoning_effort), in any of the
# names templates declare (some take xhigh, others max, some turn thinking off with NO_THINK); a template that refuses
# a value it does not declare fails the request with its own message.
NO_THINK_CAPABILITY = "chat-template-no-think-v1"   # the templates' reasoning_effort takes NO_THINK
TEMPLATE_KWARGS = {"enable_thinking": (False, True), "thinking": (False, True),
                   "reasoning_effort": ("low", "medium", "high", "minimal", "xhigh", "max", NO_THINK)}


def dry_breaker_ids(tokenizer, pieces):
    """The ids of the tokens whose text holds one of `pieces` (DRY's sequence breakers), sorted: a token is a breaker
    when the bytes it stands for (Tokenizer.token_bytes) contain a piece's UTF-8 bytes. Cached per tokenizer."""
    return _breaker_ids(tokenizer, tuple(pieces))


@lru_cache(maxsize=16)
def _breaker_ids(tokenizer, pieces):
    needles = [piece.encode("utf-8") for piece in pieces if piece]
    return tuple(t for t, data in enumerate(tokenizer.token_bytes()) if any(n in data for n in needles))


def dry_options(sampling, tokenizer):
    """A request's sampling as Core's law takes it: with any DRY field set, its dry_sequence_breakers (else
    DRY_SEQUENCE_BREAKERS) become dry_breakers, the token ids of `tokenizer` that hold them."""
    if not any(key in sampling for key in DRY_FIELDS):
        return sampling
    out = {key: value for key, value in sampling.items() if key != "dry_sequence_breakers"}
    pieces = sampling.get("dry_sequence_breakers")
    out["dry_breakers"] = list(dry_breaker_ids(tokenizer, DRY_SEQUENCE_BREAKERS if pieces is None else pieces))
    return out


def sampling_capability(name):
    """The package capability that lets crit serve forward request field `name`."""
    return "chat-sampling-" + name.replace("_", "-") + "-v1"


def template_kwarg_capability(name):
    """The package capability that lets a request set chat-template variable `name` (one of TEMPLATE_KWARGS)."""
    return "chat-template-" + name.replace("_", "-") + "-v1"


def template_kwargs(text):
    """The TEMPLATE_KWARGS the model's chat templates read, in TEMPLATE_KWARGS order."""
    from jinja2 import meta
    from crit_core.text import environment
    read = set()
    for name in text.templates:
        read |= meta.find_undeclared_variables(environment(None).parse(text.templates[name].source))
    return tuple(name for name in TEMPLATE_KWARGS if name in read)


def template_no_think(text):
    """Whether the model's chat templates turn thinking off with reasoning_effort NO_THINK: one that reads the variable
    names the value."""
    from crit_core.text import thinking_off
    return any("reasoning_effort" in thinking_off(text.templates[name].source) for name in text.templates)


def template_value(name, value):
    """Whether `value` is one TEMPLATE_KWARGS[name] takes, of the same JSON type (true is not 1)."""
    return any(type(value) is type(choice) and value == choice for choice in TEMPLATE_KWARGS[name])


def template_tool_format(text):
    """The registered tool-call format the model's chat templates teach, or None (crit_core.text.tools)."""
    from crit_core.text import templates_tool_format
    return templates_tool_format(text.templates[name].source for name in text.templates)


def template_reasoning(text):
    """The registered reasoning format the model's chat templates use, or None (crit_core.text.reasoning)."""
    from crit_core.text.reasoning import template_reasoning_format
    sources = [text.templates[name].source for name in getattr(text, "templates", {})]
    return template_reasoning_format(sources) if sources else None


def special_marker_ids(text, markers):
    """The ids of the markers the tokenizer holds as single special tokens."""
    from crit_core.text.markers import marker_ids
    return frozenset(marker_ids(text.tokenizer, markers).values())


def spelled_special_ids(text, markers):
    """The ids of the special tokens the markers spell, alone or among text (a header to=self<|message|>)."""
    tokenizer = text.tokenizer
    special = set(tokenizer.special_ids)
    return frozenset(i for marker in markers
                     for i in tokenizer.encode(marker, add_special_tokens=False, split_special_tokens=False)
                     if i in special)


def kept_special_ids(text, tool_format=None):
    """Special-token ids among the tool-call markers (of `tool_format`, else of the template's registered format):
    the reply text keeps them so the calls can be parsed; every other special token is still skipped."""
    from crit_core.text.tools import format_markers
    format = tool_format or template_tool_format(text)
    return special_marker_ids(text, format_markers(format)) if format is not None else frozenset()


def forces_calls(text, tool_format=None):
    """Whether ResidentChat can force calls (chat-tool-choice-v1) in the package's `tool_format`, else the format the
    model's chat template teaches: it writes grammars for formats crit registers, those that have one, and only when
    the tokenizer spells their markers as text, since a grammar cannot write a special token."""
    from crit_core.text.tools import FORMATS, format_markers
    format = tool_format if tool_format is not None else template_tool_format(text)
    return (isinstance(format, str) and format in FORMATS and FORMATS[format][5] is not None
            and not special_marker_ids(text, format_markers(format)))


def capabilities(text, sampling=(), *, stream=True, config=True, tool_format=None, images=False, concurrent=False,
                 logprobs=False, score=False, plain=False, grammars=False, constraints=False, continuation=True,
                 completion=None, tokenize=True, reasoning_format=None, prompt_cache=False, request_template=True):
    """The serving capabilities a package built on ResidentChat declares, for a model's ModelText and the package's
    own `tool_format` (ResidentChat.tool_format) and `reasoning_format` (ResidentChat.reasoning_format), if any; a
    reasoning format, its own or the one the templates teach, declares chat-thinking-budget-v1, and False declares
    none. logprobs: the engine sets ResidentChat.logprobs; score:
    it sets ResidentChat.scores and implements score_tokens(); plain: it sets ResidentChat.plain; grammars: it sets
    ResidentChat.grammars; constraints: it sets ResidentChat.constraints; continuation False: it renders its own prompt and does not continue a final assistant
    message; completion: raw prompts (completion-v1), which ResidentChat continues with any decoder, by default
    unless `images`: an images engine passes True when its generate_prepared also takes PreparedPrompt(ids) without
    inputs; tokenize False: its prompt_ids() override is not safe to call beside generation (ResidentChat.render).
    The TEMPLATE_KWARGS the chat templates read are declared with chat-template-kwargs-v1, and chat-template-no-think-v1
    where reasoning_effort turns thinking off (template_no_think). Every ResidentChat fits
    its output to the context (chat-fit-output-v1) and takes a request's predicted reply (chat-prediction-v1: drafts
    for an engine that sets ResidentChat.predicts, unread by any other). prompt_cache: it sets ResidentChat.prompt_cache and its
    generate_tokens takes prompt_cache (chat-prompt-cache-v1). request_template False: its prompt_ids() override
    renders its own prompt, so a request's chat_template (chat-request-template-v1) would not reach it."""
    unknown = sorted(set(sampling) - set(SAMPLING))
    if unknown:
        raise ValueError("Unknown sampling fields: " + ", ".join(unknown))
    result = [JSON_CAPABILITY, RESIDENT_CAPABILITY, FIT_OUTPUT_CAPABILITY, PREDICTION_CAPABILITY]
    result += [STREAM_CAPABILITY] if stream else []
    result += [CONFIG_CAPABILITY] if config else []
    result += [CONTINUE_CAPABILITY] if continuation else []
    result += [COMPLETION_CAPABILITY] if (not images if completion is None else completion) else []
    result += [TOKENIZE_CAPABILITY] if tokenize else []
    result += [REQUEST_TEMPLATE_CAPABILITY] if request_template else []
    result += [IMAGES_CAPABILITY] if images else []
    result += [CONCURRENT_CAPABILITY] if concurrent else []
    result += [LOGPROBS_CAPABILITY] if logprobs else []
    result += [SCORE_CAPABILITY] if score else []
    result += [PLAIN_CAPABILITY] if plain else []
    result += [PROMPT_CACHE_CAPABILITY] if prompt_cache else []
    result += [CONSTRAINTS_CAPABILITY, GRAMMAR_CAPABILITY] if constraints else []
    if tool_format is not None or template_tool_format(text):
        result += [TOOLS_CAPABILITY] + ([TOOL_STREAM_CAPABILITY] if stream else [])
        result += [TOOL_CHOICE_CAPABILITY] if grammars and forces_calls(text, tool_format) else []
    if reasoning_format is not False and (reasoning_format is not None or template_reasoning(text)):
        result += [THINKING_BUDGET_CAPABILITY]
    variables = template_kwargs(text)
    result += [TEMPLATE_KWARGS_CAPABILITY, *map(template_kwarg_capability, variables)] if variables else []
    result += [NO_THINK_CAPABILITY] if template_no_think(text) else []
    return result + [sampling_capability(name) for name in SAMPLING if name in sampling]


def engine_facts(engine):
    """The ENGINE_FACTS a resident engine holds in its `facts` (crit_core.native's engines hold their info there):
    booleans for speculative, plain, prompt_cache, decode_via_prompt and prefill_continuation, {"link", "cpu"} byte counts for
    host_bytes_per_pass, non-negative finite numbers for the rest; plain only on a speculative engine that sets
    `plain`. None when it reports none."""
    import math
    found = getattr(engine, "facts", None)
    if not isinstance(found, dict):
        return None
    out = {}
    for key in ENGINE_FACTS:
        value = found.get(key)
        if key == "prompt_activations":
            if prompt_activations(value):
                out[key] = value
        elif key in ("speculative", "plain", "prompt_cache", "decode_via_prompt", "prefill_continuation"):
            if isinstance(value, bool):
                out[key] = value
        elif key == "plugins":
            if isinstance(value, dict) and all(isinstance(k, str) and (v is None or isinstance(v, str))
                                               for k, v in value.items()):
                out[key] = dict(value)
        elif key == "kernels":
            # crit's kernels the plugins run (crit_plugins.kernels): per kernel its source (tuned: built with the
            # engine's tuning or a shipped table for this GPU; built: with its default knobs; fallback), the tuning
            # file, the shipped table (crit_kernels.shipped) and, for a fallback, why.
            if isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, dict) and
                                               v.get("source") in ("tuned", "built", "fallback") for k, v in value.items()):
                out[key] = {k: {f: v[f] for f in ("source", "tuning", "shipped", "reason", "plugins") if f in v}
                            for k, v in value.items()}
        elif key == "plain_steps":
            # The paths the model runs through step() on a GPU, where a captured graph would (crit_plugins.policy
            # PLAIN_PATHS), each with the driver's reasons: a fallback, which crit run's serve check refuses unplanned.
            if isinstance(value, dict) and value and all(
                    k in ("rounds", "prompts", "canvases") and isinstance(v, list) and v and all(isinstance(r, str) for r in v)
                    for k, v in value.items()):
                out[key] = {k: list(v) for k, v in value.items()}
        elif key == "exactness":
            # The exactness of the engine's rows (crit_plugins.Assembly.exactness): the levels its configuration
            # asks per phase (or None), the lowest level its plugins keep in each, and each plugin's own.
            report = exactness_fact(value)
            if report is not None:
                out[key] = report
        elif key == "matrices":
            # The matrix shapes the projections loaded, as the model stacked them ({N, K, format}): crit kernels sweep
            # --matrices tunes for exactly these.
            if isinstance(value, list) and value and all(
                    isinstance(m, dict) and isinstance(m.get("N"), int) and isinstance(m.get("K"), int)
                    and isinstance(m.get("format"), str) for m in value):
                out[key] = [{"N": m["N"], "K": m["K"], "format": m["format"]} for m in value]
        elif key == "spec_prices":
            # The EngineSpec's prices the engine was loaded under (crit_plugins.assemble.PRICES: KV elements a token,
            # the held and stored bytes of its 16-bit target matrices), which crit Eval sizes the engine by
            if isinstance(value, dict) and value and all(
                    isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0
                    for k, v in value.items()):
                out[key] = dict(value)
        elif key == "host_bytes_per_pass":
            # The part of bytes_per_pass read from host memory: {"link": copied over the host link, "cpu": computed
            # by the CPU}, which crit-eval prices at the probe's host rates.
            if isinstance(value, dict) and value and set(value) <= {"link", "cpu"} and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0
                    for v in value.values()):
                out[key] = dict(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
            out[key] = value
    if "plain" in out:
        out["plain"] = bool(out["plain"] and out.get("speculative") and getattr(engine, "plain", False))
    return out or None


def exactness_fact(value):
    """The engine fact "exactness" as crit serve publishes it, or None where it is not one: {"asked": {"decode":
    level, "prompt": level} or None, "decode" and "prompt": the lowest level the plugins keep (a phase none states
    left out), "plugins": {plugin: {phase: level, or None where it computes none of the phase's numbers}},
    "unstated": {plugin: [phase]}, the phases a plugin that computes the rows' numbers leaves out (only where one
    does), "setting": strict or relaxed, the setting its rows keep (an engine built before the setting states
    none)}."""
    from crit_plugins.exactness import EXACTNESS_SETTINGS, LEVELS, PHASES
    def levels(found, whole=False, none=False):
        return (isinstance(found, dict) and set(found) <= set(PHASES) and (len(found) == 2 or not whole)
                and all(level in LEVELS or (none and level is None) for level in found.values()))
    if not isinstance(value, dict) or not (value.get("asked") is None or levels(value["asked"], whole=True)):
        return None
    plugins = value.get("plugins") or {}
    if not isinstance(plugins, dict) or not all(isinstance(k, str) and levels(v, none=True)
                                                for k, v in plugins.items()):
        return None
    unstated = value.get("unstated") or {}
    if not isinstance(unstated, dict) or not all(
            isinstance(k, str) and isinstance(v, (list, tuple)) and set(v) <= set(PHASES) for k, v in unstated.items()):
        return None
    out = {"asked": dict(value["asked"]) if value.get("asked") else None}
    for phase in PHASES:
        if value.get(phase) in LEVELS:
            out[phase] = value[phase]
    if plugins:
        out["plugins"] = {k: dict(v) for k, v in plugins.items()}
    if unstated:
        out["unstated"] = {k: list(v) for k, v in unstated.items()}
    if value.get("setting") in EXACTNESS_SETTINGS:
        out["setting"] = value["setting"]
    return out


def prompt_activations(value):
    """Whether `value` declares prompt activations as crit-eval reads them: one of PROMPT_ACTIVATIONS for every quantized
    format, or per stored format (fp8, nvfp4) one of them or {activation: share} with non-negative shares."""
    import math
    if isinstance(value, str):
        return value in PROMPT_ACTIVATIONS
    if not isinstance(value, dict) or not value:
        return False
    for name, mix in value.items():
        if not isinstance(name, str):
            return False
        if isinstance(mix, str):
            if mix not in PROMPT_ACTIVATIONS:
                return False
        elif not isinstance(mix, dict) or not mix or any(
                key not in PROMPT_ACTIVATIONS or isinstance(share, bool) or not isinstance(share, (int, float))
                or not math.isfinite(share) or share < 0 for key, share in mix.items()):
            return False
    return True


def activations_served(asked, served):
    """Whether an engine whose facts declare prompt activations `served` (per stored format) serves the ones it is
    asked (`asked`: a plan's prompt_activations, one activation for every quantized format or one per format). A
    format's own name asks what "stored" does (fp8 of the FP8 matrices). An engine that declares none multiplies no
    quantized format's prompt rows, whatever is asked."""
    if served is None:
        return True
    if isinstance(asked, str) and isinstance(served, dict):
        asked = {name: asked for name in served}

    def stored(activations):
        if not isinstance(activations, dict):
            return activations
        return {name: "stored" if value == name else value for name, value in activations.items()}
    return stored(served) == stored(asked)


def continued_timing(timings, tokens):
    """The timing of a reply generated in several parts (a thinking budget's continuation): the first part's prefill
    and first token, and every later part's time, including the prefill that read the reply so far, as decode time
    over the reply's `tokens` after the first. Per-round counts are left out, since the parts' rounds do not sum to
    one decode."""
    first = timings[0]
    later = sum(float(t["prefill_ms"]) + float(t.get("decode_ms") or 0) for t in timings[1:])
    return {**{k: first[k] for k in ("prefill_tokens",) if k in first}, "prefill_ms": first["prefill_ms"],
            "first_token_ms": first["first_token_ms"], "decode_ms": float(first.get("decode_ms") or 0) + later,
            "decode_tokens": tokens - 1}


def logprob_row(token, row, alternatives):
    """[token, logprob, [[token, logprob], ...]] for a response's "logprobs": exactly `alternatives` ranked
    alternatives, log-probabilities clamped into [MIN_LOGPROB, 0] (Core allows -inf and a rounding tolerance)."""
    logprob, top = row
    if len(top) != alternatives:
        raise ValueError(f"The engine returned {len(top)} alternatives for a token, not {alternatives}")
    return [int(token), clamp_logprob(logprob), [[int(other), clamp_logprob(value)] for other, value in top]]


def clamp_logprob(value):
    """A log-probability clamped into [MIN_LOGPROB, 0] (NaN reads as MIN_LOGPROB)."""
    return min(0.0, max(MIN_LOGPROB, float(value)))


class ScoreRows:
    """Score rows as flat arrays, which score_tokens() may return in place of a list of rows (crit_core.native's
    engines do): each row's log-probability in `logprobs` and its `alternatives` ranked alternatives row by row in
    `top_tokens` (array.array "i", int32) and `top_logprobs` (array.array "f" or "d"). It reads as the rows it holds
    (len, indexing and iteration give (logprob, [(token, logprob), ...])), and ResidentChat.score packs it without a
    loop over its rows."""

    def __init__(self, logprobs, top_tokens, top_logprobs, alternatives):
        if len(top_tokens) != len(top_logprobs) or len(top_tokens) != alternatives * len(logprobs):
            raise ValueError(f"Score rows need {alternatives} alternative tokens and log-probabilities per row")
        self.logprobs, self.top_tokens, self.top_logprobs = logprobs, top_tokens, top_logprobs
        self.alternatives = alternatives

    def __len__(self):
        return len(self.logprobs)

    def __getitem__(self, index):
        index, k = range(len(self))[index], self.alternatives
        return self.logprobs[index], list(zip(self.top_tokens[index * k:(index + 1) * k],
                                              self.top_logprobs[index * k:(index + 1) * k]))

    def __iter__(self):
        return (self[index] for index in range(len(self)))


def _encoded(typecode, values):
    """base64 of `values` as a little-endian array of `typecode`."""
    try:
        same = isinstance(values, array.array) and values.typecode == typecode
        data = values if same else array.array(typecode, values)
    except OverflowError:
        raise ValueError("Score token ids must be below 2**31") from None
    if sys.byteorder != "little":
        data = array.array(typecode, data)
        data.byteswap()
    return base64.b64encode(data.tobytes()).decode("ascii")


def _clamped(values):
    """array("d") of log-probabilities clamped as clamp_logprob clamps them; the comparison keeps the values already
    in range without a call per value."""
    return array.array("d", [value if MIN_LOGPROB <= value < 0.0 else clamp_logprob(value) for value in values])


def packed_scores(tokens, rows, alternatives):
    """One part of a score response record in the packed format (ResidentChat.score for a request with "format":
    "packed"): {"count", "alternatives", "tokens", "logprobs", "top_tokens", "top_logprobs"}, base64 of
    little-endian arrays, the tokens and alternative tokens int32 and the log-probabilities float64 (an engine's values
    exactly, as JSON rows hold them), the alternatives row by row. `rows` are a ScoreRows or a list of (logprob,
    [(token, logprob), ...]) rows, one per token; log-probabilities are clamped as logprob_row clamps them."""
    if isinstance(rows, ScoreRows):
        if rows.alternatives != alternatives:
            raise ValueError(f"The engine returned {rows.alternatives} alternatives for a token, not {alternatives}")
        logprobs, top_tokens, top_logprobs = rows.logprobs, rows.top_tokens, rows.top_logprobs
    else:
        if any(len(top) != alternatives for _, top in rows):
            raise ValueError(f"The engine returned other than {alternatives} alternatives for a token")
        logprobs = [logprob for logprob, _ in rows]
        top_tokens = [int(token) for _, top in rows for token, _ in top]
        top_logprobs = [value for _, top in rows for _, value in top]
    return {"count": len(tokens), "alternatives": alternatives, "tokens": _encoded("i", [int(t) for t in tokens]),
            "logprobs": _encoded("d", _clamped(logprobs)), "top_tokens": _encoded("i", top_tokens),
            "top_logprobs": _encoded("d", _clamped(top_logprobs))}


def unpacked_scores(part):
    """(tokens, logprobs, top_tokens, top_logprobs, alternatives) of a packed part (packed_scores): array.array "i"
    and "d" in this machine's byte order. ValueError when it is malformed or its arrays do not add up."""
    if not isinstance(part, dict) or set(part) != {"count", "alternatives", "tokens", "logprobs", "top_tokens",
                                                   "top_logprobs"}:
        raise ValueError("A packed score part holds count, alternatives, tokens, logprobs, top_tokens and top_logprobs")
    count, alternatives = part["count"], part["alternatives"]
    if type(count) is not int or type(alternatives) is not int or count < 0 or not 0 <= alternatives <= TOP_LOGPROBS:
        raise ValueError("A packed score part's count and alternatives are integers")

    def numbers(typecode, key, size):
        if not isinstance(part[key], str):
            raise ValueError(f"A packed score part's {key} is base64 text")
        try:
            data = array.array(typecode, base64.b64decode(part[key], validate=True))
        except ValueError as exc:
            raise ValueError(f"A packed score part's {key} is not a {typecode} array: {exc}") from None
        if sys.byteorder != "little":
            data.byteswap()
        if len(data) != size:
            raise ValueError(f"A packed score part's {key} holds {len(data)} values, not {size}")
        return data
    return (numbers("i", "tokens", count), numbers("d", "logprobs", count),
            numbers("i", "top_tokens", count * alternatives), numbers("d", "top_logprobs", count * alternatives),
            alternatives)


def chat_prompt(request, *, images=False):
    """(messages, tools) for ModelText.encode_chat: tool history keeps its calls and results, and the request's
    tools are rendered unless tool_choice is "none"; ResidentChat parses the calls."""
    from crit_core.text import openai_messages
    tools = request.get("tools") if request.get("tool_choice", "auto") != "none" else None
    return openai_messages(request["messages"], images=images), (tools or None)


class RequestRejected(ValueError):
    """A request the engine refuses before generating anything: crit serve answers it with a 400 and keeps the engine
    loaded, where any other failure retires the host. `reason` names the rule; `details` hold its facts (JSON values)
    for the API's error."""
    reason = "rejected"

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details

    def record(self):
        return {"reason": self.reason, **self.details}


class ContextExceeded(RequestRejected):
    """The prompt plus the requested output exceeds the engine's context."""
    reason = "context_exceeded"

    def __init__(self, prompt_tokens, output_tokens, capacity):
        super().__init__(f"prompt of {prompt_tokens} tokens plus {output_tokens} output tokens exceeds the context of "
                         f"{capacity} tokens", prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                         capacity=capacity)


@contextmanager
def refused_text():
    """Invalid text-layer input (a crit_core.text.TextError: a message, template variable or token id) as a
    RequestRejected."""
    from crit_core.text import TextError
    try:
        yield
    except TextError as exc:
        raise RequestRejected(str(exc)) from None


def image_parts(request):
    """Whether a request's messages carry image parts."""
    return any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
               for m in request["messages"])


@dataclass(frozen=True)
class PreparedPrompt:
    """Request-local token ids, optional engine inputs, and actual context positions.

    Image expansion may occupy more positions than the template's placeholder ids.
    The engine supplies that count; Crit never guesses it from an image's size.
    """
    ids: object
    inputs: object = None
    token_count: int | None = None


# The model's generation fields a served request takes where it names none of its own (served_sampling).
SERVED_DEFAULTS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty")


def served_sampling(defaults, request, applied):
    """A request's sampling over the served default: `defaults` is the model's own generation settings (the run's
    frozen recon's "sampling", else generation_config.json's explicit fields), `request` the fields the request set,
    `applied` the fields the engine applies. A model that samples by default (do_sample) gives a request its
    temperature, filters and repetition penalty for each of those the request leaves out; one that does not is
    decoded greedily, as its own generate() does. A request that asks for temperature 0 takes none of them: it is
    the greedy protocol's (Eval, crit smoke, the serving checks), whose options stay exactly what it sent."""
    request = dict(request or {})
    if not (defaults or {}).get("do_sample") or request.get("temperature") == 0:
        return request
    served = {key: defaults[key] for key in SERVED_DEFAULTS if defaults.get(key) is not None and key in applied}
    return {**served, **request}


class _TemplateView:
    """A request's own chat template (ResidentChat._view): the model's text with that template as its only one, and
    what ResidentChat finds the template teaches, kept under the names it keeps them under for the model's own."""

    def __init__(self, text):
        self.text = text


# The prompt-token caches of the process by the identity (path and sha256) of the files the text layer read, so every
# ResidentChat of one tokenizer shares one: they hold tokenizer output only, bounded per cache.
_PROMPT_TOKEN_CACHES = {}


class ResidentChat:
    """chat-resident-v1 over an engine's token generator. Subclasses set `sampling` (the request fields their
    decoder applies) and implement generate_tokens(); `stop_ids` defaults to the model's generation stop tokens.
    Configuration "chat_template_kwargs" passes variables to the chat template (for example enable_thinking); a
    request's "template_kwargs" (chat-template-kwargs-v1) set those of TEMPLATE_KWARGS the templates read over them.
    Calls are parsed in the format the chat template teaches, or in `tool_format`, a crit_core.text.ToolFormat a
    package sets for a syntax crit does not register; replies carry them as tool_calls (chat-tools-v1). Reasoning is
    split from the reply in the markers the chat template uses (crit_core.text.reasoning) and returned as
    `reasoning`, streamed as {"reasoning": text}; `reasoning_format` sets a crit_core.text.ReasoningFormat for
    markers crit does not register, or False to leave reasoning in the reply. `logprobs` True: the decoder reports
    each token's log-probability and up to TOP_LOGPROBS alternatives (chat-logprobs-v1); the response then carries
    them for every generated token but stop tokens, reasoning and tool calls included. `grammars` True: the decoder
    keeps a reply to a grammar, so tool_choice "required" or a named function forces the calls (chat-tool-choice-v1)
    in a registered format; the model may reason first when the tokenizer spells the reasoning markers as text.
    `constraints` True: it keeps a reply to a request's response_format as well (chat-constraints-v1). A raw
    prompt (completion-v1) skips the template, tools and the reasoning split: the reply is all the text the model
    writes, and its log-probabilities keep the stop token's row. `prompt_token_cache` True (the default): a chat
    prompt that extends a recent one, as a conversation's next turn does, is encoded from near the seam
    (crit_core.text.PromptTokenCache); False encodes every prompt in full. `loop_stop` True (or a dict of
    crit_core.text.LoopDetector options) ends a reply that has settled into repeating one span exactly, through the
    generator's cancelled(), as "stop" with the tokens so far; a grammar-constrained reply is never cut. Off (None)
    by default. A request takes the model's own sampling for the fields it does not set (served_sampling): the
    served default is the run's frozen recon's, else generation_config.json's. A request's "chat_template"
    (chat-request-template-v1) renders that request with its template in place of the model's (_view)."""
    sampling = ()
    logprobs = False
    scores = False
    plain = False
    prompt_cache = False
    # generate_tokens takes prediction= (the tokens of the reply a request predicts) and drafts from them, every
    # draft verified; its timing may then report PREDICTION_FACTS. Off: a request's prediction is left unread.
    predicts = False
    decode_via_prompt = False
    # score_tokens takes prefill_continuation=True: the continuation rows from one prefill of prompt and continuation
    # chunked as decode_via_prompt runs them (the prompt in its chunks, every continuation token a one-token chunk).
    prefill_continuation = False
    grammars = False
    constraints = False
    tool_format = None
    reasoning_format = None
    images = False
    max_concurrent_requests = 1
    priorities = False   # generate_tokens takes priority= (Core's adapter: Core's runtime orders waiting requests)
    prompt_token_cache = True
    loop_stop = None

    def create_request(self, request):
        """Return an independent ResidentChat sharing only safe model resources.

        Concurrent packages implement this factory. The host resets and closes
        its result after generation settles; the parent keeps shared weights.
        """
        raise NotImplementedError("Concurrent adapters must provide create_request(request)")

    def __init__(self, context, model, *, configuration=None, stop_ids=None, capacity=None, template_variables=None):
        from crit_core.model import open_model
        from crit_core.text import load_model_text
        from crit_core.text.prompt_cache import PromptTokenCache
        self.context = context
        self.configuration = dict(configuration if configuration is not None else (context.configuration or {}))
        # A folder's files, or those a lone GGUF's metadata derives.
        files = open_model(model).files
        self.text = load_model_text(files, clock=None)
        if self.prompt_token_cache and getattr(self.text, "prompt_tokens", False) is None:   # a ModelText without one
            # One cache per tokenizer in the process: a package reopened in the same host (crit serve's switch back,
            # Eval's lower-context engine) finds the prompts it encoded before, instead of encoding them in full again.
            identity = tuple((r.path, r.sha256) for r in files.records)
            cache = _PROMPT_TOKEN_CACHES.get(identity)
            if cache is None:
                cache = _PROMPT_TOKEN_CACHES[identity] = PromptTokenCache(self.text.tokenizer)
            self.text = replace(self.text, prompt_tokens=cache)
        limits = getattr(context, "limits", {}) or {}
        self.capacity = int(capacity or limits.get("kv_tokens") or 0) or None
        self.stop_ids = set(self.text.generation.stop_token_ids if stop_ids is None else stop_ids)
        if template_variables is None:
            # The engine's own chat_template_kwargs, else the variables its run's recon froze (configuration["recon"]).
            template_variables = (self.configuration["chat_template_kwargs"] if "chat_template_kwargs" in self.configuration
                                  else (self.configuration.get("recon") or {}).get("template_variables"))
        self.template_variables = dict(template_variables or {})
        # The served default sampling: what the run's recon froze, else the model's generation defaults as read.
        frozen = (self.configuration.get("recon") or {}).get("sampling")
        self.default_sampling = dict(self.text.generation.sampling_defaults() if frozen is None else frozen)
        self._views, self._views_lock = OrderedDict(), threading.Lock()   # request templates (_view), shared by copies
        self.kept_special = None   # tool-marker special tokens, found on the first request with tools
        self.calls_format = None   # tool_format, else the template's registered format, found with them
        unknown = sorted(set(self.sampling) - set(SAMPLING))
        if unknown:
            raise ValueError("Unknown sampling fields: " + ", ".join(unknown))

    def generate_tokens(self, ids, max_new_tokens, sampling, on_tokens, cancelled):
        """Decode up to max_new_tokens after prompt `ids`, calling on_tokens(list of ids) as tokens are accepted.
        `sampling` holds only request fields from `self.sampling`; absent fields keep the engine's defaults.
        Return (tokens, timing), with tokens None when cancelled() turned true. timing: prefill_ms, decode_ms,
        first_token_ms, and optionally prefill_tokens (prompt tokens actually computed), decode_tokens (output
        tokens the decode phase produced, never drafting rounds; default: all but the first) and rounds (target
        passes after prefill, a speculative engine's verify rounds; crit serve reports output tokens per round).
        An engine with `logprobs` also takes logprobs=n when the request asks for them and then calls
        on_tokens(tokens, rows): per token (logprob, [(token, logprob), ...]) with its n most likely alternatives,
        ranked, natural-log probabilities of the raw logits (crit::core::TokenLogprob). An engine with `plain` also takes
        plain=True when the request asks for plain decoding: one token per target pass, no drafting. An engine with
        `grammars` also takes constraint={"type": "grammar", "grammar": artifact} when the request forces tool calls: a
        crit-byte-grammar-v1 artifact the reply's bytes must keep to (a fresh GrammarMatcher over
        ByteGrammar::load(artifact) masking every position, a stop token only where the grammar is complete), so the
        reply is the calls; one with `constraints` takes the request's response_format as constraint, {"type":
        "json_object"} or a json_schema or grammar type with its compiled "grammar" (docs/SERVING.md). timing may add accepted (drafts accepted in each round), verify_ms and
        draft_ms (device time in verify passes and draft steps), expert_reads and expert_hits (the decode's routed
        expert reads and those the device's expert cache served), and passes (the passes each canvas of a model that
        writes canvases took), which crit serve reports in its telemetry."""
        raise NotImplementedError

    def score_tokens(self, ids, continuation, top_k, cancelled, prompt_rows):
        """chat-score-v1: (prompt rows, continuation rows, timing) for prompt `ids` followed by the fixed
        `continuation`, each row (logprob of the token, [(token, logprob), ...its top_k alternatives, ranked]).
        Prompt rows score ids[1:] from one prefill of `ids`, as the engine prefills a request, reading every
        position; with prompt_rows false there are none ([]), and the prompt is only prefilled as for a reply.
        Continuation rows score each continuation token as decoding after that prefill produces it, every step
        forced to the continuation (a speculative engine's drafts accepted only while they equal it, each
        correction and bonus token taken from it): the first from the prefill's last position, the others from
        decode steps. Return None for the rows when cancelled() turned true. timing: prefill_ms, decode_ms.
        An engine whose `decode_via_prompt` is True also takes decode_via_prompt=True (a request's debug option): the
        decode steps then run the model's prompt arithmetic, each row a one-token prompt chunk, with the same KV and
        positions; ResidentChat.score refuses the option on another engine and passes it only when set. One whose
        `prefill_continuation` is True takes prefill_continuation=True (a debug option too): the continuation rows
        then come from one prefill of ids and continuation, chunked as that decode runs it (ids in its prompt chunks,
        the last ending at the continuation, every continuation token a one-token chunk), no decode step run."""
        raise NotImplementedError

    def score(self, request, cancellation):
        """The response record of a score request (chat-score-v1): {"prompt": rows, "continuation": rows,
        "telemetry"}, rows [token, logprob, [[token, logprob], ...top_logprobs]] as logprob_row makes them; for a
        request offering "format": "packed" (crit serve's), each part packed (packed_scores) and the record naming
        "format": "packed", which holds the same values without a JSON row per position."""
        ids, continuation = list(request["prompt_ids"]), list(request["continuation_ids"])
        top_k, wanted = request["top_logprobs"], request["prompt_rows"]
        via_prompt = request.get("decode_via_prompt", False)
        if type(via_prompt) is not bool or via_prompt and not self.decode_via_prompt:
            raise ValueError("decode_via_prompt is true or false, on an engine whose model plugin routes decode rows "
                             "through its prompt path (its info's decode_via_prompt)")
        prefilled = request.get("prefill_continuation", False)
        if type(prefilled) is not bool or prefilled and not self.prefill_continuation:
            raise ValueError("prefill_continuation is true or false, on an engine whose model plugin scores a text "
                             "chunked as its decode runs (its info's prefill_continuation)")
        if via_prompt and prefilled:
            raise ValueError("decode_via_prompt and prefill_continuation are two ways to score the continuation: "
                             "a request asks one")
        asked = {"decode_via_prompt": True} if via_prompt else {"prefill_continuation": True} if prefilled else {}
        prompt_rows, continuation_rows, timing = self.score_tokens(ids, continuation, top_k, cancellation.is_set,
                                                                   wanted, **asked)
        if prompt_rows is None or continuation_rows is None:
            cancellation.check()
            raise ValueError("The engine stopped scoring without being cancelled")
        expected = len(ids) - 1 if wanted else 0
        if len(prompt_rows) != expected or len(continuation_rows) != len(continuation):
            raise ValueError(f"The engine scored {len(prompt_rows)} prompt and {len(continuation_rows)} continuation "
                             f"positions, not {expected} and {len(continuation)}")
        record = {"schema_version": 1, "record_kind": "score_response", "request_id": request["request_id"],
                  "candidate_id": request["candidate_id"], "package_sha256": request["package_sha256"],
                  "telemetry": {key: timing.get(key) for key in ("prefill_ms", "decode_ms")}}
        prompt_tokens = ids[1:] if wanted else []
        if request.get("format") == "packed":
            return {**record, "format": "packed", "prompt": packed_scores(prompt_tokens, prompt_rows, top_k),
                    "continuation": packed_scores(continuation, continuation_rows, top_k)}
        return {**record, "prompt": [logprob_row(token, row, top_k) for token, row in zip(prompt_tokens, prompt_rows)],
                "continuation": [logprob_row(token, row, top_k) for token, row in zip(continuation, continuation_rows)]}

    def effective_configuration(self):
        return dict(self.configuration)

    def prompt_ids(self, request):
        messages, tools, variables = self._chat_template(request)
        text = self._text(request)
        if not request.get("continue_final_message"):
            return text.encode_chat(messages, tools=tools, **variables)
        from crit_core.text import TextError
        try:
            return text.encode_chat(messages, tools=tools, **variables)
        except TextError as exc:
            raise RequestRejected("The model's chat template cannot continue the final message: " + str(exc)) from None

    def _chat_template(self, request):
        """(messages, tools, variables) a chat request's prompt renders with: the configuration's template variables
        under the request's template_kwargs, and add_generation_prompt, or continue_final_message (chat-continue-v1),
        which leaves the final assistant message open."""
        messages, tools = chat_prompt(request, images=self.images)
        variables = dict(self.template_variables, **self._template_kwargs(request))
        if not request.get("continue_final_message"):
            return messages, tools, dict(variables, add_generation_prompt=True)
        # chat-continue-v1: the final assistant message is left open; calls are only parsed from a reply's start.
        if messages[-1]["role"] != "assistant":
            raise RequestRejected("continue_final_message needs a final assistant message")
        if request.get("tools"):
            raise RequestRejected("This engine cannot continue a final message in a request with tools")
        return messages, tools, dict(variables, continue_final_message=True)

    def _template_kwargs(self, request):
        """The request's template_kwargs: variables of TEMPLATE_KWARGS the chat templates read, each set to a value it
        takes. RequestRejected otherwise."""
        found = request.get("template_kwargs") or {}
        if not found:
            return found
        view = self._view(request)
        read = self._taught(view, "_read_variables", template_kwargs)
        for name, value in found.items():
            if name not in read or not template_value(name, value):
                raise RequestRejected(f"The chat template does not take {name} = {value!r}")
        return found

    def _view(self, request):
        """The _TemplateView of the request's own chat template (chat-request-template-v1), or None for a request
        without one: the model's text with that template as its "default", compiled on its first request and kept for
        the next ones (the last REQUEST_TEMPLATES). RequestRejected for one that is not a template's source or does
        not compile."""
        source = request.get("chat_template")
        if source is None:
            return None
        if not isinstance(source, str) or not source.strip():
            raise RequestRejected("chat_template must be a chat template's source")
        data = source.encode("utf-8", "surrogatepass")
        if len(data) > MAX_TEMPLATE_BYTES:
            raise RequestRejected(f"chat_template exceeds {MAX_TEMPLATE_BYTES:,} bytes")
        import hashlib
        key = hashlib.sha256(data).hexdigest()
        if getattr(self, "_views", None) is None:   # a subclass that set up self.text itself
            self._views, self._views_lock = OrderedDict(), threading.Lock()
        with self._views_lock:
            view = self._views.get(key)
            if view is not None:
                self._views.move_to_end(key)
                return view
        from crit_core.text import ChatTemplates, TextError
        try:
            templates = ChatTemplates.from_sources({"default": source}, special_tokens=self.text.tokenizer.special_tokens,
                                                   clock=None)
        except TextError as exc:
            raise RequestRejected("chat_template: " + str(exc)) from None
        view = _TemplateView(replace(self.text, templates=templates, template_origin="request"))
        with self._views_lock:
            view = self._views.setdefault(key, view)
            while len(self._views) > REQUEST_TEMPLATES:
                self._views.popitem(last=False)
        return view

    def _text(self, request):
        """The text a chat request renders with: its own chat template's (_view), else the model's."""
        view = self._view(request)
        return self.text if view is None else view.text

    def _taught(self, view, name, find):
        """What the chat templates teach, kept under `name` once found (find(text)): on the request template's view,
        else on the adapter for the model's own templates."""
        holder = self if view is None else view
        found = getattr(holder, name, None)
        if found is None:
            found = find(holder.text)
            setattr(holder, name, found)
        return found

    def completion_ids(self, request):
        """completion-v1: the token ids of a request's raw prompt, {"ids": [...]} as given or {"text": ...} encoded
        with the tokenizer's special tokens (the BOS its post-processor adds; one when the text already starts with
        it), control-token text read as those tokens as in a template. Ids outside the vocabulary, text the tokenizer
        cannot encode and a prompt of no tokens are refused (RequestRejected)."""
        from crit_core.text import TextError
        prompt, tokenizer = request["prompt"], self.text.tokenizer
        try:
            ids = (tokenizer.validate(prompt["ids"]) if "ids" in prompt
                   else tokenizer.encode(prompt["text"], add_special_tokens=True))
        except TextError as exc:
            raise RequestRejected("prompt: " + str(exc)) from None
        if "text" in prompt and tokenizer.bos_token_id is not None and ids[:2] == [tokenizer.bos_token_id] * 2:
            ids = ids[1:]
        if not ids:
            raise RequestRejected("The prompt encodes to no tokens")
        return ids

    @contextmanager
    def prepare_prompt(self, request, cancellation):
        """Override for images; yield PreparedPrompt and release private inputs in finally.

        Use prompt_ids() to render ordered image/text parts through the checkpoint's
        template. The engine supplies image decoding, vision arithmetic and layout.
        """
        if image_parts(request):
            raise ValueError("Image input requires the engine's prepare_prompt implementation")
        yield PreparedPrompt(self.prompt_ids(request))

    def tokenize(self, text, add_special_tokens):
        """chat-tokenize-v1: the ids of `text`, with the tokenizer's own special tokens (a BOS) when
        add_special_tokens. tokenize, render and detokenize run on their own thread beside generation and read only
        the tokenizer and the chat template; invalid input is a RequestRejected."""
        with refused_text():
            return self.text.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def render(self, request):
        """chat-tokenize-v1: (text, ids) of the prompt a chat request with these messages, tools, template_kwargs and
        continue_final_message prefills: the chat template's text and prompt_ids(). Image parts are refused, since the
        engine's vision processing places their positions (prepare_prompt)."""
        if image_parts(request):
            raise RequestRejected("Image positions come from the engine's vision processing: render text messages only")
        with refused_text():
            ids = self.prompt_ids(request)
            messages, tools, variables = self._chat_template(request)
            return self._text(request).render(messages, tools=tools, **variables), ids

    def detokenize(self, ids):
        """chat-tokenize-v1: the text of `ids`, special tokens included."""
        with refused_text():
            return self.text.tokenizer.decode(ids)

    def generate_prepared(self, prompt, max_new_tokens, sampling, on_tokens, cancelled, **options):
        """Override to consume prepared image inputs with the engine's token generator; `options` (logprobs, plain,
        constraint) go to generate_tokens. A raw prompt (completion-v1) comes as PreparedPrompt(ids), without inputs."""
        if prompt.inputs is not None:
            raise NotImplementedError("Prepared image inputs require generate_prepared")
        return self.generate_tokens(prompt.ids, max_new_tokens, sampling, on_tokens, cancelled, **options)

    def _run(self, request, cancellation, emit=None):
        if "prompt" in request:   # completion-v1: no template, so nothing to prepare
            return self._generate(request, cancellation, PreparedPrompt(self.completion_ids(request)), emit)
        with self.prepare_prompt(request, cancellation) as prompt:
            return self._generate(request, cancellation, prompt, emit)

    def _generate(self, request, cancellation, prompt, emit):
        from crit_core.text import MarkerDecoder, ReasoningSplitter, TokenText, ToolReply
        from crit_core.text.markers import prompt_ends_with

        ids, raw = prompt.ids, "prompt" in request
        view = None if raw else self._view(request)   # a request's own chat template, which its reply is parsed by
        prompt_tokens = len(ids) if prompt.token_count is None else prompt.token_count
        if type(prompt_tokens) is not int or prompt_tokens < 1:
            raise ValueError("Prepared prompt token_count must be a positive integer")
        limits = request.get("limits", {})
        output_tokens = int(limits.get("max_output_tokens") or 1024)
        bounds = [c for c in (int(limits.get("kv_tokens") or 0), self.capacity or 0) if c]
        if limits.get("fit_output") and bounds and prompt_tokens < min(bounds):
            # chat-fit-output-v1: the output stops where the context ends; a prompt that fills it is still refused.
            output_tokens = min(output_tokens, min(bounds) - prompt_tokens)
        if bounds and prompt_tokens + output_tokens > min(bounds):
            raise ContextExceeded(prompt_tokens, output_tokens, min(bounds))
        sampling = dict(request.get("sampling") or {})
        unsupported = sorted(set(sampling) - set(self.sampling))
        if unsupported:
            raise ValueError("This engine does not apply sampling field(s): " + ", ".join(unsupported))
        sampling = served_sampling(getattr(self, "default_sampling", None), sampling, self.sampling)
        sampling = dry_options(sampling, self.text.tokenizer)
        alternatives = request.get("logprobs")
        if alternatives is not None and not self.logprobs:
            raise ValueError("This engine does not report log-probabilities")
        plain = request.get("decode") == "plain"
        if request.get("decode") not in (None, "plain"):
            raise ValueError("decode must be plain")
        if plain and not self.plain:
            raise ValueError("This engine does not decode plainly (plain)")
        cached = request.get("prompt_cache")
        if cached is not None and (type(cached) is not bool or not self.prompt_cache):
            raise ValueError("prompt_cache is true or false, on an engine that takes it (chat-prompt-cache-v1)")
        if alternatives is not None and not (type(alternatives) is int and 0 <= alternatives <= TOP_LOGPROBS):
            raise ValueError(f"logprobs must be an integer in [0, {TOP_LOGPROBS}]")
        predicted = request.get("prediction")
        if predicted is not None and not isinstance(predicted, str):
            raise ValueError("prediction is the predicted reply's text")
        echo, prompt_rows = raw and bool(request.get("echo")), None
        if echo and alternatives is not None:
            # The prompt's rows come from the score path: one prefill of the prompt reading every position.
            if not self.scores:
                raise RequestRejected("This engine does not score a prompt (chat-score-v1): echo cannot carry logprobs")
            scored, _, _ = self.score_tokens(list(ids), [], alternatives, cancellation.is_set, True)
            if scored is None:
                cancellation.check()
                raise ValueError("The engine stopped scoring without being cancelled")
            if len(scored) != len(ids) - 1:
                raise ValueError(f"The engine scored {len(scored)} prompt positions, not {len(ids) - 1}")
            # Nothing precedes the first token, so it has no log-probability.
            prompt_rows = [[ids[0], None, []]] + [logprob_row(t, row, alternatives) for t, row in zip(ids[1:], scored)]
        echoed = None
        if echo:
            echoed = request["prompt"]["text"] if "text" in request["prompt"] else self.text.tokenizer.decode(ids)
        calls_format, reply = None, None
        constraint = request.get("response_format")
        if constraint is not None and constraint.get("type") == "text":
            constraint = None
        if constraint is not None and not self.constraints:
            raise RequestRejected("This engine keeps no reply to a response_format (chat-constraints-v1)")
        choice = request.get("tool_choice", "auto")
        if request.get("tools"):   # calls only come when tools are offered
            # The package's own format, else the one the templates teach (also for subclasses that set up self.text).
            calls_format = self._taught(view, "calls_format", lambda text: (
                self.tool_format if self.tool_format is not None else template_tool_format(text)))
            if calls_format is not None and choice != "none":
                if choice != "auto" and not (self.grammars and forces_calls(self.text, calls_format)):
                    raise RequestRejected("This engine parses tool calls from free generation: tool_choice must be "
                                          "auto or none")
                reply = ToolReply(calls_format, request, emit, tokenizer=self.text.tokenizer)
        thinking = None if raw else self._reasoning_format(view)
        kept = self._kept_markers(calls_format, thinking, view)
        dropped = ((set(self.text.tokenizer.special_ids) - kept) | self.stop_ids) if kept else self.stop_ids
        splitter = None
        boundaries = dict(reply.parser.token_ids) if reply else {}
        if thinking is not None:
            splitter = ReasoningSplitter(thinking, tokenizer=self.text.tokenizer)
            if prompt_ends_with(self.text.tokenizer, ids, thinking.opening, splitter.token_ids):
                splitter.state = "reasoning"
            boundaries.update(splitter.token_ids)
        if reply and choice != "auto":
            if constraint is not None:
                raise RequestRejected("A reply is kept to a response_format or to forced calls, not both")
            constraint = {"type": "grammar", "grammar": self._calls_grammar(request, calls_format, splitter)}
        budget = limits.get("thinking_tokens")
        if budget is not None:
            if type(budget) is not int or budget < 1:
                raise ValueError("limits.thinking_tokens must be a positive integer")
            if splitter is None:
                raise RequestRejected("This model's chat template writes no reasoning for a thinking budget to end")
            if prompt.inputs is not None or constraint is not None or alternatives is not None:
                raise RequestRejected("A thinking budget applies to text prompts without logprobs, a forced tool call "
                                      "or a response_format")
        stream = MarkerDecoder(self.text.tokenizer, markers={v: k for k, v in boundaries.items()},
                               stream=self.text.text_stream(ids, skip_special_tokens=not kept))
        pieces, reasoning = [], []
        rows = None if alternatives is None else []
        # Reasoning markers kept as special tokens that come again after the reasoning (a closing marker that also
        # ends the template's other messages): no content of their own where no tool parser reads them.
        leftover = {thinking.opening, thinking.closing} if thinking is not None and reply is None else set()

        def deliver(events):
            for kind, value in events:
                if kind == "reasoning":
                    reasoning.append(value)
                    if emit:
                        emit({"reasoning": value})
                    continue
                if leftover and isinstance(value, TokenText) and value.text in leftover:
                    continue
                text = value.text if isinstance(value, TokenText) else value
                pieces.append(text)
                if reply:
                    reply.push(value)
                elif emit:
                    emit(text)

        def route(text):
            deliver(splitter.push(text) if splitter else [("text", text)])

        reasoned = 0   # with a budget: the reply's tokens pushed while it was reasoning

        def push(tokens):
            nonlocal reasoned
            if budget is None:
                for part in stream.push([t for t in tokens if t not in dropped]):
                    route(part)
                return
            for token in tokens:   # one at a time, so each is counted in the state the reply had when it came
                reasoned += splitter.state == "reasoning"
                if token not in dropped:
                    for part in stream.push([token]):
                        route(part)

        detector = None
        if self.loop_stop and constraint is None:
            from crit_core.text.loops import LoopDetector
            detector = LoopDetector(**(self.loop_stop if isinstance(self.loop_stop, dict) else {}))
        step_tokens = []   # this generation's tokens, the reply when the detector stops it

        def on_tokens(tokens, logprobs=None):
            step_tokens.extend(tokens)
            if detector is not None:
                detector.push(tokens)
            if rows is not None:
                if logprobs is None or len(logprobs) != len(tokens):
                    raise ValueError("The engine returned tokens without their log-probabilities")
                # A raw prompt's rows keep the stop token, as legacy completions list it: lm-eval reads one row
                # past the prompt's.
                rows.extend(logprob_row(token, row, alternatives) for token, row in zip(tokens, logprobs)
                            if raw or token not in self.stop_ids)
            push(tokens)

        options = {} if alternatives is None else {"logprobs": alternatives}
        priority = request.get("priority") or 0
        if type(priority) is not int:
            raise ValueError("priority is an integer")
        if priority and self.priorities:
            options["priority"] = priority
        if plain:
            options["plain"] = True
        if cached is False:
            # every prompt token prefilled (chat-prompt-cache-v1), once: a budget's continuation goes on from it
            from crit_plugins.prompt_cache import KEEP
            options["prompt_cache"] = False if budget is None else KEEP
        if constraint is not None:
            options["constraint"] = constraint
        elif predicted and self.predicts and not plain:
            # chat-prediction-v1: the predicted reply's tokens, drafts the target verifies. A plain or constrained
            # reply decodes one token a pass and drafts nothing, and an engine that does not draft from one leaves it.
            options["prediction"] = self.text.tokenizer.encode(predicted, add_special_tokens=False)
        # Without a budget the reply is one generation. With one, a generation ends where the reasoning would pass
        # the budget; the reply then gets the format's closing marker, as the model would write it, and the engine
        # continues from the prompt plus everything so far.
        tokens, timings, closed, step_prompt = [], [], False, prompt
        looped = (lambda: detector.looped) if detector is not None else (lambda: False)

        def stopped():
            return cancellation.is_set() or looped()
        # A repeated format may reason again after text; where the sampler cannot bias its opening marker out, the
        # reply past the budget goes on in short steps, so reasoning opened again is closed at a step's end.
        stepped = (budget is not None and getattr(splitter.format, "repeated", False)
                   and "logit_bias" not in self.sampling)
        while True:
            left = output_tokens - len(tokens)
            unbounded = budget is None or closed or splitter.state in ("after", "text")
            step = left if unbounded else min(left, budget - reasoned)
            if stepped and (closed or reasoned >= budget):
                step = min(left, REOPEN_STEP)
            step_tokens.clear()
            got, timing = self.generate_prepared(step_prompt, step, sampling, on_tokens, stopped, **options)
            if got is None and looped() and not cancellation.is_set():
                got = list(step_tokens)   # the detector stopped it: the reply is what it streamed
            if got is None:
                cancellation.check()
                raise RuntimeError("generation cancelled")
            tokens += got
            timings.append(timing)
            if looped() or len(got) < step or len(tokens) >= output_tokens or (got and got[-1] in self.stop_ids):
                break
            options.pop("prompt_cache", None)   # its continuation reads its own prompt and reply from the cache
            if stepped and len(got) == step and splitter.state != "reasoning" and (closed or reasoned >= budget):
                step_prompt = PreparedPrompt(ids + tokens)
                continue
            if splitter.state == "reasoning" and reasoned >= budget:
                closing = splitter.format.closing
                ending = ([splitter.token_ids[closing]] if closing in splitter.token_ids
                          else self.text.tokenizer.encode(closing, add_special_tokens=False))[:left - len(got)]
                push(ending)
                tokens += ending
                closed = True
                opening = splitter.token_ids.get(splitter.format.opening)
                if getattr(splitter.format, "repeated", False) and opening is not None and "logit_bias" in self.sampling:
                    # a repeated format could open the reasoning again: past the budget it may not
                    sampling = {**sampling, "logit_bias": {**(sampling.get("logit_bias") or {}), str(opening): -100}}
                if len(tokens) >= output_tokens:
                    break
            step_prompt = PreparedPrompt(ids + tokens)
        timing = timings[0] if len(timings) == 1 else continued_timing(timings, len(tokens))
        for part in stream.finish():
            route(part)
        if splitter:
            deliver(splitter.finish())
        calls = None
        if reply:
            content, calls = reply.finish(cut=len(tokens) >= output_tokens or looped())
            pieces = [content]
        n = len(tokens)
        # A model that writes canvases computes every token after the prefill, the first one too, and its rounds are the
        # passes over its canvases.
        passes = [int(p) for p in timing.get("passes") or ()]
        most = n if passes else n - 1
        decode = timing.get("decode_tokens", most)
        telemetry = {"prompt_tokens": prompt_tokens, "output_tokens": n,
                     "prefill_tokens": int(timing.get("prefill_tokens", prompt_tokens)), "prefill_ms": timing["prefill_ms"],
                     "decode_tokens": min(int(decode), most) if most > 0 else None,
                     "decode_ms": timing["decode_ms"] if most > 0 else None,
                     "ttft_ms": timing["first_token_ms"], "missing": {}}
        if most <= 0:
            telemetry["missing"]["decode"] = "the reply has a single token"
        elif passes:
            telemetry.update(decode_rounds=sum(passes), passes=passes)
        elif timing.get("rounds"):
            telemetry["decode_rounds"] = min(int(timing["rounds"]), n)
            if isinstance(timing.get("accepted"), list) and len(timing["accepted"]) == telemetry["decode_rounds"]:
                telemetry["accepted"] = [int(a) for a in timing["accepted"]]
                if isinstance(timing.get("drafted"), list) and len(timing["drafted"]) == len(telemetry["accepted"]):
                    telemetry["drafted"] = [int(d) for d in timing["drafted"]]
        if most > 0:
            telemetry.update({key: float(timing[key]) for key in ("verify_ms", "draft_ms")
                              if isinstance(timing.get(key), (int, float)) and not isinstance(timing[key], bool)})
            # The decode's routed expert reads and those the device's expert cache served (Eval's memory tiers).
            if all(type(timing.get(key)) is int for key in EXPERT_FACTS):
                telemetry.update({key: timing[key] for key in EXPERT_FACTS})
        if "prediction" in options:   # every part's counts (a thinking budget's continuation drafts from it too)
            drafted, accepted = (sum(t[key] for t in timings if type(t.get(key)) is int) for key in PREDICTION_FACTS)
            telemetry.update(prediction_drafted=drafted, prediction_accepted=min(accepted, drafted))
        logprobs = None
        if rows is not None:
            # Each token named once by its bytes, so the server can give clients token text and bytes.
            data = self.text.tokenizer.token_bytes()
            every = rows + (prompt_rows or [])
            ids = {row[0] for row in every} | {other for row in every for other, _ in row[2]}
            if ids and not 0 <= min(ids) <= max(ids) < len(data):
                raise ValueError("The engine reported log-probabilities for ids outside the tokenizer's vocabulary")
            logprobs = {"tokens": rows, "bytes": {str(token): data[token].hex() for token in sorted(ids)}}
            if prompt_rows is not None:
                logprobs["prompt"] = prompt_rows
        # A reply that ends on a stop token finishes as stop even when that token is the last one the cap allows.
        finish = ("length" if n >= output_tokens and not (tokens and tokens[-1] in self.stop_ids) and not looped()
                  else "stop")
        return ("".join(pieces), telemetry, calls, "".join(reasoning), logprobs,
                output_tokens if limits.get("fit_output") else None, echoed, finish)

    def _calls_grammar(self, request, calls_format, splitter):
        """The grammar of a reply that makes the calls tool_choice forces (crit_core.text.tools.call_grammar), with room
        to reason first when a grammar can write the reasoning markers (text, not special tokens)."""
        from crit_core.constraints import UnsupportedConstraint
        from crit_core.text import TextError
        from crit_core.text.tools import call_grammar
        markers = (splitter.format.opening, splitter.format.closing) if splitter is not None else ()
        reasoning = markers if markers and not splitter.token_ids and "".join(markers).isascii() else None
        opened = splitter is not None and splitter.state == "reasoning"
        if opened and reasoning is None:
            raise RequestRejected("The reply starts inside reasoning whose markers a grammar cannot write: tool_choice "
                                  "must be auto or none")
        try:
            return call_grammar(calls_format, request["tools"], request["tool_choice"],
                                request.get("parallel_tool_calls", True), reasoning=reasoning, opened=opened)
        except (TextError, UnsupportedConstraint) as exc:
            raise RequestRejected("This engine cannot force the call: " + str(exc)) from None

    def _reasoning_format(self, view=None):
        """reasoning_format, else the reasoning format the chat templates use (None: no split; False disables it):
        the model's templates, or a request's own (`view`, _view)."""
        def find(text):
            chosen = getattr(self, "reasoning_format", None)
            sources = [text.templates[n].source for n in getattr(text, "templates", {})]
            if chosen is False or (chosen is None and not sources):
                return False
            from crit_core.text.reasoning import reasoning_format, template_reasoning_format
            name = chosen if chosen is not None else template_reasoning_format(sources)
            return reasoning_format(name) if name else False
        return self._taught(view, "_thinking", find) or None

    def _kept_markers(self, calls_format, thinking, view=None):
        """Special-token ids the reply text keeps: tool-call markers when tools are offered, reasoning markers and
        the message headers the splitter drops."""
        cache = self._taught(view, "_kept_cache", lambda text: {})
        key = (calls_format is not None, thinking is not None)
        if key not in cache:
            text = self.text if view is None else view.text
            kept = set(kept_special_ids(text, calls_format)) if calls_format is not None else set()
            if thinking is not None:
                kept |= spelled_special_ids(text, (thinking.opening, thinking.closing, *thinking.headers))
            cache[key] = frozenset(kept)
        return cache[key]

    def _response(self, request, text, telemetry, calls=None, reasoning="", logprobs=None, max_output_tokens=None,
                  prompt=None, finish=None):
        response = {"schema_version": 1, "record_kind": "chat_response", "request_id": request["request_id"],
                    "candidate_id": request["candidate_id"], "package_sha256": request["package_sha256"],
                    "assistant": text, "telemetry": telemetry}
        if calls:
            response["tool_calls"] = calls
        if reasoning:
            response["reasoning"] = reasoning
        if logprobs is not None:
            response["logprobs"] = logprobs
        if max_output_tokens is not None:
            response["max_output_tokens"] = max_output_tokens  # the cap a fitted request decoded under
        if prompt is not None:
            response["prompt"] = prompt   # the echoed prompt of a completion-v1 request
        if finish is not None:
            response["finish"] = finish   # "stop" or "length": how the engine ended the reply
        return response

    def generate(self, request, cancellation):
        return self._response(request, *self._run(request, cancellation))

    def generate_stream(self, request, cancellation, emit):
        return self._response(request, *self._run(request, cancellation, emit))

    def reset(self):
        pass

    def close(self):
        pass


__all__ = ["ResidentChat", "PreparedPrompt", "RequestRejected", "ContextExceeded", "SAMPLING", "DRY_FIELDS",
           "DRY_SEQUENCE_BREAKERS", "dry_breaker_ids", "dry_options", "JSON_CAPABILITY",
           "RESIDENT_CAPABILITY", "STREAM_CAPABILITY", "CONFIG_CAPABILITY", "IMAGES_CAPABILITY", "CONCURRENT_CAPABILITY",
           "TOOLS_CAPABILITY", "STRICT_TOOLS_CAPABILITY", "TOOL_STREAM_CAPABILITY", "TOOL_CHOICE_CAPABILITY",
           "TOOL_TEMPLATE_CAPABILITY", "CONSTRAINTS_CAPABILITY", "GRAMMAR_CAPABILITY", "LOGPROBS_CAPABILITY",
           "SCORE_CAPABILITY", "PLAIN_CAPABILITY", "PROMPT_CACHE_CAPABILITY",
           "COMPLETION_CAPABILITY", "CONTINUE_CAPABILITY", "FIT_OUTPUT_CAPABILITY", "PREDICTION_CAPABILITY",
           "PREDICTION_FACTS", "TEMPLATE_KWARGS_CAPABILITY", "NO_THINK", "NO_THINK_CAPABILITY",
           "TOKENIZE_CAPABILITY", "THINKING_BUDGET_CAPABILITY", "REQUEST_TEMPLATE_CAPABILITY", "MAX_TEMPLATE_BYTES",
           "TEMPLATE_KWARGS", "ENGINE_FACTS", "DRAFT_FACTS", "EXPERT_FACTS", "REQUEST_FACTS", "TOP_LOGPROBS",
           "capabilities", "engine_facts",
           "forces_calls", "chat_prompt", "kept_special_ids", "logprob_row", "clamp_logprob", "ScoreRows",
           "packed_scores", "unpacked_scores", "special_marker_ids",
           "sampling_capability", "template_kwarg_capability", "template_kwargs", "template_no_think", "template_reasoning",
           "template_tool_format", "template_value", "continued_timing"]
