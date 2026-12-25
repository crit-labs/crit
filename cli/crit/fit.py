"""crit fit: the ceiling before any build. What crit Eval's limit model says a checkpoint can reach on a device, before a
run spends an hour on it: the placement scenario that fits (crit_eval.limits.context.placement: on the device, experts
off it, beyond host memory), the context that fits (max_context, sized as crit's library engine would be:
crit.spec.library_spec), and the ceilings of decode (one plain pass's floor in each expert source the placement
prices), prefill and time to first token (crit_eval.limits.ceiling: the model's arithmetic at the device's measured
rates, one weight read at its bandwidth). Every number is a ceiling, an engine's bound, never a forecast of one.

  crit fit MODEL [--device PROBE] [--context TOKENS] [--prompt TOKENS ...] [--hub CHECKOUT] [--json]

MODEL is a checkpoint folder, a GGUF file, or a Hugging Face repository (OWNER/NAME[@REVISION]) of which crit reads only
the config and the safetensors headers (HTTP range reads; no weights), into CRIT_CACHE_HOME's headers/. PROBE is a crit
eval probe result (default: settings.toml's device). With a crit-hub checkout (--hub, default: a crit-hub folder beside
this checkout, when there is one), the cards whose checkpoints are this repository are listed beside the ceiling, with
what they measured.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request

from crit.cli import default_project
from crit.records import GIB, read_json

PROMPTS = (1024, 8192, 32768)          # the prompt lengths the prefill and TTFT ceilings are given at, by default
HF = "https://huggingface.co"
REPOSITORY = re.compile(r"(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:@(?P<revision>[A-Za-z0-9_.-]+))?")
CACHED = re.compile(r"(?P<owner>[A-Za-z0-9_.-]+?)--(?P<name>[A-Za-z0-9_.-]+?)(?:@[A-Za-z0-9_.-]+)?")   # crit pull's folders
HEADER_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "hf_quant_config.json",
                "model.safetensors.index.json")
MAX_HEADER = 256 << 20


SOURCES = {"device": "all on the device (they do not fit)", "link": "missed copied over the host link",
           "cpu": "missed computed on the CPU", "split": "missed split between CPU and link"}


def _get(url, headers=None):
    request = urllib.request.Request(url, headers={"User-Agent": "crit-fit", **(headers or {})})
    with urllib.request.urlopen(request, timeout=60) as response:   # noqa: S310 - a fixed https host
        return response.read()


def headers_only(value, cache=None, fetch=_get):
    """A local folder holding a Hugging Face checkpoint's config files and each safetensors file's header alone (its
    8-byte length and JSON, no tensor data), which crit Eval's limit model reads as the checkpoint: OWNER/NAME[@REV]
    fetched once into `cache` (default CRIT_CACHE_HOME's headers/). Each file is extended to its full length with a
    hole after the header, so the checkpoint validates as a whole one: sparse, no disk, on Linux and macOS
    filesystems. `fetch(url, headers)` reads a URL."""
    match = REPOSITORY.fullmatch(value)
    if not match:
        raise ValueError(f"{value} is no checkpoint and no Hugging Face repository (OWNER/NAME[@REVISION])")
    repo, revision = match["repo"], match["revision"] or "main"
    if cache is None:
        from crit_core import cache_home
        cache = cache_home("headers")
    folder = Path(cache) / f"{repo.replace('/', '--')}@{revision}"
    if (folder / ".complete").is_file():
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{HF}/{repo}/resolve/{revision}"
    for name in HEADER_FILES:
        try:
            (folder / name).write_bytes(fetch(f"{base}/{name}"))
        except urllib.error.HTTPError as exc:
            if name == "config.json" or exc.code != 404:
                raise ValueError(f"{repo}@{revision}: {name} could not be read ({exc.code})") from None
    index = folder / "model.safetensors.index.json"
    shards = (sorted(set(read_json(index, max_bytes=MAX_HEADER)["weight_map"].values())) if index.is_file()
              else ["model.safetensors"])
    for shard in shards:
        head = fetch(f"{base}/{shard}", {"Range": "bytes=0-7"})[:8]
        length = int.from_bytes(head, "little")
        if not 0 < length <= MAX_HEADER:
            raise ValueError(f"{repo}@{revision}: {shard} has no safetensors header")
        header = fetch(f"{base}/{shard}", {"Range": f"bytes=8-{7 + length}"})[:length]
        try:
            payload = max((row["data_offsets"][1] for name, row in json.loads(header).items()
                           if name != "__metadata__"), default=0)
        except (ValueError, KeyError, TypeError, IndexError):
            raise ValueError(f"{repo}@{revision}: {shard} has no readable safetensors header") from None
        (folder / shard).parent.mkdir(parents=True, exist_ok=True)   # a release's shards may lie in a subfolder
        with open(folder / shard, "wb") as file:
            file.write(head + header)
            file.truncate(8 + length + int(payload))
    (folder / ".complete").write_text(revision, encoding="utf-8")
    return folder


def repository_of(folder):
    """The Hugging Face repository a local checkpoint folder holds, from its name as crit pull and headers_only lay
    folders out (OWNER--NAME[@REVISION]); None for any other folder (crit fit --repository names it)."""
    match = CACHED.fullmatch(Path(folder).name)
    return f"{match['owner']}/{match['name']}" if match else None


def hub_cards(hub, repository):
    """The crit-hub cards whose checkpoints are `repository` (OWNER/NAME): engine, summary and what each measured."""
    if hub is None or not (Path(hub) / "engines").is_dir():
        return []
    try:
        import yaml
    except ImportError:
        return [{"note": "PyYAML is not installed: the cards are not read"}]
    found = []
    for card in sorted(Path(hub, "engines").glob("*/*/card.yaml")):
        value = yaml.safe_load(card.read_text(encoding="utf-8")) or {}
        models = [m for m, row in (value.get("checkpoints") or {}).items()
                  if isinstance(row, dict) and row.get("repository") == repository]
        if not models:
            continue
        found.append({"engine": f"{card.parent.parent.name}/{card.parent.name}", "summary": value.get("summary"),
                      "results": [{k: r.get(k) for k in ("gpu", "model", "quality_mode", "stats")}
                                  for r in value.get("results") or [] if r.get("model") in models]})
    return found


def fit(model, device, settings, context=None, prompts=PROMPTS, quality_mode=None):
    """The ceilings of `model` (a checkpoint folder or a GGUF file) on `device` (a crit eval probe result) under the
    machine's `settings` (settings.toml's values): placement, context and the decode, prefill and TTFT ceilings."""
    from crit_eval import DEFAULT_CONTEXT_TOKENS
    from crit_eval.limits.ceiling import best_rates, canvas_floor_ms, model_ceiling, prefill_floor_ms, ttft_floor_ms
    from crit_eval.limits.context import placement
    from crit.run.records import eval_context, eval_max_context
    from crit.settings import ram_headroom_bytes, vram_headroom_bytes
    from crit.spec import library_spec
    wanted = context or settings.get("context_tokens", DEFAULT_CONTEXT_TOKENS)
    vram, ram = vram_headroom_bytes(settings), ram_headroom_bytes(settings)
    reserve = settings.get("context_reserve_gib")
    reserve = round(reserve * GIB) if reserve is not None else None
    sized = eval_max_context(str(model), device, vram, reserve, wanted, quality_mode=quality_mode)
    tokens = sized.get("tokens") or 0
    protocol = eval_context(reserve)
    where = placement(str(model), device, vram, ram, protocol, tokens or wanted,
                      spec=library_spec(str(model), quality_mode=quality_mode)) or {}
    floors = where.get("plain_pass_floor_ms") or {}
    ceiling = model_ceiling(str(model))
    rates, sources = best_rates(device)
    canvas = _canvas(model, ceiling)
    if canvas:   # a pass computes a canvas of tokens, and takes at least their arithmetic
        arithmetic = canvas_floor_ms(ceiling, rates, 0) or 0.0
        floors = {source: max(ms, arithmetic) for source, ms in floors.items() if ms}
    gives = canvas["tokens"] / canvas["passes"] if canvas else 1.0
    decode = {source: {"floor_ms": round(ms, 3), "tok_s": round(1000 * gives / ms, 1)}
              for source, ms in floors.items() if ms}
    bandwidth = device.get("bandwidth_gbs")
    prompt = []
    for n in sorted({p for p in prompts if p > 0 and (not tokens or p <= tokens)}):
        pre, missing = prefill_floor_ms(ceiling, rates, n)
        first, missing_ttft = ttft_floor_ms(ceiling, rates, bandwidth, n, kv_bytes_per_token=sized.get("kv_bytes_per_token"))
        prompt.append({"prompt_tokens": n,
                       "prefill": ({"floor_ms": round(pre["total_ms"], 2), "tok_s": round(n / pre["total_ms"] * 1000)}
                                   if pre else {"missing": missing}),
                       "ttft": ({"floor_ms": round(first["total_ms"], 2), "bound": first["bound"]}
                                if first else {"missing": missing_ttft})})
    return {"kind": "ceiling", "note": "bounds from crit Eval's limit model on this device, not forecasts",
            "model": str(model), "device": device.get("device"), "compute_capability": device.get("compute_capability"),
            "context": {"wanted": wanted, "fits": tokens, **{k: sized.get(k) for k in ("kv_bytes_per_token", "limit")
                                                            if sized.get(k) is not None},
                        **({"missing": sized["missing"]} if sized.get("missing") else {})},
            "placement": {k: where.get(k) for k in ("scenario", "device_bytes", "host_bytes", "expert_cache_bytes",
                                                    "tables") if where.get(k) is not None},
            **({"canvas": canvas} if canvas else {}), "decode": decode, "prompt": prompt, "rates": {"tflops": rates, "sources": sources, "bandwidth_gbs": bandwidth}}


def _canvas(model, ceiling):
    """{tokens, passes} of a model that writes a canvas of tokens over several passes (crit_core.canvas): how many a
    canvas holds and the most passes one takes, by the checkpoint's generation_config.json; None for any other."""
    if not ceiling.get("canvas_length"):
        return None
    from crit_core.canvas import schedule
    from crit_core.model import open_model
    stored = open_model(model).json("generation_config.json") or {}
    return {"tokens": ceiling["canvas_length"], "passes": schedule(stored)["max_denoising_steps"]}


def render(report, cards=()):
    lines = [f"Ceilings of {report['model']} on {report['device']} ({report['note']})"]
    context = report["context"]
    lines.append(f"  context: {context['fits']:,} of the {context['wanted']:,} tokens wanted fit"
                 + (f" ({', '.join(context['missing'])} missing)" if context.get("missing") else ""))
    scenario, canvas = report["placement"].get("scenario"), report.get("canvas")
    lines.append(f"  placement: {scenario or 'unknown'}")
    for source, row in sorted(report["decode"].items(), key=lambda kv: kv[1]["floor_ms"]):
        what = SOURCES.get(source, source) if scenario != "fits_device" else "on the device"
        if canvas:
            lines.append(f"  decode, experts {what}: a pass over a canvas of {canvas['tokens']} tokens at least "
                         f"{row['floor_ms']} ms, {row['tok_s']} tok/s where a canvas takes all its {canvas['passes']} "
                         "passes and more the fewer it takes")
            continue
        lines.append(f"  decode ceiling, experts {what}: {row['tok_s']} tok/s (a plain pass at least {row['floor_ms']} ms)")
    if scenario not in (None, "fits_device") and len(report["decode"]) > 1:
        lines.append("    (off-device sources at even routing, the pessimistic case: real routing concentrates on fewer "
                     "experts, so a cache hits more often and an engine can pass these)")
    for row in report["prompt"]:
        pre, first = row["prefill"], row["ttft"]
        lines.append(f"  {row['prompt_tokens']:>6} prompt tokens: prefill ceiling "
                     + (f"{pre['tok_s']:,} tok/s" if "tok_s" in pre else f"unknown ({', '.join(pre['missing'])})")
                     + ", TTFT floor " + (f"{first['floor_ms']} ms ({first['bound']}-bound)" if "floor_ms" in first
                                          else f"unknown ({', '.join(first['missing'])})"))
    for card in cards:
        if "note" in card:
            lines.append(f"  crit-hub: {card['note']}")
            continue
        lines.append(f"  crit-hub {card['engine']}: {card['summary']}")
        for result in card["results"]:
            stats = result.get("stats") or {}
            lines.append(f"    measured on {result.get('gpu')} ({result.get('quality_mode')}): decode "
                         f"{stats.get('decode_tok_s')} tok/s, prefill {stats.get('prefill_tok_s')} tok/s, TTFT "
                         f"{stats.get('ttft_ms')} ms, at {stats.get('context_tokens')} tokens")
    return lines


def parser():
    from crit_plugins.exactness import QUALITY_MODES
    parser = argparse.ArgumentParser(prog="crit fit", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", metavar="MODEL", help="A checkpoint folder, a GGUF file, or OWNER/NAME[@REVISION] on "
                                                        "Hugging Face")
    parser.add_argument("--device", type=Path, help="A crit eval probe result (default: settings.toml's device)")
    parser.add_argument("--context", type=int, metavar="TOKENS", help="The context wanted (default: settings.toml's "
                                                                       "context_tokens, else crit Eval's default)")
    parser.add_argument("--prompt", type=int, action="append", metavar="TOKENS",
                        help=f"A prompt length for the prefill and TTFT ceilings (repeatable; default {PROMPTS})")
    parser.add_argument("--quality-mode", choices=QUALITY_MODES, help="The quality mode the library engine is sized "
                        "in (default: the library's)")
    parser.add_argument("--repository", metavar="OWNER/NAME", help="The Hugging Face repository a checkpoint folder "
                        "holds, for its crit-hub cards (default: from an OWNER--NAME@REVISION folder name)")
    parser.add_argument("--hub", type=Path, help="A crit-hub checkout whose cards of this checkpoint are listed beside "
                                                 "the ceiling (default: ../crit-hub beside this checkout)")
    parser.add_argument("--project", type=Path, default=default_project(), help="crit checkout whose settings.toml applies")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    args = parser().parse_args(argv)
    from crit.settings import device_probe, load
    try:
        settings = load(args.project)
        device = device_probe(args.project, args.device)
        if device is None:
            raise ValueError("Name the device: --device with a crit eval probe result (crit eval probe --out "
                             "device.json), or settings.toml's device")
        folder = Path(args.model).expanduser()
        if not folder.exists():
            folder = headers_only(args.model)
        report = fit(folder, device, settings, args.context, tuple(args.prompt or PROMPTS), args.quality_mode)
        repository = args.repository or repository_of(folder)
        hub = args.hub or (Path(args.project).parent / "crit-hub")
        cards = hub_cards(hub, repository) if repository else []
    except ValueError as exc:
        print(f"crit fit: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({**report, "crit_hub": cards}, indent=2))
    else:
        print("\n".join(render(report, cards)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
