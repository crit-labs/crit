"""crit profile: where a served token's time goes on the device, so speed decisions do not need hand-run profiles.

One short request through an engine's package (crit_core.engine.load, its native rounds as it serves) under the
device's profiler (torch.profiler's CUDA activity on NVIDIA; another backend's kernels where torch's profiler reports
them), split into the prompt and the decode by the first output token: per phase, the GPU time of each kernel family
(crit's own kernels by the family their kernel template declares, read as crit_kernels.launches reads a traced name;
other kernels by FAMILIES, a table of kernel name patterns, data, the first that matches wins), the kernels launched
and their time
per token, and the device's time between kernels, the part of the phase's span where no kernel ran. That last number
says which cure a phase needs: time lost between kernels (launch gaps, host waits, a graph's dependencies) is what a
persistent kernel or fewer launches win back, time inside kernels is the kernels' own.
"""
import json
from pathlib import Path

from crit_plugins.exactness import PHASES
import random
import re
import time

# Kernel families by name: (family, pattern), the first that matches. Names are those the libraries and crit's kernel
# templates give their kernels; a kernel none matches is "other". Patterns, not one engine's kernel list. routing is
# choosing and ordering a token's experts (top-k, a router's gate, sorting and aligning the routes); a matrix product
# is gemm, an expert's too (a fused MoE or grouped GEMM), as crit run ... profile files it.
FAMILIES = (
    ("attention", r"attn|attention|flash|paged|window_kernel|sparse_kernel|merge_kernel|prefill_kernel|softmax_attn"),
    ("sampling", r"sampl|verify_kernel|stage_kernel|law|topk_per|argmax|philox|gumbel"),
    ("recurrence", r"scan|recurr|delta|mamba|chunk_state|ssd"),
    ("routing", r"topk|top_k|route|router|moe_align|gating|expert_sort|sort_tokens"),
    ("norms", r"norm|rms|layernorm"),
    ("gemm", r"gemm|gemv|mma|matmul|cutlass|cublas|sm\d+_xmma|ampere|hopper|blackwell|_rows|nvjet|wgmma|dot|moe|"
             r"grouped|expert"),
    ("copies", r"memcpy|memset|copy|cat|index|gather|scatter|fill|elementwise"),
)
PROFILE_FAMILIES = tuple(found for found, _ in FAMILIES) + ("other",)


# A kernel template's family (kernel.json "family", its folder under kernels/techniques) as a profile family, where
# its kernel.json states no "profile_family" (a template whose kernels compute other than its folder says: an
# experts template's matrix products, which serve dense projections too, are gemm).
TEMPLATE_FAMILIES = {"attention": "attention", "sampling": "sampling", "recurrence": "recurrence",
                     "experts": "routing", "norms": "norms", "projections": "gemm"}
_CRIT = None


def crit_kernels(manifests=None):
    """crit's kernels as family() reads them: ({kernel id: its launches}, {kernel id: its profile family},
    {kernel id: {launch: profile family}}) over `manifests` (crit_kernels.build.manifests(): id -> (folder,
    manifest)): its kernel.json's profile_family, else its family's (TEMPLATE_FAMILIES), a template of a family
    TEMPLATE_FAMILIES does not name (a starter) having none; and its launch_families, the launches it files under
    another family than that (crit_kernels.launches.launch_families). Empty where crit's kernel library is not
    installed."""
    if manifests is None:
        try:
            from crit_kernels import build
            manifests = build.manifests()
        except (ImportError, FileNotFoundError, ValueError):
            return {}, {}, {}
    from crit_kernels.launches import launch_families
    launches = {kid: list(manifest.get("launches") or []) for kid, (_, manifest) in manifests.items()}
    families = {kid: manifest.get("profile_family") or TEMPLATE_FAMILIES[manifest["family"]]
                for kid, (_, manifest) in manifests.items()
                if manifest.get("profile_family") or manifest.get("family") in TEMPLATE_FAMILIES}
    return launches, families, launch_families(manifests)


def family(name, crit=None):
    """The family of a kernel named `name`: where crit's kernels (`crit`, default crit_kernels()) launch it, the family
    of the launch its kernel.json's launch_families states, else of the templates that do
    (crit_kernels.launches.owners), else the first of FAMILIES whose pattern it matches, else "other"."""
    global _CRIT
    if crit is None:
        if _CRIT is None:
            _CRIT = crit_kernels()
        crit = _CRIT
    launches, families, roles = (tuple(crit) + ({},))[:3]
    if launches:
        from crit_kernels.launches import declared_family, owners
        declared = declared_family(name, launches, roles)
        if declared is not None:
            return declared
        found = {families.get(kid) for kid in owners(name, launches)}
        if len(found) == 1 and None not in found:
            return found.pop()
    lowered = name.lower()
    for found, pattern in FAMILIES:
        if re.search(pattern, lowered):
            return found
    return "other"


def summarize(kernels, tokens):
    """Per family GPU ms and launches, the total, the span from the first kernel's start to the last's end and the
    device time inside it with no kernel running (ms), over `kernels` [(name, start_us, end_us)], with per-token
    figures over `tokens` (at least 1)."""
    tokens = max(1, int(tokens))
    families = {}
    for name, start, end in kernels:
        entry = families.setdefault(family(name), {"ms": 0.0, "launches": 0})
        entry["ms"] += (end - start) / 1000.0
        entry["launches"] += 1
    busy, last = 0.0, None
    for _, start, end in sorted(kernels, key=lambda k: k[1]):
        if last is None or start >= last:
            busy += end - start
            last = end
        elif end > last:
            busy += end - last
            last = end
    span = (max(e for _, _, e in kernels) - min(s for _, s, _ in kernels)) / 1000.0 if kernels else 0.0
    total = sum(f["ms"] for f in families.values())
    for entry in families.values():
        entry["ms_per_token"] = entry["ms"] / tokens
        entry["launches_per_token"] = entry["launches"] / tokens
        entry["share"] = entry["ms"] / total if total else 0.0
    return {"tokens": tokens, "kernel_ms": total, "span_ms": span, "between_kernels_ms": max(0.0, span - busy / 1000.0),
            "between_share": max(0.0, span - busy / 1000.0) / span if span else 0.0,
            "launches": sum(f["launches"] for f in families.values()),
            "launches_per_token": sum(f["launches"] for f in families.values()) / tokens,
            "ms_per_token": span / tokens,
            "families": dict(sorted(families.items(), key=lambda item: -item[1]["ms"]))}


def split(kernels, boundary_us):
    """The kernels that started before `boundary_us` (the prompt's) and the rest (the decode's)."""
    return [k for k in kernels if k[1] < boundary_us], [k for k in kernels if k[1] >= boundary_us]


def profile(package, model, prompt_tokens=512, tokens=128, seed=0, device=None, context=None):
    """The profile of one request of `prompt_tokens` random prompt tokens and `tokens` greedy output tokens through
    the package's engine (a warm request first, unprofiled), as profile() returns it: {"prompt": summarize(...),
    "decode": summarize(...), "device", "tokens_out"}."""
    import torch
    from torch.profiler import ProfilerActivity, profile as torch_profile
    from crit_core.engine import load
    engine = load(package, model, device=device, context_tokens=context)
    try:
        rng = random.Random(seed)
        ids = [rng.randrange(1000) for _ in range(prompt_tokens)]   # ids every vocabulary holds
        greedy = {"temperature": 0.0}
        engine.generate(ids, 8, stop_tokens=[], sampling=greedy)   # warm: compiles and first-touch out of the profile
        torch.cuda.synchronize()
        stamps = []

        def first(found, *rest):
            if not stamps and found:
                torch.cuda.synchronize()
                stamps.append(time.perf_counter_ns())
        activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        with torch_profile(activities=activities) as prof:
            began = time.perf_counter_ns()
            produced, _ = engine.generate(ids, tokens, stop_tokens=[], sampling=greedy, on_tokens=first)
            torch.cuda.synchronize()
        events = [e for e in prof.events() if getattr(e, "device_type", None) is not None
                  and str(e.device_type).endswith("CUDA") and e.time_range.end > e.time_range.start]
        kernels = [(e.name, float(e.time_range.start), float(e.time_range.end)) for e in events]
        out_tokens = len(produced or []) or tokens
        if kernels and stamps:
            # The profiler's clock starts with the profile; the first output token's stamp is on the host's.
            origin = min(k[1] for k in kernels)
            boundary = origin + (stamps[0] - began) / 1000.0
        else:
            boundary = float("inf")
        prompt, decode = split(kernels, boundary)
        return {"device": torch.cuda.get_device_name(), "prompt_tokens": prompt_tokens, "tokens_out": out_tokens,
                "prompt": summarize(prompt, prompt_tokens), "decode": summarize(decode, max(1, out_tokens - 1))}
    finally:
        engine.close()


def render(found):
    lines = [f"device {found['device']}: {found['prompt_tokens']} prompt tokens, {found['tokens_out']} output tokens"]
    for phase in sorted(PHASES, reverse=True):   # the prompt first
        p = found[phase]
        lines.append(f"{phase}: {p['ms_per_token']:.3f} ms a token over a {p['span_ms']:.1f} ms span, kernels "
                     f"{p['kernel_ms']:.1f} ms, between kernels {p['between_kernels_ms']:.1f} ms "
                     f"({100 * p['between_share']:.0f}%), {p['launches_per_token']:.1f} launches a token")
        for name, entry in p["families"].items():
            lines.append(f"  {name:<10} {entry['ms_per_token']:8.3f} ms/token {100 * entry['share']:5.1f}%  "
                         f"{entry['launches_per_token']:7.1f} launches/token")
    return "\n".join(lines)


def parser():
    import argparse
    found = argparse.ArgumentParser(prog="crit profile", description="Where a served token's time goes on the device: "
                                    "GPU time by kernel family, launches per token and time between kernels, for "
                                    "the prompt and the decode of one request")
    found.add_argument("--package", type=Path, required=True, help="The engine's package (a candidate's package/)")
    found.add_argument("--model", type=Path, required=True, help="The checkpoint folder")
    found.add_argument("--prompt-tokens", type=int, default=512)
    found.add_argument("--tokens", type=int, default=128, help="Output tokens (greedy)")
    found.add_argument("--seed", type=int, default=0)
    found.add_argument("--context", type=int, help="The context the engine opens at (default: the package's)")
    found.add_argument("--json", type=Path, help="Write the profile as JSON here too")
    return found


def main(argv=None):
    args = parser().parse_args(argv)
    found = profile(args.package, args.model, args.prompt_tokens, args.tokens, args.seed, context=args.context)
    if args.json:
        args.json.write_text(json.dumps(found, indent=2), encoding="utf-8")
    print(render(found))
    return 0
