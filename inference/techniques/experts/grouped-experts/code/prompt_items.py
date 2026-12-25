"""The items an FP4 prompt call's routes run in on crit's grouped-experts kernel, and whether its route rows stay in
BF16: one choice for every plugin whose prompt rows that kernel computes (grouped-experts, expert-offload)."""
import inspect
import json

KERNEL = "grouped-experts"
CHOICES = ("auto", "fp4-prompt", "fp4-tile", "fp4-wide")
WIDTHS = {"fp4-prompt": (32, False), "fp4-tile": (64, True), "fp4-wide": (128, False)}   # (width, tile)
WIDE_ROUTES = 16   # routes an expert from which an untimed prompt call takes fp4-wide
FP4_MMA = ("fp4", "fp4-row", "fp4-row2")   # the arithmetics on the FP4 tensor cores
_REPORTS = {}


def report(device):
    """The sweep report of grouped-experts beside the engine's tuning (crit kernels sweep writes <id>.json and
    <id>.report.json side by side) where it was swept on this device's model, else None."""
    from crit_plugins.kernels import tuning_file
    path = tuning_file(KERNEL)
    if path is None:
        return None
    if str(path) not in _REPORTS:
        try:
            _REPORTS[str(path)] = (json.loads(path.read_text(encoding="utf-8")),
                                   json.loads(path.with_name(f"{KERNEL}.report.json").read_text(encoding="utf-8")))
        except (OSError, ValueError):
            _REPORTS[str(path)] = None
    found = _REPORTS[str(path)]
    if found is None:
        return None
    import torch
    swept = found[0].get("device")
    here = torch.cuda.get_device_name(device) if device is not None and torch.cuda.is_available() else None
    return found[1] if swept in (None, here) else None


def takes_wide(kernel, plan, hidden, inter, arithmetic):
    """Whether the kernel's fp4-wide items take a call: W4A4 at the experts' input scales, on bundles it reads
    (grouped_experts.wide_fits, as wide_fits reads a kernel layout). plan: the experts' bundle layout
    (bundles.layout), or a function that gives it."""
    if arithmetic != "fp4" or not hasattr(kernel, "wide_fits") or hidden % 256 or inter % 256:
        return False
    parts = (plan() if callable(plan) else plan)["components"]
    return all(offset % 16 == 0 for offset, *_ in parts.values())


def choose(asked, tokens, top, experts, hidden, inter, arithmetic, wide, device):
    """(structure, why) of a call's items, or (None, None) (the kernel's width_for) but for an FP4 prompt-sized call (8
    routes an expert or more, an FP4 tensor-core arithmetic). asked, one of CHOICES: fp4-prompt (32), fp4-tile (64
    through the block tile), fp4-wide (128, where wide, takes_wide's answer; else fp4-tile), or auto: the one the
    engine's sweep report on this device timed fastest at the call's tokens over both passes
    (crit_kernels.select.fastest). Without a report of them all: fp4-wide from WIDE_ROUTES routes an expert (on an RTX
    5090, 2,048 x 512, 0.96-1.01x fp4-tile's time at 16, 0.90-0.93x at 64, 0.72-0.76x at 128), else fp4-tile
    (0.73-0.99x fp4-prompt's from 128 to 8,192 tokens at 2,560 x 640 and 2,048 x 768)."""
    if arithmetic not in FP4_MMA or tokens * top < 8 * experts:
        return None, None
    if asked != "auto":
        if asked == "fp4-wide" and not wide:
            return "fp4-tile", "fp4-wide does not take these experts"
        return asked, "the prompt_items option"
    timed = report(device)
    if timed is not None:
        from crit_kernels import select

        def both(structure):
            passes = [select.times(timed, structure, {"gate_up": g, "hidden": hidden, "inter": inter}) for g in (1, 0)]
            return {r: passes[0][r] + passes[1][r] for r in set(passes[0]) & set(passes[1])}
        names = ["fp4-prompt", "fp4-tile"] + (["fp4-wide"] if wide else [])
        found = select.fastest([(name, both(name)) for name in names], tokens, default=None)
        if found is not None:
            return found, "the sweep report's fastest at these tokens"
    return ("fp4-wide" if wide and tokens * top >= WIDE_ROUTES * experts else "fp4-tile",
            "no sweep report of every structure on this device")


def has_half(kernel):
    """Whether the kernel's workspaces keep route rows in BF16 (Workspace's half)."""
    return kernel is not None and "half" in inspect.signature(kernel.Workspace.__init__).parameters


def half_rows(arithmetic, asked):
    """Whether a prompt call's routes keep their experts' rows in BF16 until the combine: on the fp4 and fp8 arithmetics,
    where the engine asks its prompt rows row-exact or less (`asked`, crit_plugins.kernels.asks("prompt")). Decided
    by the phase, never the chunk's length: a token's bits stay its own."""
    return arithmetic in ("fp4", "fp8") and asked in ("row-exact", "repeatable")
