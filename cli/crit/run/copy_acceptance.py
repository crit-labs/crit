"""Copy-draft acceptance, simulated on the CPU: what mtp-decode's prompt and history copies would have had accepted on
recorded conversations, before an engine is built with them.

`crit run --id RUN recon --copy-acceptance RECORDS` reads RECORDS, a JSONL file of recorded requests and the replies
the model gave them, one per line, in any of three forms:

    {"messages": [...], "output": "reply text"}    rendered with the run's model's chat template (recon's frozen
                                                     template variables, a generation prompt), then encoded
    {"prompt": "rendered prompt", "output": "..."}  encoded as given, without special tokens added
    {"prompt_ids": [...], "output_ids": [...]}      token ids of the run's model

Each reply is replayed token by token through mtp-decode's own PromptCopyIndex (the rule its plugin and its device
form copy by): every round proposes at most `width` tokens from the prompt and the reply so far, the recorded reply
accepts the drafts that match it, and the round emits them plus one token (the target's correction or bonus). A
greedy reply is what speculation emits whatever it accepts, and a sampled one is a draw of the same law (a copied
draft is verified by the target's own draw), so the replay counts the rounds a real engine would run on these replies.
The reply's first token comes from the prompt pass and is not counted.

The cost model turns rounds into a speed: a plain decode step costs 1 and a round that verifies d drafts costs
1 + column_cost * d, column_cost being what one more verified position adds to a decode step (measure it: µs per step
of the engine at a width against width 0, drafter off; 0.05 is a bandwidth-bound decode step's order). The estimate is
decode tokens per unit of cost against 1 for plain decoding, before the proposal's own cost (none on the device).

Record replies the model gave at the sampling it will serve, on prompts like the ones it will serve, never crit Eval's
prompts: a setting chosen on Eval's prompts is chosen for them (mtp-decode's window choices are content-dependent).
hyperburst's ngramsim (Apache-2.0) did the same for its n-gram drafter; this one replays crit's own index.
"""
import json
from pathlib import Path

from .records import read_json

INFERENCE = Path(__file__).resolve().parents[3] / "inference" / "techniques"
WINDOWS = ((2, 4), (3, 6), (4, 8))   # (window, history_window): mtp-decode's default and one each side
WIDTHS = (2, 4, 8)                   # drafts a round proposes at most
COLUMN_COST = 0.05
MAX_RECORDS = 100_000


def _prompt_copy():
    """mtp-decode's prompt_copy module (PromptCopyIndex), from the checkout's techniques."""
    from importlib.util import module_from_spec, spec_from_file_location
    path = INFERENCE / "speculation" / "mtp-decode" / "code" / "prompt_copy.py"
    spec = spec_from_file_location("crit_copy_acceptance_prompt_copy", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ids(value, where):
    if not isinstance(value, list) or any(type(t) is not int or t < 0 for t in value):
        raise ValueError(f"{where} must be a list of token ids")
    return list(value)


def read_records(path, text=None, template_variables=None):
    """[(prompt ids, output ids)] of a RECORDS file (the module docstring's forms); `text`, a function returning the
    run's model's ModelText, is called once a record holds text."""
    cases, loaded = [], None
    with open(path, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            where = f"{path} line {number}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{where} is no JSON: {exc}") from None
            if not isinstance(row, dict):
                raise ValueError(f"{where} must be a JSON object")
            if "prompt_ids" in row or "output_ids" in row:
                case = _ids(row.get("prompt_ids"), where + ": prompt_ids"), _ids(row.get("output_ids"), where + ": output_ids")
            else:
                if not isinstance(row.get("output"), str):
                    raise ValueError(f"{where} needs output (the reply's text), or prompt_ids and output_ids")
                if text is None:
                    raise ValueError(f"{where} holds text: replaying it needs the run's model's tokenizer")
                loaded = loaded or text()
                if isinstance(row.get("messages"), list):
                    prompt = loaded.encode_chat(row["messages"], add_generation_prompt=True,
                                              **(template_variables or {}))
                elif isinstance(row.get("prompt"), str):
                    prompt = loaded.tokenizer.encode(row["prompt"], add_special_tokens=False)
                else:
                    raise ValueError(f"{where} needs messages (a list) or prompt (text) beside output")
                case = list(prompt), list(loaded.tokenizer.encode(row["output"], add_special_tokens=False))
            cases.append(case)
            if len(cases) > MAX_RECORDS:
                raise ValueError(f"{path} holds more than {MAX_RECORDS} records")
    if not cases:
        raise ValueError(f"{path} holds no records")
    return cases


def replay(prompt, output, window, history_window, width, index_class):
    """{rounds, tokens, drafted, accepted} of one reply's decode under copy drafts."""
    index = index_class(list(prompt) + list(output[:1]), window=window, history_window=history_window,
                        max_draft=width, max_tokens=len(prompt) + len(output) + 1)
    position, rounds, drafted, accepted = 1, 0, 0, 0
    while position < len(output):
        remaining = len(output) - position
        draft = index.propose(remaining=remaining - 1) if remaining > 1 else ()
        taken = 0
        while taken < len(draft) and draft[taken] == output[position + taken]:
            taken += 1
        emitted = output[position:position + taken + 1]
        index.append(emitted)
        position += len(emitted)
        rounds, drafted, accepted = rounds + 1, drafted + len(draft), accepted + taken
    return {"rounds": rounds, "tokens": max(0, len(output) - 1), "drafted": drafted, "accepted": accepted}


def simulate(cases, windows=WINDOWS, widths=WIDTHS, column_cost=COLUMN_COST):
    """Every (window, history_window, width) setting's totals over `cases` and its estimated speedup, best first."""
    if not column_cost >= 0:
        raise ValueError("column_cost must be 0 or more")
    index_class = _prompt_copy().PromptCopyIndex
    settings = []
    for window, history_window in windows:
        for width in widths:
            total = {"rounds": 0, "tokens": 0, "drafted": 0, "accepted": 0}
            for prompt, output in cases:
                for key, value in replay(prompt, output, window, history_window, width, index_class).items():
                    total[key] += value
            cost = total["rounds"] + column_cost * total["drafted"]
            settings.append({"window": window, "history_window": history_window, "width": width, **total,
                             "tokens_per_round": round(total["tokens"] / total["rounds"], 4) if total["rounds"] else 0,
                             "acceptance": round(total["accepted"] / total["drafted"], 4) if total["drafted"] else 0,
                             "estimated_speedup": round(total["tokens"] / cost, 4) if cost else 1.0})
    settings.sort(key=lambda s: -s["estimated_speedup"])
    return settings


def run_copy_acceptance(root, run, records, column_cost=COLUMN_COST):
    """The copy-acceptance replay of RECORDS on the run's model (recon --copy-acceptance), written nowhere."""
    from crit_core.model import open_model
    from crit_core.text import load_model_text
    model = run["spec"]["model_path"]
    recon_json = Path(root) / "work" / "recon.json"
    variables = ((read_json(recon_json).get("frozen") or {}).get("template_variables") or {}
                 if recon_json.is_file() else {})
    cases = read_records(records, lambda: load_model_text(open_model(model).files, clock=None), variables)
    settings = simulate(cases, column_cost=column_cost)
    best = settings[0]
    return {"model": model, "records": str(records), "cases": len(cases),
            "prompt_tokens": sum(len(p) for p, _ in cases), "decode_tokens": best["tokens"],
            "column_cost": column_cost, "best": best, "settings": settings,
            "note": "mtp-decode options window and history_window, a round's widest draft width; the estimate is "
                    "before the proposal's own cost and holds for replies like these only"}

