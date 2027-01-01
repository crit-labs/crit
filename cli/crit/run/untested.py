"""What a build leaves open when it finishes: the defaults of its engine that nothing in the run tested, and how far
each speed stands from its limit with what Eval says holds it there. crit computes both from the run's records, so
neither depends on what the agent remembers; crit run ... stop --draft writes them into the stop record's skeleton, and
stop refuses a finished build whose record does not say, per plugin, why its untested defaults were left
(docs/RUN_RECORDS.md#stop).

An option counts as tested when an ablation of the run served it at another value (crit run ... ablate --set), or when a
candidate with a completed Eval set another value than the engine's. An option left at auto (or -1, a number's auto)
is the plugin's own choice at load and is counted apart. A kernel sweep that found a faster summation order writes a
table of its own (its orders/ folder); one that no candidate took is listed too."""
import json

from . import plans
from .records import ident, read_json, safe_path, text

# The stop reasons that say a build is finished: their record accounts for what was left untested.
FINISHED = {"satisfied", "search_exhausted", "budget_exhausted"}
ORDERS = "kernel-orders"   # what the untested summation orders are named by, beside the plugins
FOLDER = "plugins"


def _configuration(root, candidate_id):
    path = root / "candidates" / candidate_id / "candidate.json"
    return (read_json(path).get("configuration") or {}) if path.is_file() else {}


def _candidate(root, selected):
    """The candidate a build ends on: the selected one, else the newest with a package."""
    if selected:
        return ident(selected, "candidate")
    packaged = sorted(folder.parent.name for folder in safe_path(root, "candidates").glob("candidate-*/package"))
    return packaged[-1] if packaged else None


def _ablated(root):
    """{(plugin, option)} that an ablation of the run served at a value of its own."""
    found = set()
    for path in safe_path(root, "candidates").glob("candidate-*/logs/ablation-*.json"):
        for row in json.loads(path.read_text(encoding="utf-8")).get("variants") or []:
            if not str(row.get("name")).startswith("set:") or row.get("state") == "refused":
                continue
            for pair in row["name"].removeprefix("set:").split(";"):
                plugin, _, option = pair.partition("=")[0].strip().rpartition(".")
                found.add((plugin, option))
    return found


def _evaluated(root, but):
    """[{plugin: {option: value}}] the other candidates with a completed Eval state."""
    from crit_core.engine import selection
    found = []
    for folder in sorted(safe_path(root, "candidates").glob("candidate-*")):
        configuration = _configuration(root, folder.name)
        if folder.name != but and configuration.get("plugins") and plans.completed_evals(root, folder.name):
            found.append(selection(configuration).get("options") or {})
    return found


def _orders(root):
    """The run's sweep tables that take a faster summation order (crit kernels sweep) and that no package holds."""
    tables = {}
    for place in ("work", "candidates"):
        for path in sorted((root / place).rglob("*.json")) if (root / place).is_dir() else ():
            if path.parent.name != "orders" and "tuning" not in path.as_posix():
                continue
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(value, dict) and value.get("orders"):
                tables.setdefault(path.name, []).append((path, value["orders"]))
    out = []
    for name, rows in sorted(tables.items()):
        taken = [orders for path, orders in rows if path.parent.name != "orders"]
        seen = []
        for path, orders in rows:
            if path.parent.name == "orders" and orders not in taken and orders not in seen:
                seen.append(orders)
                out.append({"kernel": name.removesuffix(".json"), "orders": orders,
                            "table": path.relative_to(root).as_posix()})
    return out


def defaults(root, selected=None):
    """{"candidate", "options": {plugin: [{option, default, choices or type, what}]}, "at_load": {plugin: [option]},
    "orders": [...]}, with a "note" in place of the options where the engine has no plugins to read them from."""
    candidate = _candidate(root, selected)
    out = {"candidate": candidate, "options": {}, "at_load": {}, "orders": _orders(root)}
    configuration = _configuration(root, candidate) if candidate else {}
    package = root / "candidates" / str(candidate) / "package"
    if not configuration.get("plugins") or not (package / FOLDER).is_dir():
        return {**out, "note": "no candidate with a package of plugins" if not candidate else
                f"{candidate} has no plugins whose options crit can read"}
    from crit_core.engine import registry_of
    from crit_core.spec import options
    registry, tested, others = registry_of(package), _ablated(root), _evaluated(root, candidate)
    for plugin, found in options(package, configuration).items():
        for name, item in found.items():
            manifest = registry[plugin]["options"][name]
            if item["source"] not in ("default", "mode") or manifest.get("type") == "str" and not item["value"]:
                continue   # the configuration's own value, or a path nobody named
            if (plugin, name) in tested or any(
                    (given.get(plugin) or {}).get(name, item["value"]) != item["value"] for given in others):
                continue
            if item["value"] == "auto" or (type(item["value"]) in (int, float) and item["value"] == -1):
                out["at_load"].setdefault(plugin, []).append(name)
                continue
            out["options"].setdefault(plugin, []).append({
                "option": name, "default": item["value"],
                **({"choices": manifest["choices"]} if manifest.get("choices") else {"type": manifest.get("type")}),
                "what": (manifest.get("description") or "").strip()[:160]})
    return out


def limits(root):
    """What holds the speed of the run's newest Eval: each KPI's score, limit and fraction, Eval's gaps with what closing
    each would gain, largest first, and the same in lines (plans.standing); None without an Eval."""
    path = plans.newest_eval(root)
    if path is None:
        return None
    status = plans.read_status(path)
    facts = plans.extract(status)
    return {"eval": path.relative_to(root).as_posix(), "kpis": facts["kpis"],
            "gaps": sorted(facts["gaps"], key=lambda gap: -(gap["projected_gain"] or 0)),
            "standing": plans.standing(status, plans.KPIS)}


def owed(found):
    """What a finished build's record answers for: each plugin with untested defaults, and the untested orders."""
    return [*sorted(found["options"]), *([ORDERS] if found["orders"] else [])]


def check(found, given):
    """The stop record's `untested`, {plugin: why its untested defaults were left}, against what crit found: ValueError
    where a plugin is unanswered or one is named that has none."""
    given, names = {} if given is None else given, owed(found)
    if not isinstance(given, dict):
        raise ValueError("untested maps each plugin with untested defaults to why they were left")
    missing = [name for name in names if name not in given or plans.TODO in str(given[name])]
    if missing:
        def said(name):
            rows = found["options"].get(name)
            return f"{name} ({', '.join(row['option'] for row in rows)})" if rows else name
        raise ValueError(f"{found['candidate']} leaves defaults nothing in the run tested: "
                         f"{'; '.join(map(said, missing))}. Measure those that could matter (crit run ... ablate --set, "
                         "on the next candidate), and say in the stop record's untested, per plugin, why the rest were "
                         "left; crit run ... stop --draft lists them with what they do")
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise ValueError(f"untested names {', '.join(unknown)}, which leaves no default untested")
    return {name: text(given[name], f"Why {name}'s untested defaults were left", 4000) for name in names}


def draft(root, selected=None):
    """crit run ... stop --draft: the stop record's skeleton and the facts it rests on, {"stop", "facts"}."""
    found, standing = defaults(root, selected), limits(root)
    todo = plans.TODO
    kpis = {kpi: row for kpi, row in ((standing or {}).get("kpis") or {}).items()
            if kpi not in plans.CONTEXT or row["score"]}
    for kpi in ("decode", "prefill", "ttft"):
        kpis.setdefault(kpi, {"score": None, "limit": None})
    return {"stop": {
        "reason": todo + ": " + ", ".join(sorted(FINISHED | {"blocked"})), "critique": todo, "opportunities": [],
        "cleanup": "settled",
        "headroom": {"kpis": [{"kpi": kpi, "start": None, "reached": row["score"], "limit": row["limit"],
                               "built": todo, "cause": todo + ": what physically holds it there"}
                              for kpi, row in kpis.items()]},
        "untested": {name: todo + ": why these were left" for name in owed(found)}},
        "facts": {"untested": found, "limits": standing}}
