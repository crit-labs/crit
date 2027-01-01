"""crit's technique library: the inference techniques and the kernels, each with a page anyone can port from.

A technique is a folder of inference/techniques/CATEGORY/ID or kernels/techniques/CATEGORY/ID that holds an entry.json,
its facts, and a TECHNIQUE.md, its page. Both kinds keep the same facts and the same page headings, and this module is
the one place that reads, checks, searches, shows and exports them (crit inference and crit kernels search use it too).
Standard library only, and no technique's code is imported."""
import argparse
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
from typing import NamedTuple

# The folder both kinds lie under: the checkout this crit runs from, else the copy its wheel ships (crit/library).
CHECKOUT = Path(__file__).resolve().parents[2]
ROOT = CHECKOUT if (CHECKOUT / "inference/techniques").is_dir() else Path(__file__).resolve().parent / "library"
REPOSITORY = "https://github.com/crit-labs/crit"

KINDS = {"inference": "Inference techniques", "kernels": "Kernels"}
FACTS, PAGE = "entry.json", "TECHNIQUE.md"

# --- the facts ---------------------------------------------------------------------------------------------------
GUIDANCE_TEXT = ("use_when", "avoid_when")
GUIDANCE_LISTS = ("provides", "engine_supplies", "preserve", "adapt")
REQUIRES = ("hardware", "model", "workload")
VALIDATION = ("host", "native", "performance")
# What someone notices about their engine, in their words: {id: (the sentence an index shows, more words for it)}. An
# entry names the ones it helps with (`symptoms`); search reads both parts.
SYMPTOMS = {
    "model-too-large": ("The model does not fit on the GPU",
                        "too large big out of memory oom vram exceeds offload"),
    "experts-too-large": ("A mixture of experts is larger than the GPU",
                          "moe experts do not fit too large big out of memory oom vram offload"),
    "context-too-large": ("The KV cache of a long context does not fit on the GPU",
                          "too large out of memory oom vram context length window cache size"),
    "slow-decode": ("Decode is slow: too few tokens per second",
                    "generation speed tok/s inter-token latency throughput"),
    "slow-prefill": ("Prompt processing is slow: the first token takes long",
                     "prefill ttft time to first token long prompts ingestion latency"),
    "slow-long-context": ("Speed drops as the context grows",
                          "slow long context attention kv cache"),
    "slow-matmul": ("Matrix products take most of the GPU's time",
                    "slow gemm gemv matmul linear layers projections quantized weights"),
    "many-small-launches": ("Many small operations between the matrix products take GPU time",
                            "slow kernel launches overhead norms activations elementwise fuse"),
    "gpu-waits-for-cpu": ("The GPU waits for the CPU between steps or layers",
                          "slow idle low utilization host synchronization readback stall round trip"),
    "weak-speculation": ("Speculative decoding gains little: drafts cost too much or are rejected",
                         "slow draft model acceptance rate mtp"),
    "format-not-supported": ("The checkpoint's quantized format has no kernel, or is converted before it runs",
                             "unsupported weights quantization dequantize"),
    "output-varies": ("The same request gives other tokens alone, in a batch or with drafting",
                      "nondeterministic determinism reproducible bits exact mismatch different output"),
    "wrong-output": ("The output is wrong although the model loads",
                     "garbage corrupt broken bad quality tensors shapes"),
    "prompts-recomputed": ("Prompts that share a beginning are computed again",
                           "prefix cache reuse system prompt slow repeated"),
    "slow-load": ("Loading the model is slow or needs too much memory",
                  "startup start time checkpoint read disk"),
    "constrained-output": ("Structured output breaks or slows generation",
                           "json schema grammar constrained tool calls mask"),
    "slow-sampling": ("Sampling takes a visible share of each step",
                      "top-k top-p temperature softmax vocabulary logits"),
}

# --- the page ----------------------------------------------------------------------------------------------------
HEADINGS = ("The problem", "When it helps", "When it does not", "How it works", "Port it to your engine",
            "What was measured", "Sources")
# Words only someone who knows crit understands. A page is for any engine, so it says the plain thing instead.
CRIT_WORDS = (r"\b[Ss]lots?\b", r"\bCore\b", r"\b[Pp]lug-?ins?\b", r"\brecon\b", r"\b[Yy]ardsticks?\b",
              r"\b[Ww]orkbench\b", r"\bcrit Eval\b", r"\bcrit-hub\b",
              r"\bcrit (?:run|eval|serve|pull|fit|runs|engine|smoke|core|plugins|bench|hub|kernels|models|diff|profile|"
              r"mcp|techniques|inference|contracts)\b(?! (?:page|folder)s?\b)")
# What the review of a Claude plugin that carries the pages refuses: {what: pattern}, read over the Markdown.
REFUSED = {
    # A code span may wrap over a line break, not over a blank line, and may stand in one backtick or two.
    "the word eval in code formatting": r"(?<!`)`(?!`)(?:[^`\n]|\n(?![ \t]*\n))*?\beval\b(?:[^`\n]|\n(?![ \t]*\n))*`(?!`)|"
                                        r"(?<!`)``(?!`)(?:(?!``)[^\n]|\n(?![ \t]*\n))*?\beval\b(?:(?!``)[^\n]|\n(?![ \t]*\n))*``|"
                                        r"^```.*?\beval\b.*?^```",
    "an install command": r"\b(?:pip3?|pipx|uv|conda|mamba|npm|pnpm|yarn|brew|winget|choco|apt|apt-get|cargo|go) "
                          r"(?:pip |tool )?(?:install|add)\b|\bnpx\b|\buvx\b|\bcurl\b[^\n]*\|\s*(?:ba|z)?sh\b",
    "steps for adding an MCP server": r"\bmcp (?:add|install)\b|\bmcpServers\b|\bMCP servers?\b",
    "text that sends an agent to the web for instructions":
        r"(?i)\b(?:fetch|download|curl|wget|browse|open|visit|read)\b[^.\n]*\b(?:instructions?|guide|AGENTS\.md)\b"
        r"[^.\n]*(?:https?://|\bfrom the web\b|\bonline\b)",
}
EXPORT_LIMIT = 400 * 1024
_LINK = re.compile(r"(\]\()([^)\s]+)(\))")


class Technique(NamedTuple):
    """One entry: its kind (inference or kernels), its folder relative to the root (posix), and its facts."""
    kind: str
    folder: str
    facts: dict

    @property
    def id(self):
        return self.facts["id"]

    @property
    def ref(self):
        """Its name among both kinds, since an ID may be in each (kernels/token-sampling, inference/token-sampling)."""
        return f"{self.kind}/{self.id}"


def load(root=ROOT, kinds=tuple(KINDS)):
    """[Technique] of the kinds, by category folder and ID."""
    found = []
    for kind in kinds:
        for path in sorted((Path(root) / kind / "techniques").glob(f"*/*/{FACTS}")):
            found.append(Technique(kind, path.parent.relative_to(root).as_posix(),
                                   json.loads(path.read_text(encoding="utf-8"))))
    return found


def page(technique, root=ROOT):
    return (Path(root) / technique.folder / PAGE).read_text(encoding="utf-8")


def title_and_summary(text):
    """A page's title and its first paragraph, which says in one sentence what the technique does."""
    head = text.split("\n## ", 1)[0].strip().split("\n")
    return head[0].removeprefix("# ").strip(), " ".join(line.strip() for line in head[1:] if line.strip())


# --- checks ------------------------------------------------------------------------------------------------------
def _text(value):
    return isinstance(value, str) and bool(value.strip())


def check_facts(facts):
    """What an entry's facts lack, for both kinds."""
    errors, guidance = [], facts.get("agent_guidance")
    if not _text(facts.get("summary")):
        errors.append("summary must be nonempty text")
    if not isinstance(guidance, dict):
        errors.append("agent selection, implementation and adaptation guidance required")
    else:
        for field in GUIDANCE_TEXT:
            if not _text(guidance.get(field)):
                errors.append(f"agent_guidance.{field} must be nonempty text")
        for field in GUIDANCE_LISTS:
            value = guidance.get(field)
            if not isinstance(value, list) or not value or not all(map(_text, value)):
                errors.append(f"agent_guidance.{field} must list concrete responsibilities or choices")
    for field in REQUIRES:
        if not _text((facts.get("requires") or {}).get(field)):
            errors.append(f"missing {field} requirement")
    if not all(_text((facts.get("validation") or {}).get(field)) for field in VALIDATION):
        errors.append("host/native/performance status must be explicit")
    symptoms = facts.get("symptoms")
    if not isinstance(symptoms, list) or not symptoms or any(s not in SYMPTOMS for s in symptoms):
        errors.append("symptoms must name at least one of " + ", ".join(SYMPTOMS))
    sources, own = facts.get("sources"), facts.get("own_work")
    if not isinstance(sources, list) or not all(
            isinstance(s, dict) and set(s) == {"title", "url", "for"} and all(map(_text, s.values()))
            and s["url"].startswith("https://") for s in sources):
        errors.append("sources must list {title, url, for}: the paper or project, its https address, what comes from it")
    elif not sources and not _text(own):
        errors.append("a technique without a source says so in own_work: what crit worked out itself")
    if own is not None and not _text(own):
        errors.append("own_work is text when given")
    return errors


def check_page(text):
    """What keeps a TECHNIQUE.md from standing on its own in any engine."""
    errors = []
    title, summary = title_and_summary(text)
    if not text.startswith("# ") or not title or not summary:
        errors.append("starts with a title and one paragraph that says what the technique does")
    headings = tuple(re.findall(r"^## (.+?)\s*$", text, re.M))
    if headings != HEADINGS:
        errors.append("headings must be, in this order: " + "; ".join(HEADINGS))
    for part in re.split(r"^## .+$", text, flags=re.M)[1:]:
        if not part.strip():
            errors.append("a section is empty")
    prose = _LINK.sub("]", text)   # a link's target may be any path
    for pattern in CRIT_WORDS:
        for word in sorted({m.group(0) for m in re.finditer(pattern, prose)}):
            errors.append(f"{word!r} means something only in crit: say it for any engine")
    return errors + check_refused(text)


def check_refused(text):
    return [f"holds {what}: {found.group(0)[:80]!r}" for what, pattern in REFUSED.items()
            for found in re.finditer(pattern, text, re.M | re.S if "```" in pattern else re.M)]


def check(root=ROOT, kinds=tuple(KINDS)):
    """Errors in the techniques' facts and pages, and kernels without either."""
    errors, techniques = [], load(root, kinds)
    for technique in techniques:
        found = check_facts(technique.facts)
        path = Path(root) / technique.folder
        if technique.folder != f"{technique.kind}/techniques/{technique.facts.get('category')}/{technique.id}":
            found.append("id and category must be the folder it lies in")
        if not (path / PAGE).is_file():
            found.append(f"{PAGE} missing")
        else:
            text = page(technique, root)
            found += [f"{PAGE}: {error}" for error in check_page(text)]
            cited = re.findall(r"^-\s+\[[^\]]*\]\(([^)\s]+)\)", text.split("\n## Sources\n")[-1], re.M)
            if cited != [s.get("url") for s in technique.facts.get("sources") or () if isinstance(s, dict)]:
                found.append(f"{PAGE}: Sources must list the facts' sources, in their order")
            readme = path / "README.md"
            if not readme.is_file() or f"]({PAGE}" not in readme.read_text(encoding="utf-8"):
                found.append(f"README.md must link its {PAGE}")
        errors += [f"{technique.ref}: {error}" for error in found]
    if "kernels" in kinds:
        errors += [f"kernels/{path.parent.name}: {FACTS} missing"
                   for path in sorted((Path(root) / "kernels/techniques").glob("*/*/kernel.json"))
                   if not (path.parent / FACTS).is_file()]
    return errors


# --- search ------------------------------------------------------------------------------------------------------
_STOP = frozenset("a an and any are as at be but by can do does for from get has have how i in into is it its make me "
                  "my no not of on or our so than that the their them then there this to too use very we what when "
                  "where which while why with without you your".split())
# Words people use for the same thing, each to one of them (after _stem).
_SAME = {word: words.split()[0] for words in (
    "gpu device vram cuda card", "prompt prefill ttft", "decod generat generation", "larg big huge bigger larger",
    "slow slower speed fast faster latency", "expert moe", "cpu host", "draft speculativ speculation speculat",
    "quantiz quantis quantization quantisation", "memory ram oom", "norm normalization rmsnorm layernorm",
    "matmul gemm gemv", "disk ssd nvme") for word in words.split()}


def _stem(word):
    for suffix in ("ings", "ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not word.endswith("ss"):
            word = word[:-len(suffix)] + ("y" if suffix == "ies" else "")
            break
    word = word[:-1] if len(word) > 4 and word.endswith("e") else word
    return _SAME.get(word, word)


def words(text):
    """The words of a text that carry meaning, in one form each."""
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.casefold()) if w not in _STOP]


def _fields(technique, root):
    """[(weight, words)] of what a query is looked up in: the symptoms and the name count most."""
    facts = technique.facts
    guidance = facts.get("agent_guidance") or {}
    symptoms = [" ".join(SYMPTOMS[s]) for s in facts.get("symptoms") or () if s in SYMPTOMS]
    everything = json.dumps(facts, ensure_ascii=False)
    manifest = Path(root) / technique.folder / "kernel.json"
    if manifest.is_file():   # a kernel's operations, structures and formats
        everything += manifest.read_text(encoding="utf-8")
    return [(6.0, set(words(text))) for text in symptoms] + [
        (5.0, set(words(facts["id"]))), (3.0, set(words(facts.get("summary") or ""))),
        (2.0, set(words(guidance.get("use_when") or ""))), (1.0, set(words(everything)))]


def search(query, techniques, root=ROOT):
    """The techniques a plain-words query is about, best first. A technique's score is the sum over the query's words
    of the best place that holds each (a rare word counts more, two words of one symptom more than of two); those far
    below the best one are left out."""
    asked = list(dict.fromkeys(words(query)))
    if not asked:
        return []
    fields = [_fields(t, root) for t in techniques]

    def weight(word, held):
        """1 where a field holds the word, less where it only begins one of its words."""
        return 1.0 if word in held else 0.5 if len(word) >= 4 and any(w.startswith(word) for w in held) else 0.0

    rarity = {word: math.log(1 + len(fields) / (1 + sum(any(weight(word, held) for _, held in f) for f in fields)))
              for word in asked}
    scored = []
    for technique, own in zip(techniques, fields):
        best = sum(rarity[w] * max(scale * weight(w, held) for scale, held in own) for w in asked)
        together = max(sum(rarity[w] * scale * weight(w, held) for w in asked) for scale, held in own)
        found = sum(any(weight(w, held) for _, held in own) for w in asked)
        if 2 * found >= len(asked):
            scored.append(((best + together) * found / len(asked), technique))
    top = max((score for score, _ in scored), default=0)
    return [t for score, t in sorted(scored, key=lambda s: (-s[0], s[1].ref)) if score >= 0.4 * top]


def by_symptom(techniques):
    """[(the symptom's sentence, its techniques)] in the vocabulary's order, the symptoms nothing helps left out."""
    found = [(text, [t for t in techniques if name in (t.facts.get("symptoms") or ())])
             for name, (text, _) in SYMPTOMS.items()]
    return [(text, held) for text, held in found if held]


# --- printing ----------------------------------------------------------------------------------------------------
def line(technique, name=None):
    """An entry as list and search print it, under its name among both kinds unless one is given."""
    return f"{name or technique.ref}: {technique.facts['summary']}"


def print_facts(technique):
    """An entry's facts, as crit inference show and crit techniques show print them."""
    facts, guidance = technique.facts, technique.facts["agent_guidance"]
    print("Use when: " + guidance["use_when"])
    print("Consider another approach when: " + guidance["avoid_when"])
    print("Helps with: " + "; ".join(SYMPTOMS[s][0] for s in facts["symptoms"]))
    for title, field in (("Supplied here", "provides"), ("Engine supplies", "engine_supplies"),
                         ("Preserve", "preserve"), ("Adapt", "adapt")):
        print(title + ":")
        for item in guidance[field]:
            print("  - " + item)
    print("Needs: " + "; ".join(f"{field}: {facts['requires'][field]}" for field in REQUIRES))
    print("Speed: " + facts["validation"]["performance"])
    print("Sources:")
    for source in facts["sources"]:
        print(f"  - {source['title']} ({source['url']}): {source['for']}")
    if facts.get("own_work"):
        print("  - crit's own: " + facts["own_work"])
    print(f"Page, for any engine: {technique.folder}/{PAGE}")


def find(ref, techniques):
    """The technique a name means: KIND/ID, or an ID only one kind has."""
    found = [t for t in techniques if ref in (t.ref, t.id)]
    if len(found) == 1:
        return found[0]
    if found:
        raise ValueError(f"{ref} is a technique of both kinds: name " + " or ".join(t.ref for t in found))
    near = search(ref, techniques)[:3]
    raise ValueError(f"unknown technique {ref!r}" + (": did you mean " + ", ".join(t.ref for t in near) + "?" if near else ""))


# --- the index and the export ------------------------------------------------------------------------------------
INDEX = "docs/TECHNIQUES.md"   # the index in the repository, written from the facts (tests/test_technique_library.py --write)
INTRODUCTION = """# crit's technique library

Techniques and GPU kernels that make LLM inference faster or make a larger model fit, each described so that it can be
ported into any engine whose code you control. Find what you see in your engine below, read the page, port the
technique, and measure before and after on your own GPU and model: keep it only if it helps. A number on a page holds
for the GPU, model and conditions named beside it."""
BUILDING = """## Building a kernel's source

Every kernel is source: CUDA files (`.cu`, `.cuh`), Triton files (`.py`), or both. The code is under the Apache License
2.0: keep its notice when you copy it.

- **Triton.** Copy the package folder under the kernel's `torch-ext/`. It compiles when it is first called.
- **CUDA.** Copy the source folder and [the shared headers](../kernels/core/include). The sources also include small
  generated headers: `crit_tuning.h` holds the tile sizes and similar settings, `crit_formats.h` says which weight
  formats to compile, and `registration.h` registers the operations with PyTorch.

The simplest way to get the generated files is to let an installed crit build the kernel once, on a machine with the
target GPU, PyTorch and the CUDA toolkit's `nvcc`:

```sh
crit kernels build mma-rows               # --arch 120a compiles for that architecture, on a machine without a GPU
```

It prints the `folder` that then holds the package with its compiled library, the settings that it was built with
(`tuning.json`), and the generated headers in `include/`. Compile the sources in your own build with that folder, the
shared headers and the kernel's folder on the include path. The environment variable `CRIT_KERNEL_CACHE` names the folder
that builds go to.

The settings are defaults that work for every shape. The best tile sizes depend on the GPU and the matrix, so time a few
on yours: each page says which settings change only speed and which change the order of a sum."""


def index(techniques, root=ROOT):
    """docs/TECHNIQUES.md: the introduction, the techniques by symptom, all of them by kind and category, and how to
    build a kernel's source."""
    heads = {t.ref: title_and_summary(page(t, root)) for t in techniques}
    lines = [INTRODUCTION, "", "## By symptom", "", "| What you see | Techniques |", "| --- | --- |"]
    for text, held in by_symptom(techniques):
        lines.append(f"| {text} | " + "; ".join(f"[{heads[t.ref][0]}](../{t.folder}/{PAGE})" for t in held) + " |")
    for kind, name in KINDS.items():
        lines += ["", "## " + name]
        own = [t for t in techniques if t.kind == kind]
        for category in dict.fromkeys(t.facts["category"] for t in own):
            lines += ["", f"### {name}: {category}", ""]
            lines += [f"- [{heads[t.ref][0]}](../{t.folder}/{PAGE}): {heads[t.ref][1]}" for t in own
                      if t.facts["category"] == category]
    return "\n".join(lines + ["", BUILDING]) + "\n"


def pinned(text, source, names, version, root):
    """The Markdown TEXT of the repository's page SOURCE, moved out of the repository with the pages of `names`
    ({path in the repository: path there}, SOURCE's among them): a link to one of them leads there, any other link into
    the repository to its file at the release's tag. A checkout refuses a link to a file it does not have; an installed
    crit and a source distribution lack files the pages link."""
    root = Path(root)
    complete = (root / ".github").is_dir()

    def address(match):
        target, _, anchor = match.group(2).partition("#")
        if not target or re.match(r"[a-z][a-z0-9+.-]*:", target):   # a heading of the page, or a web address
            return match.group(0)
        path = PurePosixPath(os.path.normpath(os.path.join(os.path.dirname(source), target)).replace("\\", "/")).as_posix()
        anchor = "#" + anchor if anchor else ""
        if path in names:
            there = os.path.relpath(names[path], os.path.dirname(names[source]) or ".").replace("\\", "/")
            return match.group(1) + there + anchor + match.group(3)
        if complete and not (root / path).exists():
            raise ValueError(f"{source} links {target}, which is not there")
        tree = "tree" if (root / path).is_dir() or not PurePosixPath(path).suffix else "blob"
        return f"{match.group(1)}{REPOSITORY}/{tree}/v{version}/{path}{anchor}{match.group(3)}"
    return _LINK.sub(address, text)


def exported(version, root=ROOT):
    """{path: Markdown} of the export: index.md and KIND/ID.md per technique. A link to the index or to another
    technique's page stays inside the export; any other link into the repository goes to its file at the release's tag
    (pinned)."""
    root, techniques = Path(root), load(root)
    names = {INDEX: "index.md"} | {f"{t.folder}/{PAGE}": f"{t.ref}.md" for t in techniques}
    texts = {INDEX: index(techniques, root).replace("\n\n", f"\n\nThis copy holds the pages of crit {version} "
                                                    f"({REPOSITORY}, Apache License 2.0).\n\n", 1)}
    texts |= {f"{t.folder}/{PAGE}": page(t, root) for t in techniques}
    return {names[source]: pinned(text, source, names, version, root) for source, text in texts.items()}


def export(folder, version, root=ROOT):
    """Write the export into a new or empty folder; the bytes written."""
    folder = Path(folder)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ValueError(f"{folder} exists and is not empty: name a new folder")
    texts = exported(version, root)
    refused = [f"{path} {error}" for path, text in texts.items() for error in check_refused(text)]
    if refused:
        raise ValueError("the export is refused: " + "; ".join(refused))
    files = {path: text.encode("utf-8") for path, text in texts.items()}
    size = sum(map(len, files.values()))
    if size > EXPORT_LIMIT:
        raise ValueError(f"the export is {size} bytes, over its limit of {EXPORT_LIMIT}")
    for path, data in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(data)
    return size, len(files)


# --- the command -------------------------------------------------------------------------------------------------
def add_search(subs, what):
    """A search subcommand, the same for crit techniques, crit inference and crit kernels."""
    sub = subs.add_parser("search", help=f"The {what} a query in plain words is about, best first "
                                         '("experts too large for GPU"); without a query, all of them by symptom')
    sub.add_argument("query", nargs="?", help="what you see or look for, in one quoted string")
    sub.add_argument("--json", action="store_true", help="print the entries' facts, each with its kind")
    return sub


def run_search(args, techniques, root=ROOT, name=None):
    """Answer a search subcommand, each entry under `name(technique)` where given. No match is an answer too."""
    found = search(args.query, techniques, root) if args.query else techniques
    if args.json:
        print(json.dumps([{"kind": t.kind, **t.facts} for t in found], indent=2))
    elif not args.query:
        for text, held in by_symptom(found):
            print(text + ":")
            for technique in held:
                print("  " + line(technique, name and name(technique)))
    elif not found:
        print("Nothing found. Without a query, search lists the techniques by symptom.")
    else:
        for technique in found:
            print(line(technique, name and name(technique)))
    return 0


def parser():
    """The arguments of crit techniques (crit mcp offers its tools from them)."""
    command = argparse.ArgumentParser(description="crit's technique library: inference techniques and kernels to port "
                                                  "into any engine")
    subs = command.add_subparsers(dest="command", required=True)
    listed = subs.add_parser("list", help="All techniques, by kind and category")
    listed.add_argument("--json", action="store_true", help="print the entries' facts")
    add_search(subs, "techniques and kernels")
    show = subs.add_parser("show", help="One technique's facts and its page")
    show.add_argument("technique", help="its ID, or KIND/ID (inference/ID, kernels/ID) for one both kinds have")
    show.add_argument("--json", action="store_true", help="print the facts, with the page's text as `page`")
    out = subs.add_parser("export", help="Write the library as Markdown, an index and a page a technique, whose links "
                                         "into crit's code go to the installed release's tag")
    out.add_argument("folder", type=Path, help="a new or empty folder")
    return command


def main(argv=None, root=ROOT):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parser().parse_args(argv)
    try:
        techniques = load(root)
        if not techniques:
            raise ValueError(f"crit's technique library is missing under {root}: this crit install is broken; reinstall crit")
        if args.command == "search":
            return run_search(args, techniques, root)
        if args.command == "list":
            if args.json:
                print(json.dumps([{"kind": t.kind, **t.facts} for t in techniques], indent=2))
                return 0
            for kind, name in KINDS.items():
                own = [t for t in techniques if t.kind == kind]
                for category in dict.fromkeys(t.facts["category"] for t in own):
                    print(f"{name}, {category}:")
                    for technique in own:
                        if technique.facts["category"] == category:
                            print("  " + line(technique))
        elif args.command == "show":
            technique = find(args.technique, techniques)
            if args.json:
                print(json.dumps({"kind": technique.kind, **technique.facts, "page": page(technique, root)}, indent=2))
            else:
                print(line(technique))
                print_facts(technique)
                print("\n" + page(technique, root).rstrip())
        else:
            from . import __version__
            size, files = export(args.folder, __version__, root)
            print(f"{files} files, {size} bytes: {args.folder / 'index.md'}")
        return 0
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
