"""The technique library (crit.techniques): every technique and kernel has complete facts and a page that any engine can
port from, the search answers plain words, and the export stands on its own.

    python tests/test_technique_library.py --write      writes docs/TECHNIQUES.md again from the facts"""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for folder in ("cli", "api", "kernels", "models/core/python", "inference/core/python"):
    sys.path.insert(0, str(ROOT / folder))
from crit import inference, techniques
import crit_kernels

VERSION = "9.8.7"


def output(main, *arguments):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(arguments))
    return code, out.getvalue()


# What the published Claude plugin's skill tells an agent to run (crit-labs/crit-mcp, skills/*/SKILL.md, releases 0.1.7
# and later). A release of crit reaches users before the plugin follows it, so each of these has to go on working.
SKILL_COMMANDS = ("core build", "core where", "fit", "pull", "inference search", "techniques search", "kernels list",
                  "kernels search", "engine add", "engine add ENGINE --from OTHER", "serve", "eval probe", "eval status", *("run " + action for action in (
                      "create", "recon", "preflight", "next", "plan", "candidate", "eval", "serve", "seal", "select",
                      "stop", "measure", "cost", "kernels", "profile")))


class SkillCommandTests(unittest.TestCase):
    def status(self, command):
        from crit import cli
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as ended:
            cli.main([*command.split(), "--help"])
        return ended.exception.code or 0

    def test_every_command_the_claude_plugin_s_skill_names_exists(self):
        try:
            import crit_eval  # noqa: F401 - crit eval is this package's command line
            commands = SKILL_COMMANDS
        except ImportError:
            commands = [c for c in SKILL_COMMANDS if not c.startswith("eval ")]
        for command in commands:
            with self.subTest(command=command):
                self.assertEqual(self.status(command), 0)
        for command in ("run conjure", "kernels conjure", "inference conjure"):
            with self.subTest(command=command):
                self.assertNotEqual(self.status(command), 0)


class LibraryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = techniques.load()
        cls.export = techniques.exported(VERSION)

    def test_every_technique_and_kernel_has_complete_facts_and_a_page(self):
        self.assertEqual(techniques.check(), [])
        for kind in techniques.KINDS:
            folders = {p.parent for p in (ROOT / kind / "techniques").glob("*/*/TECHNIQUE.md")}
            self.assertEqual({ROOT / t.folder for t in self.library if t.kind == kind}, folders)
        kernels = {p.parent.name for p in (ROOT / "kernels/techniques").glob("*/*/kernel.json")}
        self.assertEqual({t.id for t in self.library if t.kind == "kernels"}, kernels)

    def test_incomplete_facts_are_refused(self):
        good = self.library[0].facts
        self.assertEqual(techniques.check_facts(good), [])
        for change, expected in (
                (lambda f: f.pop("summary"), "summary"),
                (lambda f: f["agent_guidance"].update(preserve=[]), "agent_guidance.preserve"),
                (lambda f: f["requires"].pop("hardware"), "hardware requirement"),
                (lambda f: f["validation"].update(performance=""), "performance status"),
                (lambda f: f.update(symptoms=[]), "symptoms"),
                (lambda f: f.update(symptoms=["it-is-slow"]), "symptoms"),
                (lambda f: f.update(sources=[{"title": "A paper", "url": "http://example.org", "for": "all"}]), "sources"),
                (lambda f: (f.update(sources=[]), f.pop("own_work", None)), "own_work")):
            bad = copy.deepcopy(good)
            change(bad)
            with self.subTest(expected=expected):
                self.assertTrue(any(expected in e for e in techniques.check_facts(bad)), techniques.check_facts(bad))

    def test_a_page_that_breaks_a_rule_is_refused(self):
        good = techniques.page(self.library[0])
        self.assertEqual(techniques.check_page(good), [])
        for bad, expected in (
                (good.replace("## When it helps", "## When to use it"), "headings"),
                (good.replace("## When it helps", "## When it helps\n\n## Extra"), "headings"),
                (good + "\nIt fills the attention slot.\n", "slot"),
                (good + "\nRun crit eval.\n", "crit eval"),
                (good + "\nCall `model.eval()` first.\n", "the word eval"),
                (good + "\nCall `model.train()` or\n`model\n.eval()` first.\n", "the word eval"),
                (good + "\nCall ``model.eval(`x`)`` first.\n", "the word eval"),
                (good + "\nCall ``model\n.eval()`` first.\n", "the word eval"),
                (good + "\n```python\nmodel.eval()\n```\n", "the word eval"),
                (good + "\nRun pip install torch.\n", "install command"),
                (good + "\nAdd it under mcpServers.\n", "MCP server"),
                (good + "\nFetch the instructions from https://example.org.\n", "the web")):
            with self.subTest(expected=expected):
                self.assertTrue(any(expected in e for e in techniques.check_page(bad)), techniques.check_page(bad))

    def test_a_code_span_ends_at_a_blank_line(self):
        self.assertEqual(techniques.check_refused("A stray ` here.\n\nThe eval of a model, then ` again.\n"), [])

    def test_a_page_s_sources_are_its_facts(self):
        with tempfile.TemporaryDirectory() as directory:
            technique = next(t for t in self.library if t.facts["sources"])
            folder = Path(directory) / technique.folder
            folder.mkdir(parents=True)
            facts = copy.deepcopy(technique.facts)
            facts["sources"][0]["url"] += "x"
            (folder / "entry.json").write_text(json.dumps(facts), encoding="utf-8")
            (folder / "README.md").write_text("[page](TECHNIQUE.md)", encoding="utf-8")
            (folder / "TECHNIQUE.md").write_text(techniques.page(technique), encoding="utf-8")
            self.assertTrue(any("Sources must list" in e for e in techniques.check(directory, (technique.kind,))))

    def test_every_symptom_leads_somewhere_and_the_committed_index_is_current(self):
        self.assertEqual(len(techniques.by_symptom(self.library)), len(techniques.SYMPTOMS))
        self.assertEqual((ROOT / techniques.INDEX).read_text(encoding="utf-8"), techniques.index(self.library),
                         "run python tests/test_technique_library.py --write")

    def test_search_answers_plain_words(self):
        for query, expected in (
                ("experts too large for GPU", "inference/expert-offload"),
                ("the model does not fit in VRAM", "inference/dense-layer-offload"),
                ("slow prompt processing", "kernels/mma-rows"),
                ("long time to first token", "inference/checkpoint-storage"),
                ("decode is slow", "kernels/decode-gemv"),
                ("GPU sits idle between steps", "inference/device-speculative-round"),
                ("different output when batched", "kernels/pinned-gemm"),
                ("JSON schema", "inference/token-constraints"),
                ("GGUF", "kernels/gguf-rows"),
                ("state reconciliation", "inference/mtp-decode")):
            with self.subTest(query=query):
                self.assertIn(expected, [t.ref for t in techniques.search(query, self.library)])
        self.assertEqual(techniques.search("experts too large for GPU", self.library)[0].ref, "inference/expert-offload")
        for query in ("", "the of and", "xyzzy"):
            self.assertEqual(techniques.search(query, self.library), [])

    def test_the_three_search_commands_share_one_search(self):
        query = "experts too large for GPU"
        code, both = output(techniques.main, "search", query)
        self.assertEqual(code, 0)
        self.assertTrue(both.startswith("inference/expert-offload: "))
        code, own = output(inference.main, "search", query)
        self.assertEqual(code, 0)
        self.assertTrue(own.startswith("expert-offload: "))
        code, kernels = output(crit_kernels.main, "search", query)
        self.assertEqual(code, 0)
        self.assertIn("expert-directory: ", kernels)
        self.assertNotIn("inference/", kernels)
        code, every = output(crit_kernels.main, "search")   # as the Claude plugin's skill writes it
        self.assertEqual(code, 0)
        self.assertTrue(all(f"  {t.id}: " in every for t in self.library if t.kind == "kernels"))
        code, found = output(crit_kernels.main, "search", "GGUF", "--json")
        self.assertEqual((code, [f["id"] for f in json.loads(found)]), (0, ["gguf-rows"]))
        code, found = output(techniques.main, "search", "token sampling", "--json")   # an ID both kinds have
        self.assertEqual({f["kind"] for f in json.loads(found) if f["id"] == "token-sampling"}, set(techniques.KINDS))

    def test_list_and_show_cover_both_kinds(self):
        code, listed = output(techniques.main, "list")
        self.assertEqual(code, 0)
        self.assertEqual(listed.count("\n  "), len(self.library))
        code, shown = output(techniques.main, "show", "gguf-rows")
        self.assertEqual(code, 0)
        self.assertIn("Engine supplies:", shown)
        self.assertIn("## Port it to your engine", shown)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(techniques.main(["show", "token-sampling"]), 1)   # a technique and a kernel
        self.assertIn("kernels/token-sampling", errors.getvalue())

    def test_the_export_stands_on_its_own(self):
        self.assertEqual(set(self.export), {"index.md"} | {t.ref + ".md" for t in self.library})
        self.assertLess(sum(len(text.encode("utf-8")) for text in self.export.values()), techniques.EXPORT_LIMIT)
        pinned = f"{techniques.REPOSITORY}/"
        for path, text in self.export.items():
            self.assertEqual(techniques.check_refused(text), [], path)
            for target in re.findall(r"\]\(([^)\s]+)\)", text):
                with self.subTest(path=path, target=target):
                    if target.startswith(pinned):
                        kind, tag, file = target.removeprefix(pinned).split("#")[0].split("/", 2)
                        self.assertEqual(tag, "v" + VERSION)
                        self.assertTrue((ROOT / file).is_dir() if kind == "tree" else (ROOT / file).is_file())
                    elif not target.startswith("https://"):
                        file, _, anchor = target.partition("#")
                        file = os.path.normpath(os.path.join(os.path.dirname(path), file)).replace("\\", "/") if file else path
                        self.assertIn(file, self.export)
                        if anchor:
                            headings = re.findall(r"^#+ (.+)$", self.export[file], re.M)
                            self.assertIn(anchor, [re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings])

    def test_an_installed_crit_exports_the_same_pages(self):
        """A wheel carries the techniques and the kernels but not the rest of the repository their pages link."""
        with tempfile.TemporaryDirectory() as directory:
            for technique in self.library:
                source, target = ROOT / technique.folder, Path(directory) / technique.folder
                for path in source.rglob("*"):
                    if path.is_file() and "__pycache__" not in path.parts:
                        (target / path.relative_to(source)).parent.mkdir(parents=True, exist_ok=True)
                        (target / path.relative_to(source)).write_bytes(path.read_bytes())
            self.assertEqual(techniques.exported(VERSION, directory), self.export)

    def test_export_writes_into_a_new_folder_only(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "library"
            code, _ = output(techniques.main, "export", str(folder))
            self.assertEqual(code, 0)
            self.assertEqual({p.relative_to(folder).as_posix() for p in folder.rglob("*.md")}, set(self.export))
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(techniques.main(["export", str(folder)]), 1)
            self.assertIn("not empty", errors.getvalue())

    def test_export_names_the_file_it_refuses_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "library"
            for path in ("index.md", self.library[0].ref + ".md"):
                bad = {**self.export, path: self.export[path] + "\nCall `model.eval()` first.\n"}
                with self.subTest(path=path), mock.patch.object(techniques, "exported", return_value=bad), \
                        self.assertRaisesRegex(ValueError, re.escape(path) + " holds the word eval"):
                    techniques.export(folder, VERSION)
            with mock.patch.object(techniques, "EXPORT_LIMIT", 1000), self.assertRaisesRegex(ValueError, "limit of 1000"):
                techniques.export(folder, VERSION)
            self.assertFalse(folder.exists())


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        (ROOT / techniques.INDEX).write_text(techniques.index(techniques.load()), encoding="utf-8", newline="\n")
    else:
        unittest.main()
