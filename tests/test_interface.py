"""crit_plugins.interface: an engine built for an earlier crit is refused before it loads, not at its first request."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference/core/python"), str(ROOT / "models/core/python"), str(ROOT / "kernels"),
                str(ROOT / "cli")]

from crit_plugins.interface import problems  # noqa: E402


def manifest(folder):
    return {"folder": folder, "sources": {}}


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def found(self, text, name="plugin.py"):
        path = self.root / "toy" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return problems([manifest(self.root / "toy")], self.root)

    def test_rows_of_an_earlier_crit_are_named_with_their_line(self):
        # The published Qwen3.8-27B engines passed every check and failed at their first request: rows without a phase
        # (crit 0.25 asks for it).
        found = self.found("from crit_plugins import StepBatch\n"
                           "def step(rows, device):\n"
                           "    return StepBatch.build([(s, 0, len(t)) for s, t in rows], device)\n")
        self.assertEqual(found, ["toy/plugin.py:3: StepBatch.build takes rows of (sequence, first position, token "
                                 "count, phase), not of 3 values"])
        self.assertEqual(self.found("from crit_plugins.device import StepBatch\n"
                                    "StepBatch.build([(1, 0, 4, 'prefill')], None)\n"
                                    "StepBatch.build(packed, None)\n"), [])   # rows a variable holds are not judged

    def test_a_name_core_no_longer_has(self):
        self.assertEqual(self.found("from crit_plugins.decisions import settle, remember\n"
                                    "from crit_plugins import decisions, no_such_module\n"
                                    "decisions.forget()\n"),
                         ["toy/plugin.py:1: crit_plugins.decisions has no remember",
                          "toy/plugin.py:2: crit_plugins has no no_such_module",
                          "toy/plugin.py:3: crit_plugins.decisions has no forget"])
        self.assertEqual(self.found("try:\n    from crit_plugins.decisions import remember\n"
                                    "except ImportError:\n    remember = None\n"), [])   # it expects an older Core

    def test_arguments_core_does_not_take(self):
        self.assertEqual(self.found("from crit_plugins import decisions\n"
                                    "decisions.settle('toy', 'way', key={}, measure=m, decide=d)\n"
                                    "decisions.settle('toy', 'way', key={}, measure=m, decide=d, warm=True)\n"
                                    "decisions.settle('toy', 'way', key={}, measure=m)\n"
                                    "decisions.settle('toy', 'way', 'more', key={}, measure=m, decide=d)\n"
                                    "decisions.settle(*given, **options)\n"),
                         ["toy/plugin.py:3: decisions.settle takes no warm",
                          "toy/plugin.py:4: decisions.settle needs decide",
                          "toy/plugin.py:5: decisions.settle takes 2 arguments, not 3"])

    def test_tests_and_conformance_checks_are_not_the_engines(self):
        old = "from crit_plugins import StepBatch\nStepBatch.build([(1, 0, 4)], None)\n"
        self.assertEqual(self.found(old, "tests/test_toy.py"), [])
        self.assertEqual(self.found(old, "code/conformance.py"), [])
        self.assertEqual(len(self.found(old, "code/model.py")), 1)

    def test_the_librarys_plugins_call_core_as_it_is(self):
        # A change to an interface of Core's that a plugin of the library still calls the old way fails here
        from crit.plugins import library
        self.assertEqual(problems(list(library()), ROOT), [])


if __name__ == "__main__":
    unittest.main()
