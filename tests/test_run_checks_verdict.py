"""crit run serve --check's verdict: a hint item (crit-eval's gate pre-check) is reported and leaves the status."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "models/core/python", "cli"):
    sys.path.insert(0, str(ROOT / _folder))

from crit.run.checks import REQUIRED, systems_item, verdict  # noqa: E402


class VerdictTests(unittest.TestCase):
    def test_a_failed_hint_leaves_the_status_and_shows_in_the_rationale(self):
        items = [{"name": name, "state": "passed"} for name in REQUIRED]
        status, rationale = verdict(items + [{"name": "precheck_lower_context", "state": "failed", "hint": True}])
        self.assertEqual(status, "passed")
        self.assertIn("precheck_lower_context failed (hint)", rationale)

    def test_a_failed_check_still_fails(self):
        items = [{"name": name, "state": "passed"} for name in REQUIRED]
        self.assertEqual(verdict(items + [{"name": "precheck", "state": "failed"}])[0], "failed")

    def test_a_plugin_that_goes_around_a_system_is_reported_and_fails_nothing(self):
        items = [{"name": name, "state": "passed"} for name in REQUIRED]
        with tempfile.TemporaryDirectory() as folder:
            plugin = Path(folder, "plugins/attention/mine")
            plugin.mkdir(parents=True)
            (plugin / "plugin.json").write_text('{"id": "mine"}', encoding="utf-8")
            (plugin / "plugin.py").write_text("torch.cuda.empty_cache()\n", encoding="utf-8")
            log = []
            item = systems_item(folder, log.append)
        self.assertEqual([(f["system"], f["file"], f["line"]) for f in item["findings"]],
                         [("Device memory", "plugins/attention/mine/plugin.py", 1)])
        self.assertIn("Device memory 1", log[0])
        self.assertEqual(verdict(items + [item])[0], "passed")
        self.assertEqual(systems_item(None, log.append)["state"], "info")   # a package it cannot read fails nothing


if __name__ == "__main__":
    unittest.main()
