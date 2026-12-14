"""crit serve gives its engines' plugins a lasting cache folder (crit_core.engine.PLUGIN_CACHE): plugin-cache under
crit's cache home unless the environment names one, an empty value keeping none. It keeps what it offers for a package
(crit_api.engine.package_capabilities) between starts, asked again when a file it was read from changes."""
import os
import tempfile
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "kernels", "cli"):
    sys.path.insert(0, str(ROOT / _folder))
from crit_api.cli import captures, plugin_cache  # noqa: E402
from crit_core.engine import PLUGIN_CACHE  # noqa: E402


class PluginCacheTests(unittest.TestCase):
    def test_serve_keeps_plugin_files_under_crits_cache_home(self):
        with mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": "/caches/crit"}):
            os.environ.pop(PLUGIN_CACHE, None)
            self.assertEqual(Path(plugin_cache()), Path("/caches/crit/plugin-cache"))
            self.assertEqual(Path(os.environ[PLUGIN_CACHE]), Path("/caches/crit/plugin-cache"))

    def test_a_given_folder_or_none_stays(self):
        for given in ("/elsewhere", ""):
            with mock.patch.dict(os.environ, {PLUGIN_CACHE: given}):
                self.assertEqual(plugin_cache(), given)


class CapturesTests(unittest.TestCase):
    def test_serve_captures_rounds_after_it_is_ready_unless_told_otherwise(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("CRIT_CAPTURES", None)
            self.assertEqual(captures(), "background")
        with mock.patch.dict(os.environ, {"CRIT_CAPTURES": "load"}):
            self.assertEqual(captures(), "load")


class KeptCapabilitiesTests(unittest.TestCase):
    def test_a_later_start_takes_the_kept_capabilities_until_a_file_changes(self):
        from crit_api import engine as api_engine
        from crit_plugins import PluginError
        with tempfile.TemporaryDirectory() as root:
            package, model = Path(root, "package"), Path(root, "model")
            for folder in (package, model):
                folder.mkdir()
            (package / "configuration.json").write_text("{}")
            (model / "tokenizer.json").write_text("{}")
            asked = []
            def capabilities(*args):
                asked.append(args)
                return ["chat-v1"]
            with mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": str(Path(root, "cache"))}), \
                    mock.patch("crit_core.engine.check_package"), \
                    mock.patch("crit_core.engine.capabilities", side_effect=capabilities):
                for _ in range(2):
                    self.assertEqual(api_engine.package_capabilities(package, model, {}), ["chat-v1"])
                self.assertEqual(len(asked), 1)
                (model / "tokenizer.json").write_text('{"changed": 1}')
                self.assertEqual(api_engine.package_capabilities(package, model, {}), ["chat-v1"])
                self.assertEqual(len(asked), 2)
                api_engine.package_capabilities(package, model, {"other": 1})
                self.assertEqual(len(asked), 3)
            with mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": str(Path(root, "cache2"))}), \
                    mock.patch("crit_core.engine.check_package", side_effect=PluginError("not whole")):
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        api_engine.package_capabilities(package, model, {})


if __name__ == "__main__":
    unittest.main()
