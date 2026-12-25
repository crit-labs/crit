"""What an engine's host process starts with has one home (crit_api.residency.host_environment): when its rounds are
captured, the lasting cache folder of its plugins and crit's own variables for it, whoever serves the engine. crit serve
keeps what it offers for a package (crit_api.engine.package_capabilities) between starts, asked again when a file it was
read from changes."""
import os
import tempfile
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "kernels", "cli"):
    sys.path.insert(0, str(ROOT / _folder))
from crit.process.ownership import RuntimeOwnership  # noqa: E402
from crit_api import residency  # noqa: E402
from crit_core.engine import KEPT_FILES, PLUGIN_CACHE  # noqa: E402
from crit_core.native import STEP_PROBE  # noqa: E402
from crit_plugins.rounds import CAPTURES  # noqa: E402


class HostEnvironmentTests(unittest.TestCase):
    def environment(self, given=None, **options):
        """host_environment(**options) where this process's own environment holds only `given` of crit's variables."""
        with mock.patch.dict(os.environ, {"CRIT_CACHE_HOME": "/caches/crit"}):
            for name in (PLUGIN_CACHE, CAPTURES, KEPT_FILES, STEP_PROBE):
                os.environ.pop(name, None)
            os.environ.update(given or {})
            before = dict(os.environ)
            found = residency.host_environment(**options)
            self.assertEqual(dict(os.environ), before, "this process's environment is left alone")
        return found

    def test_rounds_are_captured_after_the_engine_is_ready_unless_the_user_says_otherwise(self):
        self.assertEqual(self.environment()[CAPTURES], "background")
        self.assertEqual(self.environment({CAPTURES: ""})[CAPTURES], "background")
        self.assertEqual(self.environment({CAPTURES: "load"})[CAPTURES], "load")

    def test_plugin_files_are_kept_under_crits_cache_home_or_the_servers_folder_unless_the_user_names_one(self):
        self.assertEqual(Path(self.environment()[PLUGIN_CACHE]), Path("/caches/crit/plugin-cache"))
        run = Path("runs") / "run-a" / ".plugin-cache"
        self.assertEqual(self.environment(plugin_cache=run)[PLUGIN_CACHE], str(run))
        for own in ("", "/srv/stores"):   # empty: no cache
            self.assertEqual(self.environment({PLUGIN_CACHE: own}, plugin_cache=run)[PLUGIN_CACHE], own)

    def test_crits_own_variables_go_over_everything(self):
        found = self.environment({PLUGIN_CACHE: "/srv/stores"}, variables={PLUGIN_CACHE: "", STEP_PROBE: 1})
        self.assertEqual((found[PLUGIN_CACHE], found[STEP_PROBE]), ("", "1"))
        self.assertNotIn(KEPT_FILES, found)

    def test_every_host_of_a_runtime_starts_with_it(self):
        for one_process in (False, True):
            with self.subTest(one_process=one_process), tempfile.TemporaryDirectory() as folder, \
                    mock.patch.object(residency, "guarded_tree") as started, \
                    mock.patch.object(residency, "Supervisor"), mock.patch.object(residency, "write_json"):
                owner = RuntimeOwnership(folder)
                runtime = residency.ResidentRuntime(owner, 0, 0, one_process, "stores", {STEP_PROBE: "1"})
                with mock.patch.object(owner, "update"):
                    for _ in range(2):   # the second is a fresh host for a reload
                        runtime.start()
                        runtime.log.close()
                        runtime.tree = None
                kept = runtime.kept_files() if one_process else None
                expected = residency.host_environment("stores", {STEP_PROBE: "1"}, kept)
                self.assertEqual([call.kwargs["env"] for call in started.call_args_list], [expected] * 2)
                self.assertEqual(expected.get(KEPT_FILES), str(kept) if one_process else None)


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
