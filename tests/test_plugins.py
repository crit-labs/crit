"""crit plugins: manifests, a selection's slots, needs, conflicts and memory, the assembly an engine loads, each plugin's
own tests and the variants an ablation serves (offline, CPU)."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))
sys.path.insert(0, str(ROOT / "cli"))

from crit_plugins import PluginError, Registry, assemble, check, model_problems  # noqa: E402
from crit_plugins.assemble import plugins_root  # noqa: E402
from crit_plugins.ablation import (blame, describe, engine_facts, option_variants, settings, summary,  # noqa: E402
                                   toggles, variants)  # noqa: E402
from crit_plugins.testing import run_tests  # noqa: E402
from crit.plugins import main  # noqa: E402
from support.plugins import PLUGINS, library_defines, write_plugins  # noqa: E402

FULL = {"use": {"attention": "attn-fp8", "kv_cache": "kv-fp8", "drafter": "draft-eagle"},
        "base": {"attention": "attn-plain", "kv_cache": "kv-bf16", "drafter": None},
        "options": {"draft-eagle": {"width": 4}}}


class PluginFixture:
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = write_plugins(Path(temp.name) / "plugins")
        self.registry = Registry.discover(self.root)

    def manifest(self, plugin_id, **changes):
        path = self.root / plugin_id / "plugin.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(changes)
        for key, value in changes.items():
            if value is None:
                del data[key]
        path.write_text(json.dumps(data), encoding="utf-8")


class LibraryPlaceTests(unittest.TestCase):
    def test_a_checkout_s_crit_uses_the_checkout_s_library(self):
        # An installed crit's is the copy its wheel ships, crit/library/inference/techniques (tests/test_wheel_install.py).
        import crit.inference
        import crit.plugins as plugins
        self.assertEqual((crit.inference.ROOT, crit.inference.LIBRARY), (ROOT, ROOT / "inference" / "techniques"))
        self.assertEqual(plugins.INFERENCE, ROOT / "inference" / "techniques")

    def test_a_crit_without_its_library_is_a_broken_install(self):
        from unittest.mock import patch
        import crit.inference
        import crit.plugins as plugins
        with tempfile.TemporaryDirectory() as root:
            missing = Path(root) / "inference" / "techniques"
            out = io.StringIO()
            with patch.object(plugins, "INFERENCE", missing):
                with patch.object(plugins.library, "__defaults__", (missing,)), contextlib.redirect_stderr(out):
                    self.assertEqual(main(["list"]), 1)
            with contextlib.redirect_stderr(out):
                self.assertEqual(crit.inference.main(["list"], Path(root)), 1)
        self.assertEqual(out.getvalue().count(f"crit's plugin library is missing ({missing} is no folder): this crit "
                                              "install is broken; reinstall crit"), 2, out.getvalue())


class ManifestTests(PluginFixture, unittest.TestCase):
    def test_the_fixture_plugins_load(self):
        self.assertEqual(list(self.registry.manifests), sorted(PLUGINS))
        fused = self.registry["attn-kv-fused"]
        self.assertEqual(fused["reference"], ["attn-fp8", "kv-fp8"])
        self.assertEqual(self.registry.reference_use("attn-kv-fused"), {"attention": "attn-fp8", "kv_cache": "kv-fp8"})
        self.assertEqual(self.registry["attn-plain"]["needs"], [["kv:bf16", "kv:fp8"]])

    def test_a_bad_manifest_is_refused_with_what_to_change(self):
        cases = [
            ({"id": "other"}, "id is the folder's name"),
            ({"fills": []}, "a plugin that fills no slot is a core other plugins extend: it has no entry"),
            ({"fills": "attention"}, "fills is a list"),
            ({"fills": ["Attention"]}, "fills holds 'Attention'"),
            ({"entry": "missing.py:create"}, "no file of the plugin"),
            ({"entry": "plugin.py"}, "entry is FILE.py:FUNCTION"),
            ({"schema": "v0"}, "schema is crit-plugin-v1"),
            ({"title": None}, "missing title"),
            ({"speed": "fast"}, "unknown speed"),
            ({"options": {"block": {"type": "int", "default": 8, "min": 16}}}, "option block is int in \\[16, inf\\]"),
            ({"options": {"mode": {"type": "choice", "default": "a"}}}, "lists its choices"),
            ({"reference": ["kv-fp8"]}, "they must fill the same slots, each once"),
            ({"reference": ["attn-plain"]}, "not its own reference"),
            ({"test_with": ["attn-plain"]}, "test_with names the other plugins its tests use"),
            ({"test_with": ["kv-nothing"]}, "its tests use kv-nothing, which is no plugin"),
            ({"sources": {"Code": "."}}, "source 'Code' needs a lowercase identifier"),
            ({"sources": {"plugin": "."}}, "source 'plugin' needs a lowercase identifier that names no file"),
            ({"sources": {"code": "../missing"}}, "source code names ../missing, which is no folder"),
            ({"sources": {"code": "C:\\code"}}, "relative folder path with forward slashes"),
            ({"provides": ["kv:fp8"], "conflicts": ["kv:fp8"]}, "both provided and in conflicts"),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes):
                write_plugins(self.root)
                self.manifest("attn-plain", **changes)
                with self.assertRaisesRegex(PluginError, message):
                    Registry.discover(self.root)

    def test_a_fused_plugins_reference_fills_its_slots_once(self):
        self.manifest("attn-kv-fused", reference=["attn-fp8", "attn-plain"])
        with self.assertRaisesRegex(PluginError, "must fill the same slots, each once"):
            Registry.discover(self.root)
        self.manifest("attn-kv-fused", reference=["attn-fp8", "kv-nothing"])
        with self.assertRaisesRegex(PluginError, "kv-nothing, which is no plugin"):
            Registry.discover(self.root)

    def test_a_plugin_of_one_slot_names_the_plugin_its_tests_compare_it_with(self):
        self.manifest("attn-plain", reference=["attn-fp8"])
        registry = Registry.discover(self.root)
        self.assertEqual(registry.reference_use("attn-plain"), {"attention": "attn-fp8"})
        with self.assertRaisesRegex(PluginError, "kv-fp8 names no reference"):
            registry.reference_use("kv-fp8")

    def test_a_plugin_imports_the_code_of_its_sources_as_subpackages(self):
        code = Path(self.root.parent) / "technique" / "code"
        code.mkdir(parents=True)
        (code / "helper.py").write_text("from .shared import TWO\n\ndef double(x):\n    return TWO * x\n",
                                        encoding="utf-8")
        (code / "shared.py").write_text("TWO = 2\n", encoding="utf-8")
        self.manifest("kv-fp8", sources={"technique": "../../technique/code"})
        plugin = self.root / "kv-fp8" / "plugin.py"
        plugin.write_text(plugin.read_text(encoding="utf-8").replace(
            "        return base * self.scale", "        from .technique.helper import double\n"
                                                "        return double(base) * self.scale"), encoding="utf-8")
        registry = Registry.discover(self.root)
        self.assertEqual(registry["kv-fp8"]["sources"]["technique"]["folder"], code.resolve())
        assembly = assemble({"use": {"kv_cache": "kv-fp8"}}, registry)
        self.addCleanup(assembly.close)
        self.assertEqual(assembly["kv_cache"].value(1.5), 3.0)

    def test_a_folder_of_plugins_names_the_folders_it_is_used_with(self):
        # A library split over folders (crit's: inference/techniques and models/core) is one registry from either.
        other = self.root.parent / "other"
        other.mkdir()
        (self.root / "kv-bf16").rename(other / "kv-bf16")
        (self.root / "plugins.json").write_text(json.dumps({"with": ["../other"]}), encoding="utf-8")
        (other / "plugins.json").write_text(json.dumps({"with": ["../" + self.root.name]}), encoding="utf-8")
        for start in (self.root, other):
            self.assertEqual(sorted(Registry.discover(start).manifests), sorted(PLUGINS))
        (self.root / "plugins.json").write_text("[]", encoding="utf-8")
        with self.assertRaisesRegex(PluginError, "plugins.json"):
            Registry.discover(self.root)

    def test_a_plugin_that_fills_no_slot_is_a_core_others_extend(self):
        # A core holds what its extensions share (code, options): it has no factory and no selection names it.
        from crit_plugins.assemble import load_module, plugin_package
        core = self.root / "kv-core"
        core.mkdir()
        (core / "plugin.json").write_text(json.dumps({
            "schema": "crit-plugin-v1", "id": "kv-core", "title": "Fixture core", "fills": [],
            "options": {"pages": {"type": "int", "default": 4}}}), encoding="utf-8")
        (core / "shared.py").write_text("PAGES = 4\n", encoding="utf-8")
        data = json.loads((self.root / "kv-fp8" / "plugin.json").read_text(encoding="utf-8"))
        data.update(sources={"core": "../kv-core"}, extends="core")
        (self.root / "kv-fp8" / "plugin.json").write_text(json.dumps(data), encoding="utf-8")
        registry = Registry.discover(self.root)
        self.assertEqual((registry["kv-core"]["fills"], registry["kv-core"]["entry"]), ([], None))
        self.assertIn("pages", registry["kv-fp8"]["options"])   # the extension takes the core's options
        package = plugin_package(registry["kv-fp8"])
        self.assertEqual(__import__(f"{package.__name__}.core.shared", fromlist=["PAGES"]).PAGES, 4)
        with self.assertRaisesRegex(PluginError, "kv-core fills no slot"):
            load_module(registry["kv-core"])
        with self.assertRaisesRegex(PluginError, "kv-core fills"):
            check({"use": {"attention": "attn-plain", "kv_cache": "kv-core"}}, registry)

    def test_a_folder_of_plugins_holds_plugins_and_groups_of_them(self):
        # The library's layout, and an engine's that crit plugins add made: CATEGORY/ID, the folder marked by
        # plugins.json, so a plugin in a group finds the folder of plugins it lies in.
        (self.root / "kv").mkdir()
        (self.root / "_sources" / "lent").mkdir(parents=True)   # no group: code the plugins import
        for plugin_id in ("attn-plain", "kv-bf16"):
            (self.root / plugin_id).rename(self.root / "kv" / plugin_id)
        (self.root / "plugins.json").write_text("{}", encoding="utf-8")
        registry = Registry.discover(self.root)
        self.assertEqual(sorted(registry.manifests), sorted(PLUGINS))
        self.assertEqual(Path(registry["kv-bf16"]["folder"]).parent.name, "kv")
        for plugin_id in ("kv-bf16", "kv-fp8"):
            self.assertEqual(plugins_root(registry[plugin_id]["folder"]), self.root.resolve())

    def test_two_plugins_of_one_id_are_refused(self):
        second = Path(self.root.parent) / "more"
        write_plugins(second, {"kv-fp8": PLUGINS["kv-fp8"]})
        with self.assertRaisesRegex(PluginError, "two plugins are named kv-fp8"):
            Registry.discover(self.root, second)


class SelectionTests(PluginFixture, unittest.TestCase):
    def test_plugins_are_created_after_the_plugins_whose_facts_they_need(self):
        use, order, options = check(FULL, self.registry, facts=["taps:hidden"])
        self.assertEqual(order, ["kv-fp8", "attn-fp8", "draft-eagle"])
        self.assertEqual(options["draft-eagle"], {"width": 4})
        self.assertEqual(use, FULL["use"])

    def test_a_need_no_plugin_or_engine_fact_provides_is_refused(self):
        with self.assertRaisesRegex(PluginError, "draft-eagle needs taps:hidden, which no other plugin"):
            check(FULL, self.registry)
        selection = {"use": {"attention": "attn-fp8", "kv_cache": "kv-bf16"}}
        with self.assertRaisesRegex(PluginError, "attn-fp8 needs kv:fp8"):
            check(selection, self.registry)
        # Any one of a need's alternatives will do.
        self.assertEqual(check({"use": {"attention": "attn-plain", "kv_cache": "kv-bf16"}}, self.registry)[1],
                         ["kv-bf16", "attn-plain"])

    def test_a_fused_plugin_fills_every_slot_it_names(self):
        with self.assertRaisesRegex(PluginError, "attn-kv-fused fills attention, kv_cache: name it in kv_cache too"):
            check({"use": {"attention": "attn-kv-fused", "kv_cache": "kv-fp8"}}, self.registry)
        with self.assertRaisesRegex(PluginError, "kv-fp8 fills kv_cache; it does not fill attention"):
            check({"use": {"attention": "kv-fp8", "kv_cache": "kv-fp8"}}, self.registry)
        use, order, _ = check({"use": {"attention": "attn-kv-fused", "kv_cache": "attn-kv-fused"}}, self.registry)
        self.assertEqual(order, ["attn-kv-fused"])

    def test_conflicts_and_two_providers_of_a_fact_are_refused(self):
        selection = {"use": {"drafter": "draft-eagle", "sampler": "sampler-host"}}
        with self.assertRaisesRegex(PluginError, "draft-eagle conflicts with sampler:host, which sampler-host provides"):
            check(selection, self.registry, facts=["taps:hidden"])
        self.manifest("attn-fp8", provides=["kv:fp8"])
        registry = Registry.discover(self.root)
        with self.assertRaisesRegex(PluginError, "both provide kv:fp8"):
            check({"use": {"attention": "attn-fp8", "kv_cache": "kv-fp8"}}, registry)

    def test_options_and_the_selection_are_checked(self):
        cases = [
            ({**FULL, "options": {"draft-eagle": {"width": 99}}}, "option width is int in \\[1, 16\\], not 99"),
            ({**FULL, "options": {"draft-eagle": {"depth": 2}}}, "draft-eagle has no option depth \\(it has width\\)"),
            ({**FULL, "options": {"attn-kv-fused": {}}}, "options names attn-kv-fused, which the selection does not use"),
            ({**FULL, "base": {"router": None}}, "base names router, which plugins.use does not"),
            ({**FULL, "base": {"attention": "kv-bf16"}}, "plugins.base.attention: kv-bf16 does not fill attention"),
            ({"use": {"attention": "flash"}}, "no plugin flash"),
            ({"use": {"attention": "attn-fp8"}, "other": {}}, "unknown other"),
        ]
        for selection, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(PluginError, message):
                check(selection, self.registry, facts=["taps:hidden"])

    def test_a_cycle_of_needs_is_refused(self):
        self.manifest("kv-fp8", needs=["attn:x"])
        self.manifest("attn-fp8", provides=["attn:x"])
        with self.assertRaisesRegex(PluginError, "need each other in a cycle: kv-fp8 -> attn-fp8 -> kv-fp8"):
            check({"use": {"kv_cache": "kv-fp8", "attention": "attn-fp8"}}, Registry.discover(self.root))


class AssemblyTests(PluginFixture, unittest.TestCase):
    def test_the_assembly_creates_each_plugin_once_with_the_ones_it_needs(self):
        context = {}
        assembly = assemble(FULL, self.registry, context, facts=["taps:hidden"])
        self.assertEqual(context["created"], ["kv-fp8", "attn-fp8", "draft-eagle"])
        self.assertIs(assembly["attention"].kv, assembly["kv_cache"])
        self.assertEqual(assembly["attention"].value(3), 6.0)
        self.assertEqual(assembly["drafter"].options, {"width": 4})
        # attn-fp8 and kv-fp8 fill slots that compute the rows' numbers and state no level: the engine is relaxed
        unstated = {"asked": None, "unstated": {"kv-fp8": ["decode", "prompt"], "attn-fp8": ["decode", "prompt"]},
                    "setting": "relaxed"}
        self.assertEqual(assembly.facts(), {"plugins": FULL["use"], "exactness": unstated})
        self.assertEqual(assembly.memory["kv-fp8"], {"device": 1 << 30, "host": 0})
        fused = assemble({"use": {"attention": "attn-kv-fused", "kv_cache": "attn-kv-fused"}}, self.registry, {})
        self.assertIs(fused["attention"], fused["kv_cache"])
        with self.assertRaises(KeyError):
            fused["drafter"]
        self.assertIsNone(fused.get("drafter"))

    def test_the_plugins_resolve_what_the_engine_will_state_before_any_is_made(self):
        # resolve(context, options, dry) of each plugin's module, in creation order, with the selection alone: shares
        # of an additive fact add up, two answers to another fact must agree, and a loaded engine is held to them.
        from crit_plugins.assemble import resolution_problems, resolve
        answers = {"kv-fp8": "{'kv_bytes_per_token': 96, 'kv_dtype': 'fp8'}",
                   "draft-eagle": "{'kv_bytes_per_token': 32, 'width': options['width'], "
                                  "'drafts': dry.plugin('drafter'), 'kv': dry.facts('kv_cache'), "
                                  "'priced': dry.module('kv_cache').__name__ != '', 'none': dry.module('sampler')}"}
        for plugin_id, answer in answers.items():
            with open(self.root / plugin_id / "plugin.py", "a", encoding="utf-8") as source:
                source.write(f"\n\ndef resolve(context, options, dry):\n    return {answer}\n")
        registry = Registry.discover(self.root)
        use, order, options = check(FULL, registry, ["taps:hidden"])
        found = resolve(registry, use, order, options, {})
        stated = {"kv_bytes_per_token": 128, "kv_dtype": "fp8", "width": 4, "drafts": "draft-eagle",
                  "kv": ("kv:fp8",), "priced": True, "none": None}
        self.assertEqual(found["facts"], stated)
        self.assertEqual(found["by"]["kv_bytes_per_token"], "kv-fp8 + draft-eagle")
        self.assertEqual(resolution_problems(found, stated), [])
        self.assertEqual(resolution_problems(found, {**stated, "kv_bytes_per_token": 96}),
                         ["kv-fp8 + draft-eagle's resolve() states kv_bytes_per_token 128, and the loaded engine 96"])
        # A price (PRICES: sizing an engine before it exists) adds up as kv_bytes_per_token does, and the loaded engine
        # is not held to it: the plan that sized the load is
        priced = {"facts": {**found["facts"], "held_matrix_bytes": 4096}, "by": {**found["by"],
                                                                                "held_matrix_bytes": "projections"}}
        self.assertEqual(resolution_problems(priced, stated), [])
        for answer, refusal in (("{'kv_dtype': 'bf16'}", "attn-fp8: resolve\\(\\) states kv_dtype 'bf16', which "
                                                          "kv-fp8 states as 'fp8'"),
                                ("{'kv_bytes_per_token': 1.5}", "attn-fp8: resolve\\(\\) states kv_bytes_per_token "
                                                                "as bytes")):
            with open(self.root / "attn-fp8" / "plugin.py", "a", encoding="utf-8") as source:
                source.write(f"\n\ndef resolve(context, options, dry):\n    return {answer}\n")
            for name in [name for name in sys.modules if name.startswith("crit_plugin_attn_fp8_")]:
                del sys.modules[name]   # the plugin's module imported again with its new resolve()
            with self.assertRaisesRegex(PluginError, refusal):
                resolve(Registry.discover(self.root), use, order, options, {})

    def test_the_engines_exactness_is_what_it_asks_and_the_lowest_level_its_plugins_keep(self):
        sys.path.insert(0, str(ROOT / "kernels"))   # crit_kernels.exactness, the levels
        from crit_plugins import kernels
        from crit_plugins.assemble import exactness_shortfalls
        self.addCleanup(kernels.use_exactness, None)
        assembly = assemble(FULL, self.registry, {}, facts=["taps:hidden"])
        # Nothing asked and nothing stated: attn-fp8 and kv-fp8 compute the rows' numbers (their slots are not in
        # COMPUTES_NO_ROWS), so each phase they leave out is unstated and the engine relaxed; draft-eagle's drafter
        # slot computes none of them and states nothing
        self.assertEqual(assembly.exactness(), {"asked": None, "unstated": {"kv-fp8": ["decode", "prompt"],
                                                                            "attn-fp8": ["decode", "prompt"]},
                                                "setting": "relaxed"})
        self.assertEqual(exactness_shortfalls(None), [])
        self.assertEqual(exactness_shortfalls(assembly.exactness()), [])   # nothing asked, nothing short
        kernels.use_exactness("strict")   # strict refuses every unstated phase, the plugin named
        self.assertEqual(exactness_shortfalls(assembly.exactness()), [
            "kv-fp8 states no level for its decode rows (its exactness() leaves the phase out), where the "
            "configuration's exactness asks row-exact",
            "kv-fp8 states no level for its prompt rows (its exactness() leaves the phase out), where the "
            "configuration's exactness asks exact",
            "attn-fp8 states no level for its decode rows (its exactness() leaves the phase out), where the "
            "configuration's exactness asks row-exact",
            "attn-fp8 states no level for its prompt rows (its exactness() leaves the phase out), where the "
            "configuration's exactness asks exact"])
        kernels.use_exactness({"decode": "repeatable", "prompt": "exact"})   # relaxed's floor takes any rows
        self.assertEqual([line.split(" states")[0] + " " + line.split("for its ")[1].split(" rows")[0]
                          for line in exactness_shortfalls(assembly.exactness())], ["kv-fp8 prompt", "attn-fp8 prompt"])
        kernels.use_exactness(None)
        # kv-fp8 states its decode rows and None for its prompt rows (its pages hold them as written); attn-fp8 both
        assembly.instances["kv-fp8"].exactness = lambda: {"decode": "declared", "prompt": None}
        assembly.instances["attn-fp8"].exactness = lambda: {"decode": "exact", "prompt": "repeatable"}
        assembly.instances["draft-eagle"].exactness = lambda: None   # computes no rows of the target
        plugins = {"kv-fp8": {"decode": "declared", "prompt": None},
                   "attn-fp8": {"decode": "exact", "prompt": "repeatable"}}
        self.assertEqual(assembly.exactness(), {"asked": None, "decode": "exact", "prompt": "repeatable",
                                                "plugins": plugins, "setting": "relaxed"})
        self.assertEqual(assembly.facts()["exactness"], assembly.exactness())
        self.assertEqual(exactness_shortfalls(assembly.exactness()), [])   # nothing asked, nothing short
        assembly.instances["attn-fp8"].exactness = lambda: {"decode": "row-exact", "prompt": "exact"}
        self.assertEqual(assembly.exactness()["setting"], "strict")   # every phase stated at strict's levels
        assembly.instances["kv-fp8"].exactness = lambda: {"decode": "declared"}   # its prompt rows left out
        self.assertEqual(assembly.exactness()["unstated"], {"kv-fp8": ["prompt"]})
        self.assertEqual(assembly.exactness()["setting"], "relaxed")
        assembly.instances["attn-fp8"].exactness = lambda: {"decode": "exact", "prompt": "repeatable"}
        assembly.instances["kv-fp8"].exactness = lambda: {"decode": "declared", "prompt": None}
        # The levels asked: a decode row's exact is row-exact, which attn-fp8's exact keeps; its prompt rows fall short.
        self.assertEqual(kernels.use_exactness("exact"), {"decode": "row-exact", "prompt": "exact"})
        self.assertEqual((kernels.asks("decode"), kernels.asks("prompt")), ("row-exact", "exact"))
        report = assembly.exactness()
        self.assertEqual(report["asked"], {"decode": "row-exact", "prompt": "exact"})
        self.assertEqual(exactness_shortfalls(report),
                         ["attn-fp8 keeps its prompt rows repeatable where the configuration's exactness asks exact"])
        kernels.use_exactness({"decode": "declared", "prompt": "repeatable"})
        self.assertEqual(exactness_shortfalls(assembly.exactness()),
                         ["attn-fp8 keeps its decode rows exact where the configuration's exactness asks declared"])
        kernels.use_exactness({"decode": "row-exact", "prompt": "repeatable"})
        self.assertEqual(exactness_shortfalls(assembly.exactness()), [])
        # What a plugin may run in a phase: the level asked or a higher one; anything where nothing is asked.
        self.assertTrue(kernels.allows("decode", "exact") and kernels.allows("prompt", "repeatable"))
        self.assertFalse(kernels.allows("decode", "repeatable"))
        kernels.use_exactness("strict")
        self.assertEqual(kernels.exactness(), {"decode": "row-exact", "prompt": "exact"})
        self.assertFalse(kernels.allows("prompt", "row-exact"))
        kernels.use_exactness(None)
        self.assertIsNone(kernels.exactness())
        self.assertIsNone(kernels.asks("prompt"))
        self.assertTrue(kernels.allows("prompt", "repeatable"))
        with self.assertRaisesRegex(ValueError, "decode or the prompt phase"):
            kernels.asks("verify")
        with self.assertRaisesRegex(ValueError, "not one of"):
            kernels.use_exactness("bitwise")
        assembly.instances["attn-fp8"].exactness = lambda: {"prompt": "bitwise"}
        with self.assertRaisesRegex(PluginError, "attn-fp8: exactness\\(\\) states prompt: bitwise"):
            assembly.exactness()

    def test_memory_over_the_budget_is_refused_before_any_plugin_is_created(self):
        context = {}
        selection = {"use": {"attention": "attn-plain", "kv_cache": "kv-bf16"}}
        with self.assertRaisesRegex(PluginError, "need 2.00 GiB of device memory, the budget is 1.50 GiB \\(kv-bf16 "
                                                 "2.00 GiB\\)"):
            assemble(selection, self.registry, context, budget={"device": 3 << 29})
        self.assertNotIn("created", context)
        assemble(selection, self.registry, context, budget={"device": 2 << 30})

    def test_a_failed_creation_closes_the_plugins_already_created(self):
        closed = []
        selection = {"use": {"attention": "attn-plain", "kv_cache": "kv-fp8"},
                     "options": {"attn-plain": {"fail_create": True}}}
        from crit_plugins.assemble import load_module
        module = load_module(self.registry["kv-fp8"])
        original = module.Plugin.close
        module.Plugin.close = lambda plugin: closed.append("kv-fp8")
        self.addCleanup(setattr, module.Plugin, "close", original)
        with self.assertRaisesRegex(RuntimeError, "attn-plain failed to create"):
            assemble(selection, self.registry, {})
        self.assertEqual(closed, ["kv-fp8"])

    def test_code_a_plugin_imports_belongs_to_that_plugins_folder(self):
        from crit_plugins.assemble import load_module
        from crit_plugins.kernels import plugin_folder
        module = load_module(self.registry["kv-fp8"])
        top = module.__name__.split(".")[0]
        folder = self.registry["kv-fp8"]["folder"]
        self.assertEqual(plugin_folder(module.__name__, "own"), folder)
        self.assertEqual(plugin_folder(f"{top}.lent.native", "own"), folder)   # a source's module under the plugin
        self.assertEqual(plugin_folder("native", "own"), "own")                 # imported on its own

    def test_close_runs_every_plugins_close_and_raises_the_first_error(self):
        assembly = assemble({"use": {"attention": "attn-plain", "kv_cache": "kv-fp8"},
                             "options": {"attn-plain": {"fail_close": True}}}, self.registry, {})
        with self.assertRaisesRegex(RuntimeError, "attn-plain failed to close"):
            assembly.close()
        self.assertEqual(assembly.instances, {})


# A whole engine's plugins: a model whose architecture uses a recurrence and provides a draft head, and a plugin in
# every slot an engine fills, with host references and a plugin for another device beside them.
ENGINE = {
    "model-x": {"fills": ["model"], "needs": [["model_type:x", "model_type:x_text"]], "requires": ["recurrence"],
                "provides": ["draft:head"], "devices": ["cuda"]},
    "place": {"fills": ["placement"], "devices": ["host"]},
    "proj": {"fills": ["projections"], "devices": ["cuda"], "defines": library_defines()},
    "attn": {"fills": ["attention"], "devices": ["cuda", "rocm"]},
    "attn-rocm": {"fills": ["attention"], "devices": ["rocm"]},
    "kv": {"fills": ["kv_cache"], "devices": ["cuda"]},
    "samp": {"fills": ["sampler"], "devices": ["cuda"]},
    "rec": {"fills": ["recurrence"], "devices": ["cuda"]},
    "rec-reference": {"fills": ["recurrence"]},
    "draft": {"fills": ["drafter"], "needs": ["draft:head"], "devices": ["host"]},
}
WHOLE = {"use": {"model": "model-x", "placement": "place", "projections": "proj", "attention": "attn",
                 "kv_cache": "kv", "sampler": "samp", "recurrence": "rec", "drafter": "draft"}}


class EngineSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = write_plugins(Path(temp.name) / "plugins", ENGINE)
        self.registry = Registry.discover(self.root)

    def selection(self, **use):
        return {"use": {**WHOLE["use"], **use}}

    def test_the_model_is_created_last_after_every_slot_its_step_calls(self):
        # The drafter needs the model's draft head, a fact of the engine's: it orders nothing.
        use, order, _ = check(WHOLE, self.registry, facts=["model_type:x"], device="cuda")
        self.assertEqual(order[-1], "model-x")
        self.assertEqual(sorted(order[:-1]), sorted(set(WHOLE["use"].values()) - {"model-x"}))
        self.assertEqual(order[0], use["placement"])   # before the plugins that plan their own tensors with it
        context = {}
        assembly = assemble(WHOLE, self.registry, context, facts=["model_type:x_text"], device="cuda")
        self.addCleanup(assembly.close)
        self.assertEqual(context["created"][-1], "model-x")

    def test_a_need_that_comes_with_a_fact_holds_only_where_the_fact_does(self):
        # A plugin that decodes a stored format only with a device feature: needs_when.
        root = write_plugins(self.root.parent / "when", {**ENGINE, "proj": {**ENGINE["proj"],
                                                                           "needs_when": {"stored:nvfp4": ["cuda:fp4"]}}})
        registry = Registry.discover(root)
        self.assertEqual(registry["proj"]["needs_when"], {"stored:nvfp4": [["cuda:fp4"]]})
        check(WHOLE, registry, facts=["model_type:x"], device="cuda")
        with self.assertRaisesRegex(PluginError, "proj needs cuda:fp4 where the engine provides stored:nvfp4"):
            check(WHOLE, registry, facts=["model_type:x", "stored:nvfp4"], device="cuda")
        check(WHOLE, registry, facts=["model_type:x", "stored:nvfp4", "cuda:fp4"], device="cuda")
        from crit_plugins.assemble import fit, fitting
        self.assertEqual(fit(registry["proj"], ["stored:nvfp4"], "cuda", registry), ["needs cuda:fp4"])
        self.assertEqual(fit(registry["attn-rocm"], [], "cuda", registry), ["runs on rocm"])
        self.assertEqual(fit(registry["rec-reference"], [], "cuda", registry)[0][:16], "a host reference")
        # The drafter's draft head is the model plugin's: another plugin of the library provides it, so it fits.
        self.assertEqual(fit(registry["draft"], [], "cuda", registry), [])
        found = fitting(registry, ["model_type:x"], "cuda")
        self.assertEqual(found["attention"], [("attn", []), ("attn-rocm", ["runs on rocm"])])
        self.assertEqual(found["embeddings"], [])

    def test_a_slot_required_with_a_fact_is_required_only_where_the_fact_holds(self):
        # A model plugin of several architectures calls the recurrence slot only for the hybrid one: requires_when.
        model = {k: v for k, v in ENGINE["model-x"].items() if k != "requires"}
        root = write_plugins(self.root.parent / "requires-when", {
            **ENGINE, "model-x": {**model, "requires_when": {"model_type:x_text": ["recurrence"]}}})
        registry = Registry.discover(root)
        self.assertEqual(registry["model-x"]["requires_when"], {"model_type:x_text": ["recurrence"]})
        bare = {"use": {k: v for k, v in WHOLE["use"].items() if k != "recurrence"}}
        check(bare, registry, facts=["model_type:x"], device="cuda")
        with self.assertRaisesRegex(PluginError, "model-x requires recurrence where the engine provides "
                                                 "model_type:x_text, which the selection leaves empty"):
            check(bare, registry, facts=["model_type:x_text"], device="cuda")
        check(WHOLE, registry, facts=["model_type:x_text"], device="cuda")
        # An ablation of an engine of the plain architecture: the engine's facts are the checkpoint's model_type
        # among the need's alternatives, not every alternative, which would require the slot it leaves empty.
        from crit_plugins.ablation import engine_facts, variants
        self.assertEqual(engine_facts(bare, registry), ["model_type:x", "model_type:x_text"])
        self.assertEqual(engine_facts(bare, registry, known=["model_type:x", "architecture:X"]), ["model_type:x"])
        self.assertNotIn("error", variants(bare, registry, known=["model_type:x"])[0])
        self.assertIn("requires recurrence", variants(bare, registry)[0]["error"])
        with self.assertRaisesRegex(PluginError, "requires names the other slots"):
            write_plugins(self.root.parent / "own-slot", {
                **ENGINE, "model-x": {**model, "requires_when": {"model_type:x": ["model"]}}})
            Registry.discover(self.root.parent / "own-slot")

    def test_a_plugin_on_a_device_speaks_its_slots_device_form(self):
        # A host form on a device is an oracle no engine serves: assembling on cuda refuses it as it is created.
        root = write_plugins(self.root.parent / "host-only", {**ENGINE, "proj": {**ENGINE["proj"], "device_form": False}})
        context = {}
        with self.assertRaisesRegex(PluginError, "proj in projections lacks load, matmul of the projections device "
                                                 "form: an engine on cuda serves only plugins that compute there"):
            assemble(WHOLE, Registry.discover(root), context, facts=["model_type:x"], device="cuda")
        self.assertNotIn("model-x", context["created"])

    def test_the_model_runs_only_on_the_architecture_it_names(self):
        with self.assertRaisesRegex(PluginError, "model-x needs model_type:x or model_type:x_text"):
            check(WHOLE, self.registry, facts=["model_type:llama"], device="cuda")

    def test_an_engine_fills_every_required_slot(self):
        for slot in ("placement", "projections", "attention", "kv_cache", "sampler"):
            with self.subTest(slot=slot), self.assertRaisesRegex(PluginError, f"leaves {slot} empty"):
                check(self.selection(**{slot: None}), self.registry, facts=["model_type:x"], device="cuda")
        selection = {"use": {k: v for k, v in WHOLE["use"].items() if k not in ("model", "drafter")}}
        with self.assertRaisesRegex(PluginError, "an engine fills model, placement, .*leaves model empty"):
            check(selection, self.registry, device="cuda")

    def test_a_plugin_requires_the_slots_its_step_calls(self):
        with self.assertRaisesRegex(PluginError, "model-x requires recurrence, which the selection leaves empty"):
            check(self.selection(recurrence=None), self.registry, facts=["model_type:x"], device="cuda")
        # Also in a part of an engine: the requirement is the plugin's own.
        with self.assertRaisesRegex(PluginError, "model-x requires recurrence"):
            check({"use": {"model": "model-x"}}, self.registry, facts=["model_type:x"])

    def test_an_engine_serves_no_host_reference_and_no_plugin_of_another_device(self):
        with self.assertRaisesRegex(PluginError, "rec-reference is a host reference, the oracle device plugins are "
                                                 "tested against: serve a plugin that runs on cuda in recurrence"):
            check(self.selection(recurrence="rec-reference"), self.registry, facts=["model_type:x"], device="cuda")
        with self.assertRaisesRegex(PluginError, "attn-rocm runs on rocm, not on cuda"):
            check(self.selection(attention="attn-rocm"), self.registry, facts=["model_type:x"], device="cuda")
        # A policy plugin runs on the host beside any device; a part of an engine may hold host references.
        check(self.selection(attention="attn-rocm", projections="proj"), self.registry, facts=["model_type:x"])
        check({"use": {"recurrence": "rec-reference"}}, self.registry)

    def test_a_model_or_device_manifest_that_breaks_the_rules_is_refused(self):
        cases = [
            ("model-x", {"fills": ["model", "attention"]}, "a model plugin fills only model"),
            ("model-x", {"requires": ["model"]}, "requires names the other slots the plugin calls, not its own"),
            ("attn", {"devices": ["tpu"]}, "devices holds tpu"),
            ("attn", {"devices": ["host"]}, "attention computes on the device the engine serves on"),
            ("attn", {"tool_format": "plugin.py:FORMAT"}, "tool_format is a model plugin's"),
            ("model-x", {"tool_format": "calls"}, "tool_format is FILE.py:NAME"),
            ("model-x", {"tool_format": "missing.py:FORMAT"}, "tool_format names missing.py, which is no file"),
            ("attn", {"reasoning_format": "plugin.py:THINKING"}, "reasoning_format is a model plugin's"),
            ("model-x", {"reasoning_format": "x.py"}, "reasoning_format is FILE.py:NAME"),
        ]
        for plugin_id, changes, message in cases:
            with self.subTest(message=message):
                path = self.root / plugin_id / "plugin.json"
                saved = path.read_text(encoding="utf-8")
                self.addCleanup(path.write_text, saved, encoding="utf-8")
                path.write_text(json.dumps({**json.loads(saved), **changes}), encoding="utf-8")
                with self.assertRaisesRegex(PluginError, message):
                    Registry.discover(self.root)
                path.write_text(saved, encoding="utf-8")

    def test_core_runs_a_model_that_batches(self):
        class Model:
            def __init__(self, **info):
                self._info = info

            def info(self):
                return self._info

        for name in ("open", "step", "commit", "retire", "score"):
            setattr(Model, name, lambda self, *args: None)
        self.assertEqual(model_problems(Model(vocabulary=32, context=64, max_concurrency=4)), [])
        self.assertEqual(model_problems(Model(vocabulary=32, context=64, max_concurrency=1)),
                         ["info() declares max_concurrency 1: every engine batches, so its step runs at least 2 rows "
                          "of different requests together"])
        self.assertEqual(model_problems(Model(context=64, max_concurrency=2)), ["info() names no vocabulary"])
        del Model.score
        self.assertEqual(model_problems(Model(vocabulary=32, context=64, max_concurrency=4)),
                         ["it lacks score of the model interface"])


class DeviceFormTests(unittest.TestCase):
    def test_a_gpu_plugin_has_its_slots_device_form_beside_the_host_form(self):
        from crit.plugins import library
        contracts = library().contracts   # the attention slot's device form is its base plugin's definition
        device_missing, DEVICE_INTERFACES = contracts.device_missing, contracts.device

        class Attention:
            def attend(self, sequence, queries, positions, scale=None, pending=False):
                return []

        self.assertEqual(device_missing("attention", Attention()), ["forward"])
        Attention.forward = lambda self, layer, queries, pool, batch, scale=None: queries
        self.assertEqual(device_missing("attention", Attention()), [])
        self.assertEqual(device_missing("placement", object()), [])   # a policy slot has no device form
        for slot in ("projections", "kv_cache", "attention", "recurrence", "sampler"):
            self.assertIn(slot, DEVICE_INTERFACES)

    def test_a_kv_pool_names_what_the_attention_slot_reads(self):
        # softmax-attention reads gather() and value_dim of whatever kv_cache plugin's pool it is given.
        from crit_plugins.device import KV_POOL, pool_missing

        class Pool:
            kv_heads, head_dim = 2, 8

        for name in set(KV_POOL) - {"gather"}:
            setattr(Pool, name, lambda self, *args: None)
        self.assertEqual(pool_missing(Pool()), ["gather", "value_dim"])
        Pool.gather, Pool.value_dim = (lambda self, layer, sequence, count: (None, None)), 8
        self.assertEqual(pool_missing(Pool()), [])

    def test_a_step_batch_packs_rows_of_one_sequence_each(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("a step batch's tensors are torch's")
        from crit_plugins import StepBatch
        from crit_plugins.device import DECODE, PREFILL
        batch = StepBatch.build([("a", 0, 3, PREFILL), ("b", 7, 1, DECODE), ("c", 4, 2, DECODE)], "cpu")
        self.assertEqual((batch.rows, batch.tokens, batch.starts), (3, 6, [0, 3, 4, 6]))
        self.assertEqual(batch.positions, [0, 1, 2, 7, 4, 5])
        self.assertEqual(batch.rows_t.tolist(), [0, 0, 0, 1, 2, 2])
        self.assertEqual(batch.row(2), ("c", 4, 2, 4))
        with self.assertRaisesRegex(ValueError, "one or more tokens"):
            StepBatch.build([("a", 0, 0, PREFILL)], "cpu")

    def test_a_prompt_product_finds_its_job_on_the_device(self):
        import struct
        from crit_plugins.device import JOB_ROWS, prompt_job
        for tokens in (1, 17, JOB_ROWS - 1, JOB_ROWS, 5 * JOB_ROWS):
            self.assertEqual(bytes(prompt_job("cpu", tokens).tolist()), struct.pack("<iii", 0, 0, tokens))
        self.assertEqual(prompt_job("cpu", 17).data_ptr(), prompt_job("cpu", 17).data_ptr())   # a row of one table

    def test_a_rows_phase_is_the_models_never_its_length(self):
        """Each row carries its phase: a one-token prompt chunk is a prompt row, a verify window of any width a decode
        row; a row without a phase, or with another, is refused (no plugin infers it from a length)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("a step batch's tensors are torch's")
        from crit_plugins import StepBatch
        from crit_plugins.device import DECODE, PREFILL, PromptBatch, RoundBatch
        batch = StepBatch.build([("a", 9, 1, PREFILL), ("b", 7, 40, DECODE), ("c", 0, 40, PREFILL),
                                 ("d", 3, 1, DECODE)], "cpu")
        self.assertEqual([batch.prompt_row(r) for r in range(4)], [True, False, True, False])
        self.assertEqual(batch.prompts, {0, 2})
        with self.assertRaisesRegex(ValueError, "phase"):
            StepBatch.build([("a", 0, 3)], "cpu")
        with self.assertRaisesRegex(ValueError, "phase"):
            StepBatch.build([("a", 0, 3, "prompt")], "cpu")
        round_ = RoundBatch(2, 3, "cpu").fill(2, 3, torch.zeros(2, dtype=torch.int64),
                                               torch.zeros(2, 4, dtype=torch.int64))
        self.assertEqual(([round_.prompt_row(r) for r in range(2)], round_.prompts), ([False, False], frozenset()))
        chunk = PromptBatch(16, "cpu")
        chunk.fill(16, "a", 0, [5])
        self.assertEqual((chunk.prompt_row(0), chunk.prompts), (True, {0}))

    def test_a_steps_calls_follow_its_rows_phases(self):
        """row_groups: a prompt chunk alone however short, decode tokens (decode rows, verify windows of any width, a
        round's columns) in runs, whole or of at most the rows asked for."""
        try:
            import torch
        except ImportError:
            self.skipTest("a step batch's tensors are torch's")
        from crit_plugins import StepBatch
        from crit_plugins.device import DECODE, PREFILL, RoundBatch, row_groups
        batch = StepBatch.build([("a", 9, 1, DECODE), ("b", 0, 12, DECODE), ("c", 4, 1, PREFILL), ("d", 0, 3, DECODE),
                                 ("e", 0, 40, PREFILL)], "cpu")
        self.assertEqual(row_groups(batch), [(0, 13, False), (13, 14, True), (14, 17, False), (17, 57, True)])
        self.assertEqual(row_groups(batch, 8), [(0, 8, False), (8, 13, False), (13, 14, True), (14, 17, False),
                                                (17, 57, True)])
        round_ = RoundBatch(3, 3, "cpu").fill(3, 3, torch.zeros(3, dtype=torch.int64), torch.zeros(3, 4, dtype=torch.int64))
        self.assertEqual((row_groups(round_), row_groups(round_, 8)), ([(0, 12, False)], [(0, 8, False), (8, 12, False)]))

    def test_the_routing_conformance_harness_fails_a_plugin_that_routes_by_length(self):
        """assertRoutesByPhase over its phase x length grid: a route by the phase passes, one by a row's length (a
        short prompt chunk read as a decode row) or by the rows beside it fails."""
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("a step batch's tensors are torch's")
        from crit_plugins.testing import PluginTestCase, routing_grid

        class Case(PluginTestCase):
            def plugin_id(self):
                return "a plugin"

            def runTest(self):
                pass
        case = Case()

        def route(choose):
            def run(batch):
                return [choose(batch, r) for r in range(batch.rows) for _ in range(batch.row(r)[2])]
            return run
        found = case.assertRoutesByPhase(route(lambda b, r: "prompt" if b.prompt_row(r) else "decode"))
        self.assertEqual({phase: list(paths) for phase, paths in found.items()},
                         {"prefill": [("prompt",)], "decode": [("decode",)]})
        with self.assertRaisesRegex(AssertionError, "prefill rows take other paths at other lengths"):
            case.assertRoutesByPhase(route(lambda b, r: "prompt" if b.row(r)[2] > 16 else "decode"))
        with self.assertRaisesRegex(AssertionError, "follows the rows beside it"):
            case.assertRoutesByPhase(route(lambda b, r: "decode" if not b.prompt_row(r) else
                                           "prompt" if b.rows == 1 else "prompt beside others"))
        case.assertRoutesByPhase(route(lambda b, r: f"chunk of {b.row(r)[2]}" if b.prompt_row(r) else "decode"),
                                 vary=("prefill",))
        self.assertTrue(any(phase == "prefill" and count == 1 for _, rows in routing_grid()
                            for _, _, count, phase in rows), "the grid holds a one-token prompt chunk")


PASSING = '''from crit_plugins.testing import PluginTestCase


class FusedTests(PluginTestCase):
    def test_it_equals_its_reference(self):
        fused, reference = self.assemble(), self.reference()
        for x in (0.5, 1.0, 3.0):
            self.assertClose(fused["attention"].value(x), reference["attention"].value(x))
'''
FAILING = '''from crit_plugins.testing import PluginTestCase


class PlainTests(PluginTestCase):
    def test_bias(self):
        attention = self.assemble({"kv_cache": "kv-bf16"}, {"bias": 0.5})["attention"]
        self.assertClose(attention.value(1.0), 2.0)
'''


class PluginTestRunnerTests(unittest.TestCase):
    def test_each_plugin_runs_its_own_tests_and_one_without_tests_fails(self):
        with tempfile.TemporaryDirectory() as temp:
            root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                          ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain", "kv-bf16")},
                                 tests={"attn-kv-fused": {"test_fused.py": PASSING},
                                        "attn-plain": {"test_plain.py": FAILING}})
            lines = []
            items = {i["name"]: i for i in run_tests(root, log=lines.append, jobs=1)}
        self.assertEqual(items["attn-kv-fused"]["state"], "passed", items["attn-kv-fused"])
        # The log names each failed test and its error, not only the output's last line.
        failed = [line.strip() for line in lines if line.strip().startswith(("FAIL ", "ERROR "))]
        self.assertEqual(len(failed), 1, lines)
        self.assertRegex(failed[0], r"^FAIL test_\w+ \(.+\): AssertionError: .*2\.5 differs from 2\.0")
        self.assertEqual(items["attn-kv-fused"]["detail"], "1 tests")
        self.assertEqual(items["attn-plain"]["state"], "failed")
        self.assertIn("2.5 differs from 2.0", items["attn-plain"]["detail"])
        self.assertEqual(items["kv-fp8"]["state"], "failed")
        self.assertIn("no tests", items["kv-fp8"]["detail"])

    def test_plugins_are_tested_at_once_and_reported_in_the_registrys_order(self):
        slow = '''import time
import unittest


class SlowTests(unittest.TestCase):
    def test_takes_a_while(self):
        time.sleep(1.5)
'''
        with tempfile.TemporaryDirectory() as temp:
            root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                          ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain", "kv-bf16")},
                                 tests={"attn-kv-fused": {"test_fused.py": slow},
                                        "attn-plain": {"test_plain.py": slow}})
            lines, started = [], time.perf_counter()
            items = run_tests(root, only={"attn-kv-fused", "attn-plain"}, log=lines.append, jobs=2)
            took = time.perf_counter() - started
            order = [m["id"] for m in Registry.discover(root) if m["id"] in {"attn-kv-fused", "attn-plain"}]
        self.assertEqual([i["name"] for i in items], order)
        self.assertEqual([line.split()[1] for line in lines], order)   # logged in that order too
        # each plugin's own process sleeps 1.5 s: at once, not one after the other
        self.assertLess(took, sum(i["seconds"] for i in items) - 0.5, items)

    def test_a_failure_beside_other_test_processes_runs_again_alone_and_keeps_both_outcomes(self):
        # attn-plain's test fails while attn-kv-fused's process holds a shared resource (a file standing for the
        # device both use) and passes alone; FAILING fails alone too.
        holds = '''import os
import time
import unittest
from pathlib import Path


class HoldsTests(unittest.TestCase):
    def test_holds_the_device(self):
        busy = Path(os.environ["CRIT_TEST_SHARED"]) / "busy"
        busy.write_text("held")
        try:
            time.sleep(1.5)
        finally:
            busy.unlink()
'''
        fragile = '''import os
import time
import unittest
from pathlib import Path


class FragileTests(unittest.TestCase):
    def test_needs_the_device_alone(self):
        time.sleep(0.5)
        self.assertFalse((Path(os.environ["CRIT_TEST_SHARED"]) / "busy").exists(), "another process holds it")
'''
        from unittest.mock import patch
        from crit import plugins as cli
        for second, state in ((fragile, "passed"), (FAILING, "failed")):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as temp:
                root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                              ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain",
                                                               "kv-bf16")},
                                     tests={"attn-kv-fused": {"test_fused.py": holds},
                                            "attn-plain": {"test_plain.py": second}})
                lines = []
                with patch.dict("os.environ", {"CRIT_TEST_SHARED": temp}):
                    items = {i["name"]: i for i in run_tests(root, only={"attn-kv-fused", "attn-plain"},
                                                             log=lines.append, jobs=2)}
                found = items["attn-plain"]
                self.assertEqual(found["state"], state, found)
                self.assertEqual(found["beside"]["processes"], 1)
                self.assertEqual(found["beside"]["state"], "failed")
                self.assertNotIn("beside", items["attn-kv-fused"])
                self.assertTrue(any(line.split()[:2] == ["again", "attn-plain"] for line in lines), lines)
                if state == "passed":
                    self.assertIn("another process holds it", found["beside"]["detail"])
                    self.assertRegex(found["detail"], r"^passed alone after failing beside 1 other test process \(")
                    self.assertTrue(found["detail"].endswith("alone: 1 tests"), found["detail"])
                else:
                    self.assertTrue(found["detail"].startswith("failed alone too, after failing beside 1 other test "
                                                               "process: exit code"), found["detail"])
                    self.assertIn("2.5 differs from 2.0", found["detail"])
                output = io.StringIO()
                with patch.object(cli, "run_tests", lambda *a, **k: list(items.values())), \
                        contextlib.redirect_stdout(output):
                    self.assertEqual(cli.main(["test", str(root)]), 0 if state == "passed" else 1)
                self.assertIn(f"  attn-plain: {state} alone", output.getvalue())

    def test_a_failure_with_no_other_test_process_beside_it_is_not_run_again(self):
        with tempfile.TemporaryDirectory() as temp:
            root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                          ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain", "kv-bf16")},
                                 tests={"attn-plain": {"test_plain.py": FAILING}})
            lines = []
            found = run_tests(root, only={"attn-plain"}, log=lines.append, jobs=4)[0]
        self.assertEqual(found["state"], "failed")
        self.assertNotIn("beside", found)
        self.assertFalse(any(line.split()[:1] == ["again"] for line in lines), lines)

    def test_skipped_tests_are_listed_with_their_reasons(self):
        skipping = PASSING + '''
    def test_against_the_model(self):
        """Needs the step library."""
        self.skipTest("no CRIT_CORE_STEP_LIBRARY")

    def test_on_cuda(self):
        self.skipTest("no CUDA device")
'''
        with tempfile.TemporaryDirectory() as temp:
            root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                          ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain", "kv-bf16")},
                                 tests={"attn-kv-fused": {"test_fused.py": skipping}})
            lines = []
            items = {i["name"]: i for i in run_tests(root, only={"attn-kv-fused"}, log=lines.append)}
            # crit plugins test's summary names each skipped test after the counts.
            from unittest.mock import patch
            from crit import plugins as cli
            output = io.StringIO()
            with patch.object(cli, "run_tests", lambda *a, **k: list(items.values())), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(["test", str(root)]), 0)
        found = items["attn-kv-fused"]
        self.assertEqual((found["state"], found["detail"]), ("passed", "3 tests, 2 skipped"), found)
        self.assertEqual(found["skipped"], [
            {"test": "test_fused.FusedTests.test_against_the_model", "reason": "no CRIT_CORE_STEP_LIBRARY",
             "unchecked": False},
            {"test": "test_fused.FusedTests.test_on_cuda", "reason": "no CUDA device", "unchecked": False}])
        self.assertTrue(any("skipped test_fused.FusedTests.test_on_cuda: no CUDA device" in line for line in lines))
        self.assertIn("1 passed, 0 failed; 2 tests skipped, which these passes do not cover:\n"
                      "  attn-kv-fused: test_fused.FusedTests.test_against_the_model: no CRIT_CORE_STEP_LIBRARY\n",
                      output.getvalue())

    def test_a_skip_that_leaves_the_plugin_unchecked_fails_it_and_the_machines_skip_does_not(self):
        # Core's runtime missing where an engine test gates on it (core_runtime() in setUpClass, as model-template's
        # engines do) and a model plugin's reference comparison skipped (skipUnchecked) check nothing the plugin could
        # have run here: the plugin fails, and no such pass is cached. A skip because no device the plugin runs on is
        # here passes, listed.
        unchecked = PASSING + '''
    def test_scores_against_the_reference(self):
        self.skipUnchecked("the reference model is not installed")


class EngineTests(PluginTestCase):
    @classmethod
    def setUpClass(cls):
        from unittest.mock import patch
        from crit_plugins.testing import core_runtime
        with patch("crit_core.native.step_library", return_value=None):
            core_runtime()

    def test_the_engine_on_cores_runtime(self):
        pass
'''
        machine = PASSING + '''
    def test_on_cuda(self):
        self.skipTest("attn-kv-fused runs on cuda, none of which this machine has")
'''
        from unittest.mock import patch
        from crit import plugins as cli
        from crit_plugins.testing import NO_CORE_RUNTIME
        for name, tests, state in (("unchecked", unchecked, "failed"), ("machine", machine, "passed")):
            with self.subTest(skip=name), tempfile.TemporaryDirectory() as temp:
                root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in ("attn-fp8", "kv-fp8",
                                                                                      "attn-kv-fused", "attn-plain",
                                                                                      "kv-bf16")},
                                     tests={"attn-kv-fused": {"test_fused.py": tests}})
                lines = []
                with patch.dict("os.environ", {"CRIT_PLUGIN_TEST_CACHE": str(Path(temp) / "cache")}):
                    found = run_tests(root, only={"attn-kv-fused"}, log=lines.append, cache=True)[0]
                    again = run_tests(root, only={"attn-kv-fused"}, log=lambda line: None, cache=True)[0]
                self.assertEqual(found["state"], state, found)
                self.assertEqual(again.get("cached", False), state == "passed")
                output = io.StringIO()
                with patch.object(cli, "run_tests", lambda *a, **k: [found]), contextlib.redirect_stdout(output):
                    self.assertEqual(cli.main(["test", str(root)]), 0 if state == "passed" else 1)
                if name == "machine":
                    self.assertEqual(found["detail"], "2 tests, 1 skipped")
                    self.assertEqual(found["skipped"], [{
                        "test": "test_fused.FusedTests.test_on_cuda", "unchecked": False,
                        "reason": "attn-kv-fused runs on cuda, none of which this machine has"}])
                    self.assertNotIn("unchecked", found)
                    self.assertIn("1 passed, 0 failed; 1 tests skipped", output.getvalue())
                    continue
                self.assertEqual([(s["test"], s["reason"]) for s in found["unchecked"]], [
                    ("test_fused.EngineTests.setUpClass", NO_CORE_RUNTIME),
                    ("test_fused.FusedTests.test_scores_against_the_reference",
                     "the reference model is not installed")])
                self.assertEqual(found["detail"], "2 tests, 2 skipped; 2 of them leave its correctness unchecked: "
                                 f"{NO_CORE_RUNTIME} (test_fused.EngineTests.setUpClass); the reference model is not "
                                 "installed (test_fused.FusedTests.test_scores_against_the_reference)")
                self.assertTrue(any("skipped test_fused.FusedTests.test_scores_against_the_reference: the reference "
                                    "model is not installed (unchecked: fails the plugin)" in line for line in lines),
                                lines)
                self.assertIn("0 passed, 1 failed; 2 tests skipped", output.getvalue())


class CoreRuntimeTests(unittest.TestCase):
    def test_a_plugin_test_finds_cores_runtime_as_its_loader_does_and_skips_saying_how_to_build_it(self):
        from unittest.mock import patch
        from crit_plugins.testing import PluginTestCase
        case = PluginTestCase()
        with patch("crit_core.native.step_library", return_value="/built/crit_core_steps.dll"):
            self.assertEqual(case.core_runtime(), "/built/crit_core_steps.dll")
        with patch("crit_core.native.step_library", return_value=None), \
                self.assertRaisesRegex(unittest.SkipTest, "`crit core build` builds it"):
            case.core_runtime()
        # the skip leaves what the test checks unchecked, which crit plugins test fails
        from crit_plugins.testing import UNCHECKED
        with patch("crit_core.native.step_library", return_value=None), \
                self.assertRaisesRegex(unittest.SkipTest, "^" + UNCHECKED):
            case.core_runtime()


class PluginTestCacheTests(unittest.TestCase):
    def test_a_plugin_whose_tests_passed_unchanged_is_reported_cached_and_a_change_runs_them_again(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root = write_plugins(Path(temp) / "plugins", {k: PLUGINS[k] for k in
                                                          ("attn-fp8", "kv-fp8", "attn-kv-fused", "attn-plain", "kv-bf16")},
                                 tests={"attn-kv-fused": {"test_fused.py": PASSING},
                                        "attn-plain": {"test_plain.py": FAILING}})
            with patch.dict("os.environ", {"CRIT_PLUGIN_TEST_CACHE": str(Path(temp) / "cache")}):
                first = {i["name"]: i for i in run_tests(root, only={"attn-kv-fused", "attn-plain"}, cache=True,
                                                         log=lambda line: None)}
                again = {i["name"]: i for i in run_tests(root, only={"attn-kv-fused", "attn-plain"}, cache=True,
                                                         log=lambda line: None)}
                self.assertNotIn("cached", first["attn-kv-fused"])
                self.assertTrue(again["attn-kv-fused"]["cached"])
                self.assertEqual(again["attn-kv-fused"]["detail"], "1 tests")
                # A failure is never cached, and a changed file runs the tests again.
                self.assertEqual(again["attn-plain"]["state"], "failed")
                folder = Path(temp) / "plugins" / "attn-kv-fused"
                (folder / "notes.txt").write_text("changed", encoding="utf-8")
                changed = {i["name"]: i for i in run_tests(root, only={"attn-kv-fused"}, cache=True,
                                                           log=lambda line: None)}
                self.assertNotIn("cached", changed["attn-kv-fused"])


class AblationTests(PluginFixture, unittest.TestCase):
    def test_a_paired_change_stands_out_from_its_rounds_spread(self):
        from crit_plugins.ablation import NOISE, PAIRED_NOISE, _verdict
        # The same engine served twice: four rounds that happen to fall on one side, scattered by more than their
        # median (a loaded host's prefill), are no change.
        same = [0.0023, 0.0118, 0.0055, 0.0119]
        self.assertEqual(_verdict({"prefill_tps": (0.0087, min(same), max(same), same)}, PAIRED_NOISE), "neutral")
        # A 1% slower round in every round, the rounds close together: a change.
        slower = [-0.0105, -0.0094, -0.0112, -0.0099]
        self.assertEqual(_verdict({"decode_tps": (-0.0102, min(slower), max(slower), slower)}, PAIRED_NOISE), "slows")
        # A single pass has no spread: its change against the noise alone.
        self.assertEqual(_verdict({"decode_tps": (0.05, 0.05, 0.05, None)}, NOISE), "pays")

    def test_variants_switch_each_plugin_off_and_on_alone(self):
        self.assertEqual(toggles(FULL), ["attn-fp8", "kv-fp8", "draft-eagle"])
        found = {v["name"]: v for v in variants(FULL, self.registry, facts=["taps:hidden"])}
        self.assertEqual(list(found), ["full", "base", "without:attn-fp8", "without:kv-fp8", "without:draft-eagle",
                                       "only:attn-fp8", "only:kv-fp8", "only:draft-eagle"])
        self.assertEqual(found["base"]["plugins"]["use"], {"attention": "attn-plain", "kv_cache": "kv-bf16",
                                                            "drafter": None})
        self.assertEqual(found["without:draft-eagle"]["plugins"]["use"]["drafter"], None)
        # A variant without a plugin leaves out its options, so the engine's own assembly takes the variant.
        self.assertNotIn("draft-eagle", found["without:draft-eagle"]["plugins"]["options"])
        self.assertEqual(found["full"]["plugins"]["options"], {"draft-eagle": {"width": 4}})
        for variant in found.values():
            if "error" not in variant:
                check(variant["plugins"], self.registry, facts=["taps:hidden"])
        # attn-fp8 reads FP8 KV: without the FP8 cache, or on its own over the plain cache, it has none.
        self.assertIn("attn-fp8 needs kv:fp8", found["without:kv-fp8"]["error"])
        self.assertIn("attn-fp8 needs kv:fp8", found["only:attn-fp8"]["error"])
        self.assertNotIn("error", found["only:kv-fp8"])
        # crit run ablate names no facts: the engine's own are what the candidate's plugins need and none provides.
        self.assertEqual(engine_facts(FULL, self.registry), ["taps:hidden"])
        inferred = {v["name"]: v.get("error") for v in variants(FULL, self.registry)}
        self.assertEqual(inferred, {name: v.get("error") for name, v in found.items()})
        self.assertIn("draft-eagle needs taps:hidden", variants(FULL, self.registry, facts=[])[0]["error"])
        one = {"use": {"attention": "attn-kv-fused", "kv_cache": "attn-kv-fused"},
               "base": {"attention": "attn-plain", "kv_cache": "kv-bf16"}}
        self.assertEqual([v["name"] for v in variants(one, self.registry)], ["full", "base"])
        self.assertEqual([v["name"] for v in variants(FULL, names={"full", "base"})], ["full", "base"])
        with self.assertRaisesRegex(PluginError, "no variant only:x"):
            variants(FULL, names={"only:x"})

    def test_a_slot_a_plugin_in_use_requires_falls_back_to_its_plugin_and_not_to_nothing(self):
        # The Flash-Next build: a base that did not name every slot the model plugin requires sent those slots to
        # None, and the plugins refused every only: variant. A required slot is as filled as Core's required slots.
        from crit_plugins.assemble import normalize
        self.manifest("kv-fp8", requires=["drafter"])
        self.registry = Registry.discover(self.root)
        partial = {"use": dict(FULL["use"]), "base": {"attention": "attn-plain", "kv_cache": "kv-bf16"},
                   "options": FULL["options"]}
        self.assertIsNone(normalize(partial)["base"]["drafter"])   # no registry: nothing says the slot is required
        self.assertEqual(normalize(partial, self.registry)["base"]["drafter"], "draft-eagle")
        found = {name: v for v in variants(partial, self.registry, facts=["taps:hidden"])
                 for name in [v["name"], *v.get("also", [])]}
        self.assertEqual(found["only:kv-fp8"]["plugins"]["use"]["drafter"], "draft-eagle")
        self.assertNotIn("error", found["only:kv-fp8"])
        self.assertNotIn("without:draft-eagle", found)   # a required slot's plugin is no toggle

    def test_an_option_set_to_a_number_like_text_takes_the_type_the_option_declares(self):
        manifests = [dict(m) for m in self.registry]
        eagle = next(m for m in manifests if m["id"] == "draft-eagle")
        eagle["options"] = {**eagle.get("options", {}),
                            "rows": {"type": "choice", "default": "auto", "choices": ["auto", "0", "64"]},
                            "label": {"type": "str", "default": "x"}}
        registry = Registry(manifests)
        found = option_variants(FULL, ["draft-eagle.rows=0;draft-eagle.label=12;draft-eagle.width=2"], registry,
                                facts=["taps:hidden"])
        self.assertEqual(found[0]["plugins"]["options"]["draft-eagle"], {"width": 2, "rows": "0", "label": "12"})

    def test_an_option_that_approximates_the_model_says_so_and_the_engine_and_ablation_report_it(self):
        from crit_plugins.assemble import approximations
        from crit_plugins.manifest import _option
        spec = {"type": "int", "default": 0, "min": 0, "description": "routes kept",
                "approximates": {"exact": [0], "what": "routes past N are dropped"}}
        self.assertEqual(_option("keep_routes", spec, "plugin.json")["approximates"]["exact"], [0])
        for wrong in ({"exact": [], "what": "x"}, {"exact": [0]}, {"exact": [-1], "what": "x"}, "yes"):
            with self.assertRaises(PluginError):
                _option("keep_routes", dict(spec, approximates=wrong), "plugin.json")
        registry = {"offload": {"options": {"keep_routes": spec}}, "other": {"options": {}}}
        self.assertEqual(approximations(registry, {"offload": {"keep_routes": 0}, "other": {}}), [])
        self.assertEqual(approximations(registry, {"offload": {"keep_routes": 6}}),
                         [{"plugin": "offload", "option": "keep_routes", "value": 6, "exact": [0],
                           "what": "routes past N are dropped"}])

    def test_drafting_is_switched_as_one_unit(self):
        # A variant without the drafter kept the verifier: the selection still drafted with nothing to draft, and
        # Core's load refused it (info() declares speculative False, but the selection drafts).
        drafts = {"use": {"attention": "attn-fp8", "kv_cache": "kv-fp8", "drafter": "draft-eagle",
                          "verifier": "chain"},
                  "base": {"attention": "attn-plain", "kv_cache": "kv-bf16", "drafter": None, "verifier": None},
                  "options": {}}
        found = {v["name"]: v for v in variants(drafts)}
        use = found["without:draft-eagle"]["plugins"]["use"]
        self.assertEqual((use["drafter"], use["verifier"]), (None, None))
        self.assertIn("without:chain", found["without:draft-eagle"]["also"])   # the same plain engine
        only = found["only:draft-eagle"]["plugins"]["use"]
        self.assertEqual((only["drafter"], only["verifier"], only["attention"]), ("draft-eagle", "chain", "attn-plain"))

    def test_an_option_variant_can_set_the_level_the_engine_asks_of_its_rows(self):
        sys.path.insert(0, str(ROOT / "kernels"))   # crit_kernels.exactness, the levels
        found = option_variants(FULL, ["exactness=exact", "exactness.prompt=repeatable;draft-eagle.width=2",
                                       "draft-eagle.width=2"], self.registry, facts=["taps:hidden"])
        self.assertEqual([v.get("exactness") for v in found],
                         [{"decode": "exact", "prompt": "exact"}, {"prompt": "repeatable"}, None])
        self.assertEqual(found[0]["plugins"]["options"], variants(FULL, self.registry, facts=["taps:hidden"], names={"full"})[0]["plugins"]["options"])
        self.assertEqual(found[1]["plugins"]["options"]["draft-eagle"]["width"], 2)
        for wrong in ("exactness=bitwise", "exactness.prompt=fast"):
            with self.assertRaisesRegex(PluginError, "exactness is one of declared, exact, row-exact, repeatable"):
                option_variants(FULL, [wrong], self.registry, facts=["taps:hidden"])
        with self.assertRaisesRegex(PluginError, "PLUGIN.OPTION=VALUE"):   # no phase of that name: read as a plugin's option
            option_variants(FULL, ["exactness.verify"], self.registry, facts=["taps:hidden"])

    def test_blame_names_what_each_plugin_adds_costs_and_breaks(self):
        def measured(name, decode, prefill, failed=()):
            return {"name": name, "state": "measured", "kpis": {"decode_tps": decode, "prefill_tps": prefill,
                                                                 "ttft_ms": 1000 / prefill},
                    "smoke": {"failed": list(failed)}}
        report = [measured("full", 150, 900, ["causal"]), measured("base", 100, 1000),
                  measured("without:attn-fp8", 150, 1000), measured("without:kv-fp8", 140, 905, ["causal"]),
                  measured("without:draft-eagle", 101, 899, ["causal"]),
                  measured("only:attn-fp8", 99, 905, ["causal"]), measured("only:kv-fp8", 101, 1001),
                  measured("only:draft-eagle", 149, 1000)]
        rows = {row["plugin"]: row for row in blame(report, FULL)}
        self.assertEqual(rows["attn-fp8"]["verdict"], "breaks")
        self.assertEqual(rows["attn-fp8"]["breaks"], ["causal"])
        self.assertAlmostEqual(rows["attn-fp8"]["in_engine"]["prefill_tps"], -0.1)
        self.assertEqual(rows["draft-eagle"]["verdict"], "pays")
        self.assertAlmostEqual(rows["draft-eagle"]["in_engine"]["decode_tps"], 150 / 101 - 1)
        self.assertAlmostEqual(rows["draft-eagle"]["alone"]["decode_tps"], 0.49)
        self.assertEqual(rows["kv-fp8"]["verdict"], "pays")
        self.assertIn("attn-fp8: breaks; in the engine decode +0.0%, prefill -10.0%", describe(rows["attn-fp8"]))
        self.assertIn("fails causal with it and passes without it", describe(rows["attn-fp8"]))
        # With one toggle, without:ID is the base engine itself.
        one = {"use": {"attention": "attn-fp8"}, "base": {"attention": "attn-plain"}}
        self.assertEqual(variants(one)[1]["also"], ["without:attn-fp8"])
        slow = [measured("full", 90, 1000), {**measured("base", 100, 1000), "also": ["without:attn-fp8"]}]
        (row,) = blame(slow, one)
        self.assertEqual(row["verdict"], "slows")
        self.assertAlmostEqual(row["alone"]["decode_tps"], -0.1)
        # Better on one KPI and worse on another beyond the noise: a trade the plan has to weigh.
        mixed = [measured("full", 150, 800), {**measured("base", 100, 1000), "also": ["without:attn-fp8"]}]
        (row,) = blame(mixed, one)
        self.assertEqual(row["verdict"], "trades")

    def test_a_variant_that_failed_beside_an_engine_as_built_that_failed_too_is_not_blamed(self):
        # crit run ablate serves the engine as built again after a failed variant: where that fails too, the failure
        # was the machine's (infrastructure), and neither an option nor a plugin is blamed for it
        from crit_plugins.ablation import settings
        def measured(name, decode, prefill):
            return {"name": name, "state": "measured", "kpis": {"decode_tps": decode, "prefill_tps": prefill,
                                                                 "ttft_ms": 1000 / prefill}, "smoke": {"failed": []}}
        infrastructure = "the engine as built failed right after it too (RuntimeError: CUDA error: device lost)"
        report = [measured("full", 150, 900),
                  {"name": "set:a.x=1", "state": "failed", "detail": "RuntimeError: device lost",
                   "infrastructure": infrastructure},
                  {"name": "set:b.y=2", "state": "failed", "detail": "ValueError: the option is refused"}]
        rows = {row["plugin"]: row for row in settings(report)}
        self.assertEqual((rows["set:a.x=1"]["verdict"], rows["set:a.x=1"]["detail"]), ("unmeasured", infrastructure))
        self.assertEqual(rows["set:b.y=2"]["verdict"], "breaks")   # the engine as built served after it: its doing
        one = {"use": {"attention": "attn-fp8"}, "base": {"attention": "attn-plain"}}
        (row,) = blame([measured("full", 150, 900), {"name": "base", "state": "failed", "also": ["without:attn-fp8"],
                                                      "infrastructure": infrastructure}], one)
        self.assertEqual(row["verdict"], "unmeasured")

    def test_rounds_are_combined_and_compared_round_by_round(self):
        from crit_plugins.ablation import PAIRED_NOISE, combine

        def rounds(name, decodes):
            rows = [{"name": name, "state": "measured", "load_ms": 10.0 + i,
                     "kpis": {"decode_tps": decode, "prefill_tps": 1000.0, "ttft_ms": 50.0},
                     "cases": {"case-0001": {"decode_tps": decode}}} for i, decode in enumerate(decodes)]
            rows[0]["smoke"] = {"failed": []}
            return combine(rows)
        one = {"use": {"attention": "attn-fp8"}, "base": {"attention": "attn-plain"}}
        # The device drifts by 5% over the rounds; the plugin costs 1% within every round.
        base = rounds("base", [100.0, 103.0, 105.0, 101.0])
        self.assertEqual((base["kpis"]["decode_tps"], base["load_ms"], len(base["rounds"])), (102.0, 11.5, 4))
        self.assertEqual(base["cases"]["case-0001"]["decode_tps"], 102.0)
        full = rounds("full", [99.0, 101.97, 103.95, 99.99])
        (row,) = blame([full, {**base, "also": ["without:attn-fp8"]}], one, PAIRED_NOISE)
        self.assertEqual(row["verdict"], "slows")
        self.assertEqual(len(row["paired"]["in_engine"]["decode_tps"]), 4)
        self.assertAlmostEqual(row["in_engine"]["decode_tps"], -0.01)
        self.assertIn("decode -1.0% (rounds -1.0% to -1.0%)", describe(row))
        # A 1% median whose rounds disagree in sign is no change.
        noisy = rounds("full", [102.0, 102.0, 104.0, 99.0])
        (row,) = blame([noisy, {**base, "also": ["without:attn-fp8"]}], one, PAIRED_NOISE)
        self.assertEqual(row["verdict"], "neutral")
        # A variant that failed in a round is failed, with that round's reason.
        failed = combine([dict(full["rounds"][0], name="full"), {"name": "full", "state": "failed", "detail": "OOM"}])
        self.assertEqual((failed["state"], failed["detail"]), ("failed", "OOM"))

    def test_prefill_is_scored_on_the_long_prompts_where_the_bench_has_any(self):
        # Fourteen short prompts that do not move and two long ones that do: 12% and 8% faster on the prompts Eval
        # scores prefill on, where a mean over all sixteen cases reads 1.2%.
        def variant(name, a, b):
            cases = {f"short-{i}": {"decode_tps": 100.0, "prefill_tps": 1000.0, "ttft_ms": 60.0} for i in range(14)}
            cases.update({"eval:a": {"decode_tps": 100.0, "prefill_tps": a, "ttft_ms": 1000.0},
                          "eval:b": {"decode_tps": 100.0, "prefill_tps": b, "ttft_ms": 1000.0}})
            long = ["eval:a", "eval:b"]
            return {"name": name, "state": "measured", "cases": cases, "prefill_cases": long,
                    "kpis": summary(cases, long), "smoke": {"failed": []}}
        full, faster = variant("full", 10000.0, 10000.0), variant("set:x.y=1", 11200.0, 10800.0)
        self.assertLess(summary(faster["cases"])["prefill_tps"] / summary(full["cases"])["prefill_tps"], 1.013)
        self.assertEqual(summary(full["cases"], ["elsewhere"]), summary(full["cases"]))   # none in the bench: every case
        (row,) = settings([full, faster])
        self.assertEqual(row["verdict"], "pays")
        self.assertAlmostEqual(row["in_engine"]["prefill_tps"], (1.12 * 1.08) ** 0.5 - 1)
        self.assertAlmostEqual(row["prefill_cases"]["in_engine"]["eval:a"], 0.12)
        self.assertIn("prefill +10.0% (eval:a +12.0%, eval:b +8.0%), ttft", describe(row))
        one = {"use": {"attention": "attn-fp8"}, "base": {"attention": "attn-plain"}}
        (row,) = blame([faster | {"name": "full"}, full | {"name": "base", "also": ["without:attn-fp8"]}], one)
        self.assertAlmostEqual(row["prefill_cases"]["in_engine"]["eval:b"], 0.08)

    def test_blame_compares_the_round_time_where_both_variants_draft(self):
        # A Qwen3.8-27B engine's own projections decode 1.9% faster than cuBLASLt's at 3.20 tokens a round against
        # 3.76, which is a round 20% faster.
        def drafting(name, decode, accepted):
            kpis = summary({"case-0001": {"decode_tps": decode, "prefill_tps": 8000.0, "ttft_ms": 62.0,
                                          "accepted_tokens_per_round": accepted}})
            return {"name": name, "state": "measured", "kpis": kpis, "smoke": {"failed": []}}
        full = drafting("full", 154.3, 3.20)
        self.assertAlmostEqual(full["kpis"]["round_ms"], 1000 * 3.20 / 154.3)
        self.assertEqual(full["kpis"]["accepted_tokens_per_round"], 3.20)
        one = {"use": {"attention": "attn-fp8"}, "base": {"attention": "attn-plain"}}
        (row,) = blame([full, {**drafting("base", 151.4, 3.76), "also": ["without:attn-fp8"]}], one)
        self.assertAlmostEqual(row["in_engine"]["decode_tps"], 154.3 / 151.4 - 1)
        self.assertAlmostEqual(row["in_engine"]["round_ms"], (3.76 / 151.4) / (3.20 / 154.3) - 1)
        self.assertEqual(row["verdict"], "pays")
        self.assertIn("decode +1.9%, prefill +0.0%, ttft +0.0%, round +19.8%", describe(row))
        # A drafter against none: its rounds are longer by design, so only the tokens per second count.
        (row,) = blame([full, {**drafting("base", 67.1, 1.01), "also": ["without:attn-fp8"]}], one)
        self.assertNotIn("round_ms", row["in_engine"])
        self.assertEqual(row["verdict"], "pays")
        self.assertIsNone(summary({"case-0001": {"decode_tps": 100.0}})["round_ms"])

    def test_where_both_variants_draft_a_plugin_outside_the_drafter_is_judged_by_its_round_time(self):
        # A Qwen3.8-27B engine's recurrence plugin: decode 11.6% lower at 2.6 tokens a round against 2.9, in rounds
        # 0.3% longer: the tokens the short bench accepted moved, the plugin's own cost did not.
        def drafting(name, decode, accepted):
            kpis = summary({"case-0001": {"decode_tps": decode, "prefill_tps": 6000.0, "ttft_ms": 88.0,
                                          "accepted_tokens_per_round": accepted}})
            return {"name": name, "state": "measured", "kpis": kpis, "smoke": {"failed": []}}
        recurrence = {"use": {"recurrence": "scan-two-pass"}, "base": {"recurrence": "scan-plain"}}
        full, base = drafting("full", 132.6, 2.57), drafting("base", 150.0, 2.9)
        (row,) = blame([full, {**base, "also": ["without:scan-two-pass"]}], recurrence)
        self.assertLess(row["in_engine"]["decode_tps"], -0.1)
        self.assertGreater(row["in_engine"]["round_ms"], -0.01)
        self.assertEqual(row["judged"], ["prefill_tps", "round_ms", "ttft_ms"])
        self.assertEqual(row["verdict"], "neutral")
        # The drafter's own toggle is judged by the tokens per second its drafts give, rounds of any length.
        drafter = {"use": {"drafter": "draft-wide"}, "base": {"drafter": "draft-narrow"}}
        (row,) = blame([full, {**base, "also": ["without:draft-wide"]}], drafter)
        self.assertEqual(row["judged"], ["decode_tps", "prefill_tps", "ttft_ms"])
        self.assertEqual(row["verdict"], "slows")


class CliTests(PluginFixture, unittest.TestCase):
    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = main([str(a) for a in args])
        return code, out.getvalue() + err.getvalue()

    def test_list_check_and_variants(self):
        code, out = self.run_cli("list", self.root)
        self.assertEqual(code, 0)
        self.assertIn("attn-kv-fused", out)
        self.assertIn("fused; reference attn-fp8, kv-fp8", out)
        selection = Path(self.root.parent) / "configuration.json"
        selection.write_text(json.dumps({"plugins": FULL}), encoding="utf-8")
        code, out = self.run_cli("check", self.root, "--selection", selection, "--fact", "taps:hidden")
        self.assertEqual(code, 0, out)
        self.assertIn("created in the order kv-fp8, attn-fp8, draft-eagle", out)
        code, out = self.run_cli("check", self.root, "--selection", selection)
        self.assertEqual(code, 1)
        self.assertIn("draft-eagle needs taps:hidden", out)
        code, out = self.run_cli("variants", self.root, "--selection", selection, "--fact", "taps:hidden")
        self.assertEqual(code, 0, out)
        self.assertIn("without:kv-fp8", out)
        self.assertIn("(refused: attn-fp8 needs kv:fp8", out)
        code, out = self.run_cli("variants", self.root, "--selection", selection)
        self.assertEqual(code, 0, out)
        self.assertNotIn("draft-eagle needs", out)


if __name__ == "__main__":
    unittest.main()
