"""One engine that grows per model (crit.engine): a content-addressed pool of plugin files and a route per model, each
pinning the exact bytes of a plugin package; crit engine add, remove, show and export; and crit serve --engine
serving the route table as its model catalog."""
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "../crit-eval", "kernels", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))
from crit.engine import routes as routing
from crit.engine.cli import (finish as routing_finish, main as engine_main, status as routing_status,
                             upgrade as routing_upgrade)
from crit.engine import improve
from crit.engine.routes import Engine, package_digest, package_files, route_digest
from crit.engine.sources import from_candidate
from crit.records import digest as digest_of, inventory, read_json, write_json
from support.engines import selection
from support.runs import with_plugins
from support.serve import ADAPTER, SCRIPTED, ServeFixture, scripted_serving
from test_run_plans import PlanFixture

CAPABILITIES = ["prefill", "decode", "chat-json-v1", "chat-resident-v1", "chat-sampling-temperature-v1"]
GPU = {"device": "NVIDIA GeForce RTX 5090", "compute_capability": "12.0"}
OTHER = {"device": "NVIDIA GeForce RTX 4090", "compute_capability": "8.9"}


def package(folder, note="", options=None):
    """A plugin package: the toy engine's plugins, the scripted engine crit serve's host runs in these tests, and a
    configuration (`options` set its plugins' options, so two packages can share every plugin but differ)."""
    folder = Path(folder)
    with_plugins(folder)
    (folder / SCRIPTED).write_text(ADAPTER + note, encoding="utf-8")
    (folder / "configuration.json").write_text(json.dumps({"batch": 1, "plugins": selection(options=options)},
                                                          indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return folder


def checkpoint(folder, text):
    folder = Path(folder)
    folder.mkdir(parents=True)
    (folder / "model.fixture").write_text(text, encoding="utf-8")
    return folder


class Fixture(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(routing.remove_tree, self.root)
        self.one = package(self.root / "one")
        self.two = package(self.root / "two", "\n# a second model's engine\n", {"toy-sampler": {}})
        self.model_one = checkpoint(self.root / "models" / "one", "first synthetic model")
        self.model_two = checkpoint(self.root / "models" / "two", "second synthetic model")

    def route(self, model, model_path, kv_tokens=4096):
        rows = inventory(model_path)
        return dict(checkpoint={"model": model, "path": str(model_path), "files": rows},
                    limits={"kv_tokens": kv_tokens, "vram_headroom_bytes": 1 << 30, "ram_headroom_bytes": 1 << 30})

    def grown(self):
        engine = Engine.create(self.root / "engine", "someone/grown", GPU)
        engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one), gpu=GPU)
        engine.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two), gpu=GPU)
        return engine


class RouteTests(Fixture):
    def test_a_one_route_engine_is_its_package(self):
        engine = Engine.create(self.root / "engine", "someone/one")
        route = engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one))
        self.assertEqual(route["digest"], package_digest(self.one), "a package is a one-route engine")
        self.assertEqual(route["files"], package_files(self.one))
        built = engine.materialise("one@BF16")
        self.assertEqual(inventory(built), inventory(self.one))
        self.assertEqual(package_digest(built), route["digest"])
        exported = engine.export("one@BF16", self.root / "exported")
        self.assertEqual(inventory(exported), inventory(self.one), "an exported route is today's package")
        self.assertEqual(engine.materialise("one@BF16"), built, "a materialised route that checks out is kept")
        self.assertEqual(engine.record["default"], "one@BF16")

    def test_a_package_manifest_is_no_part_of_its_route(self):
        write_json(self.one / "manifest.json", {"files": inventory(self.one)})
        self.assertNotIn("manifest.json", [row["path"] for row in package_files(self.one)])

    def test_the_digest_covers_the_configuration_and_every_file(self):
        rows = package_files(self.one)
        configuration = read_json(self.one / "configuration.json")
        base = route_digest(configuration, rows)
        self.assertNotEqual(route_digest({**configuration, "batch": 2}, rows), base)
        changed = [dict(row, sha256="0" * 64) if row["path"] == SCRIPTED else row for row in rows]
        self.assertNotEqual(route_digest(configuration, changed), base)
        self.assertEqual(route_digest(configuration, list(reversed(rows))), base, "independent of the rows' order")

    def test_routes_share_equal_bytes_in_the_pool(self):
        engine = self.grown()
        files = {row["sha256"] for model in engine.route_keys() for row in engine.route(model)["files"]}
        self.assertEqual(len(list((engine.folder / "pool").glob("*/*"))), len(files))
        one, two = (len(engine.route(m)["files"]) for m in ("one@BF16", "two@BF16"))
        self.assertLess(len(files), one + two, "the plugins both routes pin are stored once")
        self.assertEqual(engine.route_keys(), ["one@BF16", "two@BF16"])

    def test_adding_a_model_never_changes_another_route(self):
        engine = Engine.create(self.root / "engine", "someone/grown")
        first = engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one))["digest"]
        engine.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two))
        self.assertEqual(engine.route("one@BF16")["digest"], first)
        with self.assertRaisesRegex(ValueError, "has a route for one@BF16 already.*--replace"):
            engine.add(self.two, "one@BF16", **self.route("one@BF16", self.model_one))
        with self.assertRaisesRegex(ValueError, "no route for three@BF16 to replace"):
            engine.add(self.two, "three@BF16", replace=True)

    def test_a_merge_that_would_change_another_routes_bytes_is_refused_and_undone(self):
        engine = Engine.create(self.root / "engine", "someone/grown")
        engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one))
        real = Engine.digests
        calls = []
        def drifting(this):
            found = real(this)
            calls.append(1)
            return {m: ("0" * 64 if len(calls) > 1 and m == "one@BF16" else d) for m, d in found.items()}
        with patch.object(Engine, "digests", drifting):
            with self.assertRaisesRegex(ValueError, "would change the bytes of one@BF16's route"):
                engine.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two))
        self.assertEqual(engine.route_keys(), ["one@BF16"])
        self.assertFalse((engine.folder / "routes" / "two@BF16").exists())

    def test_a_route_upgrade_records_what_it_replaces(self):
        engine = Engine.create(self.root / "engine", "someone/grown")
        old = engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one))["digest"]
        new = engine.add(self.two, "one@BF16", **self.route("one@BF16", self.model_one), replace=True)
        self.assertEqual(new["replaces"], old)
        self.assertEqual(engine.record["routes"], {"one@BF16": new["digest"]})
        self.assertEqual(len(list((engine.folder / "pool").glob("*/*"))), len({row["sha256"] for row in new["files"]}),
                         "the bytes only the old route pinned are gone")

    def test_removing_a_route_deletes_only_what_no_other_route_pins(self):
        engine = self.grown()
        kept = {row["sha256"] for row in engine.route("one@BF16")["files"]}
        engine.materialise("two@BF16")
        removed = engine.remove("two@BF16")
        self.assertEqual((removed["removed"], removed["default"]), ("two@BF16", "one@BF16"))
        self.assertGreater(removed["files_deleted"], 0)
        self.assertEqual({p.name for p in (engine.folder / "pool").glob("*/*")}, kept)
        self.assertEqual([p.name for p in (engine.folder / ".routes").glob("*")], [])
        self.assertFalse((engine.folder / "routes" / "two@BF16").exists())
        self.assertEqual(inventory(engine.materialise("one@BF16")), inventory(self.one))
        removed = engine.remove("one@BF16")
        self.assertEqual((removed["default"], list((engine.folder / "pool").glob("*/*"))), (None, []))
        with self.assertRaisesRegex(ValueError, "no route for one@BF16"):
            engine.remove("one@BF16")

    def test_damaged_bytes_are_refused(self):
        engine = self.grown()
        row = next(r for r in engine.route("two@BF16")["files"] if r["path"] == SCRIPTED)
        blob = engine.blob(row["sha256"])
        os.chmod(blob, 0o644)
        blob.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differ from the bytes it pins: the engine is damaged"):
            engine.materialise("two@BF16")
        os.chmod(blob, 0o644)   # materialise made the pool file read-only again, which Windows will not delete
        blob.unlink()
        with self.assertRaisesRegex(ValueError, "pins files the pool lacks"):
            engine.route("two@BF16")
        record = read_json(engine.folder / "engine.json")
        write_json(engine.folder / "engine.json", {**record, "routes": {**record["routes"], "one@BF16": "1" * 64}})
        with self.assertRaisesRegex(ValueError, "not the one engine.json pins"):
            engine.route("one@BF16")

    def test_a_route_measured_on_another_gpu_is_that_gpus_version_of_it(self):
        engine = Engine.create(self.root / "engine", "someone/grown", GPU)
        engine.add(self.one, "one@BF16", gpu={"device": None, "compute_capability": "12.0"})
        self.assertEqual(engine.gpu, GPU)
        ported = engine.add(self.one, "one@BF16", gpu=OTHER)
        self.assertEqual(ported["route"], "one@BF16#rtx-4090")
        self.assertEqual(engine.route_keys(), ["one@BF16", "one@BF16#rtx-4090"])
        self.assertEqual(engine.routes_of("one@BF16"), ["one@BF16"], "a port is no other route of the model")
        self.assertEqual(engine.resolve("one@BF16", OTHER), "one@BF16#rtx-4090")
        self.assertEqual(engine.resolve("one@BF16", GPU), "one@BF16")
        with self.assertRaisesRegex(ValueError, "not for NVIDIA GeForce RTX 3090.*crit engine port"):
            engine.resolve("one@BF16", {"device": "NVIDIA GeForce RTX 3090", "compute_capability": "8.6"})

    def test_a_route_names_what_lies_in_its_store_by_a_store_folder(self):
        # No record in a store names an absolute path (docs/SERVING.md): a checkpoint in the store's models/ and the
        # engine a run built onto are named relative to the store, so the store still serves once moved.
        store = self.root / "store"
        model = checkpoint(store / "models" / "someone--one@main", "first synthetic model")
        engine = Engine.create(store / "someone" / "grown", "someone/grown", GPU)
        onto = store / "someone" / "other"
        route = engine.add(self.one, "one@BF16", **self.route("one@BF16", model), gpu=GPU,
                           origin={"kind": "candidate", "derived_from": {"onto_engine": str(onto)}})
        self.assertEqual(route["checkpoint"]["folder"], "models/someone--one@main")
        self.assertNotIn("path", route["checkpoint"])
        self.assertEqual(route["origin"]["derived_from"]["onto_engine"], "someone/other")
        outside = engine.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two), gpu=GPU)
        self.assertEqual(outside["checkpoint"]["path"], str(self.model_two), "a checkpoint outside the store keeps "
                         "its path: it does not move with the store")
        moved = self.root / "moved"
        store.rename(moved)
        self.assertEqual(Engine(moved / "someone" / "grown").serving("one@BF16")["model_path"],
                         str(moved / "models" / "someone--one@main"))

    def test_a_folder_that_is_no_package_or_engine_is_refused(self):
        with self.assertRaisesRegex(ValueError, "no plugin package"):
            package_files(self.model_one)
        with self.assertRaisesRegex(ValueError, "plugin package: crit engine add"):
            Engine(self.one)
        with self.assertRaisesRegex(ValueError, "not empty"):
            Engine.create(self.one, "x")
        with self.assertRaisesRegex(ValueError, "named by its model"):
            Engine.create(self.root / "engine", "x").add(self.one, "../one")


class CommandTests(Fixture):
    def run_command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["--store", str(self.root / "store"), "--project", str(self.root), *argv])
        return code, (json.loads(out.getvalue()) if out.getvalue() else None), err.getvalue()

    def test_add_show_export_remove_and_list(self):
        code, added, err = self.run_command("add", "someone/grown", "--package", str(self.one), "--model",
                                            str(self.model_one), "--context", "4096", "--as", "one@BF16")
        self.assertEqual(code, 0, err)
        self.assertEqual((added["engine"], added["routes"], added["default"]), ("someone/grown", ["one@BF16"], "one@BF16"))
        self.assertEqual(Path(added["folder"]), self.root / "store" / "someone" / "grown")
        code, added, err = self.run_command("add", "someone/grown", "--package", str(self.two), "--model",
                                            str(self.model_two), "--context", "2048")
        self.assertEqual((code, added["model"]), (0, "two"), "the checkpoint folder's name names the route")
        code, shown, _ = self.run_command("show", "someone/grown")
        self.assertEqual([(r["model"], r["default"], r["origin"]["kind"]) for r in shown["routes"]],
                         [("one@BF16", True, "package"), ("two", False, "package")])
        code, _, err = self.run_command("export", "someone/grown", "two", str(self.root / "out"))
        self.assertEqual((code, inventory(self.root / "out")), (0, inventory(self.two)), err)
        code, listed, _ = self.run_command("list")
        self.assertEqual(listed, [{"engine": "someone/grown", "name": "someone/grown", "routes": ["one@BF16", "two"],
                                   "default": "one@BF16"}])
        code, removed, _ = self.run_command("remove", "someone/grown", "two")
        self.assertEqual((code, removed["removed"]), (0, "two"))
        code, _, err = self.run_command("add", "someone/grown", "--package", str(self.two), "--model",
                                        str(self.model_two), "--context", "2048", "--as", "one@BF16")
        self.assertEqual(code, 1)
        self.assertIn("--replace", err)

    def test_another_engines_routes_join_as_they_are(self):
        from crit.measurements import FOLDER, MeasurementStore, measurement_key
        store = self.root / "store"
        drafter = checkpoint(store / "models" / "drafter", "a companion drafter")
        inside = checkpoint(store / "models" / "one", "first synthetic model")
        pulled = Engine.create(store / "hub" / "pulled", "hub/pulled", GPU)
        first = pulled.add(self.one, "one@BF16", **self.route("one@BF16", inside), gpu=GPU, label="pulled",
                           drafters=[{"repository": "x/drafter", "path": str(drafter)}],
                           origin={"kind": "pull", "package_sha256": "a" * 64})
        pulled.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two), gpu=GPU)
        MeasurementStore(pulled.folder / FOLDER).record(
            measurement_key("eval", {"package_sha256": "a" * 64}, GPU, "c" * 64, {"crit_eval": "x"}),
            result={"path": "x.json", "sha256": "0" * 64})
        code, taken, err = self.run_command("add", "someone/grown", "--from", "hub/pulled")
        self.assertEqual(code, 0, err)
        self.assertEqual((taken["routes"], taken["default"]), (["one@BF16", "two@BF16"], "one@BF16"))
        self.assertEqual(taken["taken"][0]["measurements"], {"eval": 1})
        engine = Engine(taken["folder"])
        route = engine.route("one@BF16")
        for field in ("digest", "checkpoint", "limits", "drafters", "label"):
            self.assertEqual(route[field], first[field], field)
        self.assertEqual(route["origin"], {**first["origin"], "taken_from": {"engine": "hub/pulled", "route": "one@BF16"}})
        self.assertEqual(engine.serving("one@BF16")["drafters"], [str(drafter)])
        # From an engine in another store, the checkpoint and drafter are named where they lie.
        away = Engine.create(self.root / "away" / "someone" / "else", "someone/else", GPU)
        away.take(pulled, ["one@BF16"], as_model="uno@BF16", name="fast")
        self.assertEqual(away.route_keys(), ["uno@BF16:fast"])
        self.assertEqual(away.serving("uno@BF16:fast")["model_path"], str(inside))
        self.assertEqual(away.route("uno@BF16:fast")["drafters"][0]["path"], str(drafter))
        # A checkpoint the engine serves already is read where it has it, whatever folder the other engine names.
        copy = checkpoint(self.root / "elsewhere" / "one", "first synthetic model")
        run = Engine.create(self.root / "away" / "someone" / "run", "someone/run", GPU)
        run.add(self.two, "one@BF16", **self.route("one@BF16", copy), gpu=GPU)
        engine.take(run, name="tuned")
        self.assertEqual(engine.serving("one@BF16:tuned")["model_path"], str(inside))
        engine.remove("one@BF16:tuned")
        # A route the engine has is refused before any other joins.
        three = Engine.create(store / "hub" / "three", "hub/three", GPU)
        three.add(self.one, "a@BF16", **self.route("a@BF16", self.model_one), gpu=GPU)
        three.add(self.one, "two@BF16", **self.route("two@BF16", self.model_two), gpu=GPU)
        code, _, err = self.run_command("add", "someone/grown", "--from", "hub/three")
        self.assertEqual(code, 1)
        self.assertIn("has a route for two@BF16 already", err)
        self.assertEqual(engine.route_keys(), ["one@BF16", "two@BF16"])
        code, taken, err = self.run_command("add", "someone/grown", "--from", "hub/three", "--only", "two@BF16", "--replace")
        self.assertEqual((code, taken and taken["taken"][0]["digest"]), (0, package_digest(self.one)), err)

    def test_a_package_folder_is_never_made_an_engine(self):
        code, _, err = self.run_command("add", str(self.one), "--package", str(self.two), "--model",
                                        str(self.model_two), "--context", "2048")
        self.assertEqual(code, 1)
        self.assertIn("is a plugin package, not an engine", err)

    def test_a_package_names_its_context(self):
        code, _, err = self.run_command("add", "someone/grown", "--package", str(self.one), "--model",
                                        str(self.model_one))
        self.assertEqual(code, 1)
        self.assertIn("--context", err)


class NamedRouteTests(Fixture):
    def named(self):
        """one@BF16 with its unnamed route and a named one, exact, each its own package and certification."""
        engine = Engine.create(self.root / "engine", "someone/named", GPU)
        engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one), gpu=GPU)
        engine.add(self.two, "one@BF16", name="exact", **self.route("one@BF16", self.model_one), gpu=GPU)
        return engine

    def test_a_model_has_several_routes_side_by_side(self):
        engine = self.named()
        self.assertEqual(engine.route_keys(), ["one@BF16", "one@BF16:exact"])
        self.assertEqual(engine.routes_of("one@BF16"), ["one@BF16", "one@BF16:exact"])
        exact = engine.route("one@BF16:exact")
        self.assertEqual((exact["route"], exact["model"], exact["name"]), ("one@BF16:exact", "one@BF16", "exact"))
        self.assertTrue((engine.folder / "routes" / "one@BF16~exact" / "route.json").is_file(),
                        "a folder name holds no colon")
        self.assertEqual(exact["digest"], package_digest(self.two))
        with self.assertRaisesRegex(ValueError, "has a route for one@BF16:exact already"):
            engine.add(self.two, "one@BF16", name="exact", **self.route("one@BF16", self.model_one), gpu=GPU)
        with self.assertRaisesRegex(ValueError, "lowercase"):
            engine.add(self.two, "one@BF16", name="Fast!", **self.route("one@BF16", self.model_one), gpu=GPU)
        removed = engine.remove("one@BF16:exact")
        self.assertEqual(removed["removed"], "one@BF16:exact")
        self.assertFalse((engine.folder / "routes" / "one@BF16~exact").exists())
        self.assertEqual(engine.route_keys(), ["one@BF16"])

    def test_the_command_names_a_route(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["--store", str(self.root / "store"), "--project", str(self.root), "add", "someone/n",
                                "--package", str(self.one), "--model", str(self.model_one), "--context", "4096",
                                "--as", "one@BF16", "--route", "fast"])
        self.assertEqual(code, 0, err.getvalue())
        added = json.loads(out.getvalue())
        self.assertEqual((added["route"], added["model"], added["routes"]), ("one@BF16:fast", "one@BF16", ["one@BF16:fast"]))


    def test_a_replace_without_as_finds_the_route_of_the_checkpoint(self):
        # The route's model id (--as at its first add) is not the checkpoint folder's name; a route upgrade of the
        # same checkpoint finds it, and a second add of it without --replace is refused, not a second route.
        def add(package, *extra):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = engine_main(["--store", str(self.root / "store"), "--project", str(self.root), "add",
                                    "someone/n", "--package", str(package), "--model", str(self.model_one),
                                    "--context", "4096", *extra])
            return code, out.getvalue(), err.getvalue()
        code, out, err = add(self.one, "--as", "one@BF16")
        self.assertEqual(code, 0, err)
        old = json.loads(out)["digest"]
        code, _, err = add(self.two)
        self.assertNotEqual(code, 0)
        self.assertIn("has a route for one@BF16 already", err)
        code, out, err = add(self.two, "--replace")
        self.assertEqual(code, 0, err)
        replaced = json.loads(out)
        self.assertEqual((replaced["route"], replaced["replaces"], replaced["routes"]), ("one@BF16", old, ["one@BF16"]))


class PortTests(Fixture):
    def tuned(self):
        """An engine whose route carries a per-GPU layer: kernel tuning tables, a decisions record, a compiled kernel."""
        package = self.one
        (package / "tuning").mkdir()
        (package / "tuning" / "gemm.json").write_text("{}", encoding="utf-8")
        (package / "decisions.json").write_text("{}", encoding="utf-8")
        (package / "plugins" / "toy-model" / "kernel.so").write_bytes(b"\x7fELF")
        configuration = read_json(package / "configuration.json")
        write_json(package / "configuration.json", {**configuration, "kernel_tuning": "tuning"})
        engine = Engine.create(self.root / "engine", "someone/tuned", GPU)
        engine.add(package, "one@BF16", **self.route("one@BF16", self.model_one), gpu=GPU)
        return engine

    def test_the_per_gpu_layer(self):
        engine = self.tuned()
        route = engine.route("one@BF16")
        self.assertEqual(sorted(routing.gpu_layer(engine.configuration(route), route["files"])),
                         ["decisions.json", "plugins/toy-model/kernel.so", "tuning/gemm.json"])

    def test_a_port_keeps_the_portable_part_and_joins_as_the_gpus_version(self):
        engine = self.tuned()
        result = engine.port("one@BF16", self.root / "port", OTHER)
        self.assertEqual(result["becomes"], "one@BF16#rtx-4090")
        self.assertEqual(sorted(result["dropped"]), ["decisions.json", "plugins/toy-model/kernel.so", "tuning/gemm.json"])
        self.assertEqual(result["configuration_dropped"], ["kernel_tuning"])
        ported = Path(result["package"])
        self.assertFalse((ported / "tuning").exists())
        self.assertTrue((ported / SCRIPTED).is_file(), "the plugins and the engine's own code come along")
        self.assertNotIn("kernel_tuning", read_json(ported / "configuration.json"))
        with self.assertRaisesRegex(ValueError, "a port goes to another GPU"):
            engine.port("one@BF16", self.root / "same", GPU)
        # The port run sweeps its own tuning; its route joins beside the original.
        (ported / "tuning").mkdir()
        (ported / "tuning" / "gemm.json").write_text('{"tile": 64}', encoding="utf-8")
        write_json(ported / "configuration.json", {**read_json(ported / "configuration.json"), "kernel_tuning": "tuning"})
        added = engine.add(ported, "one@BF16", **self.route("one@BF16", self.model_one), gpu=OTHER)
        self.assertEqual(added["route"], "one@BF16#rtx-4090")
        self.assertEqual(engine.route("one@BF16")["digest"], package_digest(self.one), "the original is unchanged")

    def test_the_command(self):
        engine = self.tuned()
        probe = self.root / "probe.json"
        write_json(probe, OTHER)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["port", str(engine.folder), "one@BF16", str(self.root / "p"), "--device", str(probe)])
        self.assertEqual(code, 0, err.getvalue())
        result = json.loads(out.getvalue())
        self.assertEqual(result["becomes"], "one@BF16#rtx-4090")
        self.assertIn("crit engine add", result["next"][-1])

    def test_a_run_of_the_routes_model_on_another_gpu_is_a_port(self):
        from crit.run.onto import describe_onto, store_base
        engine = self.tuned()
        probe = self.root / "probe.json"
        write_json(probe, OTHER)
        onto = describe_onto("someone/tuned", engine.folder, {"model_path": str(self.root / "one@BF16"),
                                                              "device": str(probe)})
        self.assertEqual((onto["base"]["route"], onto["port"]["gpu"]), ("one@BF16", OTHER))
        stored = store_base(onto, self.root / "run")
        self.assertEqual(stored["port"]["becomes"], "one@BF16#rtx-4090")
        self.assertFalse((self.root / "run" / "captured" / "onto" / "package" / "tuning").exists())
        same = describe_onto("someone/tuned", engine.folder, {"model_path": str(self.root / "one@BF16")})
        self.assertNotIn("port", same, "without a GPU of its own, a run builds onto the newest route")

    def test_a_run_of_a_model_the_engine_routes_on_its_gpu_starts_from_that_route(self):
        """A run of a model the engine already routes on this GPU (a pulled route taking an upgrade: crit engine
        upgrade's next step) starts from that route, not the engine's newest; another model's run from the newest."""
        from crit.run.onto import describe_onto
        engine = self.grown()   # one@BF16, then two@BF16
        probe = self.root / "probe.json"
        write_json(probe, GPU)
        # The request names the checkpoint's folder, whose name is no route key: the route is found by its checkpoint.
        own = describe_onto("someone/grown", engine.folder, {"model_path": str(self.model_one), "device": str(probe)})
        self.assertEqual((own["base"]["route"], own.get("own")), ("one@BF16", True))
        self.assertNotIn("port", own)
        from crit.run.onto import onto_terms
        terms = onto_terms({"run_id": "run-x", "spec": {"onto_engine": {**own, "package": "captured/onto/package"},
                                                         "hardware_constraints": {}}}, self.root, self.root)
        self.assertIn("Own route", terms)
        self.assertIn("--run run-x --replace", terms)
        probe_other = self.root / "other.json"
        write_json(probe_other, OTHER)
        port = describe_onto("someone/grown", engine.folder, {"model_path": str(self.model_one),
                                                              "device": str(probe_other)})
        self.assertEqual((port["base"]["route"], port["port"]["gpu"]), ("one@BF16", OTHER))
        own = describe_onto("someone/grown", engine.folder, {"model_path": str(self.root / "one@BF16")})
        self.assertEqual(own["base"]["route"], "one@BF16", "without a device, the route of the engine's own GPU")
        other = describe_onto("someone/grown", engine.folder, {"model_path": str(self.root / "three@BF16")})
        self.assertEqual((other["base"]["route"], other.get("own")), ("two@BF16", None))

    def test_a_routes_checkpoint_is_found_by_its_files_under_any_folder_name(self):
        """A pulled route records its store's folder; the run names the user's own copy (a revision's hash, say). The
        same files are the route's model, the unnamed route before a named one; other weights of its shape are not."""
        from crit.run.onto import describe_onto
        engine = self.grown()
        engine.add(self.two, "one@BF16", name="exact", **self.route("one@BF16", self.model_one), gpu=GPU)
        copy = checkpoint(self.root / "f0b7c9e7", "first synthetic model")
        own = describe_onto("someone/grown", engine.folder, {"model_path": str(copy)})
        self.assertEqual((own["base"]["route"], own.get("own")), ("one@BF16", True))
        finetune = checkpoint(self.root / "finetune", "First synthetic model")
        other = describe_onto("someone/grown", engine.folder, {"model_path": str(finetune)})
        self.assertIsNone(other.get("own"))


class StatusTests(Fixture):
    def newer_sampler(self):
        """The grown engine and a third route that pins a newer toy-sampler, added last."""
        engine = self.grown()
        three = package(self.root / "three")
        with open(three / "plugins" / "toy-sampler" / "plugin.py", "a", encoding="utf-8", newline="\n") as file:
            file.write("\n# a newer sampler\n")
        engine.add(three, "three@BF16", **self.route("three@BF16", self.model_one), gpu=GPU)
        return engine

    def test_routes_that_pin_the_same_plugin_are_current(self):
        report = {row["route"]: row for row in self.grown().status()["routes"]}
        self.assertEqual([row["behind"] for row in report.values()], [[], []])
        sampler = next(row for row in report["one@BF16"]["plugins"] if row["plugin"] == "plugins/toy-sampler")
        self.assertEqual(sampler, {"plugin": "plugins/toy-sampler", "state": "newest", "shared_with": ["two@BF16"]})

    def test_a_route_that_pins_an_older_plugin_lags(self):
        report = {row["route"]: row for row in self.newer_sampler().status()["routes"]}
        self.assertEqual(report["one@BF16"]["behind"], ["plugins/toy-sampler"])
        self.assertEqual(report["three@BF16"]["behind"], [])
        sampler = next(row for row in report["one@BF16"]["plugins"] if row["plugin"] == "plugins/toy-sampler")
        self.assertEqual((sampler["newest_in"], sampler["files"]), ("three@BF16", ["plugins/toy-sampler/plugin.py"]))

    def test_an_upgrade_writes_a_package_and_leaves_the_route_until_it_is_replaced(self):
        engine = self.newer_sampler()
        before = engine.route("one@BF16")["digest"]
        result = engine.upgrade("one@BF16", self.root / "upgrade")
        self.assertEqual(result["replaced"], [{"plugin": "plugins/toy-sampler", "from": "three@BF16"}])
        self.assertEqual(engine.route("one@BF16")["digest"], before, "the route serves its pins until it is replaced")
        upgraded = Path(result["package"])
        self.assertEqual((upgraded / "plugins/toy-sampler/plugin.py").read_bytes(),
                         (self.root / "three/plugins/toy-sampler/plugin.py").read_bytes())
        self.assertEqual((upgraded / SCRIPTED).read_bytes(), (self.one / SCRIPTED).read_bytes(), "the rest is the route's")
        self.assertEqual(package_digest(upgraded), result["digest"])
        with self.assertRaisesRegex(ValueError, "nothing to upgrade"):
            engine.upgrade("three@BF16", self.root / "nothing")
        with self.assertRaisesRegex(ValueError, "pins no plugin plugins/missing"):
            engine.upgrade("one@BF16", self.root / "missing", ["plugins/missing"])
        with self.assertRaisesRegex(ValueError, "holds the newest plugins/toy-model already"):
            engine.upgrade("one@BF16", self.root / "current", ["plugins/toy-model"])
        engine.add(upgraded, "one@BF16", **self.route("one@BF16", self.model_one), gpu=GPU, replace=True)
        self.assertEqual(engine.route("one@BF16")["replaces"], before)
        self.assertEqual({row["route"]: row["behind"] for row in engine.status()["routes"]}["one@BF16"], [])

    def test_the_commands(self):
        engine = self.newer_sampler()
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["status", str(engine.folder), "--library"])
        self.assertEqual(code, 0, err.getvalue())
        report = json.loads(out.getvalue())["routes"][0]
        self.assertEqual(report["behind"], ["plugins/toy-sampler"])
        self.assertEqual({row["name"]: row["state"] for row in report["library"]}["toy-sampler"], "own",
                         "crit plugins status of the route's plugins: the toy plugins are no library plugins")
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["upgrade", str(engine.folder), "two@BF16", str(self.root / "up"), "--plugin",
                                "plugins/toy-sampler"])
        self.assertEqual(code, 0, err.getvalue())
        result = json.loads(out.getvalue())
        (replaced,) = result["replaced"]
        self.assertEqual((replaced["plugin"], replaced["from"], replaced["state"]),
                         ("plugins/toy-sampler", "three@BF16", "unmeasured"), "with what the source measured of it")
        self.assertIn("--finish", result["next"][-1])

    def test_status_and_upgrade_say_which_kept_measurements_hold(self):
        from crit.measurements import FOLDER, MeasurementStore, measurement_key, plugin_closures
        engine = self.newer_sampler()
        kept = MeasurementStore(engine.folder / FOLDER)
        for part, closure in plugin_closures(engine.route("two@BF16")["files"]).items():
            kept.record(measurement_key("plugin-test", {"plugin": part, "closure": closure}, GPU, None, {"crit": "x"}),
                        summary={"state": "passed"})
        tested = len(plugin_closures(engine.route("two@BF16")["files"]))
        rows = {row["route"]: row for row in routing_status(engine)["routes"]}
        self.assertEqual(rows["two@BF16"]["measurements"], {"plugin-test": tested})
        self.assertEqual(rows["three@BF16"]["measurements"], {"plugin-test": tested - 1},
                         "three pins a newer sampler, whose tests were not kept")
        result = routing_upgrade(engine, "two@BF16", self.root / "up", None)
        self.assertEqual(result["measurements"]["plugin_tests_invalidated"], ["plugins/toy-sampler"])
        self.assertIn("plugins/toy-model", result["measurements"]["plugin_tests_kept"])
        self.assertEqual(result["measurements"]["route_measurements"], "invalidated")
        with self.assertRaisesRegex(ValueError, "has no run.*crit run create --onto"):
            routing_upgrade(engine, "two@BF16", None, None, self.root / "workspace")

    def test_a_pulled_routes_run_is_the_onto_run_that_starts_from_it(self):
        # A route a package made has no run of its own; crit run create --onto ENGINE starting from it is its run
        # (no parent candidate), wherever the engine lay then. A run that starts from another route, from older bytes
        # or from the route's portable part (a port to another GPU) is not.
        from crit.engine.cli import _route_run
        engine = self.newer_sampler()
        digest = engine.route("two@BF16")["digest"]
        runs = {"run-d": {"base": {"route": "two@BF16", "digest": digest}, "port": {"gpu": OTHER}},
                "run-b": {"base": {"route": "two@BF16", "digest": "0" * 64}},
                "run-a": {"base": {"route": "three@BF16", "digest": digest}},
                "run-e": None, "run-c": {"folder": "/an/older/place", "base": {"route": "two@BF16", "digest": digest}}}

        class Runs:
            def __init__(self, workspace):
                pass

            def list(self):
                return {"runs": [{"run_id": run} for run in runs], "errors": []}

            def directory(self, run_id):
                return Path("/runs") / run_id

        with patch("crit.run.store.RunStore", Runs), \
                patch("crit.run.records.load_run", lambda folder: {"spec": {"onto_engine": runs[folder.name]}
                                                                   if runs[folder.name] else {}}):
            run, parent, folder, _ = _route_run(engine, "two@BF16", self.root / "workspace")
        self.assertEqual((run, parent, folder), ("run-c", None, Path("/runs/run-c")))

class FeedBackTests(Fixture):
    """Feeding an improvement back (crit.engine.improve): what another route holds of a plugin, with its evidence."""

    def with_newer_sampler(self, origin=None):
        engine = self.grown()
        three = package(self.root / "three")
        with open(three / "plugins" / "toy-sampler" / "plugin.py", "a", encoding="utf-8", newline="\n") as file:
            file.write("\n# a newer sampler\n")
        engine.add(three, "three@BF16", **self.route("three@BF16", self.model_one), gpu=GPU, origin=origin)
        return engine

    def test_a_newer_version_without_evidence_is_unmeasured_never_an_improvement(self):
        from crit.engine.improve import offers
        engine = self.with_newer_sampler()
        found = offers(engine)
        (offer,) = [o for o in found["one@BF16"] if o["from"] == "three@BF16"]
        self.assertEqual((offer["plugin"], offer["state"], offer["newer"], offer["evidence"]),
                         ("plugins/toy-sampler", "unmeasured", True, []))
        self.assertEqual([o["from"] for o in found["three@BF16"]], ["one@BF16", "two@BF16"],
                         "the older routes' sampler is offered back too, as unmeasured")
        rows = {row["route"]: row for row in routing_status(engine)["routes"]}
        self.assertEqual(rows["one@BF16"]["improvements"], [], "status names no improvement without evidence")

    def test_a_measured_version_is_an_improvement_until_it_is_declined_without_new_evidence(self):
        from crit.measurements import FOLDER, MeasurementStore, measurement_key
        engine = self.with_newer_sampler({"kind": "package", "package_sha256": "a" * 64})
        kept = MeasurementStore(engine.folder / FOLDER)
        kept.record(measurement_key("eval", {"package_sha256": "a" * 64}, GPU, "c" * 64, {"crit_eval": "x"}),
                    result={"path": "eval.json", "sha256": "0" * 64})
        (offer,) = [o for o in improve.offers(engine, "one@BF16")["one@BF16"] if o["from"] == "three@BF16"]
        self.assertEqual((offer["state"], [e["kind"] for e in offer["evidence"]]), ("measured", ["eval"]))
        rows = {row["route"]: row for row in routing_status(engine)["routes"]}
        self.assertEqual(rows["one@BF16"]["improvements"], ["plugins/toy-sampler from three@BF16"])
        for line in ({"record": "upgrade_started", "plugins": [
                         {"plugin": offer["plugin"], "from": "three@BF16", "version": offer["version"],
                          "evidence_sha256": offer["evidence_sha256"]}]},
                     {"record": "upgrade_finished", "outcome": "not_qualified"}):
            improve.log(engine, "one@BF16", {"upgrade_id": "upgrade-1", **line})
        (offer,) = [o for o in improve.offers(engine, "one@BF16")["one@BF16"] if o["from"] == "three@BF16"]
        self.assertEqual(offer["state"], "declined")
        kept.record(measurement_key("ab", {"package_sha256": "a" * 64}, GPU, "c" * 64, {"crit": "x"}),
                    summary={"decode": 0.08})
        (offer,) = [o for o in improve.offers(engine, "one@BF16")["one@BF16"] if o["from"] == "three@BF16"]
        self.assertEqual(offer["state"], "measured", "new evidence offers it again")

    def test_an_upgrade_takes_the_versions_of_the_route_named(self):
        engine = self.with_newer_sampler()
        result = engine.upgrade("three@BF16", self.root / "back", source="one@BF16")
        self.assertEqual(result["replaced"], [{"plugin": "plugins/toy-sampler", "from": "one@BF16"}])
        self.assertEqual((Path(result["package"]) / "plugins/toy-sampler/plugin.py").read_bytes(),
                         (self.one / "plugins/toy-sampler/plugin.py").read_bytes())
        with self.assertRaisesRegex(ValueError, "pins the same plugins/toy-model as one@BF16"):
            engine.upgrade("three@BF16", self.root / "same", ["plugins/toy-model"], source="one@BF16")
        with self.assertRaisesRegex(ValueError, "from itself"):
            engine.upgrade("three@BF16", self.root / "self", source="three@BF16")

    def test_the_status_command_checks_the_fit_without_the_gpu(self):
        engine = self.with_newer_sampler()
        out, err = io.StringIO(), io.StringIO()
        with patch("crit_core.engine.check_package", lambda *args, **kwargs: None), \
                redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["status", str(engine.folder), "--fit"])
        self.assertEqual(code, 0, err.getvalue())
        rows = {row["route"]: row for row in json.loads(out.getvalue())["routes"]}
        offer = next(o for o in rows["one@BF16"]["offers"] if o["from"] == "three@BF16")
        self.assertTrue(offer["fit"]["fits"], offer)


class ServeTests(Fixture):
    def setUp(self):
        super().setUp()
        scripted_serving(self, CAPABILITIES)
        environment = patch.dict("os.environ", {"CRIT_RUNTIME_DIRECTORY": str(self.root / "runtime-owner")})
        environment.start()
        self.addCleanup(environment.stop)

    def serve(self, engine):
        from crit_api.routed import RoutedEngine
        served = RoutedEngine(engine.folder, reference="someone/grown", host_limit=1 << 20, device_limit=1 << 20)
        self.addCleanup(served.close)
        served.open()
        return served

    def ask(self, served, model):
        status, assistant, _ = served.generate([{"role": "user", "content": "hello"}], 16, threading.Event(),
                                               candidate_id=served.resolve_model(model))
        self.assertEqual(status, "completed")
        return json.loads(assistant)["weights"]

    def test_the_route_table_is_the_model_catalog(self):
        from crit_api.engine import EngineError
        from crit_api.server import Api, RequestError
        served = self.serve(self.grown())
        self.assertEqual([c["candidate_id"] for c in served.candidates()], ["one@BF16", "two@BF16"])
        self.assertEqual(self.ask(served, "two@BF16"), "second synthetic model")
        self.assertEqual(self.ask(served, "one@BF16"), "first synthetic model")
        self.assertEqual(self.ask(served, None), "first synthetic model", "no model is the default route")
        self.assertEqual(served.resolve_model("someone/grown"), "one@BF16")
        with self.assertRaises(EngineError) as missing:
            served.resolve_model("three@BF16")
        self.assertEqual(missing.exception.status, 404)
        self.assertIn("crit run create --onto someone/grown", str(missing.exception))
        api = Api(served)
        self.assertEqual([m["id"] for m in api.models()], ["one@BF16", "two@BF16"])
        with self.assertRaises(RequestError) as refused:
            api.completion_request({"model": "three@BF16", "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(refused.exception.status, 404)

    def test_a_one_route_engine_serves_any_name_as_an_installed_engine_does(self):
        engine = Engine.create(self.root / "engine", "someone/one")
        engine.add(self.one, "one@BF16", **self.route("one@BF16", self.model_one))
        served = self.serve(engine)
        self.assertEqual(served.model_id(), "someone/one")
        self.assertEqual(self.ask(served, "gpt-4o"), "first synthetic model")
        self.assertEqual(served.spec()["limits"]["kv_tokens"], 4096)
        self.assertEqual(served.spec()["package_sha256"], package_digest(self.one))

    def test_a_request_names_one_of_several_routes_of_a_model(self):
        from crit_api.engine import EngineError
        engine = Engine.create(self.root / "engine", "someone/named", GPU)
        engine.add(self.one, "one@BF16", name="fast", **self.route("one@BF16", self.model_one), gpu=GPU)
        engine.add(self.two, "one@BF16", name="exact", **self.route("one@BF16", self.model_one), gpu=GPU)
        engine.add(self.two, "two@BF16", **self.route("two@BF16", self.model_two), gpu=GPU)
        served = self.serve(engine)
        self.assertEqual(served.resolve_model("one@BF16:exact"), "one@BF16:exact")
        self.assertEqual(served.resolve_model("two@BF16"), "two@BF16")
        with self.assertRaisesRegex(EngineError, r"several routes for one@BF16 \(one@BF16:exact, one@BF16:fast\)"):
            served.resolve_model("one@BF16")
        self.assertEqual(self.ask(served, "one@BF16:fast"), "first synthetic model")

    def test_a_server_on_another_gpu_serves_the_routes_version_for_it(self):
        from crit_api.engine import EngineError
        from crit_api.routed import RoutedEngine
        engine = self.grown()
        engine.add(self.two, "one@BF16", **self.route("one@BF16", self.model_one), gpu=OTHER)
        served = RoutedEngine(engine, reference="someone/grown", gpu=OTHER, host_limit=1 << 20, device_limit=1 << 20)
        self.addCleanup(served.close)
        self.assertEqual(served.selected(), "one@BF16#rtx-4090")
        self.assertEqual([c["candidate_id"] for c in served.candidates()], ["one@BF16#rtx-4090"])
        self.assertEqual(served.model_id("one@BF16#rtx-4090"), "one@BF16")
        with self.assertRaisesRegex(EngineError, "two@BF16 is kept for .*crit engine port"):
            served.resolve_model("two@BF16")

    def test_crit_serve_engine_takes_an_engines_folder(self):
        from crit_api.routed import RoutedEngine, engine_of
        engine = self.grown()
        served = engine_of(str(engine.folder), self.root / "store")
        self.addCleanup(served.close)
        self.assertIsInstance(served, RoutedEngine)
        self.assertEqual(served.engine.route_keys(), ["one@BF16", "two@BF16"])

    def test_a_missing_checkpoint_fails_before_serving(self):
        engine = self.grown()
        shutil.rmtree(self.model_two)
        served = self.serve(engine)
        with self.assertRaisesRegex(ValueError, "checkpoint for two@BF16 is missing"):
            served.spec("two@BF16")


class CandidateRouteTests(ServeFixture, unittest.TestCase):
    """A run's sealed candidate becomes a route, and a second run builds onto the engine (crit run create --onto)."""

    def add_selected(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["--store", str(self.root / "store"), "--project", str(self.root), "add",
                                "someone/grown", "--workspace", str(self.root / "runs"), "--run", self.run_id])
        self.assertEqual(code, 0, err.getvalue())
        return json.loads(out.getvalue())

    def test_a_runs_measurements_of_the_route_join_the_engine_and_upgrade_run_writes_into_the_run(self):
        from crit.measurements import FOLDER, MeasurementStore, measurement_key
        candidate = next(c for c in self.store.get(self.run_id)["candidates"] if c["candidate_id"] == self.a)
        package_sha = digest_of(read_json(self.directory / candidate["artifacts"]["package"] / "manifest.json"))
        workspace = MeasurementStore(self.root / "runs" / FOLDER)
        workspace.record(measurement_key("eval", {"package_sha256": package_sha}, GPU, "c" * 64, {"crit_eval": "x"}),
                         result={"path": "x.json", "sha256": "0" * 64}, source={"run_id": self.run_id})
        workspace.record(measurement_key("eval", {"package_sha256": "f" * 64}, GPU, "c" * 64, {"crit_eval": "x"}),
                         result={"path": "y.json", "sha256": "0" * 64})
        added = self.add_selected()
        self.assertEqual(added["measurements"], {"eval": 1}, "only what measured the route's package")
        engine = Engine(added["folder"])
        kept = list(MeasurementStore(engine.folder / FOLDER).entries("eval"))
        self.assertEqual(kept[0]["source"]["workspace"], str((self.root / "runs").absolute()))
        self.assertEqual(routing_status(engine)["routes"][0]["measurements"], {"eval": 1})
        with self.assertRaisesRegex(ValueError, "nothing to upgrade"):   # the route's run is found; no plugin lags
            routing_upgrade(engine, added["route"], None, None, self.root / "runs")

    def fed_back(self):
        """The run's route and a second route, of another checkpoint, whose sampler the engine learned since, with the
        ablation that measured it in that route's run (its candidate B here, ablated in the same workspace)."""
        from crit.measurements import FOLDER, MeasurementStore, measurement_key
        added = self.add_selected()
        engine = Engine(added["folder"])
        other = package(self.root / "other")
        with open(other / "plugins" / "toy-sampler" / "plugin.py", "a", encoding="utf-8", newline="\n") as file:
            file.write("\n# a sampler the second model's run improved\n")
        model_two = checkpoint(self.root / "models" / "two", "second synthetic model")
        engine.add(other, "two@BF16", checkpoint={"model": "two@BF16", "path": str(model_two),
                                                  "files": inventory(model_two)},
                   limits={"kv_tokens": 4096, "vram_headroom_bytes": 1 << 30, "ram_headroom_bytes": 1 << 30}, gpu=GPU,
                   origin={"kind": "candidate", "run_id": self.run_id, "candidate_id": self.b,
                           "package_sha256": "b" * 64})
        MeasurementStore(engine.folder / FOLDER).record(
            measurement_key("eval", {"package_sha256": "b" * 64}, GPU, "c" * 64, {"crit_eval": "x"}),
            result={"path": "eval.json", "sha256": "0" * 64}, source={"workspace": str(self.root / "runs")})
        # The ablation crit run ... ablate wrote into B's logs (a copy outside the run, which the run's records keep).
        report = self.root / "ablation-attempt-0009.json"
        report.write_text(json.dumps({"attempt_id": "attempt-0009", "blame": [
            {"plugin": "toy-sampler", "verdict": "pays", "in_engine": {"decode_tps": 0.12, "ttft_ms": 0.02},
             "alone": {}}]}), encoding="utf-8")
        logs = patch("crit.engine.improve.ablation_reports",
                     lambda folder, candidate_id: [report] if candidate_id == self.b else [])
        logs.start()
        self.addCleanup(logs.stop)
        return engine, added["route"]

    def test_an_improvement_feeds_back_as_a_candidate_of_the_routes_run(self):
        engine, route = self.fed_back()
        (offer,) = [o for o in improve.offers(engine, route)[route] if o["from"] == "two@BF16"]
        self.assertEqual((offer["state"], [e["kind"] for e in offer["evidence"]]), ("measured", ["eval", "ablation"]))
        self.assertEqual(offer["evidence"][1]["in_engine"], {"decode": 0.12, "ttft": 0.02})
        result = routing_upgrade(engine, route, None, ["plugins/toy-sampler"], self.root / "runs", "two@BF16")
        self.assertEqual(engine.route(route)["origin"]["candidate_id"], self.a, "the route serves its pins meanwhile")
        plan = read_json(Path(result["run"]["plan"]))
        (lever,) = plan["levers"]
        self.assertEqual(lever["changes"]["decode"]["change"], 0.12)
        self.assertTrue(lever["changes"]["decode"]["source"].startswith("measured:work/upgrades/"), lever)
        cited = self.directory / lever["changes"]["decode"]["source"].split(":", 1)[1]
        self.assertTrue(cited.is_file(), "the source's ablation is copied into the route's run")
        self.assertEqual(plan["parent_candidate_id"], self.a)
        self.assertIn("every Eval part", result["measurements"]["reuse"])
        (started,) = improve.history(engine, route)
        self.assertEqual((started["record"], started["plugins"][0]["from"], started["plugins"][0]["state"]),
                         ("upgrade_started", "two@BF16", "measured"))
        # crit run's own plan check decides: this fixture's candidate A stands on no ladder rung, so the plan is
        # refused and left beside the package with the step that completes it.
        self.assertIn("not on the candidate ladder", result["run"]["plan_refused"])
        self.assertTrue(result["run"]["plan"].endswith(".plan.json"))
        self.assertIn(f"plan --record {result['run']['plan']}", result["next"][0])
        # The plan, completed and recorded by hand, still names the upgrade.
        self.assertEqual((plan["upgrade"], plan["upgrade_id"]), (route, started["upgrade_id"]))
        waiting = routing_finish(engine, route, self.root / "runs")
        self.assertEqual((waiting["outcome"], waiting["candidate_id"]), ("open", None))
        self.assertIn("complete and recorded", waiting["next"])

    def test_the_sources_ablation_is_found_in_its_own_runs_workspace_whatever_run_the_upgrade_names(self):
        # An upgrade's --run names the target route's workspace; the source route's run lies where its kept
        # measurements say (here runs/), so its ablation is still the lever's measured change.
        engine, _ = self.fed_back()
        (row,) = improve.ablations(engine, "two@BF16", "toy-sampler", self.root / "another-workspace")
        self.assertEqual(row["in_engine"], {"decode": 0.12, "ttft": 0.02})

    def test_an_upgrade_that_an_earlier_crit_started_is_finished(self):
        # Its line names the plan and the candidate, or neither where crit run had refused the plan, and no id.
        engine, route = self.fed_back()
        before = engine.route(route)["digest"]
        improve.log(engine, route, {"record": "upgrade_started", "run_id": self.run_id, "plan_id": "plan-0002",
                                    "candidate_id": self.b, "package_digest": "p" * 64, "from_digest": before,
                                    "plugins": [{"plugin": "plugins/toy-sampler", "from": "two@BF16",
                                                 "version": "v" * 64, "state": "measured",
                                                 "evidence_sha256": "e" * 64}]})
        candidate = read_json(self.directory / "candidates" / self.b / "candidate.json")
        self.assertEqual(candidate["plan_id"], "plan-0002")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = engine_main(["--store", str(self.root / "store"), "upgrade", "someone/grown", route, "--finish",
                                "--run", str(self.root / "runs")])
        self.assertEqual(code, 0, err.getvalue())
        opened = json.loads(out.getvalue())
        self.assertEqual(opened["outcome"], "open", "sealed and eligible, not selected yet")
        self.assertTrue(opened["next"].endswith(f"select --candidate {self.b}"), opened["next"])
        self.store.select(self.run_id, self.b)
        drafter = [{"path": str(self.root / "drafter")}]
        write_json(engine._route_file(route), {**engine.route(route), "drafters": drafter})
        result = routing_finish(engine, route, self.root / "runs")
        self.assertEqual((result["outcome"], result["replaced"]), ("replaced", before))
        moved = engine.route(route)
        self.assertEqual(moved["drafters"], drafter, "an upgrade reads the route's drafter where the route did")
        self.assertEqual((moved["origin"]["candidate_id"], moved["replaces"]), (self.b, before))
        self.assertEqual(moved["origin"]["improved_from"],
                         [{"plugin": "plugins/toy-sampler", "route": "two@BF16", "version": "v" * 64}])
        (upgrade,) = improve.upgrades(engine, route)
        self.assertEqual(upgrade["finished"]["outcome"], "replaced")

    def test_an_upgrades_candidates_are_those_built_from_its_plan(self):
        from types import SimpleNamespace
        run = SimpleNamespace(plans=[
            {"plan_id": "plan-0001", "candidate_ids": ["candidate-0001"]},
            {"plan_id": "plan-0002", "upgrade": "r", "candidate_ids": ["candidate-0002"]},   # an earlier crit's
            {"plan_id": "plan-0003", "upgrade": "r", "upgrade_id": "upgrade-a",   # a draft, then its fix
             "candidate_ids": ["candidate-0003", "candidate-0005"]},
            {"plan_id": "plan-0004", "upgrade": "r", "upgrade_id": "upgrade-b", "candidate_ids": []}])
        for started, made in (({"upgrade_id": "upgrade-a"}, ["candidate-0003", "candidate-0005"]),
                              ({"upgrade_id": "upgrade-b"}, []),   # never another upgrade's
                              ({"plan_id": "plan-0002"}, ["candidate-0002"]),
                              ({"plan_id": None, "route": "r"}, ["candidate-0002"]),   # its plan recorded by hand
                              ({"plan_id": None, "route": "other"}, [])):
            with self.subTest(started=started):
                self.assertEqual(improve.candidates(run, started), made)

    def test_a_route_reads_its_drafter_where_add_says_and_keeps_its_digest(self):
        from crit.engine import sources
        made, built, lasting, other = (self.root / name for name in ("drafting", "session", "lasting", "other-drafter"))
        for folder, weights in ((built, b"w"), (lasting, b"w"), (other, b"x")):
            folder.mkdir()
            (folder / "config.json").write_text("{}", encoding="utf-8")
            (folder / "model.safetensors").write_bytes(weights)
        package(made)
        self.assertEqual(sources.drafters(made), [])
        with self.assertRaisesRegex(ValueError, "no companion drafter"):
            sources.drafters(made, lasting)
        configuration = read_json(made / "configuration.json")
        configuration["plugins"].setdefault("options", {})["toy-model"] = {"draft_folder": str(built)}
        (made / "configuration.json").write_text(json.dumps(configuration), encoding="utf-8")
        self.assertEqual(sources.drafters(made), [{"path": str(built)}])
        with self.assertRaisesRegex(ValueError, "another drafter"):
            sources.drafters(made, other)
        model = checkpoint(self.root / "models" / "drafted", "a drafted model")
        engine = Engine.create(self.root / "store" / "someone" / "drafted", "someone/drafted", GPU)
        kept = {"checkpoint": {"model": "d@BF16", "path": str(model), "files": inventory(model)}, "gpu": GPU,
                "limits": {"kv_tokens": 4096, "vram_headroom_bytes": 1 << 30, "ram_headroom_bytes": 1 << 30}}
        first = engine.add(made, "d@BF16", drafters=sources.drafters(made), **kept)
        moved = engine.add(made, "d@BF16", drafters=sources.drafters(made, lasting), replace=True, **kept)
        self.assertEqual(moved["digest"], first["digest"])
        shutil.rmtree(built)
        served = engine.serving("d@BF16")
        self.assertEqual(served["drafters"], [str(lasting.resolve())])
        self.assertEqual(served["configuration"]["plugins"]["options"]["toy-model"]["draft_folder"], str(lasting.resolve()))

    def test_the_runs_compiled_kernels_join_the_route(self):
        # crit plugins compile PACKAGE --out RUN_ROOT/compiled writes them beside a sealed package, which stays as it
        # is; the route carries them as compiled/, so its first start on a machine like the run's compiles nothing.
        compiled = self.directory / "compiled"
        (compiled / "kernels" / "build-x").mkdir(parents=True)
        (compiled / "kernels" / "build-x" / "kernel.so").write_bytes(b"\x7fELF fixture")
        (compiled / "compiled.json").write_text('{"capability": "12.0"}\n', encoding="utf-8")
        added = self.add_selected()
        route = Engine(added["folder"]).route(added["model"])
        paths = {row["path"] for row in route["files"]}
        self.assertLessEqual({"compiled/compiled.json", "compiled/kernels/build-x/kernel.so"}, paths)
        candidate = next(c for c in self.store.get(self.run_id)["candidates"] if c["candidate_id"] == self.a)
        package = self.directory / candidate["artifacts"]["package"]
        self.assertFalse((package / "compiled").exists(), "the sealed package stays as it was")
        self.assertEqual(route["origin"]["compiled"]["files"], 2)
        self.assertEqual(list(Path(added["folder"]).glob(".add-*")), [], "nothing staged is left")

    def test_a_sealed_candidate_becomes_a_route_and_serves(self):
        added = self.add_selected()
        engine = Engine(added["folder"])
        route = engine.route(added["model"])
        candidate = next(c for c in self.store.get(self.run_id)["candidates"] if c["candidate_id"] == self.a)
        package = self.directory / candidate["artifacts"]["package"]
        self.assertEqual(route["digest"], package_digest(package), "the route pins the sealed package's bytes")
        self.assertEqual((route["origin"]["kind"], route["origin"]["run_id"], route["origin"]["candidate_id"]),
                         ("candidate", self.run_id, self.a))
        self.assertEqual(route["limits"]["kv_tokens"], 8192)
        self.assertEqual(route["checkpoint"]["path"], str(self.model))
        from crit_api.routed import RoutedEngine
        served = RoutedEngine(engine.folder, host_limit=1 << 20, device_limit=1 << 20)
        self.addCleanup(served.close)
        served.open()
        status, assistant, _ = served.generate([{"role": "user", "content": "hello"}], 16, threading.Event())
        self.assertEqual((status, json.loads(assistant)["weights"]), ("completed", "synthetic input, not a model"))

    def test_a_run_onto_an_engine_of_its_own_model_starts_from_that_route_and_is_derived(self):
        added = self.add_selected()
        folder = Path(added["folder"])
        view = self.store.create(self.data, None, ("someone/grown", folder))
        onto = view["run"]["spec"]["onto_engine"]
        self.assertEqual((onto["engine"], onto["base"]["route"]), ("someone/grown", added["model"]))
        self.assertEqual(onto["routes"], {added["model"]: added["digest"]})
        directory = self.store.directory(view["run"]["run_id"])
        self.assertEqual(package_digest(directory / onto["package"]), added["digest"])
        request = (directory / "agent_request.md").read_text(encoding="utf-8")
        # The engine's one route is this run's model's: the run starts from it, and its candidate replaces it.
        self.assertTrue(onto["own"])
        self.assertIn("Own route: this run is of a model someone/grown", request)
        self.assertIn("crit engine add someone/grown --workspace", request)
        self.assertIn("--replace", request)
        with patch("crit.run.store.RunStore.get", lambda store, run_id: {
                **view, "errors": [], "state": {**view["state"], "selected_candidate_id": None}}):
            with self.assertRaisesRegex(ValueError, "no selected candidate"):
                from_candidate(self.root / "runs", view["run"]["run_id"])
        with self.assertRaisesRegex(ValueError, "--from-engine.*--onto|not both"):
            self.store.create({**self.data, "origin_engine": {}, "onto_engine": onto})


class RouteUpgradeTests(PlanFixture, unittest.TestCase):
    """crit engine upgrade --run from its plan to the route it becomes, through crit run's own plan and candidates."""

    def grown(self, **changes):
        """An engine whose route one@BF16 is the run's first candidate and whose route two@BF16 holds a newer sampler,
        which `changes` say was measured in its engine (none: only newer). Returns (engine, workspace)."""
        first = self.first()["candidate_id"]
        self.store.seal(self.run_id, first, "built")
        engine = Engine.create(self.root / "engine", "someone/grown", GPU)
        source = from_candidate(self.store.root, self.run_id, first)
        engine.add(source["package"], "one@BF16", checkpoint=source["checkpoint"], limits=source["limits"],
                   origin=source["origin"], gpu=GPU)
        self.newer(engine, "a newer sampler")
        report = self.root / "ablation-attempt-0009.json"
        report.write_text("{}", encoding="utf-8")
        rows = [{"path": str(report), "attempt": "attempt-0009", "verdict": "pays", "in_engine": changes, "alone": {}}]
        ablations = patch("crit.engine.improve.ablations", lambda engine, route, plugin, workspace=None:
                          rows if changes and route == "two@BF16" else [])
        ablations.start()
        self.addCleanup(ablations.stop)
        return engine, self.store.root

    def newer(self, engine, note):
        """Route two@BF16 with other bytes of the sampler."""
        other = package(self.root / note.replace(" ", "-"))
        with open(other / "plugins" / "toy-sampler" / "plugin.py", "a", encoding="utf-8", newline="\n") as file:
            file.write(f"\n# {note}\n")
        held = "two@BF16" in engine.route_keys()
        model = self.root / "models" / "two"
        if not held:
            checkpoint(model, "second synthetic model")
        engine.add(other, "two@BF16", checkpoint={"model": "two@BF16", "path": str(model), "files": inventory(model)},
                   limits={"kv_tokens": 4096, "vram_headroom_bytes": 1 << 30, "ram_headroom_bytes": 1 << 30}, gpu=GPU,
                   origin={"kind": "package"}, replace=held)

    def qualified(self, candidate_id):
        """The candidate with every check, a benchmark and its seal."""
        self.serve_checked(candidate_id)
        folder = self.directory / "candidates" / candidate_id
        checks = self.checks({"candidate_id": candidate_id}, read_json(folder / "package" / "manifest.json"))
        self.store.append(self.run_id, candidate_id, "benchmark",
                          self.benchmark_data(read_json(folder / "package" / "manifest.json"), checks))
        self.store.seal(self.run_id, candidate_id, "completed")

    def test_an_upgrade_from_its_plan_through_a_failed_draft_and_its_fix_to_the_route(self):
        engine, runs = self.grown(decode=0.05, prefill=0.3)
        before = engine.route("one@BF16")["digest"]
        result = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16")
        self.assertEqual((result["run"]["plan_id"], result["run"]["candidate_id"]), ("plan-0002", "candidate-0002"),
                         "crit run takes the plan and the proposal as they are")
        self.assertEqual(self.store.next(self.run_id)["candidate"], "candidate-0002")
        found = routing_finish(engine, "one@BF16", runs)
        self.assertEqual((found["outcome"], found["candidate_id"]), ("open", "candidate-0002"))
        self.assertIn("not sealed yet", found["next"])
        self.package({"candidate_id": "candidate-0002"})
        self.store.seal(self.run_id, "candidate-0002", "check_failed", {"message": "the fixture's serve --check"})
        found = routing_finish(engine, "one@BF16", runs)
        self.assertEqual(found["outcome"], "open", "a failed draft is not the upgrade's verdict: its plan takes a fix")
        self.assertIn("same plan", found["next"])
        fix = self.candidate(plan_id="plan-0002", parent_candidate_id="candidate-0001")["candidate_id"]
        self.qualified(fix)
        found = routing_finish(engine, "one@BF16", runs, "candidate-0002")   # the upgrade that draft was made for
        self.assertTrue(found["next"].endswith(f"select --candidate {fix}"), found["next"])
        self.store.select(self.run_id, fix)
        found = routing_finish(engine, "one@BF16", runs)
        route = engine.route("one@BF16")
        self.assertEqual((found["outcome"], found["replaced"], route["origin"]["candidate_id"]),
                         ("replaced", before, fix))
        again = routing_finish(engine, "one@BF16", runs)
        self.assertEqual((again["outcome"], again["candidate_id"]), ("replaced", fix))
        self.assertIn("closed already", again["detail"])
        self.assertEqual(engine.route("one@BF16")["added_at"], route["added_at"], "nothing is moved twice")

    def test_an_upgrade_is_never_told_by_another_ones_candidate(self):
        engine, runs = self.grown(decode=0.05, prefill=0.3)
        first = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16")["run"]
        self.on_ladder(first["candidate_id"])   # sealed built: it cannot qualify
        self.assertEqual(routing_finish(engine, "one@BF16", runs)["outcome"], "not_qualified")
        tried = improve.declined(engine, "one@BF16")
        self.assertEqual([plugin for plugin, _ in tried], ["plugins/toy-sampler"])
        self.newer(engine, "the newest sampler")
        with patch("crit.engine.improve.ablations", lambda *args, **options: []):
            second = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16")
        self.assertIn("changes no KPI by more than its noise", second["run"]["plan_refused"])
        found = routing_finish(engine, "one@BF16", runs)
        self.assertEqual((found["outcome"], found["candidate_id"]), ("open", None), "the first one's is not its own")
        self.assertEqual(improve.declined(engine, "one@BF16"), tried)
        with self.assertRaisesRegex(ValueError, "no upgrade that made candidate-0009"):
            routing_finish(engine, "one@BF16", runs, "candidate-0009")

    def test_a_route_that_moved_on_is_not_put_back_by_an_older_upgrade(self):
        engine, runs = self.grown(decode=0.05, prefill=0.3)
        made = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16")["run"]["candidate_id"]
        self.qualified(made)
        self.store.select(self.run_id, made)
        moved = package(self.root / "moved")
        (moved / "plugins" / "toy-kv" / "plugin.py").open("a", encoding="utf-8").write("\n# another change\n")
        engine.add(moved, "one@BF16", origin={"kind": "package"}, gpu=GPU, replace=True)
        with self.assertRaisesRegex(ValueError, "one@BF16 has moved on since this upgrade started"):
            routing_finish(engine, "one@BF16", runs)

    def test_a_spent_budget_takes_an_upgrade_only_with_the_users_approval(self):
        self.recreate(candidate_budget=1)
        engine, runs = self.grown(decode=0.05, prefill=0.3)
        refused = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16")
        self.assertIn("candidate budget", refused["run"]["refused"])
        self.assertIn("--approved-by NAME", refused["next"][0])
        self.assertEqual(improve.history(engine, "one@BF16"), [], "nothing started")
        self.assertEqual(len(self.store.get(self.run_id)["state"]["plans"]), 1)
        result = routing_upgrade(engine, "one@BF16", None, None, runs, "two@BF16", "Yan")
        self.assertEqual((result["run"]["candidate_id"], result["run"]["resumed"]["approved_by"]),
                         ("candidate-0002", "Yan"))
        self.assertEqual(self.store.get(self.run_id)["segment"]["limits"]["candidate_budget"], 1)
        (started,) = improve.history(engine, "one@BF16")
        self.assertEqual(started["approved_by"], "Yan")


if __name__ == "__main__":
    unittest.main()
