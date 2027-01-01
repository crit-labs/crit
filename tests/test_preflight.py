"""crit run ... preflight on the CPU: what it plans for small random checkpoints of real architectures (dense, routed
experts, sliding windows with rings, a draft layer, a companion drafter), sized from the run; the cut of those
checkpoints; the library-defaults selection; the time budget; and the records crit run ... show and next read. The
loads themselves need a GPU (the end-of-cycle checks)."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import support.runs  # noqa: F401 - the product folders on sys.path
from support import layouts
from support.tiny_checkpoints import checkpoint
from crit.preflight import candidate, cut, plan, records
from crit.preflight import run as preflight_run
from crit.run.served import smoke_lower
from crit.run.store import RunStore
from crit_core.model import open_model

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = 131072
MIB = 1 << 20


class Tiny:
    """One folder of tiny checkpoints for the module's tests, each written once."""
    folder = None
    made = {}

    @classmethod
    def get(cls, name, **options):
        key = (name, tuple(sorted(options.items())))
        if key not in cls.made:
            if cls.folder is None:
                cls.temp = tempfile.TemporaryDirectory()
                cls.folder = Path(cls.temp.name)
            cls.made[key] = checkpoint(name, cls.folder / f"{name}-{len(cls.made)}", **options)
        if cls.made[key] is None:
            raise unittest.SkipTest(f"transformers lacks the {name} architecture")
        return cls.made[key]


def tearDownModule():
    if Tiny.folder is not None:
        Tiny.temp.cleanup()


class Runs:
    def run_of(self, model, mode="speed", context=CONTEXT):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        store = RunStore(Path(temp.name) / "runs", project=ROOT)
        view = store.create({"model_path": str(model), "correctness_criteria": "preflight test", "kv_tokens": context,
                             "quality_mode": mode})
        return store, view["run"]


def placement(share):
    experts = 1000 * MIB
    return {"scenario": "sparse_device_host", "bytes": {"experts": experts, "experts_on_device": int(share * experts)}}


class PlanTests(Runs, unittest.TestCase):
    def plan(self, name, mode="speed", context=CONTEXT, placement=None, companion=False, data=True, **options):
        model = Tiny.get(name, **options)
        _, run = self.run_of(model, mode, context)
        return plan.plan_loads(run, candidate.facts(model), placement, companion, data)

    def test_a_dense_checkpoint_takes_one_load_of_every_general_scenario_sized_from_the_run(self):
        found = self.plan("dense")
        self.assertEqual([load.name for load in found.loads], ["speed/natural"])
        load = found.loads[0]
        self.assertEqual(load.extras, {"short", "cancel", "followup", "concurrency", "32k", "lower", "same",
                                       "precheck"})
        self.assertEqual((load.sizes.context, load.sizes.long, load.sizes.lower, load.sizes.cancel,
                          load.sizes.followup, load.sizes.calibrate),
                         (CONTEXT, 32768, smoke_lower(CONTEXT), 65536, 4096, True))
        self.assertEqual((load.share, load.smoke, load.precheck), (None, True, True))
        left = dict(found.left_out)
        self.assertIn("draft layer", left["drafting_draft_layer"])
        self.assertIn("routes no experts", left["pressure"])

    def test_a_short_context_leaves_out_what_it_cannot_hold_and_sizes_the_rest_within_it(self):
        found = self.plan("dense", context=16384)
        load = found.loads[0]
        self.assertNotIn("32k", load.extras)
        self.assertIn("prompt_32k", dict(found.left_out))
        self.assertEqual((load.sizes.cancel, load.sizes.long, load.sizes.lower), (16384 - 1024, 16384 - 1024, 5120))
        tiny = self.plan("dense", context=5000)
        self.assertNotIn("lower", tiny.loads[0].extras)   # smoke's lower context is its floor, 5,120: none lower
        self.assertIn("same", tiny.loads[0].extras)   # a close and reopen at the run's context holds at any context
        self.assertEqual(tiny.loads[0].sizes.followup, 2500)

    def test_the_quality_mode_is_the_runs(self):
        self.assertEqual([load.mode for load in self.plan("dense", mode="preserve").loads], ["preserve"])

    def test_routed_experts_add_a_pressure_load_at_the_whole_models_share_on_the_device(self):
        found = self.plan("routed", placement=placement(0.6))
        self.assertEqual([load.name for load in found.loads], ["speed/natural", "speed/pressure"])
        pressed = found.loads[1]
        self.assertAlmostEqual(pressed.share, 0.6, places=3)
        self.assertEqual(pressed.extras, {"short", "ladder", "cancel", "smoke", "32k"})
        self.assertEqual((pressed.smoke, pressed.precheck), (False, False))
        fits = self.plan("routed", placement=placement(1.0))
        self.assertEqual(len(fits.loads), 1)
        self.assertIn("fit the device", dict(fits.left_out)["pressure"])
        unsized = self.plan("routed", placement={"scenario": None, "reason": "no device"})
        self.assertIn("device file", dict(unsized.left_out)["pressure"])

    def test_sliding_windows_size_the_follow_up_past_their_ring(self):
        found = self.plan("windows", window=4096)
        self.assertEqual(found.loads[0].sizes.followup, 8192)
        self.assertIn("followup", found.loads[0].extras)
        self.assertEqual(self.plan("windows", window=24).loads[0].sizes.followup, 4096)

    def test_a_draft_layer_drafts_and_a_companion_drafter_drafts_through_its_plugin(self):
        self.assertIn("drafting", self.plan("draft").loads[0].extras)
        found = self.plan("dense", companion=True)
        self.assertIn("companion", found.loads[0].extras)
        self.assertNotIn("drafting", found.loads[0].extras)

    def test_without_crit_evals_data_there_is_no_precheck(self):
        found = self.plan("dense", data=False)
        self.assertFalse(found.loads[0].precheck)
        self.assertIn("precheck", dict(found.left_out))


class SelectionTests(unittest.TestCase):
    def test_the_library_defaults_follow_the_checkpoints_facts(self):
        dense, _ = candidate.library_selection(Tiny.get("dense"))
        self.assertEqual(dense["use"], {"model": "llama-qwen3-model", "placement": "device-placement",
                                        "projections": "projections-dense", "attention": "partitioned-attention",
                                        "kv_cache": "attention-state", "sampler": "token-constraints",
                                        "norms": "fused-norms", "embeddings": "lookup-table-rows"})
        self.assertEqual(dense["options"], {})
        routed, plugins = candidate.library_selection(Tiny.get("routed"), tables_off_device=True)
        self.assertEqual({slot: routed["use"][slot] for slot in ("router", "experts", "expert_source")},
                         {"router": "topk-router", "experts": "expert-offload", "expert_source": "expert-tensors"})
        self.assertEqual(routed["options"]["attention-state"], {"elastic": True})
        self.assertEqual(routed["options"]["device-placement"], {"off_device": "tables."})
        self.assertIn("score_before_selection", routed["options"]["topk-router"])   # the checkpoint's own rule
        self.assertEqual(plugins, list(dict.fromkeys(routed["use"].values())))
        draft, plugins = candidate.library_selection(Tiny.get("draft"))
        self.assertEqual((draft["use"]["drafter"], draft["use"]["recurrence"]),
                         ("greedy-head-drafter", "sequential-recurrence"))
        self.assertEqual(draft["options"]["qwen3-5-model"], {"mtp": True})
        self.assertEqual(plugins[-1], candidate.SEAM_DRAFTER)
        companion, plugins = candidate.library_selection(Tiny.get("dense"), companion=True)
        self.assertNotIn("drafter", companion["use"])   # a variant of the load drafts with it
        self.assertEqual(plugins[-1], candidate.COMPANION_DRAFTER)
        # A model plugin whose layout reads a companion as its own draft block drafts through the model's draft head
        sliding = candidate.facts(Tiny.get("windows"))
        self.assertEqual(sliding["draft_companion"], "gemma4_assistant")
        _, plugins = candidate.library_selection(Tiny.get("windows"), sliding, companion=True)
        self.assertEqual(plugins[-1], candidate.DEVICE_DEFAULTS["drafter"])

    def test_a_slot_the_model_plugin_requires_is_filled_whatever_the_config_says(self):
        # inkling2-loop-model runs its short convolutions through the recurrence slot; its config names no
        # linear-attention layer
        found = {**candidate.facts(Tiny.get("routed")), "model_plugin": "inkling2-loop-model"}
        self.assertFalse(found["recurrent"])
        selection, plugins = candidate.library_selection(Tiny.get("routed"), found)
        self.assertEqual(selection["use"]["recurrence"], "sequential-recurrence")
        self.assertEqual(selection["options"]["sequential-recurrence"], {"elastic": True})
        self.assertIn("sequential-recurrence", plugins)

    def test_every_layer_kind_the_checkpoint_declares_gets_an_attention_plugin_that_serves_it(self):
        # partitioned-attention provides no attention:sliding: a sliding-window checkpoint takes softmax-attention,
        # whose manifest provides every fact its layers need, and the selection's model plugin loads beside it
        sliding = candidate.facts(Tiny.get("windows"))
        self.assertIn("sliding_attention", sliding["layer_kinds"])
        self.assertEqual(candidate.needed_facts(sliding)["attention"], {"attention:sliding"})
        selection, plugins = candidate.library_selection(Tiny.get("windows"), sliding)
        self.assertEqual(selection["use"]["attention"], "softmax-attention")
        self.assertIn("softmax-attention", plugins)
        from crit.plugins import library
        provides = set(library()[selection["use"]["attention"]]["provides"])
        self.assertLessEqual(candidate.needed_facts(sliding)["attention"], provides)
        # a dense checkpoint keeps the device default; latent attention and sinks are needs too
        dense = candidate.facts(Tiny.get("dense"))
        self.assertEqual(candidate.needed_facts(dense)["attention"], set())
        self.assertEqual(candidate.needed_facts({"latent": True, "sinks": True})["attention"],
                         {"attention:latent", "attention:sinks"})
        self.assertEqual(candidate.serving("attention", {"attention:latent"}), "softmax-attention")
        with self.assertRaisesRegex(ValueError, "no library plugin of the attention slot provides attention:nothing"):
            candidate.serving("attention", {"attention:nothing"})

    def test_several_updates_a_token_take_the_recurrence_that_counts_them(self):
        draft = Tiny.get("draft")
        found = candidate.facts(draft)
        self.assertEqual((found["householder"], candidate.needed_facts(found)["recurrence"]), (1, set()))
        with mock.patch("crit.models.options_for", return_value={}):
            selection, plugins = candidate.library_selection(draft, {**found, "householder": 3, "routed": True})
        self.assertEqual(selection["use"]["recurrence"], "householder-recurrence")
        self.assertEqual(selection["options"]["householder-recurrence"], {"elastic": True})
        self.assertIn("householder-recurrence", plugins)

    def test_recurrent_states_are_elastic_beside_an_expert_cache_as_the_kv_pools_are(self):
        draft = Tiny.get("draft")
        found = {**candidate.facts(draft), "routed": True}
        with mock.patch("crit.models.options_for", return_value={}):
            selection, _ = candidate.library_selection(draft, found)
        self.assertEqual(selection["options"]["attention-state"], {"elastic": True})
        self.assertEqual(selection["options"]["sequential-recurrence"], {"elastic": True})

    def test_a_gguf_takes_the_projections_of_its_stored_blocks(self):
        found = {**candidate.facts(Tiny.get("dense")), "stored": ["stored:gguf"]}
        selection, plugins = candidate.library_selection(Tiny.get("dense"), found)
        self.assertEqual(selection["use"]["projections"], "gguf-projections")
        self.assertIn("gguf-projections", plugins)

    def test_a_checkpoint_no_model_plugin_serves_is_refused_by_name(self):
        found = {**candidate.facts(Tiny.get("dense")), "model_plugin": None}
        with self.assertRaisesRegex(ValueError, "no finished model plugin"):
            candidate.library_selection(Tiny.get("dense"), found)


class CutTests(unittest.TestCase):
    def test_the_default_cut_keeps_the_first_layer_of_every_kind_the_draft_layer_and_links_whole_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            windows = cut.cut(Tiny.get("windows", window=24), Path(folder, "windows"))
            self.assertEqual(windows["layers"], [0, 1, 2])   # up to the first full layer, the period kept
            config = json.loads(Path(folder, "windows", "config.json").read_text(encoding="utf-8"))
            text = config.get("text_config") or config
            self.assertEqual(text["layer_types"], ["sliding_attention", "sliding_attention", "full_attention"])
            draft = cut.cut(Tiny.get("draft"), Path(folder, "draft"), draft_prefixes=("mtp.",))
            self.assertEqual(draft["layers"], [0, 1, 2, 3])   # one full layer in four: the whole period
            self.assertIn("mtp.safetensors", draft["linked"])   # kept whole under its own names: the same file
            self.assertTrue(any(name.startswith("mtp.") for name in open_model(Path(folder, "draft")).tensors))
            dense = cut.cut(Tiny.get("dense"), Path(folder, "dense"))
            self.assertEqual(dense["layers"], [0])
            self.assertEqual(json.loads(Path(folder, "dense", "config.json").read_text())["num_hidden_layers"], 1)
            self.assertTrue(Path(folder, "dense", "tokenizer.json").is_file())


    def test_a_cut_renumbers_the_sliding_layers_ids_and_the_applications_the_checkpoints_drafter_reads(self):
        config = {"text_config": {"num_hidden_layers": 12, "hidden_size": 8, "num_attention_heads": 2,
                                  "vocab_size": 16, "sliding_window_size": 4,
                                  "local_layer_ids": [0, 1, 3, 4, 5, 6, 8, 9, 10],
                                  "loop_config": {"core_start": 4, "core_end": 8, "num_passes": 3}},
                  "draft": {"reads": [2, 9, 15, 20]}}   # layer 2; the loop's 2nd pass at 5, 3rd at 7; the final row
        plugin = {"layout": {"draft": {"config": "draft", "keys": {"tap_layers": "reads"}}}}
        self.assertEqual(cut.tap_key(plugin), ("draft", "reads"))
        self.assertIsNone(cut.tap_key({"layout": {"draft": {"config": "draft"}}}))
        layers = [0, 1, 2, 4, 5, 6, 8, 11]
        found = cut.Cut(layers, 12, taps=cut.tap_key(plugin)).config(config)
        self.assertEqual(found["text_config"]["local_layer_ids"], [0, 1, 3, 4, 5, 6])
        self.assertEqual(found["draft"]["reads"], [2, 7, 11, 14])   # 7 went: the same pass at the nearest layer, 6
        self.assertEqual(config["draft"]["reads"], [2, 9, 15, 20])

    def test_a_cut_moves_the_tensors_the_layout_reads_as_a_layers_and_keeps_the_kept_loop_layers_rows(self):
        from crit_core.model.safetensors import header, inspect_safetensors
        config = {"num_hidden_layers": 6, "hidden_size": 2, "num_attention_heads": 1, "vocab_size": 16,
                  "loop_config": {"core_start": 2, "core_end": 5, "num_passes": 2}}
        rules = [[r"^mix\.queries\.(\d+)$", r"layers.\1.attention_input.query", 1],
                 ["cross_queries$", "message_input.query"]]
        names = {"mix.queries.0": (2,), "mix.queries.1": (2,), "mix.queries.3": (2,), "mix.queries.4": (2,),
                 "mix.queries.2": (2,), "layers.4.w": (2,), "cross_queries": (6, 2), "other": (6, 2)}
        plan_ = cut.Cut([0, 1, 2, 4, 5], 6)
        moved, kept = cut.tensor_plan(names, config, plan_, rules, ("message_input.query",))
        # queries.N is layer N + 1's: layer 3's goes, 4's and 5's take the names of the new layers 3 and 4
        self.assertEqual(moved, {"mix.queries.0": "mix.queries.0", "mix.queries.1": "mix.queries.1",
                                 "mix.queries.2": None, "mix.queries.3": "mix.queries.2",
                                 "mix.queries.4": "mix.queries.3"})
        self.assertEqual(kept, {"cross_queries": [(0, 2), (4, 6)]})   # loop layers 2 and 4 of 2 to 4, two rows each
        with self.assertRaisesRegex(ValueError, "5 rows"):
            cut.tensor_plan({"cross_queries": (5, 2)}, config, plan_, rules, ("message_input.query",))
        self.assertIn("message_input.query", cut.loop_rows())
        with tempfile.TemporaryDirectory() as folder:
            source, made = Path(folder, "a.safetensors"), Path(folder, "b.safetensors")
            rows = [("cross_queries", "F32", (6, 2), 48), ("other", "F32", (6, 2), 48)]
            source.write_bytes(header(rows, {}) + bytes(range(96)))
            cut._write_shard(inspect_safetensors(source), made, {"cross_queries": "cross_queries", "other": "other"},
                             ranges=kept)
            found = {tensor.name: tensor for tensor in inspect_safetensors(made).tensors}
            data = made.read_bytes()
            read = {name: data[t.data_begin:t.data_begin + t.nbytes] for name, t in found.items()}
            self.assertEqual((found["cross_queries"].shape, found["other"].shape), ((4, 2), (6, 2)))
            self.assertEqual(read["cross_queries"], bytes([*range(16), *range(32, 48)]))
            self.assertEqual(read["other"], bytes(range(48, 96)))


class BudgetTests(unittest.TestCase):
    def test_a_cut_of_a_looped_decoder_keeps_layers_of_each_part_and_counts_them(self):
        kinds = ["linear_attention", "mlp", "full_attention", "mlp"]
        counted = {"num_hidden_layers": 12, "layer_types": kinds * 3, "n_input_layers": 4, "n_recurrent_layers": 6,
                   "n_output_layers": 2, "n_recurrent_loops": 3}
        bounded = {"num_hidden_layers": 12, "layer_types": kinds * 3, "loop_core_start": 4, "loop_core_end": 10,
                   "loop_num_passes": 3}
        for config, stated in ((counted, {"n_input_layers": 3, "n_recurrent_layers": 3, "n_output_layers": 2}),
                               (bounded, {"loop_core_start": 3, "loop_core_end": 6})):
            with self.subTest(config=sorted(stated)):
                layers = cut.default_layers(config)
                self.assertEqual(layers, [0, 1, 2, 4, 5, 6, 10, 11])
                found = cut.Cut(layers, 12).config(config)
                self.assertEqual({key: found[key] for key in stated}, stated)
                self.assertEqual((found["num_hidden_layers"], len(found["layer_types"])), (8, 8))
        self.assertEqual(cut.default_layers({"num_hidden_layers": 12, "layer_types": kinds * 3}), [0, 1, 2])

    def test_a_scenario_runs_only_where_its_estimate_fits_what_is_left(self):
        now = [0.0]
        budget = plan.Budget(100, {"prompt_32k": 50.0}, clock=lambda: now[0])
        self.assertTrue(budget.fits("prompt_32k"))
        now[0] = 60.0
        self.assertFalse(budget.fits("prompt_32k"))
        self.assertTrue(budget.fits("short_request"))   # the default guess, 2 s
        self.assertIn("40 s left", budget.describe("prompt_32k"))

    def test_a_previous_report_measures_each_scenario_and_the_load_less_what_ran_inside_it(self):
        report = {"items": [{"scenario": "speed/natural/load", "state": "passed", "seconds": 300.0},
                            {"scenario": "speed/natural/prompt_32k", "state": "passed", "seconds": 12.0},
                            {"scenario": "speed/natural/smoke_decode_long", "state": "passed", "seconds": 30.0},
                            {"scenario": "speed/natural/precheck/honesty", "state": "passed", "seconds": 40.0},
                            {"scenario": "speed/natural/ready", "state": "info", "seconds": 100.0},
                            {"scenario": "cut", "state": "info", "seconds": 5.0}]}
        found = plan.measured(report)
        self.assertEqual((found["prompt_32k"], found["smoke"], found["precheck"], found["load"]),
                         (12.0, 30.0, 40.0, 300.0 - 82.0))
        load = plan.Load("speed/natural", "speed", {"short", "32k"}, plan.sizes_for(CONTEXT, {}), precheck=True)
        estimate = plan.Budget(900, found).estimate(load)
        self.assertEqual(estimate, 218.0 + 2.0 + 12.0 + 2 * 30.0 + 40.0)

    def test_the_ballast_leaves_the_cut_its_own_room_and_the_whole_models_share_of_its_experts(self):
        basis = {"vram_headroom_bytes": 1, "reserve_bytes": 10, "resident_weight_bytes": 100,
                 "fixed_state_bytes": 1000, "expert_bytes": 10000}
        self.assertEqual(plan.leave_bytes(basis, 2, 50000, 0.5), 1 + 10 + 100 + 1000 + 100000 + 5000)


class RecordTests(Runs, unittest.TestCase):
    def report_for(self, root, model, key=None, failed=False):
        items = [{"scenario": "speed/natural/load", "state": "passed", "seconds": 1.0, "detail": ""},
                 {"scenario": "speed/natural/prompt_cache_followup", "state": "failed" if failed else "passed",
                  "seconds": 1.0, "detail": ""}]
        return records.write(items, records.folder(root, key or records.key(model)), finished_at=records.now())

    def test_a_report_is_keyed_by_crits_code_and_the_checkpoints_revision(self):
        model = Tiny.get("dense")
        self.assertEqual(records.key(model), f"{records.crit_key()}-{records.checkpoint_revision(model)}")
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder, "copy")
            cut.cut(model, copy, [0, 1], link=False)
            self.assertNotEqual(records.checkpoint_revision(copy), records.checkpoint_revision(model))

    def test_show_and_next_name_the_preflight_until_a_report_for_this_crit_and_checkpoint_exists(self):
        from crit.run.cli import main
        from crit.run.state import render
        model = Tiny.get("dense")
        store, run = self.run_of(model)
        root = store.directory(run["run_id"])
        found = store.next(run["run_id"])
        self.assertEqual((found["step"], found["command"].rsplit(" ", 1)[-1]), ("preflight", "preflight"))
        self.report_for(root, model, key="0123456789ab-feedfacecafe")   # another crit's: not this one's
        found = store.next(run["run_id"])
        self.assertEqual(found["step"], "preflight")
        self.assertIn("0123456789ab-feedfacecafe", found["why"])
        self.report_for(root, model, failed=True)
        found = store.next(run["run_id"])
        self.assertEqual(found["step"], "recon")   # a failed scenario is feedback, never a gate
        self.assertEqual(found["state"]["preflight"]["failed_scenarios"], ["speed/natural/prompt_cache_followup"])
        self.assertIn("at the library's defaults: speed/natural/prompt_cache_followup", render(found))
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(["--root", str(store.root), "--id", run["run_id"], "show"]), 0)
        shown = json.loads(output.getvalue())["preflight"]
        self.assertEqual((shown["current"], shown["failed"], shown["report"]),
                         (True, 1, f"preflight/{records.key(model)}/preflight.md"))

    def test_a_model_the_preflight_cannot_cut_takes_no_step(self):
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder, "model.gguf")
            weights.write_bytes(b"GGUF")
            self.assertIsNone(records.brief(folder, weights))

    def test_a_checkpoint_that_is_gone_unfinished_or_damaged_takes_no_step_and_its_preflight_says_why(self):
        with tempfile.TemporaryDirectory() as folder:
            model = layouts.describe(Path(folder, "model"), {"config.json": layouts.CONFIG})
            for path in (Path(folder, "gone"), model):   # no weights yet
                self.assertFalse(records.cuttable(path))
            with self.assertRaisesRegex(ValueError, "is no folder of safetensors weights with a config.json"):
                cut.checkpoint(model)
            (model / "model.safetensors").write_bytes(b"")
            self.assertIsNone(records.brief(folder, model))
            with self.assertRaisesRegex(ValueError, "model.safetensors"):
                cut.cut(model, Path(folder, "cut"))


class PreflightTests(Runs, unittest.TestCase):
    def test_it_cuts_packages_plans_and_serves_each_load_under_the_lock_and_keeps_the_report(self):
        from crit.preflight import scenarios
        model = Tiny.get("dense")
        store, run = self.run_of(model, context=16384)
        served = []

        served_caches, served_plugins = [], []

        def load(report, store_, run_id, candidate_id, prefix, extras, sizes, data, plugin_tests, **options):
            served.append((prefix, sorted(extras), sizes.context, data is not None, options["smoke"]))
            served_caches.append(options["plugin_cache"])
            report.add(prefix + "load", "passed", 1.0, "fixture")
            report.add(prefix + "concurrency", "failed", 1.0, "fixture")

        from crit.preflight import candidate as preflight_candidate
        library_selection = preflight_candidate.library_selection

        def selected(*args, **kwargs):
            found = library_selection(*args, **kwargs)
            served_plugins.append(found[1])
            return found

        locks = []

        @contextlib.contextmanager
        def gpu(shared, label, log=None):
            locks.append((shared, label))
            yield

        recorded_under = []

        def record(store_, run_id, candidate_id, folder, log):   # crit plugins decisions, which loads the engine
            recorded_under.append(list(locks))
            return False

        with mock.patch.object(scenarios, "load", load), mock.patch.object(scenarios, "gpu", gpu), \
                mock.patch("crit.run.recorded.record", record), \
                mock.patch.object(scenarios, "prepare_data", lambda model, data: Path(data)), \
                mock.patch.object(preflight_candidate, "library_selection", selected):
            found = preflight_run.preflight(store, run["run_id"], lock="/tmp/gpu.lock", log=lambda line: None)
        root = store.directory(run["run_id"])
        self.assertEqual(served, [("speed/natural/", ["cancel", "concurrency", "followup", "lower", "precheck",
                                                      "same", "short"], 16384, True, True)])
        self.assertEqual(locks, [("/tmp/gpu.lock", f"crit run preflight {run['run_id']} speed/natural")])
        self.assertEqual(recorded_under, [locks])   # the package carries its timings, taken with the GPU held
        self.assertEqual((found["key"], found["failed"], found["failed_scenarios"]),
                         (records.key(model), 1, ["speed/natural/concurrency"]))
        value = json.loads((records.folder(root, found["key"]) / "preflight.json").read_text(encoding="utf-8"))
        self.assertEqual(value["cut"]["layers"], [0])
        self.assertEqual(value["selection"]["use"]["model"], "llama-qwen3-model")
        names = [item["scenario"] for item in value["items"]]
        self.assertIn("prompt_32k", names)   # left out with why: the context holds none
        self.assertTrue((records.folder(root, found["key"]) / "preflight.md").is_file())
        cache = root / ".plugin-cache" / "preflight" / records.checkpoint_revision(model)
        self.assertTrue((cache / "cut").is_dir())
        built = preflight_run.build_folder(cache, value["selection"], served_plugins[0], value["crit_key"])
        self.assertTrue((built / "runs.json").is_file())
        self.assertEqual(served_caches, [str(built / "plugin-cache")])
        self.assertEqual(store.next(run["run_id"])["step"], "recon")
        self.assertEqual(store.get(run["run_id"])["candidates"], [])   # nothing else recorded

    def test_the_candidates_run_and_plugin_cache_are_keyed_by_crits_code_and_the_selection(self):
        # A preflight after a new crit commit reused the candidate an earlier commit packaged (runs.json keyed by the
        # quality mode alone) and served it without a plugin the new library had.
        cache = Path("cache")
        selection = {"use": {"model": "m", "drafter": None}, "options": {}}
        one = preflight_run.build_folder(cache, selection, ["m"], "aaaa")
        self.assertEqual(one, preflight_run.build_folder(cache, json.loads(json.dumps(selection)), ["m"], "aaaa"))
        self.assertNotEqual(one, preflight_run.build_folder(cache, selection, ["m"], "aaaa-dirty-1234"))
        other = {**selection, "use": {"model": "m", "drafter": "mtp-decode"}}
        self.assertNotEqual(one, preflight_run.build_folder(cache, other, ["m", "mtp-decode"], "aaaa"))
        self.assertEqual(one.parent, cache / "builds")

    def test_the_gpu_lock_is_the_options_then_the_environments_then_the_settings(self):
        with mock.patch.dict("os.environ", {}, clear=False) as environment:
            environment.pop("CRIT_GPU_LOCK", None)
            self.assertEqual(preflight_run.gpu_lock(None, {"gpu_lock": "/x.lock"}), "/x.lock")
            self.assertEqual(preflight_run.gpu_lock("", {"gpu_lock": "/x.lock"}), "")
            environment["CRIT_GPU_LOCK"] = ""   # gpu-job's jobs hold the lock already
            self.assertEqual(preflight_run.gpu_lock(None, {"gpu_lock": "/x.lock"}), "")



class ReopenCloseTests(unittest.TestCase):
    """A reopen scenario judges the engine closes it made (crit serve's last_close, read into Served.closes)."""

    def judged(self, closes):
        from crit.preflight.scenarios import judge_closes
        found = {"state": "passed", "detail": "reopened"}
        judge_closes(found, closes)
        return found

    def test_a_close_that_kept_memory_fails_the_reopen_and_an_unjudged_one_does_too(self):
        returned = {"returned": True, "judged": True, "message": "returned"}
        self.assertEqual(self.judged([returned])["state"], "passed")
        kept = {"returned": False, "judged": True, "message": "elastic range attention-state/pages is open"}
        found = self.judged([returned, kept])
        self.assertEqual(found["state"], "failed")
        self.assertIn("did not return its memory: elastic range attention-state/pages is open", found["detail"])
        self.assertEqual(self.judged([{"returned": None, "message": "not judged"}])["state"], "failed")
        self.assertIn("reported no engine close", self.judged([])["detail"])


class FloorTests(unittest.TestCase):
    """decode_rate and host_memory: what a load must reach where its caller gives Floors, reported only otherwise."""

    def report(self):
        from crit.preflight.scenarios import Report
        return Report(log=lambda line: None)

    def decode(self, floors, seconds):
        from types import SimpleNamespace
        from crit.preflight import scenarios

        class Chat:
            def __init__(self, port):
                self.port = port

            def chat(self, content, max_tokens=16, **extra):
                return {"usage": {"completion_tokens": max_tokens, "prompt_tokens": 20}}, seconds.pop(0)
        report = self.report()
        with mock.patch.object(scenarios, "Chat", Chat):
            scenarios.in_load(report, "p/", SimpleNamespace(current=None), 0, {"decode"},
                              scenarios.Sizes(context=4096), floors=floors)
        return {item["scenario"]: item for item in report.items}["p/decode_rate"]

    def test_a_loads_pressure_and_cache_go_to_the_engines_host(self):
        from crit.preflight import scenarios
        from crit.run import served
        from crit_core.engine import PLUGIN_CACHE
        from crit_plugins.memory import BALLAST
        asked = []

        def serve(store, run_id, candidate_id, ready, variables, **options):
            asked.append((variables, options["check"]))
            ready("the Served", 8123)
            raise ValueError("no engine here")
        report = self.report()
        with mock.patch.object(served, "serve", serve), mock.patch.object(scenarios, "in_load") as in_load, \
                mock.patch.object(scenarios.traceback, "print_exc"):
            for options in ({}, {"leave": 5, "plugin_cache": ""}):
                scenarios.load(report, None, "run", "candidate", "p/", {"short"}, scenarios.Sizes(context=4096),
                               **options)
        self.assertEqual(asked, [({}, True), ({BALLAST: "leave:5", PLUGIN_CACHE: ""}, True)])
        self.assertEqual(in_load.call_args.args[2:4], ("the Served", 8123))
        self.assertEqual({item["scenario"]: item["state"] for item in report.items}["p/load"], "failed")

    def test_a_gate_only_a_whole_model_passes_is_skipped_on_a_cut_and_fails_the_whole_model(self):
        from crit.preflight import scenarios
        from crit.run import served
        items = [{"name": "drafts_accepted", "state": "failed", "detail": "none of 1800 drafts"},
                 {"name": "compiles_after_load", "state": "failed", "detail": "a compile"}]
        for is_cut, want in ((True, "skipped"), (False, "failed")):
            with self.subTest(cut=is_cut), tempfile.TemporaryDirectory() as folder:
                logs = Path(folder) / "candidates" / "candidate" / "logs"
                logs.mkdir(parents=True)
                (logs / "serve-check-attempt-0001.json").write_text(json.dumps({"checks": items}), encoding="utf-8")
                report, store = self.report(), mock.Mock()
                store.directory.return_value = Path(folder)
                with mock.patch.object(served, "serve", return_value={"attempt": {"outcome": "completed"}}):
                    scenarios.load(report, store, "run", "candidate", "p/", {"short"}, scenarios.Sizes(context=4096),
                                   cut=is_cut)
                found = {item["scenario"]: item for item in report.items}
                self.assertEqual(found["p/drafts_accepted"]["state"], want)
                self.assertIn("none of 1800 drafts", found["p/drafts_accepted"]["detail"])
                self.assertEqual(found["p/compiles_after_load"]["state"], "failed")

    def settle(self, details, strict):
        """settle_rounding over failed causal items {name: detail}, the strict engine answering `strict` ({test: state}).
        Returns ({name: state}, the contexts and configurations it opened, the tests it asked)."""
        import crit_smoke
        from crit.preflight import scenarios
        from crit.run import served
        opened, tests = [], []

        class Served:
            def open(self, tokens=None, configuration=None):
                opened.append((tokens, configuration))
                return None, None, 8123

        def serve(store, run_id, candidate_id, ready, stop, variables=None):
            self.assertTrue(stop.is_set())
            ready(Served(), 8123)

        def run(client, only, **options):
            tests.append((sorted(only), options["exactness"]))
            return [{"name": name, "state": strict[name], "detail": "its rows"} for name in sorted(only)]
        items = [{"name": "smoke_rows_valid", "state": "passed", "detail": ""}] + [
            {"name": name, "state": "failed", "detail": detail} for name, detail in details.items()]
        with mock.patch.object(served, "serve", serve), mock.patch.object(crit_smoke, "run", run):
            found = scenarios.settle_rounding(None, "run", "candidate", items, log=lambda line: None)
        return {item["name"]: item["state"] for item in found[1:]}, opened, tests

    def test_a_cuts_prefix_that_matches_with_exact_prompt_rows_parted_by_rounding(self):
        strict = {"exactness": "strict"}
        gap = "510 rows, 28 top-1 disagreements; top-1 disagreements beyond the limit"
        found, opened, tests = self.settle(
            {"smoke_causal": gap, "smoke_causal_long": gap, "smoke_causal@8192": gap, "smoke_isolated": gap},
            {"causal": "passed", "causal_long": "failed"})
        self.assertEqual(found, {"smoke_causal": "skipped", "smoke_causal_long": "failed",   # one the exact rows fail too
                                 "smoke_causal@8192": "skipped", "smoke_isolated": "failed"})
        self.assertEqual(opened, [(None, strict), (8192, strict)])
        self.assertEqual(tests, [(["causal", "causal_long"], "strict"), (["causal"], "strict")])

    def test_a_cuts_prefix_that_parts_in_a_faults_shape_stays_failed_unasked(self):
        from crit_smoke.compare import LEANS, PARTS_AT_END
        for shape in (LEANS, PARTS_AT_END, "judged strictly: the engine asks exact prompt rows"):
            self.assertEqual(self.settle({"smoke_causal": "510 rows; " + shape}, {}),
                             ({"smoke_causal": "failed"}, [], []))

    def test_the_decode_rate_is_the_best_replys_and_fails_under_the_floor(self):
        from crit.preflight.scenarios import DECODE_TOKENS, Floors
        found = self.decode(Floors(decode=30.0), [DECODE_TOKENS / 5.0, DECODE_TOKENS / 40.0, DECODE_TOKENS / 20.0])
        self.assertEqual(found["state"], "passed")
        self.assertIn("40.0 tok/s, the best of 3", found["detail"])
        found = self.decode(Floors(decode=30.0), [DECODE_TOKENS / 5.0, DECODE_TOKENS / 4.0, DECODE_TOKENS / 3.0])
        self.assertEqual(found["state"], "failed")
        self.assertIn("the floor is 30 tok/s", found["detail"])
        self.assertEqual(self.decode(Floors(), [1.0, 1.0, 1.0])["state"], "info")

    def test_host_memory_is_the_least_available_of_each_phase_and_fails_under_the_floor(self):
        from crit.preflight.scenarios import HostWatch
        with tempfile.TemporaryDirectory() as folder:
            meminfo = Path(folder) / "meminfo"

            def available(gib):
                meminfo.write_text(f"MemTotal: {80 << 20} kB\nMemFree: 1 kB\nMemAvailable: {int(gib * (1 << 20))} kB\n")
            available(20)
            with mock.patch.object(HostWatch, "MEMINFO", str(meminfo)):
                watch = HostWatch(every=3600).start()
                available(3.5)
                watch.phase("checks")
                available(9)
                watch.stop()
                self.assertEqual(watch.least, {"load": int(3.5 * (1 << 30)), "checks": int(3.5 * (1 << 30))})
                failed = watch.item(self.report(), "host_memory", 4.0)
                passed = watch.item(self.report(), "host_memory", 3.0)
                info = watch.item(self.report(), "host_memory")
            missing = HostWatch()
            with mock.patch.object(HostWatch, "MEMINFO", str(Path(folder) / "none")):
                skipped = missing.start().item(self.report(), "host_memory", 4.0)
                missing.stop()
        self.assertEqual((failed["state"], passed["state"], info["state"], skipped["state"]),
                         ("failed", "passed", "info", "skipped"))
        self.assertIn("3.5 GiB during the load, 3.5 GiB during the checks, of 80 GiB; the floor is 4 GiB",
                      failed["detail"])


if __name__ == "__main__":
    unittest.main()
