"""A candidate's prompt step projected from its parent's records before a build (crit.run.projection), on the
figures real engine builds recorded: their serve --check reports and their packages' spans calibrations."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "cli"): sys.path.insert(0, str(ROOT / _folder))

from crit.run import projection
from crit.run.checks import step_memory_item

GIB = 2 ** 30
VRAM_HEADROOM = GIB // 4     # the runs' vram_headroom_bytes
LIMIT = 1.5                  # crit_core.machine.step_time_limit() under WSL: 0.75 of Windows' 2 s TDR

# Qwen3.8-27B (2026-12-11), candidate-0007: its serve --check report's items as crit 0.29 wrote them. Its package
# records no decisions, and candidate-0011, the same engine with prefill_chunk 2048, lost the GPU to Windows' TDR at
# a 200k prompt step.
QWEN_27B = [
    {"name": "full_context_prompt_step", "state": "passed",
     "detail": "the slowest of 392 prompt steps, up to a 199,965-token prompt, took 0.532 s; a cancel settles between "
               "steps and crit serve retires the host after 1 s", "seconds": 122.7},
    {"name": "step_memory", "state": "passed",
     "detail": "every step's segments within the arena and the headroom (1073 steps, arena 286 MiB, least free 1090 "
               "MiB; memory outside the engine held 2,062 to 2,062 MiB, its growth set aside)"}]
QWEN_27B_OPTIONS = {"mtp": True, "kv_margin": 1024, "prompt_cache_host_share": 0}

# Nemotron Super VL (2026-11-29), candidate-0009, whose child candidate-0010 set prefill_chunk 2048: its arena went
# from 317 to 572 MiB and step_memory failed.
NEMOTRON = [
    {"name": "full_context_prompt_step", "state": "passed",
     "detail": "the slowest of 212 prompt steps, up to a 199,974-token prompt, took 0.660 s; a cancel settles between "
               "steps and crit serve retires the host after 1 s"},
    {"name": "step_memory", "state": "passed",
     "detail": "every step's segments within the arena and the headroom (793 steps, arena 317 MiB, least free 294 MiB; "
               "memory outside the engine held 2,136 to 2,143 MiB, its growth set aside)"}]
NEMOTRON_OPTIONS = {"context": 200000, "mtp": False, "activations_mib": 512}

# NemoChonk Nano (2026-12-17), candidate-0005: its package's spans decision and its serve --check report.
NEMOCHONK_SPANS = {"name": "spans", "plugin": "model-template", "key": {"chunk": 512, "context": 200000},
                   "choice": {"a": 0.002739, "b": 1.494e-10, "c": 0.5032, "m": 491500.0}}
NEMOCHONK_LOWER = {"name": "spans", "plugin": "model-template", "key": {"chunk": 512, "context": 49152},
                   "choice": {"a": 0.002539, "b": 1.766e-09, "c": 0.3695, "m": 491500.0}}
NEMOCHONK = [
    {"name": "full_context_prompt_step", "state": "passed",
     "detail": "the slowest of 211 prompt steps, up to a 199,973-token prompt, took 0.586 s; a cancel settles between "
               "steps and crit serve retires the host after 1 s", "seconds": 102.187},
    {"name": "step_memory", "state": "passed",
     "detail": "every step's segments within the arena and the headroom (376 steps, arena 380 MiB, least free 302 MiB; "
               "memory outside the engine held 2,755 to 2,757 MiB, its growth set aside)"}]
NEMOCHONK_OPTIONS = {"mtp": True, "width": 3, "widths": "1,2,3", "width_policy": "rate"}

# Qwen4-35B's published engine (mtp-rate-captured-2k-chunks): its spans decision, calibrated at a 2,048-row chunk.
QWEN4_SPANS = {"name": "spans", "plugin": "model-template", "key": {"chunk": 2048, "context": 200000},
               "choice": {"a": 2.496e-05, "b": 1.608e-10, "c": 0.1528, "m": 258000.0}}


def configuration(model, options, decisions=None):
    found = {"plugins": {"use": {"model": model}, "options": {model: dict(options)}}}
    if decisions:
        found["decisions"] = "decisions.json"
    return found


class ProjectionFixture(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)

    def parent(self, model, options, checks=None, decisions=None, default=512, candidate_id="candidate-0007"):
        """A parent candidate's records as a run keeps them: candidate.json, its package (the models core's manifest
        with its default prefill_chunk, the decisions record) and its serve --check report."""
        folder = self.root / "candidates" / candidate_id
        (folder / "logs").mkdir(parents=True)
        (folder / "candidate.json").write_text(json.dumps(
            {"candidate_id": candidate_id, "configuration": configuration(model, options, decisions)}))
        toy = ROOT / "inference/starters/plugin-engine/plugins/toy-model"
        core = folder / "package" / "plugins" / model
        shutil.copytree(toy, core, ignore=shutil.ignore_patterns("__pycache__"))
        manifest = json.loads((core / "plugin.json").read_text(encoding="utf-8"))
        manifest["id"], manifest["options"]["prefill_chunk"]["default"] = model, default
        (core / "plugin.json").write_text(json.dumps(manifest))
        if decisions:
            (folder / "package" / "decisions.json").write_text(json.dumps({"decisions": decisions}))
        if checks is not None:
            (folder / "logs" / "serve-check-attempt-0002.json").write_text(json.dumps(
                {"attempt_id": "attempt-0002", "checks": checks}))
        return folder


class RecordTests(ProjectionFixture):
    def test_the_figures_come_from_old_details_and_from_the_new_fields(self):
        self.assertEqual(projection.observed({"checks": QWEN_27B}),
                         {"slowest_seconds": 0.532, "prompt_tokens": 199965, "arena_bytes": 286 * 2 ** 20,
                          "least_free_bytes": 1090 * 2 ** 20, "prompt_step_bytes": None})
        failed = {"name": "step_memory", "state": "failed",
                  "detail": "1 segments past the step arena (a step larger than any the load measured); 1 segments "
                            "that left less free than the VRAM headroom over the check's requests (627 steps, arena "
                            "572 MiB, least free 245 MiB; memory outside the engine held 2,144 to 2,152 MiB, its growth "
                            "set aside; the most a step took, by kind: prompt 586 MiB, score 47 MiB). Core's arena"}
        self.assertEqual(projection.observed({"checks": [failed]})["prompt_step_bytes"], 586 * 2 ** 20)
        # serve --check's items carry the figures themselves now
        item = step_memory_item([{"steps": {"steps": 10, "arena": 300 << 20, "least_free": 900 << 20,
                                            "most": {"prompt": 250 << 20}}}])
        self.assertEqual((item["arena_bytes"], item["least_free_bytes"], item["most_bytes"]),
                         (300 << 20, 900 << 20, {"prompt": 250 << 20}))
        found = projection.observed({"checks": [item, {"name": "full_context_prompt_step", "state": "passed",
                                                       "detail": "", "slowest_seconds": 0.5, "prompt_tokens": 1000}]})
        self.assertEqual((found["slowest_seconds"], found["arena_bytes"], found["prompt_step_bytes"]),
                         (0.5, 300 << 20, 250 << 20))

    def test_the_parent_chunk_is_its_option_or_its_models_cores_default_or_its_calibrations(self):
        record = projection.parent_record(self.parent("qwen3-5-model", QWEN_27B_OPTIONS, QWEN_27B))
        self.assertEqual((record["chunk"], record["costs"], record["missing"]), (512, None, []))
        other = projection.parent_record(self.parent("nemochonk-model", NEMOCHONK_OPTIONS, NEMOCHONK,
                                                     [NEMOCHONK_LOWER, NEMOCHONK_SPANS], candidate_id="candidate-0005"))
        self.assertEqual(other["costs"], NEMOCHONK_SPANS["choice"])   # the calibration at the deepest context


class ProjectionTests(ProjectionFixture):
    def project(self, folder, model, options, limit=LIMIT):
        return projection.project(projection.parent_record(folder), configuration(model, options), 200000, VRAM_HEADROOM,
                                  limit)

    def test_qwen_27b_at_2048_rows_passes_the_watchdog_and_budget_shortens_it(self):
        # The TDR build: 0.532 s at 512 rows becomes about 2.1 s at 2,048, past WSL's 1.5 s. Core's guard shortens
        # the deep spans, so the plan is warned, with the chunk that keeps it whole.
        folder = self.parent("qwen3-5-model", QWEN_27B_OPTIONS, QWEN_27B)
        found = self.project(folder, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 2048})
        self.assertEqual(found["state"], "warned")
        self.assertAlmostEqual(found["seconds"], 2.128, places=3)
        self.assertIn("past this host's GPU watchdog limit of 1.50 s", found["detail"])
        self.assertIn("prefill_chunk 1440 or less keeps it whole", found["detail"])
        # With every span the chunk (span_seconds 0) no budget shortens it: refused
        untimed = self.project(folder, "qwen3-5-model",
                               {**QWEN_27B_OPTIONS, "prefill_chunk": 2048, "span_seconds": 0})
        self.assertEqual(untimed["state"], "refused")
        self.assertIn("span_seconds 0 sizes every span at the chunk", untimed["detail"])
        with self.assertRaisesRegex(ValueError, "prompt step is refused before a build: .*prefill_chunk to 1440"):
            projection.check(self.root, "candidate-0007", configuration(
                "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 2048, "span_seconds": 0}), 200000, VRAM_HEADROOM,
                LIMIT)
        # The parent's chunk again: nothing to project; a host without a watchdog judges by the cancel grace
        self.assertEqual(self.project(folder, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 512})["state"],
                         "same")
        linux = self.project(folder, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 2048}, limit=None)
        self.assertEqual(linux["state"], "warned")
        self.assertIn("past the 1 s cancel grace", linux["detail"])
        self.assertEqual(self.project(folder, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 768})["state"],
                         "fits")
        # 1,024 rows: about 1.06 s, within the watchdog's limit and past the cancel grace
        self.assertIn("past the 1 s cancel grace", self.project(folder, "qwen3-5-model", {
            **QWEN_27B_OPTIONS, "prefill_chunk": 1024})["detail"])

    def test_nemotron_at_2048_rows_grows_the_arena_past_the_room_its_parent_left(self):
        folder = self.parent("nemotron-h-model", NEMOTRON_OPTIONS, NEMOTRON, candidate_id="candidate-0009")
        found = projection.project(projection.parent_record(folder),
                                   configuration("nemotron-h-model", {**NEMOTRON_OPTIONS, "prefill_chunk": 2048}),
                                   200000, VRAM_HEADROOM, LIMIT)
        self.assertEqual(found["state"], "warned")
        self.assertEqual((found["parent_arena_bytes"], found["spare_bytes"]), (317 << 20, 38 << 20))
        self.assertIn("step arena grows by 951 MiB", found["detail"])
        self.assertIn("left 38 MiB above the run's VRAM headroom", found["detail"])
        self.assertIn("prefill_chunk 544 or less fits the parent's room", found["detail"])

    def test_nemochonk_with_its_calibration_and_qwen4_at_its_own_chunk(self):
        folder = self.parent("nemochonk-model", NEMOCHONK_OPTIONS, NEMOCHONK, [NEMOCHONK_SPANS],
                             candidate_id="candidate-0005")
        found = self.project(folder, "nemochonk-model", {**NEMOCHONK_OPTIONS, "prefill_chunk": 2048})
        # The form says 6.2 s for a 2,048-row step at 198k tokens: the budget's guard shortens it to ~352 rows
        self.assertEqual((found["state"], found["ratio"]), ("warned", 1.0))
        self.assertAlmostEqual(found["seconds"], 6.17, places=1)
        self.assertIn("shortens the deep spans to about 352 rows", found["detail"])
        # The arena at the calibration's bytes a row: 491,500 x 2,048 x 1.125 = 1,080 MiB against 380 + 46 spare
        self.assertIn("step arena grows by", found["detail"])
        # A shorter chunk than the parent's: no step longer than the parent's budget served, no more memory
        shorter = self.project(folder, "nemochonk-model", {**NEMOCHONK_OPTIONS, "prefill_chunk": 256})
        self.assertEqual(shorter["state"], "fits")
        self.assertEqual(shorter["arena_bytes"], 380 << 20)
        # Qwen4-35B's engine calibrated at 2,048 rows: 4,096 rows at 196k tokens is about 0.39 s
        qwen4 = self.parent("qwen4-model", {}, [dict(NEMOCHONK[0], detail=NEMOCHONK[0]["detail"].replace(
            "0.586", "0.310")), NEMOCHONK[1]], [QWEN4_SPANS], default=512, candidate_id="candidate-0003")
        found = self.project(qwen4, "qwen4-model", {"prefill_chunk": 4096})
        self.assertEqual(found["parent_chunk"], 2048)
        self.assertEqual(found["state"], "warned")   # its arena: 258,000 x 4,096 x 1.125 = 1,134 MiB
        self.assertLess(found["seconds"], 1.0)

    def test_other_options_are_named_unprojected_and_missing_records_say_so(self):
        folder = self.parent("qwen3-5-model", QWEN_27B_OPTIONS, QWEN_27B)
        found = self.project(folder, "qwen3-5-model", {**QWEN_27B_OPTIONS, "exact_rows": 256})
        self.assertEqual((found["state"], found["unprojected"]), ("same", {"qwen3-5-model": ["exact_rows"]}))
        self.assertIn("not projected, as no record of the parent times its steps under them: qwen3-5-model "
                      "exact_rows", found["detail"])
        bare = self.parent("qwen3-5-model", QWEN_27B_OPTIONS, candidate_id="candidate-0002")
        found = self.project(bare, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 2048})
        self.assertEqual(found["state"], "unavailable")
        self.assertIn("lack a serve --check report with the full-context request", found["detail"])
        unverified = self.parent("qwen3-5-model", QWEN_27B_OPTIONS, [
            {"name": "full_context_prompt_step", "state": "unverified", "detail": "no probe"}],
            candidate_id="candidate-0003")
        found = self.project(unverified, "qwen3-5-model", {**QWEN_27B_OPTIONS, "prefill_chunk": 2048})
        self.assertEqual(found["state"], "unavailable")
        self.assertIn("neither a spans calibration nor a full-context step time", found["detail"])
        self.assertIsNone(projection.check(self.root, None, {}, 200000, VRAM_HEADROOM, LIMIT))
        self.assertIsNone(projection.check(self.root, "candidate-0009", {}, 200000, VRAM_HEADROOM, LIMIT))


if __name__ == "__main__":
    unittest.main()
