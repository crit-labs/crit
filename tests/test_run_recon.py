"""Model recon: facts gathered from tiny fixture model folders and frozen into candidates; no network, no GPU."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "../crit-eval", "../crit-eval/tests", "kernels", "cli", "tests"): sys.path.insert(0, str(ROOT / _folder))
from core_text_fixtures import llama_files, write_files
from crit.run import recon
from crit.run.cli import main
from crit.run.records import file_sha, read_json
from crit.run.store import RunStore
from support.engines import selection
from support.runs import with_plugins

THINKING = """{%- for message in messages %}<|im_start|>{{ message.role }}
{{ message.content }}<|im_end|>
{% endfor %}{%- if add_generation_prompt %}<|im_start|>assistant
{%- if enable_thinking is defined and not enable_thinking %}<think>

</think>{% endif %}{% endif %}"""


class ReconTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = write_files(self.root / "model", llama_files(**{
            "README.md": "# Fixture model\nUse temperature 0.7 without thinking.\n",
            "config.json": {"architectures": ["FixtureForCausalLM"], "model_type": "fixture", "eos_token_id": 1,
                            "text_config": {"eos_token_id": 4, "vocab_size": 420, "num_hidden_layers": 2,
                                            "rope_scaling": {"type": "yarn", "factor": 4.0}}}}))
        self.store = RunStore(self.root / "runs")
        self.run_id = self.store.create({"model_path": str(self.model), "correctness_criteria": "Fixture gates",
                                         "budget_minutes": 1, "kv_tokens": 8192})["run"]["run_id"]
        self.directory = self.store.directory(self.run_id)

    def candidate(self, configuration):
        captured = self.directory / "captured/input.fixture"
        if not (self.directory / "inputs.json").exists():
            captured.write_text("fixed workload", encoding="utf-8")
            self.store.freeze_inputs(self.run_id, {"hardware_manifest": {"device": "host"},
                "environment_manifest": {"benchmark": "synthetic"}, "case_manifests": {"case-0001": [
                    {"path": "captured/input.fixture", "bytes": captured.stat().st_size, "sha256": file_sha(captured)}]}})
        source = with_plugins(self.root / "source")
        (source / "engine.fixture").write_text("source", encoding="utf-8")
        notes = self.directory / recon.RECON_MD
        if notes.is_file():   # recon.md's plans are written before any candidate
            text = notes.read_text(encoding="utf-8")
            for title in recon.PLANS + (recon.PLACEMENT_PLAN,):
                text = text.replace(f"## {title}\n\nTODO", f"## {title}\n\nWritten for the fixture. TODO")
            notes.write_text(text, encoding="utf-8")
        plan = {"parent_candidate_id": None, "decision": "build", "gaps": [], "levers": [], "rejected": [],
                "needed": {name: {"needed": True, "evidence": "fixture"} for name in ("decode", "prefill")},
                "strategy": {"current": {"name": "fixture", "ceiling": "unknown", "evidence": "fixture"},
                             "alternative": {"name": "none", "ceiling": "unknown", "evidence": "fixture"},
                             "choice": "current", "reason": "fixture"},
                "forecast": None, "gates": "fixture", "prompt_activations": "stored"}
        try:
            plan_id = self.store.plan(self.run_id, plan)["plan_id"]
        except ValueError as error:   # the same open plan recorded again is refused: its candidates build from it
            import re
            found = re.search(r"recorded already, as (plan-\d+)", str(error))
            if found is None:
                raise
            plan_id = found.group(1)
        return self.store.candidate(self.run_id, source, {"label": "Fixture", "rationale": "Recon freezing",
            "strategy": "Fixture", "configuration": {"plugins": selection(), **configuration}, "store_decisions": {},
            "plan_id": plan_id, "lever_fates": {}})

    def test_the_architecture_reads_the_text_section_over_the_root_as_core_does(self):
        # a multimodal wrapper's root names the wrapper; its text model's keys win, nulls left out, under either key
        for key in ("text_config", "llm_config"):
            found = recon._architecture({"model_type": "wrapper", "hidden_size": 8, "vocab_size": 9,
                                         key: {"model_type": "text", "hidden_size": 64, "vocab_size": None}})
            self.assertEqual((found["model_type"], found["hidden_size"]), ("text", 64))
            self.assertNotIn("vocab_size", found)

    def test_the_family_keys_beyond_the_shared_ones_are_listed_outside_the_fingerprint(self):
        # DeepSeek-V4's compressed attention, hyper-connections and indexer keys: none of ARCHITECTURE_KEYS, so
        # recon.md listed nothing about them; ids, bookkeeping and nested configs stay out
        config = {"model_type": "deepseek_v4", "hidden_size": 64, "compress_ratios": list(range(12)), "hc_mult": 4,
                  "index_n_heads": 64, "swiglu_limit": 10.0, "eos_token_id": 1, "transformers_version": "5.20.2",
                  "use_cache": True, "vision_config": {"hidden_size": 8}, "o_lora_rank": None}
        found = recon._config_other(config)
        self.assertEqual(found, {"compress_ratios": {"count": 12, "first": list(range(8))}, "hc_mult": 4,
                                 "index_n_heads": 64, "swiglu_limit": 10.0})
        self.assertNotIn("hc_mult", recon._architecture(config))
        value = self.store.recon(self.run_id)
        self.assertEqual(value["gathered"]["architecture_other"], {})
        notes = (self.directory / recon.RECON_MD).read_text(encoding="utf-8")
        self.assertIn("Other keys the config sets", notes)

    def test_gathers_sampling_stops_template_and_architecture_with_sources(self):
        value = self.store.recon(self.run_id)
        gathered, frozen = value["gathered"], value["frozen"]
        self.assertEqual(gathered["generation"]["sampling"], {"do_sample": True, "temperature": 0.6, "top_p": 0.9})
        self.assertEqual(frozen["sampling"], {"do_sample": True, "temperature": 0.6, "top_p": 0.9})
        self.assertEqual(gathered["eos_token_ids"], [1, 4])
        self.assertEqual(frozen["stop_token_ids"], gathered["stop_token_ids"])
        self.assertIn(4, frozen["stop_token_ids"])
        self.assertEqual(gathered["stop_token_text"]["4"], "<|eot_id|>")
        self.assertEqual(frozen["chat_template"]["name"], "default")
        self.assertEqual(frozen["template_variables"], {})   # a template without a thinking switch
        self.assertEqual(gathered["architecture"]["architectures"], ["FixtureForCausalLM"])
        self.assertEqual(gathered["architecture"]["rope_scaling"], {"type": "yarn", "factor": 4.0})
        self.assertEqual(gathered["architecture"]["num_hidden_layers"], 2)
        self.assertEqual(gathered["model_card"], "README.md")
        sources = {row["path"]: row for row in value["sources"]}
        for name in ("generation_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja",
                     "config.json", "README.md"):
            self.assertEqual(sources[name]["sha256"], file_sha(self.model / name), name)
        notes = (self.directory / recon.RECON_MD).read_text(encoding="utf-8")
        for heading in ("## Sources", "## Model card", "## Reference implementation", "## Decisions"):
            self.assertIn(heading, notes)
        self.assertIn("<|eot_id|>", notes)

    def test_companion_drafters_are_recorded_with_their_taps(self):
        eagle = self.root / "eagle"
        eagle.mkdir()
        (eagle / "config.json").write_text(json.dumps({
            "speculators_model_type": "eagle3", "eagle_aux_hidden_state_layer_ids": [0, 1, 2], "draft_vocab_size": 64,
            "transformer_layer_config": {"num_hidden_layers": 1},
            "speculators_config": {"proposal_methods": [{"speculative_tokens": 3}], "verifier": {"name_or_path": "fixture"}}}),
            encoding="utf-8")
        mtp = self.root / "block"
        mtp.mkdir()
        (mtp / "config.json").write_text(json.dumps({"architectures": ["DFlashDraftModel"], "num_hidden_layers": 1,
                                                     "dflash_config": {"target_layer_ids": [1], "block_size": 4,
                                                                       "mask_token_id": 5}}),
            encoding="utf-8")
        value = self.store.recon(self.run_id, drafters=[eagle, mtp])
        first, second = value["gathered"]["drafters"]
        self.assertEqual((first["kind"], first["taps"], first["draft_vocab_size"], first["speculative_tokens"]),
                         ("eagle3", [0, 1, 2], 64, 3))
        self.assertEqual(first["config_sha256"], file_sha(eagle / "config.json"))
        self.assertEqual((second["kind"], second["taps"], second["drafts_per_pass"]), ("block", [2], 3))
        notes = (self.directory / recon.RECON_MD).read_text(encoding="utf-8")
        self.assertIn(str(eagle), notes)
        self.assertIn("map through d2t", notes)
        deep = self.root / "deep"
        deep.mkdir()
        (deep / "config.json").write_text(json.dumps({"speculators_model_type": "eagle3",
                                                      "eagle_aux_hidden_state_layer_ids": [2, 9]}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reach past"):
            self.store.recon(self.run_id, force=True, drafters=[deep])
        with self.assertRaisesRegex(ValueError, "not a hidden-state drafter"):
            self.store.recon(self.run_id, force=True, drafters=[self.model])

    def test_a_companion_drafter_the_model_plugin_reads_and_the_familys_own_pieces(self):
        # A Gemma 4 config's model plugin (gemma4-model) reads a gemma4_assistant folder as its draft block and holds
        # pieces of its own; a folder of another model_type it does not read.
        model = self.root / "gemma"
        model.mkdir()
        (model / "config.json").write_text(json.dumps({
            "model_type": "gemma4_text", "hidden_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 256, "intermediate_size": 256,
            "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 24}), encoding="utf-8")
        assistant = self.root / "gemma-assistant"
        assistant.mkdir()
        (assistant / "config.json").write_text(json.dumps({"model_type": "gemma4_assistant",
                                                           "backbone_hidden_size": 128}), encoding="utf-8")
        draft = recon._companion_draft(assistant, model)
        self.assertEqual((draft["plugin"], draft["block"], draft["companion"]),
                         ("gemma4-model", "gemma4-assistant", "gemma4_assistant"))
        self.assertIsNone(recon._companion_draft(model, model))
        self.assertIsNone(recon._companion_draft(assistant, self.model))   # its plugin names no companion
        own = recon.family(model)
        self.assertEqual(own["plugin"], "gemma4-model")
        self.assertEqual({(p["kind"], p["id"]) for p in own["pieces"]},
                         {("technique", "shared-kv-attention"), ("technique", "assistant-drafter")})
        (row,) = recon._drafters([assistant], (2, 128), model)
        self.assertEqual((row["kind"], row["read_by"], row["block"], row["drafts_per_pass"]),
                         ("companion draft block", "gemma4-model", "gemma4-assistant", 1))

    def test_a_drafters_target_is_read_through_the_checkpoints_view(self):
        # a text config under llm_config whose layers only their kinds count: the drafter's target layers still known
        nested = {"model_type": "wrapper", "llm_config": {"hidden_size": 64,
                                                          "layers_block_type": ["mamba", "moe", "attention"]}}
        self.assertEqual(recon._target(nested), (3, 64))
        self.assertEqual(recon._target({"num_hidden_layers": 2, "hidden_size": 8}), (2, 8))
        self.assertEqual(recon._target({}), (None, None))

    def test_template_switches_are_listed_and_rerun_needs_force_but_keeps_notes(self):
        (self.model / "chat_template.jinja").write_text(THINKING, encoding="utf-8")
        value = self.store.recon(self.run_id)
        self.assertEqual(value["gathered"]["chat_templates"]["default"]["variables"], ["enable_thinking"])
        # Served with thinking off by default, as crit Eval renders every prompt; requests turn it on.
        self.assertEqual(value["frozen"]["template_variables"], {"enable_thinking": False})
        self.assertIn("Thinking is off by default", (self.directory / recon.RECON_MD).read_text(encoding="utf-8"))
        notes = self.directory / recon.RECON_MD
        notes.write_text("my findings", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--force"):
            self.store.recon(self.run_id)
        self.store.recon(self.run_id, force=True)
        self.assertEqual(notes.read_text(encoding="utf-8"), "my findings")

    def test_a_template_that_spells_thinking_off_as_an_effort_is_served_with_it(self):
        (self.model / "chat_template.jinja").write_text(
            "{{ messages[0].content }}{% if reasoning_effort == 'no_think' %}</think>{% endif %}", encoding="utf-8")
        value = self.store.recon(self.run_id)
        self.assertEqual(value["frozen"]["template_variables"], {"reasoning_effort": "no_think"})
        self.assertIn("Thinking is off by default", (self.directory / recon.RECON_MD).read_text(encoding="utf-8"))

    def test_inputs_are_refused_when_a_case_renders_otherwise_than_candidates_serve_it(self):
        from crit_core.model import open_model
        from crit_core.text import load_model_text
        (self.model / "chat_template.jinja").write_text(THINKING, encoding="utf-8")
        messages = [{"role": "user", "content": "Summarize the maintenance log in three lines."}]
        text = load_model_text(open_model(self.model).files, clock=None)
        thinking = len(text.encode_chat(messages, add_generation_prompt=True, enable_thinking=True))
        self.assertNotEqual(thinking, len(text.encode_chat(messages, add_generation_prompt=True, enable_thinking=False)))
        workload = {"prompt_tokens": thinking, "output_tokens": 16, "concurrency": 1, "repetitions": 1, "warmup_runs": 0,
                    "mode": "resident"}
        run_id = self.store.create({"model_path": str(self.model), "correctness_criteria": "Fixture gates",
                                    "budget_minutes": 1, "kv_tokens": 8192, "workload": workload})["run"]["run_id"]
        directory = self.store.directory(run_id)
        self.store.recon(run_id)   # served with thinking off
        captured = directory / "captured/case-0001/request.json"
        captured.parent.mkdir(parents=True)

        def freeze(request):
            captured.write_text(json.dumps(request), encoding="utf-8")
            return self.store.freeze_inputs(run_id, {"hardware_manifest": {"device": "host"},
                "environment_manifest": {"benchmark": "synthetic"}, "case_manifests": {"case-0001": [
                    {"path": "captured/case-0001/request.json", "bytes": captured.stat().st_size,
                     "sha256": file_sha(captured)}]}})
        with self.assertRaisesRegex(ValueError, rf"case-0001: its captured messages render to \d+ prompt tokens with "
                                                f"template variables .*enable_thinking.*, the workload has {thinking}"):
            freeze({"messages": messages})
        self.assertFalse((directory / "inputs.json").exists())
        self.assertIn("case_manifests", freeze({"messages": messages, "chat_template_kwargs": {"enable_thinking": True}}))

    def test_recon_records_the_placement_scenario_and_asks_for_its_plan(self):
        # A run created with kv_tokens names no device: no scenario, and the placement plan is not required.
        value = self.store.recon(self.run_id)
        self.assertIsNone(value["gathered"]["placement"]["scenario"])
        self.assertIn("names no device file", (self.directory / recon.RECON_MD).read_text(encoding="utf-8"))
        self.assertNotIn(recon.PLACEMENT_PLAN, recon.unfinished(self.directory))
        found = {"scenario": "sparse_device_host", "number": 2, "meaning": "routed experts beyond device memory fit host "
                 "memory", "tokens": 8192, "bytes": {"resident": 6e9, "experts": 70e9, "experts_on_device": 14e9,
                 "experts_off_device": 56e9, "lookup_tables": 51e9, "host_memory_for_weights": 80e9},
                 "lookup_tables": {"bytes": 51e9, "tier": "disk"}, "active_expert_bytes_per_token": 1.6e9,
                 "missed_expert_bytes_per_token": 1.3e9, "rates_gbs": {"device": 1400, "link": 27, "host_memory_read": 45},
                 "plain_pass_floor_ms": {"device": 5.4, "link": 48.1, "cpu": 28.9},
                 "plain_pass_ceiling_tps": {"device": 185.2, "link": 20.8, "cpu": 34.6}}
        (self.directory / recon.RECON_MD).unlink()
        with patch.object(recon, "placement", return_value=found):
            value = self.store.recon(self.run_id, force=True)
        self.assertEqual(value["gathered"]["placement"]["scenario"], "sparse_device_host")
        notes = (self.directory / recon.RECON_MD).read_text(encoding="utf-8")
        self.assertIn("placement sparse_device_host (2)", notes)
        self.assertIn("misses computed on the CPU", notes)
        self.assertIn("device expert cache", notes)
        self.assertIn("a device expert cache that takes every byte the device has free", notes)
        self.assertIn("together they come at most at its read rate", notes)
        self.assertIn("hit rate under real routing is the main lever", notes)
        self.assertIn("no read-ahead", notes)
        self.assertIn(recon.PLACEMENT_PLAN, recon.unfinished(self.directory))
        notes = notes.replace(f"## {recon.PLACEMENT_PLAN}\n\nTODO.", f"## {recon.PLACEMENT_PLAN}\n\nCache and MTP.")
        (self.directory / recon.RECON_MD).write_text(notes, encoding="utf-8")
        self.assertNotIn(recon.PLACEMENT_PLAN, recon.unfinished(self.directory))

    def test_recon_records_smokes_reference_from_evals_reference_scores(self):
        """recon --data copies a few conversations and the reference's log-probability of each answer token from crit
        Eval's prepared data into recon.json, which crit smoke's fluent judges against; on an existing recon.json it
        records only that, and gathering again keeps it for the same checkpoint."""
        from crit_eval import EVAL_DIR, load_json
        from crit_eval.quality import fixed
        from crit_eval.quality.prepare import PREPARED, model_identity
        from crit_eval.quality.reference import REFERENCE_VERSION
        sys.path.insert(0, str(ROOT / "smoke"))
        from crit_smoke.reference import load, validate
        data = self.root / "data"
        data.mkdir()
        identity = model_identity(self.model)
        quality = [{"id": f"c{i}", "set": "conversations", "prompt_ids": [1, 5 + i, 6], "continuation_ids": [7, 8, 9]}
                   for i in range(6)]
        quality.insert(1, {"id": "long", "set": "long-1024", "prompt_ids": [1] * 2000, "continuation_ids": [7]})
        prepared = {"model": identity, "quality": quality, "valid_vocab": 420}
        (data / PREPARED).write_text(json.dumps(prepared), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "holds no reference scores"):
            self.store.recon(self.run_id, data=data)
        self.assertFalse((self.directory / recon.RECON_JSON).exists())
        top_k = load_json(EVAL_DIR / "protocol.json")["quality"]["top_k"]
        scores = {}
        for row in quality:   # position p predicts token p + 1; the answer's tokens read at -1, -2, -3
            n = len(row["prompt_ids"]) + len(row["continuation_ids"])
            target = [-9.0] * (len(row["prompt_ids"]) - 1) + [-1.0 - j for j in range(len(row["continuation_ids"]))]
            scores[row["id"]] = (target, [[7] * top_k] * (n - 1), [[-0.5] * top_k] * (n - 1))
        fixed.write(data, {"model_sha256": identity["sha256"], "reference": REFERENCE_VERSION,
                           **fixed.identity(fixed.texts(prepared), top_k, 420)}, scores)
        self.store.recon(self.run_id)
        notes = self.directory / recon.RECON_MD
        notes.write_text("my findings", encoding="utf-8")
        value = self.store.recon(self.run_id, data=data)   # an existing recon.json: only the reference
        block = validate(value["gathered"]["smoke_reference"])
        self.assertEqual([t["id"] for t in block["texts"]], ["c0", "c1", "c2", "c3"])   # conversations only, 4
        self.assertEqual(block["texts"][0], {"id": "c0", "set": "conversations", "prompt_tokens": 3,
                                             "ids": [1, 5, 6, 7, 8, 9], "target": [-1.0, -2.0, -3.0]})
        self.assertAlmostEqual(block["perplexity"], math.exp(2.0), 3)
        self.assertEqual(block["source"]["model_sha256"], identity["sha256"])
        path = self.directory / recon.RECON_JSON
        self.assertEqual(load(path), block)
        self.assertEqual(recon.smoke_reference_of(self.directory), block)
        self.assertEqual(notes.read_text(encoding="utf-8"), "my findings")
        self.store.recon(self.run_id, force=True)   # gathered again: the same checkpoint keeps its reference
        self.assertEqual(read_json(path)["gathered"]["smoke_reference"], block)
        prepared["model"] = {**identity, "sha256": "0" * 64}
        (data / PREPARED).write_text(json.dumps(prepared), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "prepared from another model"):
            self.store.recon(self.run_id, data=data)

    def test_candidates_freeze_the_recon_block(self):
        self.store.recon(self.run_id)
        path = self.directory / recon.RECON_JSON
        value = read_json(path)
        value["frozen"]["template_variables"] = {"enable_thinking": False}
        path.write_text(json.dumps(value), encoding="utf-8")
        candidate = self.candidate({"batch": 1})
        self.assertEqual(candidate["configuration"]["batch"], 1)
        self.assertEqual(candidate["configuration"]["recon"], value["frozen"])
        self.assertEqual(candidate["extensions"]["recon"], {"path": recon.RECON_JSON, "sha256": file_sha(path),
                                                            "fingerprint_sha256": value["gathered"]["fingerprint"]["sha256"]})
        with self.assertRaisesRegex(ValueError, "differs"):
            self.candidate({"recon": {**value["frozen"], "sampling": {}}})
        self.assertEqual(self.candidate({"recon": value["frozen"]})["configuration"]["recon"], value["frozen"])

    def test_the_sampling_is_the_models_and_recon_says_the_agent_cannot_change_it(self):
        value = self.store.recon(self.run_id)
        self.assertEqual(value["gathered"]["eval_sampling"],
                         {"settings": {"temperature": 0.6, "top_p": 0.9}, "source": "generation_config"})
        notes = (self.directory / recon.RECON_MD).read_text(encoding="utf-8")
        self.assertIn("## Eval sampling", notes)
        self.assertIn("run at `{'temperature': 0.6, 'top_p': 0.9}`, from the model's generation_config.json. "
                      "You cannot change them", notes)
        self.assertIn("## Drafting plan for both decode modes", notes)
        self.assertIn("## Required context\n\nEvery candidate must serve 8,192 tokens of prompt plus output, given "
                      "explicitly as kv_tokens at run create.", notes)
        self.assertIn("You cannot change it: only the user does", notes)
        self.assertIn("Plan the KV cache", notes)
        self.assertIn("token-exact against plain greedy", notes)
        self.assertIn("rejection sampling", notes)
        path = self.directory / recon.RECON_JSON
        edited = read_json(path)
        edited["frozen"]["sampling"] = {"do_sample": True, "temperature": 0.3, "top_p": 0.9}
        path.write_text(json.dumps(edited), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not the engine builder's to change"):
            self.candidate({"batch": 1})

    def test_a_users_eval_sampling_override_is_recorded_served_and_required_of_the_data(self):
        from crit.run import evaluation
        run = self.store.create({"model_path": str(self.model), "correctness_criteria": "Fixture gates",
                                 "budget_minutes": 1, "kv_tokens": 8192,
                                 "eval_sampling": {"settings": "temperature=0.3,top_k=20", "approved_by": "the user"}})["run"]
        self.assertEqual(run["spec"]["eval_sampling"], {"settings": {"temperature": 0.3, "top_k": 20}, "approved_by": "the user"})
        value = self.store.recon(run["run_id"])
        self.assertEqual(value["gathered"]["eval_sampling"]["source"], "override")
        self.assertEqual(value["frozen"]["sampling"], {"do_sample": True, "temperature": 0.3, "top_k": 20})
        self.assertIn("the user's eval_sampling override (approved by the user)",
                      (self.store.directory(run["run_id"]) / recon.RECON_MD).read_text(encoding="utf-8"))
        override = {"sampling": {"temperature": 0.3, "top_k": 20}, "sampling_source": "override"}
        own = {"sampling": {"temperature": 0.6, "top_p": 0.9}, "sampling_source": "generation_config"}
        evaluation.check_sampling(run, override, "DATA", "MODEL")
        with self.assertRaisesRegex(ValueError, "--sampling temperature=0.3,top_k=20"):
            evaluation.check_sampling(run, own, "DATA", "MODEL")
        plain = self.store.get(self.run_id)["run"]
        evaluation.check_sampling(plain, own, "DATA", "MODEL")
        with self.assertRaisesRegex(ValueError, "only the user"):
            evaluation.check_sampling(plain, override, "DATA", "MODEL")
        for bad in ({"settings": "temperature=0.3"}, {"settings": "top_k=20", "approved_by": "the user"}):
            with self.assertRaises(ValueError):
                self.store.create({"model_path": str(self.model), "correctness_criteria": "Fixture gates",
                                   "budget_minutes": 1, "kv_tokens": 8192, "eval_sampling": bad})

    def test_model_folder_requires_recon_and_frozen_block_is_validated(self):
        with self.assertRaisesRegex(ValueError, "Run recon before the first candidate"):
            self.candidate({"batch": 1})
        self.assertEqual(list((self.directory / "candidates").iterdir()), [])
        self.store.recon(self.run_id)
        path = self.directory / recon.RECON_JSON
        value = read_json(path)
        value["frozen"]["stop_token_ids"] = ["<|eot_id|>"]
        path.write_text(json.dumps(value), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stop_token_ids"):
            self.candidate({"batch": 1})

    def test_a_lone_gguf_gathers_the_files_its_metadata_derives(self):
        from test_eval_gguf import gguf_folder
        (self.root / "gguf").mkdir()
        model = gguf_folder(self.root / "gguf", config=None) / "model-IQ3_S.gguf"
        rows, gathered, frozen = recon.gather(model)
        self.assertEqual(gathered["derived_files"], ["chat_template.jinja", "config.json", "generation_config.json",
                                                     "tokenizer.json", "tokenizer_config.json"])
        self.assertEqual((gathered["architecture"]["model_type"], gathered["eos_token_ids"]), ("qwen3_5_text", [2, 0]))
        self.assertEqual((frozen["chat_template"]["name"], frozen["stop_token_ids"]), ("default", [2, 0]))
        self.assertIn("came from the weights' own metadata", recon.scaffold(
            {"model_path": str(model), "created_at": "now", "sources": rows, "gathered": gathered, "frozen": frozen}))

    def test_copy_acceptance_replays_recorded_replies_on_the_runs_model(self):
        records = self.root / "records.jsonl"
        records.write_text(json.dumps({"messages": [{"role": "user", "content": "say hello world hello world"}],
                                       "output": "hello world hello world hello world"}) + "\n" +
                           json.dumps({"prompt_ids": [1, 2, 3, 4, 1, 2], "output_ids": [3, 4, 1, 2, 3]}) + "\n",
                           encoding="utf-8")
        result = self.store.recon_copy_acceptance(self.run_id, records, 0.05)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(len(result["settings"]), 9)
        self.assertEqual(result["best"], result["settings"][0])
        self.assertGreater(result["best"]["accepted"], 0)
        self.assertFalse((self.directory / recon.RECON_JSON).exists())   # written nowhere
        with patch("sys.stdout"):
            self.assertEqual(main(["--project", str(ROOT), "--root", str(self.root / "runs"), "--id", self.run_id,
                                   "recon", "--copy-acceptance", str(records)]), 0)

    def test_cli_and_single_file_models(self):
        self.assertEqual(main(["--project", str(ROOT), "--root", str(self.root / "runs"), "--id", self.run_id, "recon"]), 0)
        self.assertTrue((self.directory / recon.RECON_JSON).is_file())
        single = self.root / "model.bin"
        single.write_bytes(b"not a model folder")
        with self.assertRaisesRegex(ValueError, "description files; .* has none"):
            recon.gather(single)
        # A single-file model needs no recon; its candidates are unchanged but for what crit completes (the plan's
        # prompt activations and the run's VRAM headroom among it).
        store = RunStore(self.root / "single-runs")
        run_id = store.create({"model_path": str(single), "correctness_criteria": "Fixture gates",
                               "budget_minutes": 1, "kv_tokens": 8192})["run"]["run_id"]
        self.store, self.run_id, self.directory = store, run_id, store.directory(run_id)
        self.assertEqual(self.candidate({"batch": 1})["configuration"],
                         {"batch": 1, "plugins": selection(),
                          "exactness": {"decode": "repeatable", "prompt": "repeatable"},
                          "quality_mode": "speed", "prompt_activations": "stored",
                          "vram_headroom_bytes": store.get(run_id)["run"]["spec"]["hardware_constraints"][
                              "vram_headroom_bytes"],
                          # where the run's values came from (crit_core.spec's sources): Core's default headroom
                          "provenance": {"vram_headroom_bytes": "default"}})


def header_only_safetensors(path, tensors):
    """A safetensors file with real headers and zeroed data for {name: (dtype, shape)}."""
    import struct
    width = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = width[dtype]
        for dim in shape:
            size *= dim
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + bytes(offset))


class FingerprintTests(unittest.TestCase):
    """Two checkpoints compare by what an engine is written against: architecture, weight layout, tokenizer, template."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.store = RunStore(self.root / "runs")

    def model(self, name, layers=2, dtype="BF16", **extra):
        folder = write_files(self.root / name, llama_files(**{
            "config.json": {"architectures": ["FixtureForCausalLM"], "model_type": "fixture", "hidden_size": 8,
                            "num_hidden_layers": layers, "torch_dtype": "bfloat16", "eos_token_id": 1,
                            "text_config": {"eos_token_id": 4, "vocab_size": 420}}, **extra}))
        tensors = {"model.embed_tokens.weight": ("BF16", (420, 8)), "lm_head.weight": ("BF16", (420, 8))}
        for index in range(layers):
            tensors[f"model.layers.{index}.mlp.down_proj.weight"] = (dtype if index == layers - 1 else "BF16", (8, 16))
        header_only_safetensors(folder / "model.safetensors", tensors)
        return folder

    def test_fingerprint_sections_and_the_weight_layout(self):
        _, gathered, _ = recon.gather(self.model("a"))
        print_ = gathered["fingerprint"]
        self.assertEqual(print_["version"], recon.FINGERPRINT_VERSION)
        self.assertEqual(sorted(print_["hashes"]), sorted(recon.FINGERPRINT_SECTIONS))
        self.assertEqual(print_["architecture"]["num_hidden_layers"], 2)
        self.assertNotIn("torch_dtype", print_["architecture"])
        self.assertEqual(print_["weights"]["format"], "safetensors")
        self.assertEqual(print_["weights"]["dtype"], "bfloat16")
        self.assertEqual(print_["weights"]["layout"]["model.layers.*.mlp.down_proj.weight"],
                         [{"dtype": "BF16", "shape": [8, 16], "count": 2}])
        self.assertIn("tokenizer.json", print_["tokenizer"]["files"])
        self.assertEqual(print_["tokenizer"]["eos_token_ids"], [1, 4])
        self.assertEqual(print_["template"], {"default": gathered["chat_templates"]["default"]["sha256"]})
        _, again, _ = recon.gather(self.model("a-copy"))
        self.assertEqual(again["fingerprint"]["sha256"], print_["sha256"], "the fingerprint is the checkpoint's shape, not its path")

    def test_the_nvfp4_matrices_without_input_scales_are_named_before_the_build(self):
        folder = self.model("weights-only")
        self.assertEqual(recon.gather(folder)[1]["activation_calibration"], {"calibrated": {}, "weight_only": {}})
        self.assertEqual(recon._calibration({"calibrated": {"a": 1}, "weight_only": {}}), "")
        tensors = {"model.embed_tokens.weight": ("BF16", (420, 8)), "lm_head.weight": ("BF16", (420, 8))}
        for layer, scaled in ((0, True), (1, False), (2, False)):
            block = "mlp" if scaled else "block"
            base = f"model.layers.{layer}.{block}.experts.0.up_proj"
            tensors.update({f"{base}.weight": ("U8", (16, 8)), f"{base}.weight_scale": ("F8_E4M3", (16, 1)),
                            f"{base}.weight_scale_2": ("F32", (1,))})
            if scaled:
                tensors[f"{base}.input_scale"] = ("F32", (1,))
        header_only_safetensors(folder / "model.safetensors", tensors)
        found = recon.gather(folder)[1]["activation_calibration"]
        self.assertEqual(found, {"calibrated": {"model.layers.*.mlp.experts.*.up_proj": 1},
                                 "weight_only": {"model.layers.*.block.experts.*.up_proj": 2}})
        said = recon._calibration(found)
        self.assertIn("- `model.layers.*.block.experts.*.up_proj`: 2\n", said)
        self.assertIn("prompt_arithmetic: fp4-row", said)

    def test_compare_names_what_changes_for_the_engine(self):
        a = self.model("a")
        same = recon.compare_models(a, self.model("finetune"))["comparison"]
        self.assertTrue(same["same"])
        self.assertEqual(same["differences"], [])
        self.assertIn("weight values only", same["assessment"][0])
        layers = recon.compare_models(a, self.model("deeper", layers=3))["comparison"]
        self.assertFalse(layers["same"])
        self.assertEqual(layers["sections"]["architecture"], "differs")
        self.assertIn({"section": "architecture", "key": "num_hidden_layers", "a": 2, "b": 3}, layers["differences"])
        self.assertEqual(layers["sections"]["weights"], "differs", "a third layer changes the layout's counts")
        self.assertTrue(any(note.startswith("Architecture differs in num_hidden_layers") for note in layers["assessment"]))
        quant = recon.compare_models(a, self.model("fp8", dtype="F8_E4M3"))["comparison"]
        self.assertEqual(quant["sections"], {"architecture": "same", "weights": "differs", "tokenizer": "same", "template": "same"})
        self.assertTrue(any("1 tensor patterns differ" in note and "down_proj" in note for note in quant["assessment"]))
        other_template = self.model("template", **{"chat_template.jinja": THINKING})
        template = recon.compare_models(a, other_template)["comparison"]
        self.assertEqual(template["sections"]["template"], "differs")
        self.assertTrue(any(note.startswith("Chat template differs") for note in template["assessment"]))
        (other_template / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "added_tokens_decoder": {}}), encoding="utf-8")
        tokenizer = recon.compare_models(a, other_template)["comparison"]
        self.assertEqual(tokenizer["sections"]["tokenizer"], "differs")
        self.assertIn("files.tokenizer_config.json", {row["key"] for row in tokenizer["differences"]})

    def test_a_run_compares_its_model_through_the_cli(self):
        a = self.model("a")
        run_id = self.store.create({"model_path": str(a), "correctness_criteria": "Fixture gates", "budget_minutes": 1,
                                    "kv_tokens": 8192})["run"]["run_id"]
        with self.assertRaisesRegex(ValueError, "Run recon first"):
            self.store.recon_compare(run_id, self.model("b"))
        self.store.recon(run_id)
        notes = (self.store.directory(run_id) / recon.RECON_MD).read_text(encoding="utf-8")
        self.assertIn("## Fingerprint", notes)
        result = self.store.recon_compare(run_id, self.model("b", layers=1))
        self.assertEqual(result["run_model"]["model"], str(a))
        self.assertFalse(result["comparison"]["same"])
        code = main(["--project", str(ROOT), "--root", str(self.store.root), "--id", run_id, "recon", "--compare", str(self.root / "b")])
        self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
