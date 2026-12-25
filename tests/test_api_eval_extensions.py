"""crit serve's extensions for Eval: the loaded engine's facts on /v1/models, plain decoding on request
(chat-plain-v1), draft telemetry, and packed fixed-text scores."""
import array
import base64
import http.client
import json
import threading
import unittest

from test_api_score import SCORE_ADAPTER
from support.serve import ServeFixture
from crit_api.engine import telemetry
from crit_api.server import Api, Server
from crit_core.serving import ResidentChat, capabilities, engine_facts

# The engine speculates three drafts wide and decodes plainly on request; a message "decode" echoes the request's
# decode mode with a reply of seven tokens in two rounds and their draft telemetry.
EVAL_ADAPTER = SCORE_ADAPTER + r'''
Engine.facts = {'speculative': True, 'plain': True, 'draft_width': 3, 'bytes_per_pass': 1000,
                'kv_bytes_per_token': 64, 'implementation': 'fixture', 'draft_ms': float('nan'), 'prompt_cache': False}
Engine.plain = True
_generate = Engine.generate

def _eval_generate(self, request, cancellation):
    if request['messages'][-1]['content'] != 'decode':
        return _generate(self, request, cancellation)
    response = self.response(request, json.dumps({'decode': request.get('decode')}), output_tokens=7, rounds=2)
    response['telemetry'].update(accepted=[3, 2], drafted=[4, 2], verify_ms=4.0, draft_ms=1.5, expert_reads=48,
                                 expert_hits=36)
    return response

Engine.generate = _eval_generate
Engine.telemetry = lambda self: {"kv": {"pages": 4, "free_pages": 2}, "core": {"steps": 9}}
'''


class Served(ServeFixture):
    shared_engine = True   # its tests leave the served engine as they found it, or get a new one (ServeFixture)
    def setUp(self):
        super().setUp()
        self.server = Server(("127.0.0.1", 0), Api(self.engine()))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method, path, body=None):
        connection = http.client.HTTPConnection(*self.server.server_address[:2], timeout=30)
        self.addCleanup(connection.close)
        connection.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response, json.loads(response.read())

    def chat(self, message, **extra):
        return self.call("POST", "/v1/chat/completions",
                         {"model": "default", "messages": [{"role": "user", "content": message}], **extra})


class EvalExtensionTests(Served, unittest.TestCase):
    extra_capabilities = ("chat-score-v1", "chat-plain-v1")
    adapter_suffix = EVAL_ADAPTER

    def test_the_loaded_engines_facts_are_listed_with_its_model(self):
        response, value = self.call("GET", "/v1/models")
        self.assertEqual(response.status, 200, value)
        cards = {card["id"].rsplit("/", 1)[-1]: card for card in value["data"]}
        loaded = next(card for card in value["data"] if card["default"])
        # Numbers and booleans of the known facts only: the implementation name and a NaN draft time stay out.
        self.assertEqual(loaded["engine_facts"], {"speculative": True, "plain": True, "draft_width": 3,
                                                  "bytes_per_pass": 1000, "kv_bytes_per_token": 64,
                                                  "prompt_cache": False})
        self.assertIsNone(cards[self.b]["engine_facts"])   # not loaded

    def test_health_asks_the_loaded_engine_for_its_telemetry(self):
        response, value = self.chat("hello")
        self.assertEqual(response.status, 200, value)
        response, health = self.call("GET", "/health")
        self.assertEqual(response.status, 200, health)
        self.assertEqual(health["engine_telemetry"], {"kv": {"pages": 4, "free_pages": 2}, "core": {"steps": 9}})
        self.assertNotIn("engine_telemetry", health["engine"], "a request's end asks no plugin for telemetry")

    def test_plain_decoding_reaches_the_adapter_only_when_asked(self):
        response, value = self.chat("decode", crit={"decode": "plain"})
        self.assertEqual(response.status, 200, value)
        self.assertEqual(json.loads(value["choices"][0]["message"]["content"]), {"decode": "plain"})
        response, value = self.chat("decode")
        self.assertEqual(json.loads(value["choices"][0]["message"]["content"]), {"decode": None})
        response, value = self.chat("decode", crit={"decode": "plain", "timeout": 30})
        self.assertEqual(json.loads(value["choices"][0]["message"]["content"]), {"decode": "plain"})
        for extension, param in (({"decode": "greedy"}, "crit.decode"), ({"speculative": False}, "crit"), ("plain", "crit")):
            with self.subTest(extension=extension):
                response, value = self.chat("decode", crit=extension)
                self.assertEqual(response.status, 400, value)
                self.assertEqual(value["error"]["param"], param)

    def test_draft_telemetry_passes_through(self):
        response, value = self.chat("decode")
        self.assertEqual(response.status, 200, value)
        found = value["crit_telemetry"]
        self.assertEqual((found["accepted"], found["verify_ms"], found["draft_ms"]), ([3, 2], 4.0, 1.5))
        self.assertEqual((found["drafted"], found["tokens_per_round"]), ([4, 2], 3.5))
        self.assertEqual((found["expert_reads"], found["expert_hits"]), (48, 36))   # Eval's memory tiers price them

    def test_packed_scores_hold_the_json_rows(self):
        body = {"prompt_ids": [5, 6, 7], "continuation_ids": [8, 9], "top_logprobs": 2}
        _, plain = self.call("POST", "/v1/crit/score", body)
        response, packed = self.call("POST", "/v1/crit/score", {**body, "format": "packed"})
        self.assertEqual(response.status, 200, packed)
        self.assertEqual(packed["format"], "packed")

        def unpack(part):
            numbers = lambda kind, key: array.array(kind, base64.b64decode(part[key])).tolist()
            tops, values = numbers("i", "top_tokens"), numbers("f", "top_logprobs")
            k = part["alternatives"]
            return [[t, v, [[a, b] for a, b in zip(tops[i * k:(i + 1) * k], values[i * k:(i + 1) * k])]]
                    for i, (t, v) in enumerate(zip(numbers("i", "tokens"), numbers("f", "logprobs")))]
        for part in ("prompt", "continuation"):
            self.assertEqual(packed[part]["count"], len(plain[part]))
            self.assertEqual(unpack(packed[part]), plain[part])
        response, value = self.call("POST", "/v1/crit/score", {**body, "format": "npz"})
        self.assertEqual((response.status, value["error"]["param"]), (400, "format"))


class WithoutPlainTests(Served, unittest.TestCase):
    def test_plain_decoding_needs_its_capability(self):
        response, value = self.chat("hello", crit={"decode": "plain"})
        self.assertEqual(response.status, 400, value)
        self.assertEqual((value["error"]["param"], value["error"]["code"]), ("crit.decode", "unsupported_parameter"))
        _, models = self.call("GET", "/v1/models")
        self.assertTrue(all(card["engine_facts"] is None for card in models["data"]))


class HostTelemetryTests(unittest.TestCase):
    def test_a_failing_telemetry_report_is_none_and_fails_nothing(self):
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from crit_api.host import Host, Unloaded

        class Failing:
            def telemetry(self):
                raise KeyError("a plugin's counter")
        with tempfile.TemporaryDirectory() as temp:
            host = Host(Path(temp), 1 << 30, 1 << 30, lambda message: None)
            request = {"request_id": "r", "run_id": "run", "candidate_id": "c", "package_sha256": "0" * 64}
            with self.assertRaises(Unloaded):
                host.telemetry(request)
            host.identity = {"run_id": "run", "candidate_id": "c", "package_sha256": "0" * 64}
            host.engine = Failing()
            with contextlib.redirect_stderr(io.StringIO()) as logged:
                found = host.telemetry(request)
            self.assertIsNone(found["engine_telemetry"])
            self.assertIn("KeyError", logged.getvalue())
            self.assertFalse(host.blocked)
            self.assertEqual(host.texts, 0)


class TelemetryTests(unittest.TestCase):
    def test_accepted_drafts_are_one_count_per_round(self):
        request = {"limits": {"kv_tokens": 100, "max_output_tokens": 10, "timeout_seconds": 60}}
        base = {"prompt_tokens": 5, "output_tokens": 7, "prefill_tokens": 5, "prefill_ms": 1.0, "decode_tokens": 6,
                "decode_ms": 2.0, "ttft_ms": 1.0, "missing": {}, "decode_rounds": 2}
        self.assertEqual(telemetry({**base, "accepted": [3, 2], "draft_ms": 0.5}, request)["accepted"], [3, 2])
        self.assertEqual(telemetry({**base, "accepted": [3, 2], "drafted": [4, 2]}, request)["drafted"], [4, 2])
        for bad in ({"accepted": [3]}, {"accepted": [3, -1]}, {"accepted": [3, 2.0]}, {"verify_ms": -1},
                    {"accepted": [1, 1], "decode_rounds": None}, {"drafted": [4, 2]},
                    {"accepted": [3, 2], "drafted": [4]}, {"accepted": [3, 2], "drafted": [2, 2]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                telemetry({**base, **bad}, request)

    def test_the_passes_of_canvases_are_the_decode_rounds(self):
        request = {"limits": {"kv_tokens": 100, "max_output_tokens": 10, "timeout_seconds": 60}}
        base = {"prompt_tokens": 5, "output_tokens": 7, "prefill_tokens": 5, "prefill_ms": 1.0, "decode_tokens": 7,
                "decode_ms": 2.0, "ttft_ms": 1.0, "missing": {}, "decode_rounds": 14}
        found = telemetry({**base, "passes": [9, 5]}, request)
        self.assertEqual((found["passes"], found["tokens_per_round"], found["decode_tps"]), ([9, 5], 0.5, 3500.0))
        for bad in ({}, {"passes": [9, 4]}, {"passes": [14, 0]}, {"passes": 14}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                telemetry({**base, **bad}, request)

    def test_expert_cache_hits_go_with_their_reads_and_never_exceed_them(self):
        request = {"limits": {"kv_tokens": 100, "max_output_tokens": 10, "timeout_seconds": 60}}
        base = {"prompt_tokens": 5, "output_tokens": 7, "prefill_tokens": 5, "prefill_ms": 1.0, "decode_tokens": 6,
                "decode_ms": 2.0, "ttft_ms": 1.0, "missing": {}}
        found = telemetry({**base, "expert_reads": 48, "expert_hits": 36}, request)
        self.assertEqual((found["expert_reads"], found["expert_hits"]), (48, 36))
        for bad in ({"expert_reads": 48}, {"expert_hits": 1}, {"expert_reads": 4, "expert_hits": 5},
                    {"expert_reads": 4.0, "expert_hits": 1}, {"expert_reads": -1, "expert_hits": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                telemetry({**base, **bad}, request)


class ResidentPlainTests(unittest.TestCase):
    def test_capabilities_and_facts_of_a_plain_engine(self):
        class Text:
            templates = {}
        self.assertIn("chat-plain-v1", capabilities(Text(), ("temperature",), plain=True))
        self.assertNotIn("chat-plain-v1", capabilities(Text(), ("temperature",)))

        class Engine(ResidentChat):
            plain = True
            facts = {"speculative": True, "plain": True, "draft_width": 2}
        self.assertEqual(engine_facts(Engine.__new__(Engine)), {"speculative": True, "plain": True, "draft_width": 2})
        Engine.plain = False   # facts alone do not make a resident engine decode plainly
        self.assertEqual(engine_facts(Engine.__new__(Engine))["plain"], False)
        self.assertIsNone(engine_facts(object()))
        # Bytes a pass reads from host memory reach Eval as {"link", "cpu"}; anything else is dropped.
        Engine.facts = {"draft_width": 2, "host_bytes_per_pass": {"link": 1.3e9, "cpu": 0}}
        self.assertEqual(engine_facts(Engine.__new__(Engine))["host_bytes_per_pass"], {"link": 1.3e9, "cpu": 0})
        for wrong in ({"disk": 1}, {"link": -1}, {"cpu": True}, {}, 5):
            Engine.facts = {"draft_width": 2, "host_bytes_per_pass": wrong}
            self.assertNotIn("host_bytes_per_pass", engine_facts(Engine.__new__(Engine)))

    def test_the_engines_exactness_reaches_eval(self):
        class Engine(ResidentChat):
            plain = False
            facts = {"draft_width": 2}
        asked = {"decode": "row-exact", "prompt": "exact"}
        for stated in ({"asked": asked}, {"asked": None, "prompt": "repeatable",
                                          "plugins": {"quantized-projections": {"prompt": "repeatable"}}},
                       {"asked": asked, "decode": "declared", "prompt": "exact",
                        "plugins": {"a": {"decode": "declared", "prompt": "exact"}, "b": {"prompt": "exact"}}},
                       # a plugin that computes none of a phase's numbers states None there (attention-state), and
                       # one that leaves a phase out is unstated: both reach Eval and crit smoke as the engine has them
                       {"asked": asked, "decode": "row-exact", "prompt": "exact", "setting": "relaxed",
                        "plugins": {"kv": {"decode": None, "prompt": None}, "a": {"prompt": "exact"}},
                        "unstated": {"a": ["decode"]}}):
            Engine.facts = {"draft_width": 2, "exactness": stated}
            self.assertEqual(engine_facts(Engine.__new__(Engine))["exactness"], stated)
        for wrong in ("exact", {"asked": "exact"}, {"asked": {"prompt": "exact"}}, {"asked": {**asked, "verify": "exact"}},
                      {"asked": None, "plugins": {"a": {"prompt": "bitwise"}}}, {"asked": None, "plugins": ["a"]},
                      {"asked": None, "unstated": {"a": ["verify"]}}, {"asked": None, "unstated": ["a"]}, 3):
            with self.subTest(wrong=wrong):
                Engine.facts = {"draft_width": 2, "exactness": wrong}
                self.assertNotIn("exactness", engine_facts(Engine.__new__(Engine)))

    def test_the_engines_declared_prompt_activations_reach_eval(self):
        class Engine(ResidentChat):
            plain = False
            facts = {"draft_width": 2}
        for declared in ("fp16_acc", {"nvfp4": "fp16_acc", "fp8": "fp8"}, {"nvfp4": {"fp16_acc": 0.93, "bf16": 0.07}}):
            Engine.facts = {"draft_width": 2, "prompt_activations": declared}
            self.assertEqual(engine_facts(Engine.__new__(Engine))["prompt_activations"], declared)
        for wrong in ("int4", {"nvfp4": "int4"}, {"nvfp4": {"bf16": -1}}, {"nvfp4": {"bf16": True}}, {}, 3, [None]):
            with self.subTest(wrong=wrong):
                Engine.facts = {"draft_width": 2, "prompt_activations": wrong}
                self.assertNotIn("prompt_activations", engine_facts(Engine.__new__(Engine)))


# A message "template" answers with the chat template the request record carries.
TEMPLATE_ADAPTER = EVAL_ADAPTER + r'''
_plain_generate = Engine.generate

def _template_generate(self, request, cancellation):
    if request['messages'][-1]['content'] != 'template':
        return _plain_generate(self, request, cancellation)
    return self.response(request, json.dumps({'chat_template': request.get('chat_template')}), output_tokens=1)

Engine.generate = _template_generate
'''


class RequestTemplateTests(Served, unittest.TestCase):
    """Eval's own chat template (chat-request-template-v1) reaches the engine with the request, over crit serve's
    --chat-template."""
    extra_capabilities = ("chat-score-v1", "chat-plain-v1", "chat-request-template-v1")
    adapter_suffix = TEMPLATE_ADAPTER

    def test_the_request_s_template_reaches_the_engine_over_crit_serve_s(self):
        for default, extra, expected in ((None, {}, None), (None, {"chat_template": "E"}, "E"), ("S", {}, "S"),
                                         ("S", {"chat_template": "E"}, "E")):
            with self.subTest(default=default, extra=extra):
                self.server.api.chat_template = default
                response, value = self.chat("template", **extra)
                self.assertEqual(response.status, 200, value)
                self.assertEqual(json.loads(value["choices"][0]["message"]["content"]), {"chat_template": expected})
        self.server.api.chat_template = None


if __name__ == "__main__":
    unittest.main()
