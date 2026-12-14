"""crit serve's session loop guard (crit_api.loop_guard): the three signs of an agent loop in a request's messages, and
what each action makes of a request (crit_api.server.Api)."""
from pathlib import Path
import sys
from types import SimpleNamespace
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "cli"): sys.path.insert(0, str(ROOT / _folder))
from crit_api.loop_guard import LoopGuard, detect  # noqa: E402
from crit_api.server import Api, Handler, RequestError  # noqa: E402

TOOLS = ["chat-tools-v1"]


def call(name, arguments, ident="c"):
    return {"id": ident, "type": "function", "function": {"name": name, "arguments": arguments}}


def turn(name, arguments, result, ident="c"):
    """An assistant turn calling one tool, and its result."""
    return [{"role": "assistant", "content": None, "tool_calls": [call(name, arguments, ident)]},
            {"role": "tool", "tool_call_id": ident, "content": result}]


def text(content):
    return {"role": "assistant", "content": content}


USER = {"role": "user", "content": "Fix the failing test."}
REPLY = "I will look at the test file again and check what the assertion compares before changing anything."


class DetectTests(unittest.TestCase):
    def test_a_call_made_three_times_with_the_same_results_is_a_loop(self):
        messages = [USER] + turn("run", '{"cmd": "pytest", "k": 1}', "1 failed") * 2 \
            + turn("run", '{"k": 1, "cmd": "pytest"}', "1 failed")   # the same arguments in another key order
        loop = detect(messages)
        self.assertEqual((loop.sign, loop.repeats), ("repeated_call", 3))
        self.assertIn("run", loop.detail)
        self.assertIsNone(detect(messages[:-2]))                       # twice is not yet three
        self.assertEqual(detect(messages[:-2], repeats=2).sign, "repeated_call")

    def test_a_repeated_call_whose_results_change_is_progress(self):
        # polling a job until it ends: the same call, other results
        messages = [USER] + turn("status", "{}", "running 10%") + turn("status", "{}", "running 50%") \
            + turn("status", "{}", "running 90%")
        self.assertIsNone(detect(messages))

    def test_a_user_turn_starts_a_new_exchange(self):
        loop = [USER] + turn("run", "{}", "x") * 3
        self.assertIsNotNone(detect(loop))
        self.assertIsNone(detect(loop[:-2] + [{"role": "user", "content": "Try once more."}] + loop[-2:]))

    def test_a_cycle_of_two_or_three_turns_repeated_three_times(self):
        cycle = turn("edit", '{"line": 3}', "ok") + turn("run", "{}", "1 failed")
        loop = detect([USER] + cycle * 3)
        self.assertEqual((loop.sign, loop.repeats), ("cycle", 3))
        self.assertIn("edit / run", loop.detail)
        self.assertIsNone(detect([USER] + cycle * 2 + turn("edit", '{"line": 4}', "ok") + turn("run", "{}", "1 failed")))
        three = turn("a", "{}", "1") + turn("b", "{}", "2") + [text(REPLY)]
        self.assertEqual(detect([USER] + three * 3).sign, "cycle")
        self.assertIsNone(detect([USER] + three * 2))

    def test_nearly_the_same_text_three_times(self):
        messages = [USER, text(REPLY), {"role": "user", "content": "Go on."}, text(REPLY.replace("test file", "test files")),
                    text(REPLY + " Step 2."), text(REPLY + " Step 3.")]
        loop = detect(messages)
        self.assertEqual((loop.sign, loop.repeats), ("repeated_text", 3))
        self.assertIsNone(detect(messages[:-1]))
        different = [USER, text(REPLY), text("Here is the plan: first read the fixture, then the conftest."),
                     text(REPLY)]
        self.assertIsNone(detect(different))
        self.assertIsNone(detect([USER, text("ok"), text("ok"), text("ok")]))   # too short to judge

    def test_messages_it_cannot_read_are_no_loop(self):
        for messages in (None, [], "x", [USER], [1, 2, USER], [{"role": "assistant", "tool_calls": ["x", {}]}]):
            with self.subTest(messages=messages):
                detect(messages)
        self.assertIsNone(detect([USER, {"role": "assistant", "content": [{"type": "text", "text": "a"}]}]))


class GuardTests(unittest.TestCase):
    LOOP = [USER] + [m for i in range(3) for m in turn("run", "{}", "1 failed", f"call_{i}")]   # ids unique

    def api(self, action, generate=None):
        engine = mock.Mock(default="a")
        engine.model_id.return_value = "run/a"
        engine.spec.return_value = {"capabilities": TOOLS, "limits": {"kv_tokens": 8192},
                                    "package_sha256": "0" * 64}
        if generate is not None:
            engine.generate.side_effect = generate
        return Api(engine, log=lambda line: None, loop_guard=LoopGuard(action)), engine

    def test_off_by_default_and_its_options_are_checked(self):
        api, _ = self.api("off")
        self.assertIsNone(api.completion_request({"messages": self.LOOP})["loop"])
        self.assertFalse(Api(mock.Mock()).loop_guard.on)
        with self.assertRaises(ValueError):
            LoopGuard("loud")
        with self.assertRaises(ValueError):
            LoopGuard("stop", 1)

    def test_stop_answers_without_the_engine_and_reports_the_loop(self):
        api, engine = self.api("stop")
        request = api.completion_request({"messages": self.LOOP})
        self.assertEqual(request["loop"].sign, "repeated_call")
        pieces = []
        ran = api.run(request, pieces.append, threading.Event())
        engine.generate.assert_not_called()
        self.assertEqual((ran.finish, ran.measured, ran.calls), ("stop", None, []))
        self.assertIn("repeats itself", "".join(pieces))
        headers = Handler.headers_for(SimpleNamespace(api=api), request)
        self.assertIn(("X-Crit-Loop", "repeated_call; repeats=3; action=stop"), headers)
        # a request without a loop runs as before and reports none
        clean = api.completion_request({"messages": [USER]})
        self.assertIsNone(clean["loop"])
        self.assertEqual(Handler.headers_for(SimpleNamespace(api=api), clean), [])

    def test_hint_runs_the_request_with_a_note_after_its_last_message(self):
        api, _ = self.api("hint")
        request = api.completion_request({"messages": self.LOOP})
        self.assertEqual(request["loop"].sign, "repeated_call")
        last = request["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertTrue(last["content"].startswith("System: Note from the server: this session repeats itself"))
        plain, _ = self.api("off")
        self.assertEqual(request["messages"][:-1], plain.completion_request({"messages": self.LOOP})["messages"])

    def test_context_error_refuses_the_request_as_a_full_context(self):
        api, _ = self.api("context-error")
        with self.assertRaises(RequestError) as caught:
            api.completion_request({"messages": self.LOOP})
        self.assertEqual((caught.exception.status, caught.exception.code, caught.exception.param),
                         (400, "context_length_exceeded", "messages"))
        self.assertIn("repeats itself", str(caught.exception))
        self.assertIsNone(api.completion_request({"messages": [USER]})["loop"])


if __name__ == "__main__":
    unittest.main()
