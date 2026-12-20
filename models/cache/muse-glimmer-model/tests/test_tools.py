"""Muse Glimmer's reply through crit serve's parsers as ResidentChat chains them (crit_core.text.reasoning's splitter,
then crit_core.text.tools.ToolReply on its text): the reasoning message comes apart, the user and commentary messages
lose their headers, a call's message parses with typed arguments and leaves no header in the content, and a block
naming no offered function stays text."""
import importlib.util
from pathlib import Path
import unittest

from crit_core.text.reasoning import ReasoningSplitter
from crit_core.text.tools import ToolReply

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("glimmer_tools", HERE / "tools.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
REQUEST = {"tools": [{"type": "function", "function": {
    "name": "get_weather", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": "array"},
        "zip": {"type": "string"}}}}}]}
# As the template renders an assistant turn with reasoning, a note and a call (render_atem), after <|start|>assistant
CALL = ('<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Paris</atem:parameter>\n'
        '<atem:parameter name="days">3</atem:parameter>\n<atem:parameter name="units">["c", "f"]</atem:parameter>\n'
        '<atem:parameter name="zip">75001</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
TURN = (" to=self<|message|>The user wants the weather.<|eom|><|start|>assistant to=commentary<|message|>Checking."
        "<|eom|><|start|>assistant to=get_weather<|message|>" + CALL)
ANSWER = " to=self<|message|>Easy.<|eom|><|start|>assistant to=user<|message|>It is sunny in Paris."


def run(text, chunk=None, request=REQUEST):
    splitter, deltas = ReasoningSplitter(tools.REASONING_FORMAT), []
    reply = ToolReply(tools.TOOL_FORMAT, request, deltas.append) if request else None
    reasoning, content = [], []

    def deliver(events):
        for kind, value in events:
            if kind == "reasoning":
                reasoning.append(value)
            elif reply:
                reply.push(value)
            else:
                content.append(value if isinstance(value, str) else value.text)
    for start in range(0, len(text), chunk or len(text)):
        deliver(splitter.push(text[start:start + (chunk or len(text))]))
    deliver(splitter.finish())
    if reply:
        found, calls = reply.finish()
        return "".join(reasoning), found, calls
    return "".join(reasoning), "".join(content), []


class GlimmerReplyTests(unittest.TestCase):
    def test_reasoning_a_note_and_a_call_come_apart_in_any_chunking(self):
        for chunk in (None, 1, 7):
            with self.subTest(chunk=chunk):
                reasoning, content, calls = run(TURN, chunk)
                self.assertEqual((reasoning, content.strip()), ("The user wants the weather.", "Checking."))
                self.assertEqual([(c["function"]["name"], c["function"]["arguments"]) for c in calls],
                                 [("get_weather", '{"city": "Paris", "days": 3, "units": ["c", "f"], "zip": "75001"}')])

    def test_the_answer_loses_its_header_with_and_without_tools(self):
        for request in (REQUEST, None):
            for chunk in (None, 1, 5):
                with self.subTest(tools=bool(request), chunk=chunk):
                    self.assertEqual(run(ANSWER, chunk, request), ("Easy.", "It is sunny in Paris.", []))
        self.assertEqual(run(" to=user<|message|>Straight away.", request=None), ("", "Straight away.", []))

    def test_a_block_naming_no_offered_function_stays_text(self):
        other = CALL.replace("get_weather", "send_mail")
        reasoning, content, calls = run(" to=send_mail<|message|>" + other)
        self.assertEqual((reasoning, calls), ("", []))
        self.assertIn("send_mail", content)

    def test_parse_reads_the_templates_values_and_escapes(self):
        functions = {"f": {"parameters": {"properties": {"s": {"type": "string"}, "n": {"type": "number"}}}}}
        body = ('\n<atem:invoke name="f">\n<atem:parameter name="s">a &amp; "b"\nline</atem:parameter>\n'
                '<atem:parameter name="n">2.5</atem:parameter>\n<atem:parameter name="x">null</atem:parameter>\n'
                '<atem:parameter name="t">true</atem:parameter>\n<atem:parameter name="w">two words</atem:parameter>\n'
                '</atem:invoke>\n')
        self.assertEqual(tools.parse(body, functions),
                         ("f", {"s": 'a &amp; "b"\nline', "n": 2.5, "x": None, "t": True, "w": "two words"}))
        self.assertIsNone(tools.parse(body.replace(">2.5<", ">many<"), functions))   # a number that is none
        self.assertIsNone(tools.parse("\n<atem:invoke name=\"g\">\n</atem:invoke>\n", functions))
        self.assertEqual(tools.stream('\n<atem:invoke name="f">\n<atem:par', functions), ("f", "{"))


if __name__ == "__main__":
    unittest.main()
