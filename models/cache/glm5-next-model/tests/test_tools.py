"""GLM-5.3-Flash's tool-call syntax through crit serve's parser (crit_core.text.tools.ToolReply): a call parses whole
and streamed, its values typed by the function's schema, text around it stays, and a block that is no call stays
text as written."""
import importlib.util
from pathlib import Path
import unittest

from crit_core.text.errors import TextError
from crit_core.text.tools import ToolReply

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("glm5_tools", HERE / "tools.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
WEATHER = {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "units": {"type": ["string", "null"]}}}}
REQUEST = {"tools": [{"type": "function", "function": WEATHER}]}
# as the chat template writes an assistant's call: strings as they are, other values as JSON
CALL = ("<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key>"
        "<arg_value>3</arg_value></tool_call>")


def reply(pieces, request=REQUEST):
    deltas = []
    r = ToolReply(tools.TOOL_FORMAT, request, deltas.append)
    for piece in pieces:
        r.push(piece)
    return r.finish(), deltas


class ToolFormatTests(unittest.TestCase):
    def test_a_call_parses_whole_and_streamed_with_its_schemas_types(self):
        for pieces in ([CALL], list(CALL), [CALL[:20], CALL[20:61], CALL[61:]]):
            (content, calls), _ = reply(pieces)
            self.assertEqual(content, "")
            self.assertEqual([(c["function"]["name"], c["function"]["arguments"]) for c in calls],
                             [("get_weather", '{"city": "Paris", "days": 3}')])

    def test_an_undeclared_value_and_a_string_that_looks_like_json_stay_text(self):
        call = CALL.replace("<arg_value>Paris", "<arg_value>12").replace("</tool_call>",
                                                                         "<arg_key>note</arg_key><arg_value>[1]"
                                                                         "</arg_value></tool_call>")
        (_, calls), _ = reply([call])
        self.assertEqual(calls[0]["function"]["arguments"], '{"city": "12", "days": 3, "note": "[1]"}')

    def test_calls_in_a_row_and_text_before_them(self):
        (content, calls), _ = reply(["Let me check.\n", CALL, "\n", CALL.replace("Paris", "Rome")])
        self.assertEqual(content.strip(), "Let me check.")
        self.assertEqual([c["function"]["arguments"] for c in calls],
                         ['{"city": "Paris", "days": 3}', '{"city": "Rome", "days": 3}'])

    def test_no_call_stays_text_as_written(self):
        for block in (CALL.replace("get_weather", "send_mail"),                       # no offered function
                      CALL.replace("</arg_value><arg_key>days", "</arg_value> stray <arg_key>days"),   # stray text
                      CALL.replace("days</arg_key>", "city</arg_key>")):               # a repeated key
            with self.subTest(block=block):
                deltas = []
                r = ToolReply(tools.TOOL_FORMAT, REQUEST, deltas.append)
                try:
                    r.push(block)
                    content, calls = r.finish()
                except TextError:   # a block that streamed as a call and then fails fails the reply
                    continue
                self.assertEqual((content, calls), (block, []))

    def test_a_call_without_arguments(self):
        (_, calls), _ = reply(["<tool_call>get_weather</tool_call>"])
        self.assertEqual(calls[0]["function"]["arguments"], "{}")


if __name__ == "__main__":
    unittest.main()
