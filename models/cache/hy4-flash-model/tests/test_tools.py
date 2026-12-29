"""Hy4.1-flash's tool-call and reasoning syntax through crit serve's parsers: a call parses whole and streamed, its
values typed by the function's schema."""
import importlib.util
from pathlib import Path
import unittest

from crit_core.text.tools import ToolReply

HERE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hy4_tools", HERE / "tools.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
WEATHER = {"name": "get_weather", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}}}}
REQUEST = {"tools": [{"type": "function", "function": WEATHER}]}
CALL = ("<tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris"
        "</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3"
        "</arg_value:opensource></tool_call:opensource>")


class ToolFormatTests(unittest.TestCase):
    def test_calls_parse_whole_and_streamed_with_their_schemas_types(self):
        for pieces in ([CALL], list(CALL), [CALL + CALL.replace("Paris", "Rome")]):
            reply = ToolReply(tools.TOOL_FORMAT, REQUEST, lambda delta: None)
            for piece in pieces:
                reply.push(piece)
            content, calls = reply.finish()
            self.assertEqual(content, "")
            self.assertEqual([c["function"]["arguments"] for c in calls],
                             ['{"city": "Paris", "days": 3}', '{"city": "Rome", "days": 3}'][:len(calls)])
            self.assertEqual(len(calls), 2 if "Rome" in "".join(pieces) else 1)

    def test_the_reasoning_format_drops_the_tags_around_the_calls(self):
        self.assertEqual(tools.REASONING_FORMAT.opening, "<think:opensource>")
        self.assertIn("<tool_calls:opensource>", tools.REASONING_FORMAT.headers)
        self.assertIn("</tool_calls:opensource>", tools.REASONING_FORMAT.headers)


if __name__ == "__main__":
    unittest.main()
