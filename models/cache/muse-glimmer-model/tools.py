"""Muse Glimmer's reply as its chat template writes it, for crit serve's parsers (the manifest's tool_format and
reasoning_format).

A reply is a run of messages after the generation prompt <|start|>assistant, each headed by its recipient:

    to=self<|message|>REASONING<|eom|>
    <|start|>assistant to=commentary<|message|>A NOTE BEFORE CALLS<|eom|>
    <|start|>assistant to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>
    <|start|>assistant to=user<|message|>THE ANSWER<|eot|>

The reasoning is the message to self (REASONING_FORMAT, which may open again after other messages); the user and
commentary messages are the reply, their headers and the messages' <|eom|> ends dropped (the format's headers). A call
is its own message (the template's render_atem):

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

its header to=NAME<|message|> part of the call (TOOL_FORMAT's lead). The template writes a string value as it is, true
and false, null, and an object or array as JSON, and escapes the attribute values as HTML does. A block that does not
parse, or names a function the request does not offer, stays text (crit_core.text.tools).

Standard library and crit_core only: the resident engine imports this file to parse its replies."""
import html
import json
import re

from crit_core.text.reasoning import ReasoningFormat
from crit_core.text.tools import ToolFormat

OPEN, CLOSE = "<atem:function_calls>", "</atem:function_calls>"
INVOKE = re.compile(r'\A\s*<atem:invoke name="([^"]*)">\n?(.*?)</atem:invoke>\s*\Z', re.S)
PARAMETER = re.compile(r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>\n?', re.S)
STARTED = re.compile(r'\A\s*<atem:invoke name="([^"]*)">')
MESSAGE = "<|message|>"
# The call's message header before its block, and any start of it: text that may still lead a call waits for what
# follows it (ToolFormat.lead), so the header leaves no trace in the content however the reply arrives.
LEAD = r"t(?:o(?:=[^\s<]*(?:" + "|".join(re.escape(MESSAGE[:i]) for i in range(len(MESSAGE), 0, -1)) + ")?)?)?"


def _value(text, schema):
    """A parameter's text as the template wrote its value: a string as written where the schema says string (or
    the text is no JSON), else the JSON it reads as."""
    kind = (schema or {}).get("type")
    if kind == "string":
        return text
    try:
        return json.loads(text)
    except ValueError:
        if kind in ("integer", "number", "boolean", "object", "array", "null"):
            raise
        return text


def parse(body, functions):
    """(name, arguments) of a call block's body, or None."""
    found = INVOKE.match(body)
    if not found:
        return None
    name = html.unescape(found.group(1))
    if name not in functions:
        return None
    properties = ((functions[name] or {}).get("parameters") or {}).get("properties") or {}
    rest, arguments = found.group(2), {}
    at = 0
    for parameter in PARAMETER.finditer(rest):
        if rest[at:parameter.start()].strip():
            return None   # text between parameters: not the template's block
        key = html.unescape(parameter.group(1))
        if key in arguments:
            return None
        try:
            arguments[key] = _value(parameter.group(2), properties.get(key))
        except ValueError:
            return None
        at = parameter.end()
    if rest[at:].strip():
        return None
    return name, arguments


def stream(body, functions):
    """(name, "{") of an unfinished call once its function is named; the arguments stream when the block closes."""
    found = STARTED.match(body)
    if not found:
        return None
    name = html.unescape(found.group(1))
    return (name, "{") if name in functions else None


TOOL_FORMAT = ToolFormat(parse, OPEN, CLOSE, markers=("<|message|>",), stream=stream, lead=LEAD)

REASONING_FORMAT = ReasoningFormat("to=self<|message|>", "<|eom|>", repeated=True,
                                   headers=("<|eom|>", "<|start|>assistant", "to=user<|message|>",
                                            "to=commentary<|message|>"))
