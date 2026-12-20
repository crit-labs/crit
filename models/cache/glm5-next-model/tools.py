"""The tool calls GLM-5.3-Flash's chat template teaches:
<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>, a string value written as it is and
any other as JSON (the template's `v | tojson if v is not string else v`). crit serve parses them through TOOL_FORMAT
(crit_core.text.ToolFormat, the manifest's tool_format): a value is JSON where the function's schema declares the
parameter another type than string, else the text (an undecodable one stays text); a block with text outside its
pairs, a repeated key or a function no request offers stays text, as written."""
import json
import re

from crit_core.text.tools import ToolFormat

OPENING, CLOSING = "<tool_call>", "</tool_call>"
MARKERS = ("<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>")
_NAME = re.compile(r"\A\s*([^<\s][^<]*?)\s*(?=<arg_key>|\Z)")
_PAIR = re.compile(r"\s*<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.S)


def _schema_type(function, key):
    properties = ((function.get("parameters") or {}).get("properties") or {}) if isinstance(function, dict) else {}
    kind = properties.get(key, {}).get("type") if isinstance(properties.get(key), dict) else None
    if isinstance(kind, list):
        return "string" if "string" in kind else next((k for k in kind if isinstance(k, str) and k != "null"), None)
    return kind if isinstance(kind, str) else None


def _value(function, key, text):
    if _schema_type(function, key) in (None, "string"):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def _pairs(body, start):
    """[(key, text)] of the finished pairs from `start` and where they end."""
    found, end = [], start
    for match in _PAIR.finditer(body, start):
        if match.start() != end:
            break
        found.append((match.group(1).strip(), match.group(2)))
        end = match.end()
    return found, end


def parse(body, functions):
    """(name, arguments) of a call's body, or None."""
    name = _NAME.match(body)
    if name is None or name.group(1) not in functions:
        return None
    pairs, end = _pairs(body, name.end())
    if body[end:].strip() or len({key for key, _ in pairs}) != len(pairs):
        return None
    function = functions[name.group(1)]
    return name.group(1), {key: _value(function, key, text) for key, text in pairs}


def stream(body, functions):
    """(name, the arguments' start as JSON text) of an unfinished call, once its name is written (its first pair
    opened): every finished pair, written as json.dumps writes the whole arguments."""
    name = _NAME.match(body)
    if name is None or name.end() == len(body) or name.group(1) not in functions:
        return None
    pairs, _ = _pairs(body, name.end())
    keys, parts = set(), []
    for key, text in pairs:
        if key in keys:   # the block will not parse
            break
        keys.add(key)
        parts.append(json.dumps(key, ensure_ascii=False) + ": "
                     + json.dumps(_value(functions[name.group(1)], key, text), ensure_ascii=False))
    return name.group(1), "{" + ", ".join(parts)


TOOL_FORMAT = ToolFormat(parse, OPENING, CLOSING, markers=MARKERS, stream=stream)
