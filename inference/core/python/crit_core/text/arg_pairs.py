"""Tool calls written as a function's name and its arguments' pairs, for the model plugins whose chat templates teach
it (a manifest's tool_format: a file of the plugin that calls arg_pairs with the template's spelling):

    <tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call>

A string value is written as it is and any other as JSON (the template's `v | tojson if v is not string else v`), so a
value is read as JSON where the function's schema declares the parameter another type than string, else as the text (an
undecodable one stays text). A block with text outside its pairs, a repeated key or a function no request offers stays
text, as written."""
import json
import re

from .tools import ToolFormat, _schema_type


def _value(function, key, text):
    if _schema_type(function, key) in (None, "string"):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def arg_pairs(suffix=""):
    """The ToolFormat; `suffix`: what the template writes at the end of every tag's name (<tool_call{suffix}>)."""
    def tag(name):
        return f"<{name}{suffix}>"
    key, key_end, value, value_end = markers = tuple(tag(n) for n in ("arg_key", "/arg_key", "arg_value", "/arg_value"))
    name_of = re.compile(rf"\A\s*([^<\s][^<]*?)\s*(?={re.escape(key)}|\Z)")
    pair = re.compile(rf"\s*{re.escape(key)}(.*?){re.escape(key_end)}\s*{re.escape(value)}(.*?){re.escape(value_end)}",
                      re.S)

    def pairs(body, start):
        """[(key, text)] of the finished pairs from `start` and where they end."""
        found, end = [], start
        for match in pair.finditer(body, start):
            if match.start() != end:
                break
            found.append((match.group(1).strip(), match.group(2)))
            end = match.end()
        return found, end

    def parse(body, functions):
        """(name, arguments) of a call's body, or None."""
        name = name_of.match(body)
        if name is None or name.group(1) not in functions:
            return None
        found, end = pairs(body, name.end())
        if body[end:].strip() or len({k for k, _ in found}) != len(found):
            return None
        function = functions[name.group(1)]
        return name.group(1), {k: _value(function, k, text) for k, text in found}

    def stream(body, functions):
        """(name, the arguments' start as JSON text) of an unfinished call, once its name is written (its first pair
        opened): every finished pair, written as json.dumps writes the whole arguments."""
        name = name_of.match(body)
        if name is None or name.end() == len(body) or name.group(1) not in functions:
            return None
        seen, parts = set(), []
        for k, text in pairs(body, name.end())[0]:
            if k in seen:   # the block will not parse
                break
            seen.add(k)
            parts.append(json.dumps(k, ensure_ascii=False) + ": "
                         + json.dumps(_value(functions[name.group(1)], k, text), ensure_ascii=False))
        return name.group(1), "{" + ", ".join(parts)

    return ToolFormat(parse, tag("tool_call"), tag("/tool_call"), markers=markers, stream=stream)
