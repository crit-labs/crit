"""Hy4.1-flash's reply as its chat template writes it, for crit serve's parsers (the manifest's tool_format and
reasoning_format): every tag's name ends in :opensource, a reply's reasoning stands between <think:opensource> tags, and
its calls between <tool_calls:opensource> tags, which are dropped with them (the format's headers):

    <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>KEY</arg_key:opensource>
    <arg_value:opensource>VALUE</arg_value:opensource>...</tool_call:opensource>...</tool_calls:opensource>"""
from crit_core.text.arg_pairs import arg_pairs
from crit_core.text.reasoning import ReasoningFormat

SUFFIX = ":opensource"
TOOL_FORMAT = arg_pairs(SUFFIX)
REASONING_FORMAT = ReasoningFormat(f"<think{SUFFIX}>", f"</think{SUFFIX}>",
                                   headers=(f"<tool_calls{SUFFIX}>", f"</tool_calls{SUFFIX}>"))
