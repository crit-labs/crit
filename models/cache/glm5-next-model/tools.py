"""The tool calls GLM-5.3-Flash's chat template teaches:
<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>...</tool_call> (crit_core.text.arg_pairs)."""
from crit_core.text.arg_pairs import arg_pairs

TOOL_FORMAT = arg_pairs()
