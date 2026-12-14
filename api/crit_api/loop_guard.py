"""crit serve's session loop guard (--loop-guard): whether a chat request's messages show the agent driving it in a loop.

An agent loop resends the whole conversation every turn, so a loop is visible in the request itself: the assistant
turns since the last user message (a user turn starts a new exchange; tool results are not user turns) repeat. Three
signs, each over the last `repeats` turns or cycles (default 3):

    repeated_call   the last assistant turn's tool calls (each name and its arguments as JSON with sorted keys) made
                    `repeats` times in a row, every time with the same tool results
    cycle           the last turns repeat a cycle of 2 or 3 different turns `repeats` times (A B A B A B), the calls
                    with their results, a turn without calls by its normalized text
    repeated_text   the last `repeats` assistant turns are text without calls and nearly the same: their character
                    4-grams (lower case, whitespace collapsed, digits as #) overlap by at least TEXT_OVERLAP (Jaccard)

Calls whose results differ are progress, not a loop (polling a job until it ends), so a repeated call counts only with
the same results. Nothing here reads a tool's name or what its arguments mean: the guard holds for any tools.

The serve option chooses what a detected loop does, and the response reports it (X-Crit-Loop: `sign; repeats=N;
action=A`): stop answers without running the engine, an assistant message saying the session repeats itself
(finish_reason stop); hint runs the request with a note after its last message telling the model it repeats itself;
context-error refuses the request as a full context (400, code context_length_exceeded), which agent clients answer by
compacting their history. Off by default.

The signs follow warpgrid's session loop analyzer (loop_guard.hpp, Apache-2.0), written anew for crit without its
tool-name lists.
"""
from dataclasses import dataclass
import hashlib
import json
import re

ACTIONS = ("off", "stop", "hint", "context-error")
CYCLES = (2, 3)          # the cycle lengths the guard looks for
TEXT_OVERLAP = 0.8       # repeated_text: the least Jaccard overlap of two turns' character 4-grams
TEXT_LEAST = 40          # repeated_text: the fewest characters of a turn it compares
WINDOW = 16              # the most trailing assistant turns read


@dataclass(frozen=True)
class Loop:
    sign: str        # repeated_call, cycle or repeated_text
    repeats: int     # times the turn or cycle was made
    detail: str      # what repeats, for the response and the log

    def header(self, action):
        return f"{self.sign}; repeats={self.repeats}; action={action}"


def _text(content):
    """A message content's text: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part if isinstance(part, str) else str(part.get("text", "")) for part in content
                         if isinstance(part, str) or (isinstance(part, dict) and isinstance(part.get("text"), str)))
    return ""


def _arguments(value):
    """A call's arguments as canonical JSON (sorted keys), or as given where they are no JSON."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _calls(message):
    """The canonical form of a message's tool calls, and their names; ("", []) for none."""
    found, names = [], []
    for call in message.get("tool_calls") or ():
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        name = str(function.get("name", ""))
        names.append(name)
        found.append(name + ":" + _arguments(function.get("arguments", "{}")))
    return " | ".join(found), names


def normalized(text):
    return re.sub(r"\s+", " ", re.sub(r"[0-9]", "#", text.lower())).strip()


def grams(text):
    """The set of character 4-grams of normalized text."""
    text = normalized(text)
    return {text[i:i + 4] for i in range(len(text) - 3)} if len(text) >= 4 else {text}


def overlap(a, b):
    """The Jaccard overlap of two sets (1 for two empty ones)."""
    union = a | b
    return len(a & b) / len(union) if union else 1.0


@dataclass
class _Turn:
    calls: str
    names: list
    text: str
    results: str

    @property
    def signature(self):
        if self.calls:
            return "calls " + self.calls + " -> " + hashlib.sha256(self.results.encode()).hexdigest()
        return "text " + normalized(self.text)


def turns(messages):
    """The assistant turns since the last user message, each with the tool results that follow it."""
    found = []
    messages = [m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else []
    for i, message in enumerate(messages):
        role = message.get("role")
        if role == "user":
            found = []
        elif role == "assistant":
            calls, names = _calls(message)
            results = []
            for later in messages[i + 1:]:
                if later.get("role") != "tool":
                    break
                results.append(_text(later.get("content")))
            found.append(_Turn(calls, names, _text(message.get("content")), "\n".join(results)))
    return found[-WINDOW:]


def detect(messages, repeats=3):
    """The loop the request's messages show, or None (the module's three signs, in that order)."""
    repeats = max(2, int(repeats))
    made = turns(messages)
    if not made:
        return None
    last = made[-1]
    if last.calls:
        same = 0
        for turn in reversed(made):
            if turn.calls != last.calls or turn.results != last.results:
                break
            same += 1
        if same >= repeats:
            return Loop("repeated_call", same, f"{', '.join(last.names) or 'a call'} with the same arguments and "
                                               f"results {same} times")
    signatures = [turn.signature for turn in made]
    for period in CYCLES:
        span = period * repeats
        if len(signatures) < span:
            continue
        cycle = signatures[-period:]
        if len(set(cycle)) < period:
            continue   # a cycle of different turns; one turn repeated is repeated_call's or repeated_text's
        if all(signatures[-span:][i] == cycle[i % period] for i in range(span)):
            kinds = [", ".join(t.names) if t.calls else "text" for t in made[-period:]]
            return Loop("cycle", repeats, f"a cycle of {period} turns ({' / '.join(kinds)}) {repeats} times")
    if len(made) >= repeats and all(not t.calls and len(t.text) >= TEXT_LEAST for t in made[-repeats:]):
        reference = grams(last.text)
        if all(overlap(reference, grams(t.text)) >= TEXT_OVERLAP for t in made[-repeats:-1]):
            return Loop("repeated_text", repeats, f"nearly the same assistant text {repeats} times")
    return None


class LoopGuard:
    """crit serve's guard: its action (ACTIONS) and the repeats that make a loop."""

    def __init__(self, action="off", repeats=3):
        if action not in ACTIONS:
            raise ValueError(f"--loop-guard is one of {', '.join(ACTIONS)}, not {action!r}")
        if int(repeats) < 2:
            raise ValueError("--loop-repeats is 2 or more")
        self.action, self.repeats = action, int(repeats)

    @property
    def on(self):
        return self.action != "off"

    def check(self, messages):
        """The loop a chat request's messages show where the guard is on, else None."""
        return detect(messages, self.repeats) if self.on else None

    def notice(self, loop):
        """The reply of a stopped request (action stop)."""
        return (f"crit serve stopped this request: the session repeats itself ({loop.detail}). Change the approach, "
                f"or compact or restart the conversation.")

    def hint(self, loop):
        """The note a request with action hint carries after its last message."""
        return (f"Note from the server: this session repeats itself ({loop.detail}), and doing the same again will "
                f"give the same result. Try a different approach or explain what is blocking you.")

    def refusal(self, loop):
        """The message of a refused request (action context-error)."""
        return (f"crit serve's loop guard refused this request as a full context: the session repeats itself "
                f"({loop.detail}). Compact the conversation and continue.")
