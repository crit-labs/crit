"""Reasoning in generated text, split from the reply in the markers the model's own chat template uses (standard
library only).

Reasoning models write their thinking between markers before the reply, and their chat templates know the markers:
they strip thinking from history turns, and many open the generation prompt with the opening marker already in
place. `template_reasoning_format(sources)` names the registered format a model's templates use, and
`ReasoningSplitter` splits streamed reply text into reasoning and reply text. REASONING_FORMATS holds the syntaxes
several model families share; a package whose model writes another one supplies a `ReasoningFormat` on
`crit_core.serving.ResidentChat.reasoning_format`, so crit carries no model-specific syntax.

- "think-tags": <think>REASONING</think>REPLY.
- "thought-channel": <|channel>thought REASONING<channel|>REPLY, the channel's name dropped.

A template whose reply is a run of headed messages (each opened by a header naming its recipient or channel, the
reasoning one of them) states the literal headers and separators of the other messages as `headers`: the reply text
drops them, so it holds the messages' bodies alone.

Reasoning begins where the reply begins: when the generation prompt ends with the opening marker, or when the reply's
first text (after whitespace) is the opening marker. A marker anywhere else is reply text. A reply cut before the
closing marker is all reasoning. Whitespace around the markers belongs to the format and is dropped.
"""
from typing import NamedTuple

from .errors import TextError
from .markers import MarkerBuffer, marker_ids

NO_THINK = "no_think"   # the reasoning_effort that turns thinking off in the chat templates that name it


class ReasoningFormat(NamedTuple):
    """A reasoning syntax: the literal markers around the thinking. A tokenizer may hold them as special tokens, which
    the reply text then has to keep (ResidentChat does). `delimiters="auto"` uses token identity for single special
    tokens when a tokenizer is supplied; `delimiters="text"` always matches their spelling. `repeated`: the
    reasoning is a message of its own that a reply may open again after text (each opening marker more reasoning).
    `label`: text right after the opening marker that names the channel the reasoning is written in (a template that
    opens a named channel), dropped with the whitespace around it; reasoning that does not begin with it is kept
    whole. `headers`: literal text the reply writes at the head of and between its messages outside the reasoning (a
    reply of headed messages: a message start, a recipient's header, a message's end marker), dropped from the reply
    text with the whitespace after it, the longest that matches first; a single special token among them is matched
    by identity as the markers are. The special tokens the markers and headers spell, alone or among text, stay in the
    reply text for this (ResidentChat)."""
    opening: str
    closing: str
    delimiters: str = "auto"
    repeated: bool = False
    label: str = ""
    headers: tuple = ()


REASONING_FORMATS = {
    "think-tags": ReasoningFormat("<think>", "</think>"),
    "think-brackets": ReasoningFormat("[THINK]", "[/THINK]"),   # bracketed markers, usually special tokens
    "thought-channel": ReasoningFormat("<|channel>", "<channel|>", label="thought"),
}


def reasoning_format(format):
    """A ReasoningFormat for a registered name or a ReasoningFormat."""
    if isinstance(format, ReasoningFormat):
        return format
    if format not in REASONING_FORMATS:
        raise TextError(f"unknown reasoning format {format!r}; registered: {', '.join(REASONING_FORMATS)}")
    return REASONING_FORMATS[format]


def template_reasoning_format(sources):
    """The registered reasoning format a model's chat template sources (an iterable of strings) use, or None; a
    format counts when a template writes both of its markers. TextError when the templates use different ones."""
    found = set()
    for source in sources:
        if not isinstance(source, str):
            raise TextError("chat template source must be a string")
        found |= {name for name, f in REASONING_FORMATS.items() if f.opening in source and f.closing in source}
    if len(found) > 1:
        raise TextError("the model's chat templates disagree on the reasoning format: " + ", ".join(sorted(found)))
    return found.pop() if found else None


class ReasoningSplitter:
    """Incremental split of reply text into ("reasoning", str) and ("text", str) events.

    `opened`: the generation prompt already ends with the opening marker, so the reply starts inside the reasoning.
    Text that could still be a marker is held back, and so is whitespace that may turn out to sit next to one.
    With `tokenizer`, special delimiters require TokenText events from MarkerDecoder. Text events preserve these
    events for a downstream tool parser; reasoning events contain plain strings."""

    def __init__(self, format, *, opened=False, tokenizer=None):
        self.format = reasoning_format(format)
        self.token_ids = marker_ids(tokenizer, (self.format.opening, self.format.closing, *self.format.headers),
                                    self.format.delimiters)
        self._headers = sorted(self.format.headers, key=len, reverse=True)   # the longest that matches first
        self.state = "reasoning" if opened else "start"   # start -> reasoning -> text, or start -> text
        self.buffer, self.finished, self._leading = MarkerBuffer(), False, True
        self._label = bool(self.format.label)   # the channel's label may still follow the opening marker
        self._finishing = False

    def _reasoning(self, text, events):
        if self._leading:
            text = text.lstrip()
        if text:
            events.append(("reasoning", text))
            self._leading = False

    def _text(self, text, events):
        events.extend(("text", part) for part in text.parts())

    def _header_at(self, buffer, at=0):
        """The header that begins `buffer` at `at`, or None."""
        return next((h for h in self._headers if buffer.find(h, self.token_ids) == at
                     and (h in self.token_ids or buffer.text.startswith(h, at))), None)

    def _dropped(self, buffer):
        """`buffer` past the headers (and the whitespace after each) at its head, and whether what is left could
        still begin one (text held back until it is known)."""
        while True:
            buffer = buffer.lstrip()
            header = self._header_at(buffer)
            if header is None:
                held = not self._finishing and any(h not in self.token_ids and h.startswith(buffer.text)
                                                   for h in self._headers) and bool(buffer.text)
                return buffer, held
            buffer = buffer.slice(len(header))

    def push(self, text):
        if self.finished:
            raise TextError("the reasoning splitter has finished")
        self.buffer.append(text)
        events = []
        opening, closing = self.format.opening, self.format.closing
        if self.state == "start":
            stripped = self.buffer.lstrip()
            if self._headers:
                stripped, held = self._dropped(stripped)
                self.buffer = stripped
                if held:
                    return events   # perhaps a header still
            if stripped.find(opening, self.token_ids) == 0:
                self.state, self.buffer = "reasoning", stripped.slice(len(opening))
                self._label = bool(self.format.label)
            elif not stripped.text or (opening not in self.token_ids and opening.startswith(stripped.text)):
                return events   # still whitespace or a partial opening marker
            else:
                self.state = "text"
        if self.state == "reasoning" and self._label:
            stripped, label = self.buffer.lstrip(), self.format.label
            if stripped.text.startswith(label):
                self.buffer, self._label = stripped.slice(len(label)), False
            elif label.startswith(stripped.text) and not self._finishing:
                return events   # nothing yet, or a part of the label
            else:
                self._label = False
        if self.state == "reasoning":
            end = self.buffer.find(closing, self.token_ids)
            if end < 0:
                keep = self.buffer.held(closing, self.token_ids)
                ready = self.buffer.text[:len(self.buffer.text) - keep]
                keep += len(ready) - len(ready.rstrip())   # whitespace that may precede the closing marker
                end = len(self.buffer.text) - keep
                self._reasoning(self.buffer.text[:end], events)
                self.buffer = self.buffer.slice(end)
                return events
            self._reasoning(self.buffer.text[:end].rstrip(), events)
            self.state, self.buffer = "after", self.buffer.slice(end + len(closing))
        if self.state == "after":
            stripped = self.buffer.lstrip()
            if self._headers:
                stripped, held = self._dropped(stripped)
                if held:
                    self.buffer = stripped
                    return events
            if not stripped.text:
                self.buffer = MarkerBuffer()
                return events
            self.state, self.buffer = "text", stripped
        if self.state == "text" and self._headers:   # a header ends a message: the next begins after it
            found = [(at, -len(h), h) for h in self._headers for at in [self.buffer.find(h, self.token_ids)]
                     if at >= 0 and self._header_at(self.buffer, at) == h]
            start = self.buffer.find(opening, self.token_ids) if self.format.repeated else -1
            if found and (start < 0 or min(found)[0] < start):
                at, _, header = min(found)
                self._text(self.buffer.slice(0, at), events)
                self.state, self.buffer = "after", self.buffer.slice(at + len(header))
                return events + self.push("")
        if self.state == "text":
            if self.format.repeated or self._headers:   # reasoning opened again after text, or a header to come
                start = self.buffer.find(opening, self.token_ids) if self.format.repeated else -1
                if start >= 0:
                    self._text(self.buffer.slice(0, start), events)
                    self.state, self.buffer, self._leading = "reasoning", self.buffer.slice(start + len(opening)), True
                    self._label = bool(self.format.label)
                    return events + self.push("")
                keep = max([self.buffer.held(opening, self.token_ids)] * self.format.repeated +
                           [self.buffer.held(h, self.token_ids) for h in self._headers])
                self._text(self.buffer.slice(0, len(self.buffer.text) - keep), events)
                self.buffer = self.buffer.slice(len(self.buffer.text) - keep)
                return events
            self._text(self.buffer, events)
            self.buffer = MarkerBuffer()
        return events

    def finish(self):
        """Flush held text: a reply cut inside the reasoning keeps it as reasoning."""
        self._finishing = True
        events = self.push("")
        self.finished = True
        if self.state == "reasoning":
            self._reasoning(self.buffer.text.rstrip(), events)
        elif self.state in ("start", "text"):
            self._text(self.buffer, events)
        self.buffer = MarkerBuffer()
        return events


__all__ = ["REASONING_FORMATS", "ReasoningFormat", "ReasoningSplitter", "reasoning_format", "template_reasoning_format"]
