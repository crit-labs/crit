"""Bounded exact-window lookup over accepted tokens; proposals still need verification."""
from collections import deque
from dataclasses import dataclass


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _tokens(values):
    result = tuple(values)
    if any(type(t) is not int or not 0 <= t < 1 << 31 for t in result):
        raise ValueError("tokens must be nonnegative signed-32-bit IDs")
    return result


class PromptCopyIndex:
    """Serial callers; bounded context and recent occurrences per exact token window.

    Tuple dictionary keys compare actual tokens even when their hashes collide.
    Evicting older occurrences can reduce proposal quality, never bypass target checks.
    Rewind rebuilds the index so previously evicted occurrences can become visible again.
    """

    def __init__(self, prompt=(), *, window=4, history_window=8, max_draft=8,
                 max_matches=64, max_tokens=32768):
        self.window = _integer(window, "window", 1)
        self.history_window = _integer(history_window, "history_window", self.window)
        self.max_draft = _integer(max_draft, "max_draft", 1)
        self.max_matches = _integer(max_matches, "max_matches", 1)
        self.max_tokens = _integer(max_tokens, "max_tokens", 1)
        self._tokens = []
        self._positions = {}
        self.append(prompt)
        self._prompt_end = len(self._tokens)

    @property
    def tokens(self):
        return tuple(self._tokens)

    def __len__(self):
        return len(self._tokens)

    def _add_window(self, end):
        start = end - self.window
        if start < 0:
            return
        key = tuple(self._tokens[start:end])
        bucket = self._positions.get(key)
        if bucket is None:
            bucket = self._positions[key] = deque(maxlen=self.max_matches)
        bucket.append(start)

    def append(self, accepted):
        accepted = _tokens(accepted)
        if len(self._tokens) + len(accepted) > self.max_tokens:
            raise ValueError("accepted context exceeds index capacity")
        old = len(self._tokens)
        self._tokens.extend(accepted)
        for end in range(old, len(self._tokens)):
            self._add_window(end)

    def rewind(self, length):
        _integer(length, "length")
        if length > len(self._tokens):
            raise ValueError("rewind cannot extend accepted context")
        if length == len(self._tokens):
            return
        del self._tokens[length:]
        self._prompt_end = min(self._prompt_end, length)
        self._positions.clear()
        for end in range(self.window, length):
            self._add_window(end)

    def propose(self, remaining=None, *, vocabulary=None, stop_tokens=()):
        return self.propose_matched(remaining, vocabulary=vocabulary, stop_tokens=stop_tokens)[0]

    def propose_matched(self, remaining=None, *, vocabulary=None, stop_tokens=(), longest=64):
        """(propose()'s draft, matched): how many accepted tokens before the copied continuation equal the context's
        last tokens, at least `window` with a draft and at most `longest`, 0 without one. A long match is evidence
        the copy continues, for overriding another drafter's tokens (device-speculative-round's CopyDrafts)."""
        _integer(longest, "longest", 1)
        limit = self.max_draft if remaining is None else min(
            self.max_draft, _integer(remaining, "remaining"))
        if vocabulary is not None:
            _integer(vocabulary, "vocabulary", 1)
        stops = frozenset(_tokens(stop_tokens))
        length, width = len(self._tokens), self.window
        if not limit or length <= width:
            return (), 0
        suffix = tuple(self._tokens[-width:])
        best, source = (), 0
        for start in reversed(self._positions.get(suffix, ())):
            end = start + width
            if end >= length:  # The suffix itself has no known continuation.
                continue
            if start >= self._prompt_end:
                required = self.history_window
                if end < required or length < required or (
                    self._tokens[end-required:end] != self._tokens[length-required:length]
                ):
                    continue
            candidate = []
            for token in self._tokens[end:min(length, end + limit)]:
                if vocabulary is not None and token >= vocabulary:
                    break
                candidate.append(token)
                if token in stops:
                    break
            if len(candidate) > len(best):
                best, source = tuple(candidate), end
            if len(best) == limit:
                break
        if not best:
            return (), 0
        matched = width
        while (matched < longest and matched < source
               and self._tokens[source - matched - 1] == self._tokens[length - matched - 1]):
            matched += 1
        return best, matched


def hold_prediction(tokens, prediction, outputs=1, keep=64, room=None):
    """Where a request's predicted reply sits among the tokens its copies search: (own, prediction, lead) for the
    held order tokens[:own] + prediction + lead + tokens[own:]. `tokens` are the request's so far (the prompt, then its
    `outputs` output tokens, the pending one last) and own = the prompt's length, so the prediction follows the prompt
    as a reply would: the context continues into it as soon as its last `window` tokens (the prompt's end and the
    reply's first tokens) occur there. lead: the prompt's last `keep` tokens again, so the context a copy is matched
    against is unbroken behind the outputs. The prediction and the lead are prompt to the copy rule (an occurrence
    there needs the window alone) and more recent than the prompt (a copy of equal length comes from the prediction).
    room: the most positions the prediction and the lead may take (None: any), the prediction's head kept; without a
    prediction that fits, (own, [], [])."""
    tokens, prediction = list(tokens), list(_tokens(prediction or ()))
    own = max(0, len(tokens) - _integer(outputs, "outputs"))
    lead = tokens[max(0, own - _integer(keep, "keep")):own]
    if room is not None:
        prediction = prediction[:max(0, room - len(lead) - (len(tokens) - own))]
    return (own, prediction, lead) if prediction else (own, [], [])


class RecallStore:
    """Past requests' texts (prompt and output, in the order they ended) that a new request's copies may continue:
    SuffixDecoding's and TensorFold's recall over earlier requests, as an exact-window store. At most `max_tokens`
    tokens are kept, the oldest texts leaving first. recall(tokens, budget) picks the texts that share the most
    `window`-token windows with the context's last `probe` tokens (the more recent first among equals), at most
    `budget` tokens of them, which the copy index then holds before the request's own tokens as prompt. reset()
    forgets every text (a store must not carry one tenant's or one evaluation case's text into another)."""

    def __init__(self, max_tokens, window=3, probe=256):
        self.max_tokens = _integer(max_tokens, "max_tokens", 1)
        self.window, self.probe = _integer(window, "window", 1), _integer(probe, "probe", 1)
        self.texts = deque()   # (serial, tokens), oldest first
        self.held, self.serial = 0, 0

    def add(self, tokens):
        tokens = _tokens(tokens)
        if len(tokens) <= self.window:
            return
        tokens = tokens[-self.max_tokens:]
        self.serial += 1
        self.texts.append((self.serial, tokens))
        self.held += len(tokens)
        while self.held > self.max_tokens:
            self.held -= len(self.texts.popleft()[1])

    def recall(self, tokens, budget):
        """The tokens a request with context `tokens` holds before its own: the texts most like its tail, joined
        oldest first (so the most alike sits next to the context), within `budget` tokens; () without any."""
        _integer(budget, "budget")
        tokens = _tokens(tokens)
        w = self.window
        if not budget or not self.texts or len(tokens) < w:
            return ()
        tail = tokens[-self.probe:]
        wanted = {tail[i:i + w] for i in range(len(tail) - w + 1)}
        scored = []
        for serial, text in self.texts:
            hits = len(wanted & {text[i:i + w] for i in range(len(text) - w + 1)})
            if hits:
                scored.append((hits, serial, text))
        chosen, used = [], 0
        for hits, serial, text in sorted(scored, reverse=True):
            if used + len(text) > budget:
                continue
            chosen.append((serial, text))
            used += len(text)
        return tuple(t for _, text in sorted(chosen) for t in text)

    def reset(self):
        self.texts.clear()
        self.held = 0


@dataclass(frozen=True)
class CopyBatch:
    proposals: tuple[tuple[int, ...], ...]
    width: int
    verification_rows: int


def propose_batch(indices, row_budget, *, bucket=1, remaining=None,
                  vocabulary=None, stop_tokens=()):
    """Charge every row for the shared draft width plus one target prediction.

    Proposals stay ragged: the engine must mask padding and reconcile each row's
    actual prefix. Bucketing does not invent accepted tokens or target predictions.
    """
    indices = tuple(indices)
    _integer(row_budget, "row_budget")
    _integer(bucket, "bucket", 1)
    if not indices:
        return CopyBatch((), 0, 0)
    if row_budget < len(indices):
        raise ValueError("budget cannot cover one target prediction per request")
    stop_tokens = _tokens(stop_tokens)
    remaining = (None,) * len(indices) if remaining is None else tuple(remaining)
    if len(remaining) != len(indices):
        raise ValueError("one remaining output budget per request required")
    limit = row_budget // len(indices) - 1
    proposals = tuple(index.propose(limit if r is None else min(limit, _integer(r, "remaining")),
                                    vocabulary=vocabulary, stop_tokens=stop_tokens)
                      for index, r in zip(indices, remaining))
    width = max(map(len, proposals))
    width = min(limit, ((width + bucket - 1) // bucket) * bucket)
    return CopyBatch(proposals, width, len(indices) * (width + 1))
