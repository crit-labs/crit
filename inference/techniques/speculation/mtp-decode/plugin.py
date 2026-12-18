"""Copy drafts in the drafter slot: mtp-decode's bounded exact-window index over accepted tokens (prompt_copy.py) as the
host form; inside captured decode rounds the same copies from each round slot's token history on the device
(device_drafts.HistoryCopies, the draft:device extension), so they need no host between rounds. With `override`, the
model's draft head drafts the chain and a copy matching at least `override` tokens replaces its first drafts.

A request's predicted reply (draft:prediction: start's and seed's `prediction`, the tokens of the text its client
expects back) is one more text the copies continue, held after the prompt as a reply would be
(prompt_copy.hold_prediction). Its tokens are drafts like any copy's: the target verifies each one, so the reply's
tokens are those of the request without it. The device form counts, per request, the drafts that came from the
prediction and those of them the target accepted (round_counters)."""
from .mtp import prompt_copy

# The host index bounds its context; the device ring searches its last `capacity` - (widest + 1) positions.
MAX_TOKENS = 1 << 30


def argmax(row):
    return max(range(len(row)), key=lambda t: (row[t], -t))


class PromptCopyDrafter:
    # What the device form adds to each request's facts (crit_plugins.rounds: a part's round counters): the drafts
    # that came from the request's predicted reply, and those of them the target accepted.
    round_counters = ("prediction_drafted", "prediction_accepted")

    def __init__(self, options):
        self.options, self.indices = options, {}
        # Recall (option recall, off at 0): past requests' texts, held before a new request's own tokens.
        self.recall = prompt_copy.RecallStore(options["recall_store"], options["window"]) \
            if options["recall"] else None
        # sequence -> the tokens its index holds that are not its own: (recalled ones before its own, its prompt's
        # length, a prediction's and its lead's after the prompt)
        self.recalled = {}
        self.copies, self._threshold = None, options["override"]
        # Whether this drafter, as configured, asks the model's draft head: copy drafts alone never do, so a model
        # that loads a draft layer for it keeps that layer up for nothing (a model plugin reads this to refuse it).
        self.uses_head = bool(self._threshold)

    def _recalled(self, tokens):
        """The past text a request with these tokens holds before its own (recall), () without recall."""
        return self.recall.recall(list(tokens), self.options["recall"]) if self.recall is not None else ()

    def start(self, sequence, tokens, prediction=None, outputs=0):
        """`sequence` drafts from here: its `tokens` so far (the prompt, then `outputs` output tokens), after the past
        text recall holds for them. prediction: the tokens of the reply the request predicts (None: none)."""
        window = self.options["window"]
        tokens = list(tokens)
        history = max(window, self.options["history_window"])
        recalled = self._recalled(tokens)
        own, prediction, lead = prompt_copy.hold_prediction(tokens, prediction, min(outputs, len(tokens)),
                                                            max(64, history))
        self.recalled[sequence] = (len(recalled), own, len(prediction) + len(lead))
        self.indices[sequence] = prompt_copy.PromptCopyIndex(
            list(recalled) + tokens[:own] + prediction + lead + tokens[own:], window=window, history_window=history,
            max_draft=64, max_tokens=MAX_TOKENS)

    def reset_recall(self):
        """Forget every past request's text (a new tenant, an evaluation case of its own)."""
        if self.recall is not None:
            self.recall.reset()

    def propose(self, sequence, width, head=None):
        index = self.indices[sequence]
        if self._threshold and head is None:
            raise ValueError("mtp-decode with override drafts the chain from the engine's draft head: pass head")
        if self._threshold:
            path = []
            for _ in range(width):
                path.append(argmax(head([list(path)])[0]))
            copied, matched = index.propose_matched(width) if width else ((), 0)
            if matched >= self._threshold:
                path[:len(copied)] = copied
            drafts = path
        else:
            drafts = list(index.propose(width)) if width else []
        return {"tokens": [index.tokens[-1]] + list(drafts), "parents": list(range(-1, len(drafts))), "laws": None}

    def observe(self, sequence, emitted):
        self.indices[sequence].append(list(emitted))

    def release(self, sequence):
        index = self.indices.pop(sequence, None)
        skip, own, extra = self.recalled.pop(sequence, (0, 0, 0))
        if index is not None and self.recall is not None:   # its own text: no recalled one, no prediction
            self.recall.add(index.tokens[skip:skip + own] + index.tokens[skip + own + extra:])

    # draft:device (crit_plugins.device.DEVICE_EXTENSIONS)
    def reserve(self, rows, widest, vocab, device):
        """Each of `rows` round slots' token history ring for rounds of up to `widest` drafts, once, before any bind
        or capture (the round driver calls it)."""
        from .mtp import device_drafts
        w = self.options["window"]
        self.copies = device_drafts.HistoryCopies(rows, self.options["capacity"], w,
                                                  max(w, self.options["history_window"]), widest, device)
        self.bound = {}
        return self.copies

    def _ring(self):
        if self.copies is None:
            raise ValueError("mtp-decode: reserve(rows, widest, vocab, device) its round buffers first")
        return self.copies

    def bind(self, slot, sequence):
        """Round slot `slot` holds `sequence` (the round driver's bind): its history is empty until seed(). Outside a
        capture."""
        self._ring().bind(slot, [])

    def seed(self, slot, tokens, prediction=None, outputs=1):
        """Round slot `slot`'s tokens so far, positions 0 .. frontier: the prompt and the `outputs` output tokens, the
        pending token last (the round driver seeds the slot as it binds it), after the past text recall holds for
        them. prediction: the tokens of the reply the request predicts (None: none), held after the prompt. Outside a
        capture."""
        tokens = list(tokens)
        self._ring().bind(slot, tokens, self._recalled(tokens), prediction or (), outputs)
        self.bound[slot] = True

    def unbind(self, slot):
        """The slot's request ended: with recall its text (the ring's history, read back once) joins the store."""
        ring = self._ring()
        if self.recall is not None and self.bound.pop(slot, False):
            self.recall.add(ring.history(slot))
        ring.bind(slot, [])

    def move(self, source, target):
        self._ring().move(source, target)
        if hasattr(self, "bound"):
            self.bound[target] = self.bound.pop(source, False)

    def draft(self, view, head=None, sampler=None):
        """view.drafts[:, :width]: each row's copy (PAD past it), or with `override` the head's chain with long copies
        over its first drafts; in sampled rounds a copied draft has no law (its column is verified by the target's own
        draw); capture-safe."""
        import torch
        from .mtp import device_drafts
        rows, width = view.rows, view.width
        ring = self._ring()
        if self._threshold:
            if head is None:
                raise ValueError("mtp-decode with override drafts the chain from the model's draft head")
            device_drafts.head_chain(view, head, sampler)
        if not width:
            return
        copies, counts, matched = ring.propose(view, width)
        if self._threshold:
            device_drafts.override(view, copies, counts, matched, self._threshold, ring.sourced[:rows])
        else:
            view.drafts[:rows, :width] = copies
            if view.mode == "sampled":   # every column a copy or PAD: none was drawn from a law
                view.draft_laws.clear(rows, width, torch.ones_like(copies, dtype=torch.bool))

    def commit_round(self, view):
        """Each row's history takes the round's emitted tokens (a row that emitted none keeps its own); idempotent
        from the round's start. The round driver commits the draft head itself."""
        self._ring().commit(view)

    def count_round(self, view):
        """The round's drafts that came from each row's predicted reply (those the row's own width kept, in a row that
        emitted) and the ones among them the target accepted, added into the round's counters; capture-safe."""
        import torch
        rows = view.rows
        offered = torch.minimum(self._ring().sourced[:rows], view.limit).clamp(max=view.width)
        offered = offered * (view.n_emitted > 0).long()
        view.counter("prediction_drafted").add_(offered)
        view.counter("prediction_accepted").add_(torch.minimum(offered, view.n_matched))


def create(context, options, parts):
    return PromptCopyDrafter(options)
