"""Constrained sampling in the sampler slot: token-constraints' laws (constrained.py) drawn with Core's uniform
(token-sampling's sampling.py), so structured output stays exact under sampled speculation.

The device form masks each constrained row's logits by its Allowed set before any rule, then draws by token-sampling's
device law: sample(logits, params) per step, and staged(rows, device, vocabulary) for a step captured in a CUDA graph,
whose masks sit in a buffer at a fixed address that set(params) fills from the host's bitmask words before the
launch. Inside captured decode rounds (rounds:sampler) it is token-sampling's round form (device_rounds.py) with each
slot's mask staged beside its rules (RoundMasks): every logits row of a constrained slot masked before the law, and
its drafts cut, so it emits one token a round, its column 0's, whose allowed set is the one Core staged (stage_mask,
between rounds, from the request's matcher after the last round's token). Core decodes constrained requests plainly
(one token a round, Core's StepRequest.plain): a verify window under a constraint needs the matcher's mask at every
draft position, which Core computes on the host only once the tokens before it are known; predictions() stays the
host form of that."""
from .constraints import constrained
from .token_sampling import device_law, sampling


def rows_params(rows, params):
    found = params if isinstance(params, list) else [params] * len(rows)
    if len(found) != len(rows) or not all(isinstance(p, dict) for p in found):
        raise ValueError("params is one dict for every row or a list of one dict per row")
    return found


class ConstrainedSampler:
    _rounds, kernel = None, "native"
    draw = "inverse"   # the draw option (token-sampling's sampling.DRAWS): Core's inverse-CDF walk, or the race

    def _drawn(self, params):
        """params with the sampler's draw rule (a list of dicts, or one dict)."""
        if isinstance(params, list):
            return [dict(p, draw=self.draw) for p in params]
        return dict(params, draw=self.draw)

    def _full(self, row, params, allowed):
        """The full-vocabulary law of a row under `allowed` (every token when None)."""
        allowed = sorted(set(allowed)) if allowed is not None else list(range(len(row)))
        return constrained.constrained_law([float(v) for v in row], allowed, params.get("temperature", 0.0),
                                           params.get("top_k", 0), params.get("top_p", 1.0), params.get("min_p", 0.0))

    @staticmethod
    def _ranked(row, probabilities):
        order = sorted(range(len(row)), key=lambda t: (-row[t], t))
        return [(t, probabilities[t]) for t in order if probabilities[t] > 0]

    def law(self, row, params):
        return self._ranked(row, self._full(row, params, params.get("allowed")))

    def _draw(self, row, params, allowed, position, purpose=sampling.SAMPLE):
        pairs = self._ranked(row, self._full(row, params, allowed))
        if not params.get("temperature", 0.0) > 0:
            return pairs[0][0]
        if self.draw == "race" and purpose == sampling.SAMPLE:
            # The race over the constrained law: token-sampling's race (sampling.race) keyed by seed, position,
            # stream and token, so a constrained row draws as token-sampling's race does over the masked row.
            return sampling.race(pairs, params.get("seed", 0), position, params.get("stream", 0))
        u = sampling.uniform(params.get("seed", 0), position, params.get("stream", 0), purpose)
        return sampling.walk(pairs, u * sum(p for _, p in pairs))

    def select(self, rows, params):
        return [self._draw(row, p, p.get("allowed"), p.get("position", 0))
                for row, p in zip(rows, rows_params(rows, params))]

    def predictions(self, rows, drafts, params, draft_laws=None):
        allowed = params.get("allowed")
        per_column = allowed if allowed and isinstance(allowed[0], (list, tuple, set)) else [allowed] * len(rows)
        sampled = params.get("temperature", 0.0) > 0
        out = []
        for c, (row, a) in enumerate(zip(rows, per_column)):
            at = params.get("position", 0) + c
            # Under the race every column predicts the target's own race draw: a draft drawn with the target's keys
            # stands exactly when it equals it (token-sampling's sampling.verify), so no draft law is read.
            if c == len(drafts) or not sampled or not draft_laws or drafts[c] < 0 or self.draw == "race":
                out.append(self._draw(row, params, a, at))
                continue
            d, target = drafts[c], self._full(row, params, a)
            draft = [draft_laws[c].get(t, 0.0) for t in range(len(row))]
            u = sampling.uniform(params.get("seed", 0), at, params.get("stream", 0), sampling.ACCEPT)
            if u < constrained.accept_probability(target, draft, d):
                out.append(d)
                continue
            try:
                repair = constrained.residual(target, draft)
            except ValueError:   # no residual mass: the draft law equals the target law
                out.append(d)
                continue
            pairs = self._ranked(row, repair)
            u = sampling.uniform(params.get("seed", 0), at, params.get("stream", 0), sampling.RESIDUAL)
            out.append(sampling.walk(pairs, u * sum(p for _, p in pairs)))
        return out

    # -- the device form ---------------------------------------------------------------------------------------------------
    def sample(self, logits, params):
        """One token per logits row ([rows][vocabulary], a tensor on the device) by Core's law, each constrained row
        (params' allowed: a crit_plugins.Allowed, or sorted ids) masked to its allowed tokens before the rules."""
        return device_law.sample(logits, self._drawn(params))

    def staged(self, rows, device, vocabulary):
        """Buffers for up to `rows` rows over `vocabulary` tokens at fixed addresses (StagedMasks): set(params) before
        a step, sample(logits) inside it with no host work, the constrained rows masked before the rules."""
        return StagedMasks(rows, device, vocabulary, self.draw)

    # rounds:sampler (crit_plugins.device.DEVICE_EXTENSIONS): token-sampling's round form under RoundMasks.
    def _round_sampling(self):
        if self._rounds is None:
            from .token_sampling import device_rounds
            inner = device_rounds.RoundSampling()
            inner.kernel = self.kernel
            inner.draw = self.draw
            inner.scratch = getattr(self, "scratch", None)   # the engine's scratch, closed with the engine
            self._rounds = RoundMasks(inner)
        return self._rounds

    def close(self):
        """The rounds' buffers go, and a scratch they made for themselves where the engine gave none."""
        if self._rounds is not None:
            self._rounds.inner.close()

    def reserve(self, rows, widest, vocab, device, logprobs=0):
        """The round buffers for up to `rows` rows at up to `widest` drafts over `vocab` logits, the slots' masks
        among them, once, before capturing rounds."""
        return self._round_sampling().reserve(rows, widest, vocab, device, logprobs)

    def stage(self, slot, params):
        """The rules of the request in round slot `slot` (select()'s params; its allowed, a crit_plugins.Allowed or
        sorted ids over the vocabulary, the mask of its next token), in the round's device buffers. Outside a capture."""
        self._round_sampling().stage(slot, params)

    def stage_mask(self, slot, allowed):
        """The allowed set (a crit_plugins.Allowed, or sorted ids) of the next token of the constrained request in
        round slot `slot`, its rules as staged: Core's step engine stages it between two rounds. Outside a capture."""
        self._round_sampling().stage_mask(slot, allowed)

    def laws(self, rows, width):
        return self._round_sampling().inner.laws(rows, width)

    def draft_device(self, view, logits, depth, targets=None):
        """token-sampling's draft (a constrained slot's drafts are cut when its round verifies them)."""
        return self._round_sampling().inner.draft_device(view, logits, depth, targets)

    def predictions_device(self, view, logits, draft_laws=None):
        """Each verify column's prediction by token-sampling's round form over the logits, every row of a
        constrained slot masked to its allowed set first and its drafts cut (it emits its column 0's token);
        capture-safe."""
        return self._round_sampling().predictions_device(view, logits, draft_laws)

    def logprobs_device(self, view, logits, tokens):
        """Core's TokenLogprob of the emitted tokens over the masked logits rows (a constrained slot's law)."""
        return self._round_sampling().logprobs_device(view, logits, tokens)

    def facts(self):
        return self._rounds.inner_facts() if self._rounds is not None else {}


class StagedMasks:
    """A step's sampling rules and allowed masks in device buffers: set(params) copies each row's rules (token-sampling's
    staged form) and its Allowed bitmask words (crit::core::TokenMatcher::allowed_bits: bit t % 32 of word t // 32) into
    pinned host buffers and from them to the device in one asynchronous copy; sample(logits) unpacks the words, puts
    every disallowed token of a constrained row at -inf, and draws by the staged law. Capture-safe."""

    def __init__(self, rows, device, vocabulary, draw="inverse"):
        import torch
        from .token_sampling import device_staged
        self.torch, self.rows, self.vocabulary = torch, int(rows), int(vocabulary)
        self.device = torch.device(device)
        self.words = (self.vocabulary + 31) // 32
        pinned = self.device.type == "cuda"
        self.h_words = torch.zeros(self.rows, self.words, dtype=torch.int32, pin_memory=pinned)
        self.h_masked = torch.zeros(self.rows, dtype=torch.bool, pin_memory=pinned)
        self.d_words = torch.zeros(self.rows, self.words, dtype=torch.int32, device=self.device)
        self.d_masked = torch.zeros(self.rows, dtype=torch.bool, device=self.device)
        self.bits = torch.arange(32, dtype=torch.int32, device=self.device)
        self.law = device_staged.Staged(self.rows, self.device, draw)
        self._copied = None

    def set(self, params):
        """The step's rows in row order: dicts as sample() takes them, a constrained row's allowed a
        crit_plugins.Allowed over this vocabulary."""
        torch = self.torch
        if len(params) > self.rows:
            raise ValueError(f"{len(params)} rows for staged buffers of {self.rows}")
        if self._copied is not None:
            self._copied.synchronize()
        rules = []
        self.h_masked[len(params):] = False     # rows past this step's: no mask left from an earlier one
        for r, p in enumerate(params):
            allowed = p.get("allowed")
            self.h_masked[r] = allowed is not None
            if allowed is not None:
                if not hasattr(allowed, "words"):
                    from crit_plugins import Allowed
                    allowed = Allowed.of(allowed, self.vocabulary)
                if allowed.vocabulary != self.vocabulary:
                    raise ValueError(f"an allowed set over {allowed.vocabulary} tokens for a vocabulary of "
                                     f"{self.vocabulary}")
                if not allowed:
                    raise ValueError("an allowed set holds at least one token")
                self.h_words[r] = torch.frombuffer(bytearray(allowed.words.tobytes()), dtype=torch.int32)
            rules.append({k: v for k, v in p.items() if k != "allowed"})
        self.law.set(rules)
        self.d_words.copy_(self.h_words, non_blocking=True)
        self.d_masked.copy_(self.h_masked, non_blocking=True)
        if self.device.type == "cuda":
            self._copied = torch.cuda.Event()
            self._copied.record()

    def mask(self, rows, width):
        """The allowed tokens of the first `rows` rows over `width` logit columns ([rows][width] bool): every token of
        the vocabulary for an unconstrained row, its allowed ones for a constrained one, none past the vocabulary."""
        return _allowed(self.torch, self.d_words, self.d_masked, self.bits, rows, width, self.vocabulary)

    def sample(self, logits):
        """One token per row of logits ([rows][width]): each constrained row masked, then the staged law."""
        rows, width = logits.shape
        masked = logits.masked_fill(~self.mask(rows, width), float("-inf"))
        return self.law.sample(masked)


class RoundMasks:
    """token-sampling's round form (device_rounds.RoundSampling) with each round slot's allowed mask: stage(slot,
    params) keeps the slot's rules in the inner form and its Allowed bitmask words in device buffers at fixed addresses;
    a round reads every logits row of a constrained slot under its mask, and cuts the slot's drafts (-1: a draft never
    matched, the target's own draw taken), so a constrained slot emits its column 0's token, whose allowed set is the
    one staged. Capture-safe.

    An unconstrained slot's words are every token's (_open: each bit below the vocabulary set) and a staged set's bits
    past the vocabulary are cleared, so the words alone say what each slot allows. The inner form's law reads them with
    the logits, in its own launches, where it can (reads_allowed); elsewhere (the torch law, greedy rounds,
    log-probabilities) _masked blocks the rows first: an AND with each bit's value, a compare and the fill. A view that
    says `constrained` False (a canvas's, whose requests take no constraint) is read as it is."""

    def __init__(self, inner):
        self.inner, self.rows, self.vocabulary = inner, 0, 0
        self.d_words = self.d_masked = None
        self._masks = {}    # slot -> its Allowed words (int32 tensor), kept across a reserve()

    def reserve(self, rows, widest, vocab, device, logprobs=0):
        import torch
        state = self.inner.reserve(rows, widest, vocab, device, logprobs)
        device = torch.device(device)
        if self.d_words is None or (self.rows, self.vocabulary, self.d_words.device) != (rows, vocab, device):
            self.rows, self.vocabulary = int(rows), int(vocab)
            self._open = _inside_words(torch, self.vocabulary, (self.vocabulary + 31) // 32 * [-1])
            self.d_words = self._open.to(device).repeat(self.rows, 1)
            self.d_masked = torch.zeros(self.rows, dtype=torch.bool, device=device)
            self.bits = torch.arange(32, dtype=torch.int32, device=device)
            self._bit_values = torch.tensor([b - (1 << 32) if b >= 1 << 31 else b for b in (1 << i for i in range(32))],
                                            dtype=torch.int32, device=device)   # bit i's value as an int32 word
            for slot, words in sorted(self._masks.items()):
                if slot < self.rows:
                    self.d_words[slot].copy_(words)
                    self.d_masked[slot] = True
        return state

    def stage(self, slot, params):
        if self.d_words is None:
            raise ValueError("reserve(rows, widest, vocab, device) the sampler's round buffers before staging")
        if not 0 <= slot < self.rows:
            raise ValueError(f"round slot {slot} outside the {self.rows} reserved")
        self.inner.stage(slot, {k: v for k, v in params.items() if k != "allowed"})
        self.stage_mask(slot, params.get("allowed"))

    def stage_mask(self, slot, allowed):
        """Only the slot's allowed set (None: unconstrained), its rules as they are: one copy of the bitmask words."""
        import torch
        if self.d_words is None:
            raise ValueError("reserve(rows, widest, vocab, device) the sampler's round buffers before staging")
        if not 0 <= slot < self.rows:
            raise ValueError(f"round slot {slot} outside the {self.rows} reserved")
        if allowed is None:
            if self._masks.pop(int(slot), None) is not None:   # else its words are open already
                self.d_words[slot].copy_(self._open)
                self.d_masked[slot] = False
            return
        if not hasattr(allowed, "words"):
            from crit_plugins import Allowed
            allowed = Allowed.of(allowed, self.vocabulary)
        if allowed.vocabulary != self.vocabulary:
            raise ValueError(f"an allowed set over {allowed.vocabulary} tokens for round logits of {self.vocabulary}")
        if not allowed:
            raise ValueError("an allowed set holds at least one token")
        words = _inside_words(torch, self.vocabulary, torch.frombuffer(bytearray(allowed.words.tobytes()),
                                                                       dtype=torch.int32))
        self._masks[int(slot)] = words
        self.d_words[slot].copy_(words)
        self.d_masked[slot] = True

    def _masked(self, view, logits):
        import torch
        if not getattr(view, "constrained", True):   # a view whose rows never take a mask, over the vocabulary alone
            return logits
        rows = view.rows
        x = logits.reshape(rows, -1, logits.shape[-1])
        width, words = x.shape[-1], self.d_words[:rows]
        if words.shape[1] * 32 >= width:
            blocked = ((words[:, :, None] & self._bit_values) == 0).view(rows, -1)[:, :width]
        else:   # logits wider than the words: the columns past them blocked too
            blocked = ~_allowed(torch, self.d_words, self.d_masked, self.bits, rows, width, self.vocabulary)
        return x.masked_fill(blocked[:, None, :], float("-inf")).reshape(logits.shape)

    def predictions_device(self, view, logits, draft_laws=None):
        if view.width:
            view.drafts[:view.rows, :view.width].masked_fill_(self.d_masked[:view.rows, None], -1)
        if getattr(view, "constrained", True) and self.inner.reads_allowed(view, logits.shape[-1]):
            return self.inner.predictions_device(view, logits, draft_laws, allowed=self.d_words)
        return self.inner.predictions_device(view, self._masked(view, logits), draft_laws)

    def logprobs_device(self, view, logits, tokens):
        return self.inner.logprobs_device(view, self._masked(view, logits), tokens)

    def inner_facts(self):
        state = self.inner._round
        return {"round_sampling": "native" if state.native is not None else "torch"} if state is not None else {}


def _inside_words(torch, vocabulary, words):
    """Bitmask words (int32, a list or a CPU tensor) with every bit past `vocabulary` cleared."""
    words = torch.as_tensor(words, dtype=torch.int32).clone()
    if vocabulary % 32:
        words[-1] &= (1 << vocabulary % 32) - 1
    return words


def _allowed(torch, words, masked, bits, rows, width, vocabulary):
    """[rows][width] bool: each row's allowed columns from its bitmask words (bit t % 32 of word t // 32), every
    column for a row not masked, none past the vocabulary."""
    found = ((words[:rows, :, None] >> bits) & 1).view(rows, -1).bool()
    if found.shape[1] >= width:
        found = found[:, :width]
    else:
        found = torch.cat([found, found.new_zeros(rows, width - found.shape[1])], dim=1)
    inside = torch.arange(width, device=words.device) < vocabulary
    return (found | ~masked[:rows, None]) & inside[None, :]


def create(context, options, parts):
    found = ConstrainedSampler()
    found.kernel = options["rounds"]
    found.draw = options.get("draw", "inverse")
    found.scratch = getattr(context, "scratch", None)   # the engine's scratch: every launch computes in it
    return found
