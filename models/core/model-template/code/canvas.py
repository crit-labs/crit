"""CanvasModel: a composed model that decodes canvases, a fixed number of output tokens computed together over several
passes, by the rule its layout's `canvas` names (a technique's CANVASES: models/techniques/canvases).

The decoder is one: a prompt runs through it as any model's does and writes the KV pools, token after token reading
the ones before. A canvas's tokens stand after the sequence, all see each other and it, and leave the pools as they
are (StepBatch.span, attention:span). A decode row runs one pass of its canvas a step (Core's decode passes: info's
decode_pass_steps), and the pass that settles the canvas gives its tokens, at most the row's output left. The first
pass of the next canvas runs the tokens of the finished one through the prompt path before it, so they join the
sequence as a prompt's do.

A canvas takes no constraint that follows a reply token by token, no drafter, no captured rounds and no preemption by
replay. A replayed request runs its canvases as any request does and gives the tokens it replays; one that asks
log-probabilities is a score of the text it replays, a pass over each of score()'s canvases (crit_core.canvas).

The rule a technique gives, made as Class(model, prefix, spec):

    length, passes                      a canvas's tokens, and the most passes one takes
    open(seed, position)                a new canvas (ids: the tokens its next pass reads; best: the last pass's
                                        tokens)
    stage(canvas, sampling)             before a pass, on the host: what the pass reads of the canvas, into buffers at
                                        fixed addresses, its tokens in `ids`
    enter(x, ctx)                       in the pass: the rows the decoder reads for the staged canvas's embedding rows x
    read(h)                             in the pass: the head's rows, what they give the canvas left in the buffers
    settled(canvas, sampling)           after it, on the host: the canvas takes what the pass left; whether it settled,
                                        its tokens then canvas.best. sampling (None: no pass follows): the parameters
                                        of the next pass, which it stages as stage() does where the canvas did not
    exactness(), facts()                as a block's

A pass is one device program from the staged buffers to the read ones: where every plugin it calls runs inside a
captured graph, it is captured once at load and replayed (crit_plugins.captures), so it costs the host one launch. Each
canvas has its own pass, whatever canvases share a step. A canvas alone in its step starts its next pass before the step
returns, so the device works while the host schedules the next step, which then waits for that pass; a step without the
canvas drops the pass, and the canvas runs it again.
"""
from crit_core.canvas import PATH, canvases, noised
from crit_core.native import StepResult
from crit_plugins.device import PREFILL, SpanBatch, StepBatch

from . import residual
from .blocks import Context
from .model import CORE_SAMPLING, TOP, ComposedModel, Scored

CANVAS = "canvas"   # Session.phase of a decode row


class CanvasModel(ComposedModel):
    def __init__(self, context, options, parts, layout, blocks=None, folder=None, residuals=None):
        drafter = parts.plugin("drafter")
        if drafter is not None:
            raise ValueError(f"model-template: a model that decodes canvases takes no drafter ({drafter}): its tokens "
                             "do not follow one another")
        if options["admission"] == "replay":
            raise ValueError("model-template: option admission replay rebuilds a request token by token: a model that "
                             "decodes canvases takes admission reserve")
        super().__init__(context, {**options, "rounds": False}, parts, layout, blocks, folder, residuals)
        if "attention:span" not in parts.facts("attention"):
            raise ValueError(f"model-template: a canvas's tokens all see each other, and the attention plugin "
                             f"{parts.plugin('attention')} does not provide attention:span")
        for i, layer in enumerate(self.decoder):
            if not getattr(layer.mixer, "spans", False):
                raise ValueError(f"model-template: layer {i} mixes a token with the ones before it only "
                                 f"({type(layer.mixer).__name__}): it computes no canvas")
        from crit_plugins.captures import Captures
        from crit_plugins.prompt_graphs import prompt_fact
        self.span = SpanBatch(self.canvas.length, self.device)
        self.canvas_passes = Captures(self._denoised, device=self.device, keys=(CANVAS,), parts=parts, name="canvases",
                               uses=[*self.uses, "sampler"],
                               fact=lambda slot: "rounds:sampler" if slot == "sampler" else prompt_fact(slot))
        self.pass_problems = self.canvas_passes.problems or [
            f"the attention plugin gathers a canvas's keys on the host (layer {i})" for i, layer in
            enumerate(self.decoder) if not self._captures_span(layer.mixer)][:1]
        if not self.pass_problems:
            self._place(None, 0)
            self.canvas.stage(self.canvas.open(0, 0), {})
            self.canvas_passes.prepare()
        elif self.device.type == "cuda":   # a fallback the engine's facts carry (plain_steps)
            from crit_plugins.policy import record_plain_steps
            record_plain_steps("canvases", self.pass_problems)

    def _captures_span(self, mixer):
        """Whether a layer's attention over a canvas runs inside a captured graph."""
        ask = getattr(self.attention, "captures_span", None)
        return ask is not None and ask(self.pools[mixer.pool], mixer.heads, self.torch.bfloat16)

    def info(self):
        length = self.canvas.length
        found = {**super().info(), "max_batch_tokens": self.chunk + self.concurrency * length,
                 "max_row_tokens": length, "decode_token_work": length, "decode_pass_steps": self.canvas.passes - 1,
                 "score_paths": [PATH], "constraints": False}
        for key in ("decode_via_prompt", "prefill_continuation"):   # a canvas is no prompt's last row
            found.pop(key, None)
        return found

    def facts(self):
        return {**super().facts(), **self.canvas.facts(),
                "canvas_graph": {"captured": self.canvas_passes.captured(CANVAS), "problems": self.pass_problems}}

    def open(self, request):
        session = super().open(request)
        session.canvas = None
        return session

    _ahead = None   # (session, the head's rows) of a pass the step before started, or None

    def step(self, rows):
        results = [None] * len(rows)
        prompts = [i for i, row in enumerate(rows) if not row.prefill_complete]
        decoding = [i for i, row in enumerate(rows) if row.prefill_complete]
        if self._ahead is not None:   # the pass that runs is read first, before another takes its buffers
            started = self._ahead[0]
            decoding.sort(key=lambda i: rows[i].session is not started)
            if not decoding or rows[decoding[0]].session is not started:
                if started.canvas is not None:
                    started.canvas.passes -= 1
                self._ahead = None
        if decoding:
            alone = len(rows) == 1 and self.canvas_passes.captured(CANVAS)
            for i, result in zip(decoding, self._denoise([rows[i] for i in decoding], alone)):
                results[i] = result
        if prompts:
            for i, result in zip(prompts, super().step([rows[i] for i in prompts])):
                results[i] = result
        return results

    def _denoise(self, rows, alone=False):
        """One pass of each row's canvas, a new one where the row has none under way. alone: the canvas's next pass is
        started too (the module's description)."""
        length, results = self.canvas.length, []
        for row in rows:
            s, logprobs = row.session, None
            first = len(s.prompt) + len(s.outputs)
            s.phase, s.rows, s.produced, s.graphed, s.settled = CANVAS, 0, [], False, True
            if s.canvas is None:
                s.rows = first - s.done
                self._written(s.handle, s.prompt + s.outputs, s.done, first)
                s.canvas = self.canvas.open(s.request.sampling.get("seed", 0), len(s.outputs))
                if self._scores(s):
                    s.canvas.ids = self._noised(s.prompt + list(s.request.replay), first)
            sampling = {k: s.request.sampling[k] for k in CORE_SAMPLING if k in s.request.sampling}
            ahead, self._ahead = self._ahead, None
            h = ahead[1] if ahead is not None else self._pass(s.handle, first, s.canvas, sampling)
            if self._scores(s) or self.canvas.settled(s.canvas, sampling if alone else None):
                count = min(length, row.output_tokens)
                s.produced = (list(s.request.replay[len(s.outputs):len(s.outputs) + count]) if s.request.replay
                              else s.canvas.best[:count].tolist())
                s.canvas = None
                if s.request.logprobs is not None:
                    logprobs = self._canvas_logprobs(h, s.produced, min(int(s.request.logprobs), TOP))
            elif alone:   # staged by settled(), at the same place
                self._ahead = s, self.canvas_passes.run(CANVAS)
            results.append(StepResult(0, s.produced, True, token_work=min(length, row.token_work), logprobs=logprobs))
        return results

    @staticmethod
    def _scores(session):
        """Whether the request scores the reply it replays."""
        return bool(session.request.replay) and session.request.logprobs is not None

    def _noised(self, ids, start):
        """A score's canvas over the text `ids` from position start, on the device."""
        return self.torch.tensor(noised(ids, start, self.canvas.length, self.vocabulary), dtype=self.torch.int64,
                                 device=self.device)

    def _canvas_logprobs(self, h, tokens, top_k):
        """[(log-probability, [(id, log-probability), ...])] of a settled canvas's tokens under its last pass."""
        found = self._scored_canvas(Scored(None, top_k), h, tokens)
        return list(zip(found.target, found.top or [[]] * len(tokens)))

    def _scored_canvas(self, found, h, tokens):
        """`found` (Scored) with the scores of `tokens`, a canvas's first ones, under its pass's head rows h."""
        for first, logits in self.canvas_logits(h, len(tokens)):
            some = tokens[first:first + logits.shape[0]]
            found.add(logits[:len(some)], some)
        return found

    def canvas_head(self, h):
        """The head's outputs for a canvas's rows h over the vocabulary, before the family's cap, in the dtype the head
        gives them: one call for the whole canvas, as a prompt chunk's rows are, so the head is read once a pass."""
        whole = [(0, h.shape[0], True)]
        heads = self.head if isinstance(self.head, list) else [self.head]
        parts = [self.program.matmul(h, m, whole) for m in heads]
        found = (parts[0] if len(parts) == 1 else self.torch.cat(parts, dim=-1))[..., :self.vocabulary]
        return found if self.logit_multiplier == 1.0 else found.float() * self.logit_multiplier

    def canvas_logits(self, h, count=None):
        """(first row, FP32 logits) of a canvas's head rows h (its first `count`), a slice at a time: the head's outputs
        the pass read (canvas_head), whatever part of the canvas is asked."""
        step, rows = self.score_slice(), self.canvas_head(h)
        for first in range(0, h.shape[0] if count is None else count, step):
            logits = rows[first:first + step].float()
            yield first, (logits / self.softcap).tanh_().mul_(self.softcap) if self.softcap else logits

    def _place(self, sequence, first):
        """The canvas at positions first .. of `sequence` in the pass's batch and the pools' prompt tables."""
        batch = self.span.place(sequence, first)
        for key, pool in self.pools.items():
            if key not in self.draft_keys:
                stage = getattr(pool, "stage_prompt", None)
                if stage is not None:
                    stage(batch)

    def _pass(self, sequence, first, canvas, sampling):
        """The head's rows of one pass over `canvas`, at position `first` of `sequence`, which reads its logits by the
        request's sampling parameters: the canvas's graph replayed where it is captured. The rows are the pass's own
        until the next one."""
        self._place(sequence, first)
        self.canvas.stage(canvas, sampling)
        return self.canvas_passes.run(CANVAS)

    def _denoised(self, key):
        """A pass over the staged canvas, on the device alone (capture-safe)."""
        batch, rule = self.span, self.canvas
        batch.derive()
        ctx = Context(self, batch, self.rows.of(batch), {}, ids=rule.ids)
        h = ctx.run(lambda x: residual.forward(self, self.decoder, rule.enter(x, ctx), ctx)[0], self.embedded(rule.ids))
        rule.read(h)
        batch.release()
        return h

    def _written(self, sequence, ids, start, end):
        """Positions start .. end of a sequence's tokens `ids` through the prompt path into its pools, a prompt chunk
        at a time: its captured graph where one holds the chunk."""
        while start < end:
            stop = min(end, start + self._score_rows(self.spans.stop(start) - start))
            if self.prompts is not None and self.prompts.graphs and \
                    self.prompts.run(sequence, start, ids[start:stop]) is not None:
                start = stop
                continue
            batch = StepBatch.build([(sequence, start, stop - start, PREFILL)], self.device)
            self._hidden(self.torch.tensor(ids[start:stop], dtype=self.torch.int64, device=self.device), batch)
            for pool in self.kv_pools:
                pool.keep(sequence, stop)
            start = stop

    def score(self, ids, first_target, path="", queries=None, top_k=0):
        """A fixed text's scores as canvases (crit_core.canvas): one pass over each noised canvas of the targets, the
        text before it read as a prompt."""
        length, found = self.canvas.length, Scored(queries, top_k)
        with self._scored(len(ids)) as sequence:
            done = 0
            for start, targets in canvases(first_target, len(ids), length):
                self._written(sequence, ids, done, start)
                done = start
                canvas = self.canvas.open(0, 0)
                canvas.ids = self._noised(ids, start)
                self._scored_canvas(found, self._pass(sequence, start, canvas, {}), ids[start:start + targets])
        return found.scores()
