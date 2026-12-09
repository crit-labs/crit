"""A toy model plugin on the CPU, over its slots' device forms in torch: a batched step model whose next token is a hash
of every token its row sees, so wrong bookkeeping changes it. Its history lives in the kv_cache slot's pool (each
token as its key), its logits rows go to the sampler slot, and with a drafter in the selection a decode row verifies
the drafter's drafts: it emits the drafter's tokens_per_round (2 by default) a round, each computed after the one
before, as an engine whose drafts are always accepted. A step takes step_ms, plus the attention plugin's
seconds_per_token for each token a row of it emits, if it names one. A row's allowed set (a constrained request's)
goes to the sampler with the row's params. With prompt_cache it keeps that many ended requests' sequences in Core's
prompt cache (crit_plugins.prompt_cache): a request that allows it and begins as one of them did prefills only the
rest, and reports the prefix it reused."""
import json
from pathlib import Path
import time

from crit_core.batch import DECODE, PREFILL, StepLayout, step_item
from crit_core.native import Scores, StepResult
from crit_plugins import StepBatch
from crit_plugins.prompt_cache import PromptCache

CORE_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed")


def successor(seen, vocabulary):
    h = 1469598103934665603
    for position, token in enumerate(seen):
        h = ((h ^ ((token + 1) * (position + 1))) * 1099511628211) % 2 ** 64
    return h % vocabulary


class Session:
    def __init__(self, handle, request):
        self.handle, self.request, self.prompt = handle, request, list(request.prompt)
        self.done, self.outputs = 0, []          # KV rows kept; published outputs
        self.reused = 0                          # the prefix the prompt cache gave it, until its first step reports it
        self.pending, self.produced, self.phase, self.rows = None, [], None, 0


class ToyModel:
    def __init__(self, context, options, parts):
        import torch
        self.torch, self.options, self.parts = torch, options, parts
        self.sampler = parts["sampler"]
        # Every slot takes part in a step, as Core's loader checks: the toy's one-weight projection and attention over
        # the step's rows read nothing the toy's tokens depend on. `skip` leaves one slot out (a test).
        self.skip = options["skip"]
        self.proj, self.attention = parts["projections"], parts["attention"]
        device = getattr(context, "device", None)   # the loader's device (the CPU for a context without one)
        self.device = torch.device(device if isinstance(device, str) else "cpu")
        self.weight = self.proj.load({"weight": torch.ones(1, 1, device=self.device)}, "fp32")
        self.drafts = parts.get("drafter") is not None
        self.width = int(getattr(parts.get("drafter"), "tokens_per_round", 2)) if self.drafts else 1
        self.per_token = float(getattr(parts["attention"], "seconds_per_token", 0.0))
        config = getattr(context, "config", None) or {}
        text = config.get("text_config") or {}
        self.vocabulary = int(text.get("vocab_size") or config.get("vocab_size") or options["vocabulary"])
        self.context = int(getattr(context, "context_tokens", None) or options["context"])
        model = getattr(context, "model", None)
        generation = Path(model) / "generation_config.json" if isinstance(model, (str, Path)) else None
        eos = json.loads(generation.read_text(encoding="utf-8")).get("eos_token_id") if generation and generation.is_file() else []
        self.stops = sorted(set(eos if isinstance(eos, list) else [eos])) if eos is not None else []
        if self.skip != "placement":
            parts["placement"].plan({"toy.table": 4 * self.vocabulary}, {"device": 1 << 40, "host": 1 << 40})
        self.pool = parts["kv_cache"].pool([0], 1, 1, self.context, self.device, dtype="fp32")
        self.handles, self.steps, self.closed = 0, [], False
        self.cache = PromptCache([self.pool], entries=options["prompt_cache"]) if options.get("prompt_cache") else None
        # prompt_graphs: the step's projection work as a captured chunk of its rows, replayed (a test of Core's loader,
        # which counts a replay as the calls its capture made). prompt_width: the columns each row's product sums (wide,
        # cuBLAS splits the sum through its workspace: a test of engines side by side).
        self.prompts = None
        if options.get("prompt_graphs", "off") != "off" and torch.cuda.is_available():   # toy-vision has no such option
            from crit_plugins.prompt_graphs import PromptGraphs
            width = int(options.get("prompt_width", 1))
            self.graph_weight = self.proj.load({"weight": torch.ones(1, width, device="cuda")}, "fp32")
            self.prompts = PromptGraphs(self._chunk, device="cuda", buckets=(16,), parts=parts, uses=["projections"])
            self.prompts.prepare()

    def _chunk(self, batch):
        x = batch.tokens_t.float()[:, None].expand(-1, self.graph_weight.shape[1]).contiguous()
        if self.options["prompt_graphs"] == "skip":
            return x @ self.graph_weight.T
        return self.proj.matmul(x, self.graph_weight, prompt=True)   # a captured prompt chunk

    def info(self):
        return {"implementation": "toy step model", "vocabulary": self.vocabulary, "context": self.context,
                "prefill_chunk": self.options["prefill_chunk"], "max_concurrency": self.options["concurrency"],
                "max_pending": self.options["pending"], "max_batch_tokens": 64, "max_row_tokens": self.width,
                "stop_tokens": self.stops, "sampling": {key: True for key in CORE_SAMPLING},
                "token_logprobs": True, "max_top_logprobs": 20, "scoring": True, "query_scoring": True,
                "score_paths": ["prefill"], "replay": True, "speculative": self.drafts, "plain": self.drafts,
                # A toy draft step reads one FP32 value a vocabulary entry.
                **({"draft_bytes_per_step": 4 * self.vocabulary} if self.drafts else {}),
                **({"prompt_cache": True} if self.cache is not None else {})}

    def open(self, request):
        self.handles += 1
        session = Session(self.handles, request)
        if self.cache is None:
            self.pool.open(session.handle)
        else:
            # The rows a kept sequence already holds for this prompt: prefill starts after them.
            session.done = session.reused = self.cache.open(session.handle, session.prompt, request.prompt_cache)
        return session

    # -- the pool holds each token as its key ----------------------------------------------------------------------------
    def _write(self, rows):
        """Rows of (session, first position, tokens) into the pool, each row in its session's phase (a verified
        draft's row a decode row); returns the StepBatch they form."""
        batch = StepBatch.build([(s.handle, first, len(tokens), s.phase) for s, first, tokens in rows], self.device)
        ids = self.torch.tensor([t for _, _, tokens in rows for t in tokens], dtype=self.torch.float32,
                                device=self.device).view(-1, 1, 1)
        self.pool.write(0, self.pool.reserve(batch), ids, ids)
        return batch

    def _history(self, session, count):
        return [int(t) for t in self.pool.gather(0, session.handle, count)[0].view(-1).tolist()]

    def _token(self, session, count, allowed=None):
        """The token after the first `count` positions of the session's KV."""
        replay = session.request.replay
        if replay:
            return replay[len(session.outputs) + len(session.produced)]
        logits = self.torch.zeros(1, self.vocabulary, device=self.device)
        logits[0, successor(self._history(session, count), self.vocabulary)] = 10.0
        params = {key: session.request.sampling[key] for key in CORE_SAMPLING if key in session.request.sampling}
        if allowed is not None and self.skip != "masks":
            params["allowed"] = allowed
        return int(self.sampler.sample(logits, [params])[0])

    def step(self, rows):
        if self.options["step_ms"]:
            time.sleep(self.options["step_ms"] / 1000)
        if self.per_token:
            time.sleep(self.per_token * max(min(self.width, row.output_tokens or 1) for row in rows))
        layout = StepLayout(step_item(row, len(row.session.prompt), row.session.done) for row in rows)
        self.steps.append((len(rows), layout.decode_items))
        placed = []
        for placement in layout.placements:
            s = rows[placement.item].session
            s.phase, s.produced = placement.phase, []
            inputs = [s.pending] if placement.phase == DECODE else s.prompt[s.done:s.done + placement.rows]
            s.rows = len(inputs)
            placed.append((s, s.done, inputs))
        batch = self._write(placed)
        if self.prompts is not None:
            for s, first, inputs in placed:
                if self.prompts.run(s.handle, first, inputs) is None:
                    self.proj.matmul(self.torch.ones(1, 1, device=self.device), self.weight, prompt=False)
        elif self.skip != "projections":
            self.proj.matmul(self.torch.ones(1, 1, device=self.device), self.weight, prompt=False)
        if self.skip != "attention":
            self.attention.forward(0, self.torch.ones(batch.tokens, 1, 1, device=self.device), self.pool, batch)
        results = [None] * len(rows)
        for placement, (s, first, inputs) in zip(layout.placements, placed):
            row = rows[placement.item]
            if placement.logits:
                s.produced.append(self._token(s, first + len(inputs), row.allowed))
                width = self.width if placement.phase == DECODE and not s.request.plain else 1
                while len(s.produced) < min(width, row.output_tokens):
                    # A draft, verified: its token goes in as the next row before the next token is computed.
                    at = first + len(inputs) + len(s.produced) - 1
                    self._write([(s, at, [s.produced[-1]])])
                    s.produced.append(self._token(s, at + 1, row.allowed))
            logprobs = None
            if s.request.logprobs is not None:
                width = min(int(s.request.logprobs), 20)
                logprobs = [(-0.5, [((t + a) % self.vocabulary, -0.5 - 0.25 * a) for a in range(width)])
                            for t in s.produced]
            # A prompt's first step reports the reused prefix with the rows it computed (Core's retained prefixes).
            reused, s.reused = (s.reused, 0) if placement.phase == PREFILL else (0, s.reused)
            results[placement.item] = StepResult(placement.rows + reused if placement.phase == PREFILL else 0, s.produced,
                                                 placement.logits > 0, reused, placement.rows, logprobs)
        return results

    def commit(self, decisions):
        for d in decisions:
            s = d.session
            if s.phase is None:
                continue
            if d.cancelled:
                self.pool.keep(s.handle, s.done)
            elif s.phase == PREFILL:
                # A prompt chunk keeps every row it wrote.
                self.pool.keep(s.handle, s.done + s.rows)
            else:
                # A decode round keeps the pending token and the drafts Core accepted after it.
                self.pool.keep(s.handle, s.done + d.accepted)
            s.done = self.pool.length(s.handle)
            if not d.cancelled and d.accepted:
                s.pending = s.produced[d.accepted - 1]
                s.outputs += s.produced[:d.accepted]
            s.phase, s.produced = None, []

    def retire(self, session, finish):
        if self.cache is None:
            self.pool.close(session.handle)
        else:
            # The pool holds the prompt and every output written as a row: all but the last, still pending.
            held = (session.prompt + session.outputs)[:session.done]
            self.cache.retire(session.handle, None if finish == "failed" else held)

    def telemetry(self):
        return self.cache.telemetry() if self.cache is not None else {}

    def exactness(self):
        """The level of its own arithmetic (crit_plugins.exactness): a token is an integer hash of what its row sees,
        the same whether the row decodes or prefills, so a prompt row has the bits of the same token decoded (exact)
        and a decode row's bits are its own (row-exact). Its slots state their own."""
        return {"decode": "row-exact", "prompt": "exact"}

    def score(self, ids, first_target, path="", queries=None, top_k=0):
        targets = range(first_target, len(ids))
        v = self.vocabulary
        return Scores([-0.5] * len(targets), [[-1.0] * len(row) for row in queries] if queries else None,
                      [successor(ids[:t], v) for t in targets],
                      [[((ids[t] + a) % v, -0.5 - 0.25 * a) for a in range(top_k)] for t in targets] if top_k else None)

    def close(self):
        if self.cache is not None:   # the prompt cache leaves the device's givers
            self.cache.close()
        self.closed = True


def create(context, options, parts):
    return ToyModel(context, options, parts)
