"""A canvas of output tokens denoised together: accepted by an entropy bound, conditioned on the pass before.

A model technique: the model plugin (models/core/model-template) mounts this code as its source `entropy_canvas` and
decodes by the rule entropy-canvas a layout's `canvas` names (README.md).

A canvas starts as tokens drawn uniformly from the vocabulary. Each pass runs the whole canvas through the decoder,
its tokens seeing each other and the sequence before them, and reads every position's logits at the pass's temperature
(a line from t_max down to t_min): the token drawn there, the most likely token, and the law's entropy. The positions
of lowest entropy are accepted while the entropies of those before them sum to at most the bound, and keep the token
drawn; every other position takes a fresh uniform token. The canvas settles once its most likely tokens are those of
the passes before and the mean entropy is below a threshold, or at the last pass, and its most likely tokens are the
output. The next pass is conditioned on this one: the expected embedding of each position's law, through a norm and a
gated MLP, is added to the canvas's embedding rows, and their sum normed.

Every draw is Core's (crit_core.draws), keyed by the request's seed, the output position and the pass, so a request's
canvases are the same whatever canvases share its steps."""

from crit_core.canvas import schedule, temperature
from crit_core.draws import USER, signed, uniforms

from crit_plugins.arithmetic import ALONE, kept

from ..swiglu.swiglu import SwiGLU

EMBEDDED = 16384   # the embedding rows a pass's expected embeddings read at a time
# The expected embeddings leave out a token whose probability is below this share of the most likely one's at every
# position: together below 2e-4 of a position's law on a released checkpoint's passes, less than BF16 rounds its sums by
NEGLIGIBLE = 2.0 ** -24

ENTROPY_BOUND = 0.1   # where the checkpoint's generation_config.json names none


class Canvas:
    """A canvas under way: the tokens its next pass reads (ids, [length]), the expected embeddings of the pass before
    (soft, None before the first), the passes run, the most likely tokens of the last passes (history,
    [stability_threshold][length]), and best, the last pass's: the output once it settled. seed and position key its
    draws: the request's seed and the first output position."""

    def __init__(self, ids, seed, position):
        self.ids, self.seed, self.position = ids, seed, position
        self.soft, self.passes, self.history, self.best = None, 0, None, None


class Draws:
    """What the sampler's round form reads of a slice of a canvas (crit_plugins.rounds' view): one row of `count`
    columns, no draft among them, the first at output position out_count, under no constraint."""
    rows, mode, draft_laws, constrained = 1, "sampled", None, False

    def __init__(self, torch, count, device):
        self.width = count - 1
        self.out_count = torch.zeros(1, dtype=torch.int64, device=device)
        self.drafts = torch.full((1, max(self.width, 1)), -1, dtype=torch.int64, device=device)
        self.predictions = torch.zeros(1, count, dtype=torch.int64, device=device)


class EntropyCanvas:
    """The rule (the module's description), made as Class(model, prefix, spec): prefix is the conditioning's tensors
    (its pre_norm, gate_proj, up_proj and down_proj), spec the layout's canvas entry, whose length names the config
    key of a canvas's tokens. The schedule and the thresholds are generation_config.json's (crit_core.canvas.schedule)."""

    def __init__(self, model, prefix, spec):
        m = self.m = model
        torch = m.torch
        self.length = int(m.whole.config[spec["length"]])
        stored = m.whole.json("generation_config.json") or {}
        self.rule = rule = schedule(stored)
        self.passes, self.stable = rule["max_denoising_steps"], rule["stability_threshold"]
        self.confident = rule["confidence_threshold"]
        bound = (stored.get("sampler_config") or {}).get("entropy_bound")
        self.bound = ENTROPY_BOUND if bound is None else float(bound)
        if self.length < 1 or self.passes < 1:
            raise ValueError(f"model-template: a canvas of {self.length} tokens in {self.passes} passes decodes nothing")
        self.norm = m.ck.get(prefix + "pre_norm.weight", m.device)
        # The sum's norm stores no weight: what its weight would be where the family's norms add an offset to theirs
        self.unit = torch.full_like(self.norm, 1.0 - m.norm_offset)
        self.mlp = SwiGLU(m, None, prefix, spec)
        self.at = torch.arange(self.length, dtype=torch.int64, device=m.device)
        # A pass's buffers, at fixed addresses. Staged: the canvas's tokens, the expected embeddings and the most likely
        # tokens of the passes before, the seed, first output position and pass its draws are keyed by, the pass's
        # temperature. Read: the next pass's tokens, the most likely tokens, what the next pass's expected
        # embeddings are made of (the laws' weights, their sums, and in the first places of `kept` the tokens any of
        # them gives more than a negligible weight), and in `state` whether the most likely tokens are the passes'
        # before and sure, and how many tokens are kept.
        ids = dict(dtype=torch.int64, device=m.device)
        self.ids, self.next_ids, self.best = (torch.zeros(self.length, **ids) for _ in range(3))
        self.soft = torch.zeros(self.length, m.hidden, dtype=torch.bfloat16, device=m.device)
        self.history = torch.zeros(self.stable, self.length, **ids)
        self.keys = torch.zeros(3, **ids)
        self.heat = torch.zeros(1, dtype=torch.float32, device=m.device)
        # Staged from pinned memory on CUDA, which waits for the last copy out of it alone
        pinned = m.device.type == "cuda"
        self.host = torch.zeros(3, dtype=torch.int64, pin_memory=pinned)
        self.copied = torch.cuda.Event() if pinned else None
        self.kernel = m.kernel("token-sampling")
        self.weights = torch.zeros(self.length, m.vocabulary, device=m.device,
                                   dtype=torch.float32 if self.kernel is None else torch.bfloat16)
        self.totals = torch.zeros(self.length, dtype=torch.float32, device=m.device)
        self.tokens = torch.arange(m.vocabulary, **ids)
        self.kept = torch.zeros(m.vocabulary + 1, **ids)
        self.state = torch.zeros(2, **ids)
        self.draws = None   # each slice's Draws, made with the sampler's buffers at the first canvas staged

    def exactness(self):
        """A canvas's own arithmetic (its entropies and its expected embeddings) runs in calls of that canvas alone,
        of one shape whatever canvases share the step."""
        return kept(ALONE)

    def facts(self):
        return {"canvas": self.length, "denoising_passes": self.passes, "temperatures": [self.rule["t_max"], self.rule["t_min"]],
                "entropy_bound": self.bound, "stability_threshold": self.stable,
                "confidence_threshold": self.confident}

    def noise(self, seed, position, stream):
        """[length] uniform tokens of the vocabulary, the draws of a stream (a pass; 0 before the first) of the canvas
        whose request has `seed` ([1] int64) and whose first token is output `position`."""
        drawn = uniforms(seed, self.at + position, stream, USER)
        return (drawn * self.m.vocabulary).to(self.m.torch.int64)

    def open(self, seed, position):
        """A new canvas of the request with `seed`, its first token output `position`."""
        canvas = Canvas(None, int(seed), int(position))
        canvas.ids = self.noise(self.m.torch.tensor([signed(canvas.seed)], device=self.m.device), canvas.position, 0)
        return canvas

    def stage(self, canvas, sampling):
        """The canvas's next pass, numbered here, in the pass's buffers, and the request's sampling parameters in the
        sampler's: its temperature multiplies the schedule's in the draw (0 or none: the most likely token), its top_k,
        top_p and min_p cut the drawn law. Outside the pass's graph, and without waiting for one that runs."""
        m, torch = self.m, self.m.torch
        canvas.passes += 1
        if self.draws is None:
            step = m.score_slice()
            counts = [min(step, self.length - first) for first in range(0, self.length, step)]
            m.sampler.reserve(1, max(counts) - 1, m.vocabulary, m.device)
            self.draws = [Draws(torch, count, m.device) for count in counts]
        m.sampler.stage(0, {**sampling, "stream": canvas.passes})
        self.ids.copy_(canvas.ids)
        if canvas.soft is None:
            self.soft.zero_()
        else:
            self.soft.copy_(canvas.soft)
        if canvas.history is not None:
            self.history.copy_(canvas.history)
        if self.copied is not None:
            self.copied.synchronize()
        self.host[0], self.host[1], self.host[2] = signed(canvas.seed), canvas.position, canvas.passes
        self.keys.copy_(self.host, non_blocking=True)
        if self.copied is not None:
            self.copied.record()
        self.heat.fill_(temperature(self.rule, canvas.passes))

    def enter(self, x, ctx):
        """The rows the decoder reads for the staged canvas's embedding rows x ([length][hidden]): the expected
        embeddings of the pass before through the conditioning, added, and the sum normed. Before the first pass they
        are zero, and so is what the conditioning, which has no bias, makes of them."""
        m = self.m
        return m._norm(x + self.mlp.forward(m._norm(self.soft, self.norm), ctx).to(x.dtype), self.unit)

    def accepted(self, entropy):
        """The positions ([length] bool) whose drawn token a pass keeps, by their entropies: from the lowest, while
        those before a position sum to at most the bound."""
        ranked, order = entropy.sort(stable=True)
        return self.m.torch.zeros_like(order, dtype=self.m.torch.bool).scatter(
            0, order, ranked.cumsum(0) - ranked <= self.bound)

    def read(self, h):
        """A pass's reading of h, the head's rows of the staged canvas ([length][hidden]), into the buffers: the most
        likely tokens, whether they are those of the passes before with a mean entropy below the threshold, the tokens of
        a next pass and the laws its expected embeddings come from (expected()). On the device alone."""
        m, torch = self.m, self.m.torch
        raw = m.canvas_head(h)
        drawn, best, entropies, totals = [], [], [], []
        for draws in self.draws:
            first = sum(len(found) for found in drawn)
            some = slice(first, first + draws.width + 1)
            logits, likely, entropy, total = self._laws(raw[some], self.weights[some])
            draws.out_count.copy_(self.keys[1:2] + first)
            drawn.append(m.sampler.predictions_device(draws, logits)[0])
            best.append(likely)
            entropies.append(entropy)
            totals.append(total)
            del logits
        torch.cat(totals, out=self.totals)
        self.keep(self.weights.amax(0))
        torch.cat(best, out=self.best)
        entropy = torch.cat(entropies)
        self.state[0].copy_(self.sure(self.best, entropy))
        self.next_ids.copy_(torch.where(self.accepted(entropy), torch.cat(drawn),
                                        self.noise(self.keys[:1], self.keys[1:2], self.keys[2:3])))

    def _laws(self, raw, weights):
        """The laws of the head's outputs raw ([rows][vocabulary]) at the staged temperature: (FP32 logits over it, the
        most likely tokens, the entropies, the sums of `weights`), weights [rows][vocabulary] taking each token's
        probability over the most likely one's, so a law is weights / sums. In crit's token-sampling kernel (laws), or
        in torch where it is not here."""
        torch, cap = self.m.torch, self.m.softcap
        if self.kernel is not None:
            return self.kernel.laws(raw, self.m.vocabulary, self.heat, cap or 0.0, weights)
        logits = raw.float()
        logits = ((logits / cap).tanh_() * cap if cap else logits) / self.heat
        largest, best = logits.max(-1, keepdim=True)
        below = logits - largest
        torch.exp(below, out=weights)
        total = weights.sum(-1)
        moment = (weights * below.clamp_(min=torch.finfo(below.dtype).min)).sum(-1)
        return logits, best[:, 0], total.log() - moment / total, total

    def keep(self, largest):
        """The tokens whose largest weight over the canvas ([vocabulary]) is not negligible into `kept`, ascending, and
        their count into `state`; what follows them there is of no meaning."""
        torch = self.m.torch
        counts = largest >= NEGLIGIBLE
        place = counts.cumsum(0)
        self.kept.scatter_(0, torch.where(counts, place - 1, len(largest)), self.tokens)
        self.state[1].copy_(place[-1])

    def expected(self, count):
        """The mean embedding row of every law of the pass read last ([length][hidden]), scaled as the embedding rows
        are, over the `count` tokens it kept. How many those are follows from the laws, so it runs after the pass's
        graph."""
        m = self.m
        soft = self._mixed(self.weights, self.kept[:count]) / self.totals[:, None]
        return (soft if m.embed_scale is None else soft * m.embed_scale).to(self.soft.dtype)

    def _mixed(self, weights, ids):
        """weights ([length][vocabulary]) @ the embedding table over the tokens `ids`, FP32, multiplied in the table's
        dtype: the whole table where the device holds it and most tokens count, else the rows of `ids`."""
        m = self.m
        table = getattr(m.embed, "device_table", None)
        if (len(ids) > m.vocabulary // 2 and table is not None and table.is_floating_point()
                and table.device == weights.device):
            return (weights.to(table.dtype) @ table[:m.vocabulary]).float()
        mixed = 0.0
        for some in ids.split(EMBEDDED):
            rows = m.embed.lookup(some)
            mixed = mixed + (weights.index_select(1, some).to(rows.dtype) @ rows).float()
        return mixed

    def sure(self, best, entropy):
        """Whether a pass's most likely tokens are those of the staged passes before it, its mean entropy below the
        threshold ([] bool)."""
        return (self.history == best).all() & (entropy.mean() < self.confident)

    def settled(self, canvas, sampling=None):
        """The canvas after its pass: whether it settled, its tokens then canvas.best, else what its next pass reads.
        sampling: the parameters of a next pass that follows at once, staged here, most of it while this pass still
        runs: False then leaves that pass ready to run."""
        torch, passes = self.m.torch, canvas.passes
        canvas.best, canvas.soft, ends, count = self.best.clone(), None, True, 0
        if passes < self.passes:
            canvas.ids = self.next_ids.clone()
            if self.stable:   # the last passes' most likely tokens, this one's last (read once there are enough)
                past = self.history if canvas.history is None else canvas.history
                canvas.history = torch.cat([past[1:], canvas.best[None]])
            if sampling is not None:
                self.stage(canvas, sampling)
            ends, count = self.state.tolist()   # waits for the pass
            ends = ends and passes > self.stable   # the passes before this one
        if ends:
            canvas.passes, canvas.history = passes, None
            return True
        canvas.soft = self.expected(count)
        if sampling is not None:
            self.soft.copy_(canvas.soft)
        return False


CANVASES = {"entropy-canvas": EntropyCanvas}
