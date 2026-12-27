"""What the recurrence slot's gated-delta plugins share (sequential-recurrence and recurrent-state-recovery): the host
form's arguments as chunked_prefill takes them, crit's kernel recurrent-scans for a CUDA pool, every sequence's state
and convolution window in a device_states.StatePool, its prompt rows' crossover from the exact_rows option, the facts
and exactness they report, and the pools given back at close. Each plugin adds its own host prefill() and options."""
from crit_plugins.arithmetic import ALONE, kept

from . import chunk_states
from . import chunked_prefill as recurrence
from . import device_states

KERNEL = "recurrent-scans"
MAX_KEYS = 256   # the pool rows' widest key dimension


def steps_of(steps):
    return [recurrence.Step(tuple(s["query"]), tuple(s["key"]), tuple(s["value"]), s["log_decay"], s["beta"])
            for s in steps]


def geometry_of(geometry):
    return recurrence.Geometry(**geometry)


def check_state(state, geometry):
    if len(state) != geometry.keys * geometry.values:
        raise ValueError("the state is keys * values values")
    return tuple(float(v) for v in state)


FOLLOWS = "exact_rows -1: the longest prompt span"   # the prompt records' source where exact_rows follows the spans
PAIRS = "exact_rows -1: every prompt row through the pairs' kernel"   # and where no prompt row needs the scan for it


class RecurrenceSlot:
    """The device form of a gated-delta recurrence plugin. owner: the plugin's id (its pools' name in the device's
    readings); folder: the plugin's folder (where load_kernel finds its kernel tuning); chunk_fp32: the chunked
    kernel's FP32 accumulation (device_states.forward); decode: scan (decode rows through the column scan) or chunk
    (every row through recurrent-scans' chunk-aligned exact form, chunk_states)."""
    prompt = "two_pass"   # prompt rows: recurrent-scans' chunked prefill (the prefill option's), else the scan

    def __init__(self, owner, folder, exact_rows=device_states.DEFAULT_EXACT_ROWS, commit="deferred", kernels=True,
                 prefill="auto", scan="pool-delta-pipe", chunk_fp32=True, decode="scan"):
        if decode not in ("scan", "chunk"):
            raise ValueError(f"decode is scan or chunk, not {decode!r}")
        self.owner, self.folder, self.decode = owner, folder, decode
        self.exact_rows, self.commit, self.chunk_fp32 = exact_rows, commit, chunk_fp32
        self.use_kernels, self.arithmetic, self.scan = kernels, prefill, scan
        self.prompts = []   # each pool's prompt rows: where the scan hands them to the chunked kernel
        self.elastic = False   # the pools' states backed for the sequences that are open (the elastic option)
        self.made = []   # the device pools made, which close() discards
        self.decay_keys = False   # a decay a key row (decays_keys), set by the model's block before its pools are made

    def decays_keys(self):
        """The model's layers decay each key row of the state by its own factor (a channel-wise forget
        gate: log decays [tokens][heads][keys] in forward): its block says so before the pools are made, and
        the pools then keep a decay vector a token (device_states.StatePool's decay_keys, the torch formula)."""
        self.decay_keys = True

    def close(self):
        """The engine closes: every pool made gives its device memory back (device_states.StatePool.discard)."""
        for made in self.made:
            made.discard()
        self.made = []

    def kernels(self, device, keys, conv=None):
        """crit's kernel recurrent-scans (built for this GPU, tuned or default knobs) for a CUDA pool of `keys` key
        dimensions and convolution `conv`, or None (the torch formula, recorded in the engine's facts when the
        kernel builds but does not cover the shape)."""
        import torch
        if not self.use_kernels or torch.device(device).type != "cuda":
            return None
        from crit_plugins.kernels import record_fallback, load_kernel
        module = load_kernel(KERNEL, folder=self.folder)
        if module is not None and keys > MAX_KEYS:
            record_fallback(KERNEL, folder=self.folder,
                            reason=f"key dimensions {keys} past the pool rows' {MAX_KEYS}: the torch formula runs them")
            return None
        if module is not None and conv is not None:
            _, width, dilation = device_states.conv_shape(conv)
            if not module.pool_conv_supported(width, dilation):
                record_fallback(KERNEL, folder=self.folder,
                                reason=f"a convolution of {width} taps at dilation {dilation} the pool rows do not run: "
                                       "the torch formula runs the pool")
                return None
        return module

    def pool(self, layers, heads, keys, values, device, sequences=None, widest=0, conv=None, key_heads=None, rows=None):
        """The device form: every sequence's state per layer (device_states.StatePool), committed by `commit`."""
        pool = device_states.StatePool(layers, heads, keys, values, device, sequences, widest, conv, key_heads, rows,
                                       self.commit, None if self.decay_keys else self.kernels(device, keys, conv),
                                       elastic=self.elastic, owner=self.owner, decay_keys=self.decay_keys)
        if self.decode == "chunk":   # every row through the chunk-aligned exact form (chunk_states)
            pool.chunk = chunk_states.ChunkState(pool)
        self.prompted(pool)
        self.made.append(pool)
        return pool

    def _rows(self):
        """The pools' crossover: exact_rows, or where it is -1 the model's longest prompt span once told (spans()), at
        least DEFAULT_EXACT_ROWS."""
        if self.exact_rows >= 0:
            return int(self.exact_rows)
        return max(device_states.DEFAULT_EXACT_ROWS, getattr(self, "longest", 0))

    def prompted(self, pool):
        """Sets the pool's crossovers from the exact_rows option, the same value in an eager call and inside a captured
        graph: prompt rows of up to that many tokens run the scan, longer ones the chunked kernel (0: every prompt
        row). The two give other bits, so the configuration chooses, never a timing; device_states.scan_rows measures a
        value to recommend. The chunked kernel's arithmetic is the prefill option's (pool.prefill)."""
        pool.prefill = device_states.asked_prefill(self.arithmetic)
        pool.pipelined = self.scan == "pool-delta-pipe"
        chunked = device_states.chunked_kind(pool, device_states.STANDARD, self.prompt)
        pool.scan_rows = pool.scan_rows_captured = self._rows()
        # exact_rows -1 asks that a prefix's rows equal the whole prompt's at any span: the pairs' kernel gives that by
        # itself (a token's bits follow the tokens before it and its 32-token chunk), so every prompt row runs it.
        pool.pairs_always = self.exact_rows < 0
        always = pool.pairs_always and chunked == "tensor_pairs"
        if pool.chunk is not None:
            chunked = "chunk_rows"
        self.prompts.append({"decode": "chunk" if pool.chunk is not None else "scan",
                             "heads": pool.heads, "key_heads": pool.key_heads, "keys": pool.keys, "values": pool.values,
                             "layers": len(pool.layers), "chunked": chunked,
                             "chunked_arithmetic": device_states.CHUNKED_ARITHMETIC.get(chunked),
                             "chunked_row_invariant": None if chunked is None else False,
                             "scan_rows": None if chunked is None else 0 if always else pool.scan_rows,
                             "scan_rows_captured": None if chunked is None else 0 if always else pool.scan_rows_captured,
                             "source": "exact_rows" if self.exact_rows >= 0 else PAIRS if always else FOLLOWS,
                             "default": device_states.DEFAULT_EXACT_ROWS,
                             "scan": self.scan if pool.kernels is not None else None})

    def spans(self, longest):
        """The model's longest prompt span (model-template's prefill_chunk), told once its pools are made: where it
        passes exact_rows on a pool whose long prompt rows reach the chunked kernel, a chunk's rows past exact_rows sum
        in the chunked kernel's order, so a long prompt's rows follow its chunking and a prefix's leave the whole
        prompt's past exact_rows tokens (crit smoke's causal_long: a hybrid MoE candidate at exact_rows 1024 under
        2,048-token spans). Each pool's prompt record keeps the span (facts: longest_span); stderr says it once.
        exact_rows -1 (FOLLOWS) takes the span instead (at least DEFAULT_EXACT_ROWS): every pool's crossover becomes
        it, so every span runs the scan; a pool on the pairs' kernel runs every prompt row there (PAIRS), whose rows do
        not follow the chunking. Returns the warning, or None."""
        longest = int(longest)
        if self.exact_rows < 0:
            self.longest = longest
            for pool in self.made:
                pool.scan_rows = pool.scan_rows_captured = self._rows()
            for record in self.prompts:
                if record["scan_rows"] is not None and record.get("source") != PAIRS:
                    record["scan_rows"] = record["scan_rows_captured"] = self._rows()
                    record["source"] = FOLLOWS
        past = [record for record in self.prompts
                if record["chunked"] is not None and record["decode"] == "scan" and record["scan_rows"] is not None
                and record.get("source") != PAIRS
                and record["scan_rows"] < longest]
        for record in self.prompts:
            record["longest_span"] = longest
        if not past:
            return None
        rows = min(record["scan_rows"] for record in past)
        message = (f"{self.owner}: prompt spans of up to {longest} tokens pass exact_rows {rows}: a span's rows past "
                   f"{rows} tokens run the chunked kernel ({past[0]['chunked']}), so a long prompt's rows follow its "
                   f"length and chunking and a prefix's differ from the whole prompt's past {rows} tokens (crit "
                   f"smoke's causal_long). Set exact_rows to {longest} or more, or the model's prefill_chunk to "
                   f"{rows} or less, where every prompt span should run the scan")
        if not getattr(self, "warned", False):
            import sys
            print("crit: " + message, file=sys.stderr)
            self.warned = True
        return message

    def round_problems(self, packed=False):
        """Why its pools cannot run as configured inside a captured round (none), and with packed, why they cannot
        verify a captured packed round's rows (crit_plugins.rounds' ragged verify): a CUDA pool on the torch formula,
        which runs a round's rows one by one at host offsets (recurrent-scans reads a packed round's from the device)."""
        if not packed:
            return []
        torch = [made for made in self.made if made.kernels is None and getattr(made.device, "type", "") == "cuda"]
        return ["a pool runs the torch formula (recurrent-scans does not load or cover its shape), which reads a packed "
                "round's rows on the host"] if torch else []

    def facts(self):
        """Where prompt rows run (the scan up to scan_rows tokens eagerly, scan_rows_captured in a captured graph, then
        the chunked kernel) and how far each path's state after a prompt is from the exact recurrence's (scan: the bits
        of decode rows of the same tokens; chunked: within the plugin's stated tolerance)."""
        if not self.prompts:
            return {}
        return {"recurrence_prompts": {"pools": list(self.prompts), "scan": device_states.SCAN_AGREEMENT,
                                       "chunked": device_states.CHUNKED_AGREEMENT, "captured": device_states.CAPTURED}}

    # The host form's level (its prefill()), which a plugin states before its device form makes a pool: each plugin's own
    HOST_EXACTNESS = kept(ALONE, ALONE)

    def exactness(self):
        """The level its rows keep (device_states.prompt_exactness): prompt rows exact where every one runs the scan
        (prompt_rows scan, or no chunked kernel for the pools' shapes), repeatable where long ones reach a chunked
        kernel. Before a pool is made, the host form's (HOST_EXACTNESS)."""
        return device_states.prompt_exactness(self.prompts) if self.prompts else dict(self.HOST_EXACTNESS)

    def forward(self, layer, query, key, value, log_decay, beta, pool, batch, geometry, out=None):
        return device_states.forward(layer, query, key, value, log_decay, beta, pool, batch, geometry, None,
                                     self.chunk_fp32, self.prompt, out)

    def convolve(self, layer, x, weight, bias, pool, batch, activation="silu", out=None):
        return device_states.convolve(layer, x, weight, bias, pool, batch, activation, out)
