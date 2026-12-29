"""The checkpoint a composed model reads: its tensors, which Core's description lists (crit_core.model.open_model: the
one reader of a checkpoint's files and headers), read one at a time onto a device, and its matrices as the projections
and experts slots load them (stored as they are: bf16, fp8 per channel or tensor, mxfp8, nvfp4 with its scales decoded
where the checkpoint compresses them), several matrices that read the same input stacked by output rows into one. A
matrix only a drafter reads may be stored in a format the slots do not take (FP8 in blocks, as an NVFP4 checkpoint
keeps its MTP layer's experts): it is re-encoded at load (crit_plugins.encodings), and the stored target verifies every
draft."""
import functools
import hashlib
import json
import os
from pathlib import Path

from crit_core.model.safetensors import torch_dtype
from crit_plugins.files import uncache_file

BLOCK = 4096        # hold() reads whole blocks, as a direct read asks
PIECE = 32 << 20    # in pieces of this many bytes, several at once
HOST = 16 << 20     # a tensor for host memory is copied there up to this size, a larger one is a view of its file


def _host_buffer(size):
    """Anonymous host memory of `size` bytes, page aligned (Core's direct reads need it)."""
    import mmap
    return mmap.mmap(-1, size)


class Checkpoint:
    """A safetensors checkpoint's tensors, read one at a time onto a device: every one Core's description lists
    (`headers`: {name: TensorInfo}), wherever the checkpoint keeps it (shards in a subfolder, a draft layer in a file
    of its own). `names`: the layout's rules for a checkpoint that names its tensors its own way, [[pattern,
    replacement], ...] regular expressions applied in order to every name (re.sub), so the blocks read it under the
    names they know; each tensor keeps its bytes where they are. A rule's third entry shifts the number its first
    group matched (a layer's tensor the checkpoint keeps under the number before). `reads`: the load's reader
    (LoadContext.reads), which get() takes the tensors from; without one (a planner, a tool) the files' mappings."""
    crit_holds_nothing = True   # its index: host data alone, which unobserve and the census never walk (observe)

    def __init__(self, model, names=None, reads=None):
        from crit_core.model import open_model
        source = open_model(model)
        if source.format != "safetensors":
            raise ValueError(f"model-template: no safetensors files in {model}")
        self.folder, self.headers, self.reads = Path(model), dict(source.tensors), reads
        self.files = {}   # {shard: its mapping}, opened at the first tensor read through it
        self._held, self._buffer, self._reads = {}, None, {}   # hold(): {name: its offset in the buffer}, shard reads
        self._ahead, self._spare = None, None   # hold_next()'s read in flight; a buffer of the checkpoint's not in use
        self._lent = False   # whether get() lends the tensors held (hold(lend=True))
        self.stored_names = {}   # the names the rules changed: {the blocks' name: the checkpoint's}
        if names:
            from crit_models.names import renamed
            try:
                found = renamed(self.headers, names)
            except ValueError as error:
                raise ValueError(f"model-template: {error}") from None
            self.stored_names = {new: old for new, old in found.items() if new != old}
            self.headers = {new: self.headers[old] for new, old in found.items()}

    def __contains__(self, name):
        return name in self.headers

    def names(self):
        return self.headers.keys()

    def nbytes(self, name):
        return self.headers[name].nbytes

    def identity(self, prefix):
        """What the tensors named `prefix`... are read from, to know them again at a later load: [[name, its shard's
        file name, the file's size and modification time in ns, the tensor's byte span in it], ...] by name; [] where none
        has the prefix. A file rewritten, or replaced by another, changes its size or its modification time."""
        return self.identity_of(self._named(prefix))

    def _named(self, prefix):
        """The names that start with `prefix`, sorted: by bisection of the names sorted once (a load asks a prefix
        of each layer's of 200k names, twice and more)."""
        import bisect
        if getattr(self, "_sorted", None) is None or len(self._sorted) != len(self.headers):
            self._sorted = sorted(self.headers)
        names = self._sorted
        at = bisect.bisect_left(names, prefix)
        end = at
        while end < len(names) and names[end].startswith(prefix):
            end += 1
        return names[at:end]

    def identity_of(self, names):
        """identity()'s entries of the tensors `names` alone, in their order (a name the checkpoint does not store:
        a KeyError)."""
        stats, found = {}, []
        for name in names:
            info = self.headers[name]
            shard = str(info.shard)
            if shard not in stats:
                stat = os.stat(shard)
                stats[shard] = [Path(shard).name, stat.st_size, stat.st_mtime_ns]
            found.append([name, *stats[shard], info.data_begin, info.data_end])
        return found

    def shape(self, name):
        return tuple(self.headers[name].shape)

    def get(self, name, device):
        """The tensor `name` as stored, on `device`. It is the caller's own, but for a large one in host memory, a view
        of its file, and what hold() lends."""
        import torch
        info, device = self.headers[name], torch.device(device)
        dtype = torch_dtype(info.dtype)   # None: one that safetensors alone can tell
        at, host = self._held.get(name), device.type == "cpu"
        if at is not None and dtype is not None:   # held (hold()): copied out of the memory the next hold reuses
            flat = torch.frombuffer(self._buffer, dtype=torch.uint8, count=info.nbytes, offset=at)
            if not self._lent or at % dtype.itemsize:   # (lent: that memory itself, at the dtype's alignment)
                flat = flat.clone()
        elif self.reads is None or dtype is None or host and info.nbytes > HOST:
            return self._mapping(str(info.shard)).get_tensor(self.stored_names.get(name, name)).to(device)
        else:
            flat = self.reads.take(info.shard, info.data_begin, info.nbytes, host=host)
        return flat.view(dtype).reshape(tuple(info.shape)).to(device)

    def _mapping(self, shard):
        if shard not in self.files:
            from safetensors import safe_open
            self.files[shard] = safe_open(shard, "pt", device="cpu")
        return self.files[shard]

    def spans(self, names):
        """Where the tensors `names` lie, in their order, as LoadContext.reads expects them."""
        for name in names:
            info = self.headers[name]
            yield str(info.shard), info.data_begin, info.nbytes

    def hold(self, prefix, lend=False):
        """Reads the bytes of every tensor named `prefix`... into memory of the checkpoint's own, past the OS's page
        cache (Core's host reads: direct, at a queue depth), and serves get() of those names from it until the next
        hold() or release(). For tensors read once on their way elsewhere (a layer's routed experts, packed into an
        experts plugin's store): through the shards' mappings a cold layer comes off the drive a page a fault, and
        its pages stay in the page cache, where a store that fills host memory then has to push them out page by
        page (65 GiB of experts filled their store at 130 MB/s beside them). For the same reason the page cache's
        copy of a shard is dropped at the shard's first hold (whatever read it before: a hash of the model's files):
        the bytes are read past it from now on. Returns the bytes held; 0, and the mappings serve as before, where
        no tensor has the prefix. lend: get() of the names held hands out views of that memory instead of copies,
        good until the next hold() or release(), for a caller that copies what it is given (an experts plugin that
        packs its bundles on the host), where each of a layer's thousands of tensors was copied only to be packed
        (a MoE model's 3,072 a layer: 0.14 s of its 0.4 s of packing)."""
        self._lent = lend
        ahead, self._ahead = self._ahead, None
        if ahead is not None:   # hold_next()'s read: taken where it read this prefix, else waited for and let go
            failed = ahead["held"].exception()   # waits for it; a read that failed is read again here
            if ahead["prefix"] == prefix and failed is None:
                self._spare, self._buffer = self._buffer, ahead["buffer"]
                self._held = ahead["held"].result()
                return ahead["bytes"]
            self._spare = ahead["buffer"]
        self.release()
        planned = self._hold_plan(prefix)
        if planned is None:
            return 0
        plan, size, held, nbytes = planned
        if self._buffer is None or len(self._buffer) < size:
            self._buffer = _host_buffer(size)
        self._held = self._hold_read(plan, held, self._buffer)
        return nbytes

    def hold_next(self, prefix):
        """Starts hold(prefix)'s read on a thread of the host's, into memory of the checkpoint's own beside the bytes held now: the
        next hold() of the same prefix takes it (waiting for it where it is not done), so a layer's experts come off
        the drive while the layer before them is packed. Another hold() lets it go."""
        from crit_plugins.host import current
        if self._ahead is not None:
            self._ahead["held"].exception()
            self._spare = self._ahead["buffer"]
            self._ahead = None
        planned = self._hold_plan(prefix)
        if planned is None:
            return
        plan, size, held, nbytes = planned
        buffer = self._spare if self._spare is not None and len(self._spare) >= size else _host_buffer(size)
        self._spare = None
        reading = current().background("model-template", "hold").once(self._hold_read, plan, held, buffer)
        self._ahead = {"prefix": prefix, "buffer": buffer, "bytes": nbytes, "held": reading}

    def _hold_plan(self, prefix):
        """(plan, buffer size, {name: (shard, range, offset in it)}, the tensors' bytes) of hold(prefix)'s read, the
        shards' readers made (on the calling thread: Core's host is the engine's); None where no tensor has the
        prefix."""
        from crit_plugins.host import current
        spans, nbytes = {}, 0
        for name in self._named(prefix):
            info = self.headers[name]
            if info.nbytes:
                spans.setdefault(str(info.shard), []).append((info.data_begin, info.data_end, name))
                nbytes += info.nbytes
        if not spans:
            return None
        plan, size, held = [], 0, {}   # (shard, file offset, bytes, buffer offset) of each merged range, whole blocks
        for path, found in sorted(spans.items()):
            limit, merged = Path(path).stat().st_size, []
            for first, end, name in sorted(found):
                first, end = first // BLOCK * BLOCK, min(limit, -(-end // BLOCK) * BLOCK)
                if merged and first <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end)
                else:
                    merged.append([first, end])
            at = 0
            for first, end, name in sorted(found):
                while merged[at][1] < end:
                    at += 1
                # the buffer offset of merged range `at` is known once the plan has it: its place in this shard's
                held[name] = (path, at, first - merged[at][0])
            for index, (first, end) in enumerate(merged):
                plan.append((path, index, first, end - first, size))
                size += -(-(end - first) // BLOCK) * BLOCK
        for path in {path for path, *_ in plan}:
            if path not in self._reads:
                self._reads[path] = current().reads("model-template", path, depth=8, direct=True)
                uncache_file(path)
        return plan, size, held, nbytes

    def _hold_read(self, plan, held, buffer):
        """The plan's ranges read into `buffer`; returns {name: its offset in the buffer}."""
        view, where = memoryview(buffer), {}
        for path, index, first, nbytes, at in plan:
            where[path, index] = at
        for path in sorted({path for path, *_ in plan}):   # a shard's ranges together, in pieces a reader takes whole
            self._reads[path].read([(first + done, view[at + done:at + done + min(PIECE, nbytes - done)])
                                    for shard, _, first, nbytes, at in plan if shard == path
                                    for done in range(0, nbytes, PIECE)])
        view.release()
        return {name: where[path, index] + inside for name, (path, index, inside) in held.items()}

    def release(self):
        """Ends hold(): get() reads the shards' mappings again. The memory stays for the next hold()."""
        self._held = {}

    def drop_holds(self):
        """Ends hold() and hold_next() for good: their memory goes (a layer's experts, twice: 2.7 GB of a 66 GB
        store's checkpoint) once the last layer is loaded, not when the checkpoint closes after the engine's warm-up."""
        if self._ahead is not None:
            self._ahead["held"].exception()
            self._ahead = None
        self.release()
        self._buffer, self._spare = None, None

    def close(self):
        if self._ahead is not None:
            self._ahead["held"].exception()
            self._ahead = None
        self.release()
        for reads in self._reads.values():
            reads.close()
        self._reads, self._buffer, self._spare = {}, None, None
        self.files.clear()


def open_checkpoint(model, config, layout=None, reads=None):
    """(checkpoint, its Matrices class): the safetensors files (renamed by the layout's `names`, read by the load's
    `reads`), or a GGUF read under the same names by the entry the layout's `gguf` gives its architecture (gguf.py)."""
    from crit_core.model import open_model
    layout = layout or {}
    if open_model(model).format == "gguf":
        from .gguf import GgufCheckpoint, GgufMatrices
        return GgufCheckpoint(model, config, layout), GgufMatrices
    return Checkpoint(model, layout.get("names"), reads), Matrices


def stop_tokens(whole):
    """The checkpoint's end tokens: generation_config.json's eos_token_id, else config.json's. whole: its config and
    its description files (ComposedModel.whole)."""
    eos = (whole.json("generation_config.json") or {}).get("eos_token_id")
    if eos is None:
        from crit_core.model.config import parse_model_config
        eos = list(parse_model_config(whole.config).eos_token_ids)   # the text section's, else the root's
    return sorted(set(eos if isinstance(eos, list) else [eos]))


class Made:
    """A matrix a model plugin makes from stored ones (Matrices.load's made): `make(values)` gives its FP32 values from
    theirs (Matrices.dense), `names` are the other tensors it reads, and `identity`, a JSON value, says what it does
    with them (what makes two matrices of the same tensors differ, such as a loop's pass). `code` is a digest of the
    file `make` is written in, so a matrix an earlier start encoded and kept is not taken for one that is made
    differently since."""

    def __init__(self, make, names, identity):
        self.make, self.names, self.identity = make, tuple(names), identity

    @property
    def code(self):
        return _file_digest(getattr(self.make, "func", self.make).__code__.co_filename)


@functools.lru_cache(maxsize=None)
def _file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Matrices:
    """A checkpoint's matrices as the projections slot's load() and the experts slot's load() take them."""

    def __init__(self, checkpoint, projections, quantization, device):
        from crit_core.model.schemes import matrix_parts
        import torch
        self.ck, self.proj, self.quant, self.device, self.torch = checkpoint, projections, quantization or {}, device, torch
        self.parts = matrix_parts

    def has(self, base):
        return self.parts(self.ck.headers, base, self.quant) is not None

    def _matrix(self, base):
        """How the checkpoint stores matrix `base` (Core's StoredMatrix, whose `format` names it), read from the
        headers alone. KeyError where it stores none, ValueError for one no engine runs as it is stored."""
        p = self.parts(self.ck.headers, base, self.quant)
        if p is None:
            raise KeyError(f"model-template: no matrix {base} in the checkpoint")
        if p.format is None:
            raise ValueError(f"model-template: {base} is FP8 with E8M0 scales other than MXFP8's (one per 32 inputs of "
                             "each row), which no engine runs as stored")
        return p

    def format(self, base):
        """The format name `base` loads as (bf16, fp8:channel, fp8:tensor, fp8:block, mxfp8, nvfp4)."""
        return self._matrix(base).format

    def stored(self, base, device=None, index=None):
        """(format, tensors) of matrix `base` as the projections slot's load takes them, on `device` (the model's
        by default); `index`: of a stack of matrices stored as one tensor ([experts][out][in]), matrix `index`."""
        torch, ck = self.torch, self.ck
        p = self._matrix(base)
        device = self.device if device is None else device
        if index is None:
            get = lambda name: ck.get(name, device)  # noqa: E731
        else:
            stack = p.shape[:-2]
            if len(stack) != 1 or not 0 <= index < stack[0]:
                raise ValueError(f"model-template: {base} is no stack of matrices with a matrix {index} "
                                 f"(shape {list(p.shape)})")

            def get(name):   # the stack's tensor of matrix `index`, or a tensor the stack shares
                cache = self.__dict__.setdefault("_stacks", {})   # a layer's stacks, read once for all its matrices
                if name not in cache:
                    if len(cache) >= 8:
                        cache.clear()
                    cache[name] = ck.get(name, "cpu")
                found = cache[name]
                return (found[index] if found.dim() and found.shape[0] == stack[0] else found).contiguous().to(device)
        fmt = p.format
        if fmt == "bf16":
            return fmt, {"weight": get(p.codes).to(torch.bfloat16)}
        if fmt == "fp8:channel":
            return fmt, {"weight": get(p.codes), "scale": get(p.scales).float().reshape(-1)}
        if fmt == "fp8:tensor":
            return fmt, {"weight": get(p.codes), "scale": get(p.scales).float().reshape(())}
        if fmt == "mxfp8":
            return fmt, {"weight": get(p.codes), "scale": get(p.scales)}
        if fmt == "fp8:block":   # a multiplier a block: the projections slot loads it as stored (fp8-block-rows)
            return fmt, {"weight": get(p.codes), "scale": get(p.scales).float(), "block": tuple(p.block)}
        g = self._divisor(p, get)
        if p.scale_encoding == "csf":   # ModelOpt's compressed scales: E4M3 bytes again, as an uncompressed one stores
            from crit_core.model.schemes import CSF_EXCEPTIONS
            from crit_plugins.device import csf_decode
            words = base + CSF_EXCEPTIONS
            scales = csf_decode(get(p.scales), get(words) if words in ck else None).view(torch.float8_e4m3fn)
        else:
            scales = get(p.scales)
        found = {"weight": get(p.codes), "scale": scales, "global_scale": g}
        if p.input_scale is not None:
            i = get(p.input_scale).float().reshape(())
            found["input_scale"] = i if p.input_divides else 1.0 / i
        return fmt, found

    def _divisor(self, p, get):
        """An NVFP4 matrix's global scale as the projections slot takes it: the divisor of code * scale."""
        g = get(p.global_scale).float().reshape(())
        if p.global_denominator is not None:   # weight = code * scale * amax / denominator: the slot's divisor
            g = get(p.global_denominator).float().reshape(()) / g
        elif not p.global_divides:
            g = 1.0 / g
        return g

    def nvfp4_table(self, base):
        """(scale tensor name, global multiplier) of `base` stored NVFP4 with one E4M3 scale per 16 values of each row
        as stored (a token embedding in ModelOpt's W4A16 group), as the embeddings slot reads such a table; None for
        any other format, or scales it cannot read as stored (ModelOpt's compressed ones)."""
        p = self.parts(self.ck.headers, base, self.quant)
        if p is None or p.scheme != "nvfp4" or p.scale_encoding == "csf":
            return None
        return p.scales, 1.0 / float(self._divisor(p, lambda name: self.ck.get(name, "cpu")))

    def reformat(self, base, want):
        """(format, tensors) of matrix `base` in format `want`: as stored where it is stored so, else its exact
        values re-encoded (bf16, nvfp4 without input scales, fp8:channel), for a matrix only a drafter reads."""
        from crit_plugins import encodings
        fmt, tensors = self.stored(base)
        if fmt == want:
            return fmt, tensors
        if fmt not in encodings.SOURCES:
            raise ValueError(f"model-template: {base} is stored {fmt}, which does not re-encode to {want}")
        return self._reencoded(tensors, fmt, want, base)

    def _reencoded(self, tensors, fmt, want, base):
        """(format, tensors) of a matrix's tensors in format `fmt` re-encoded to `want` (bf16, nvfp4 without input
        scales, fp8:channel), on the model's device."""
        from crit_plugins import encodings
        if want == "bf16":
            rows = tensors["weight"].shape[0]
            return "bf16", {"weight": encodings.values(tensors, fmt, self.device, 0, rows).to(self.torch.bfloat16)}
        if want in ("nvfp4", "fp8:channel"):
            encoded, fmt = encodings.encode(tensors, fmt, "fp8" if want == "fp8:channel" else want, self.device)
            return fmt, encoded
        raise ValueError(f"model-template: {base} is stored {fmt}; a draft layer's matrices re-encode to bf16, "
                         f"nvfp4 or fp8:channel, not {want}")

    def encoded_expert(self, gate_up, down, want, device=None, name="experts"):
        """(format, gate_up, down) of one routed expert held as 16-bit matrices, gate_up [2 * inter][in] (the gate's
        rows, then the up projection's) and down [hidden][inter], re-encoded to `want` as expert() re-encodes an
        expert stored one matrix apart: gate and up each its own matrix, stacked by rows. For a draft layer whose
        experts a checkpoint stores as 16-bit stacks beside target experts held in another format. device: where
        the tensors are handed over (the model's by default)."""
        torch = self.torch
        inter = gate_up.shape[0] // 2

        def encoded(rows, part):
            fmt, tensors = self._reencoded({"weight": rows.to(self.device, torch.bfloat16).contiguous()}, "bf16", want,
                                           f"{name} {part}")
            return fmt, {k: v.to(device) if device is not None and hasattr(v, "to") else v
                         for k, v in tensors.items()}
        fmt, stacked = self._stack([encoded(gate_up[:inter], "gate rows"), encoded(gate_up[inter:], "up rows")],
                                   [f"{name} gate rows", f"{name} up rows"])
        _, down_t = encoded(down, "down")
        if fmt == "bf16":
            return fmt, stacked["weight"], down_t["weight"]
        return fmt, stacked, down_t

    def stacked(self, bases, device=None):
        """(format, tensors) of matrices `bases` (one input) stacked by output rows, on `device` (the model's by
        default)."""
        return self._stack([self.stored(b, device) for b in bases], bases)

    def _stack(self, found, bases):
        torch = self.torch
        fmt = found[0][0]
        if any(f != fmt for f, _ in found):
            raise ValueError(f"model-template: {bases} are stored in different formats; stack only one")
        if len(found) == 1:
            return fmt, found[0][1]
        parts = [t for _, t in found]
        tensors = {"weight": torch.cat([t["weight"] for t in parts])}
        if fmt in ("fp8:channel", "mxfp8"):
            tensors["scale"] = torch.cat([t["scale"] for t in parts])
        elif fmt == "fp8:block":
            if any(t["weight"].shape[0] % t["block"][0] for t in parts[:-1]) or len({t["block"] for t in parts}) > 1:
                raise ValueError(f"model-template: {bases} are FP8 in blocks that do not stack by rows")
            tensors["scale"], tensors["block"] = torch.cat([t["scale"] for t in parts]), parts[0]["block"]
        elif fmt == "fp8:tensor":
            if len({float(t["scale"]) for t in parts}) == 1:
                tensors["scale"] = parts[0]["scale"]
            else:   # each matrix its own scale (ModelOpt's per-matrix FP8): the same codes, a scale per row
                fmt = "fp8:channel"
                tensors["scale"] = torch.cat([t["scale"].float().reshape(()).expand(t["weight"].shape[0])
                                              for t in parts]).contiguous()
        elif fmt == "nvfp4":
            tensors["scale"] = torch.cat([t["scale"] for t in parts])
            tensors["global_scale"] = torch.cat([t["global_scale"].expand(t["weight"].shape[0]) for t in parts])
            inputs = [t.get("input_scale") for t in parts]
            if all(i is not None for i in inputs) and len({float(i) for i in inputs}) == 1:
                tensors["input_scale"] = inputs[0]
        return fmt, tensors

    def load(self, bases, role, encode=None, rows=None, made=None):
        """The matrices `bases` stacked into one, loaded in the projections slot (re-encoded to `encode` when only a
        drafter reads it: by the slot, or here where the slot does not take the stored format). Loaded once: the
        layers that run one checkpoint layer (a looped decoder's passes) get the same loaded matrix. rows: the
        first rows alone (a head stored with padded rows past the vocabulary). made: the matrix is made from the
        stored one (Made: a looped layer's matrix with one pass's conditioning in it)."""
        # what one projections slot loaded
        key = (id(self.proj), tuple(bases), role, encode, rows, made and json.dumps(made.identity, sort_keys=True))
        cache = self.__dict__.setdefault("_loaded", {})
        if key not in cache:
            cache[key] = self._load(bases, role, encode, rows) if made is None else self._load_made(bases, role, made, encode)
        return cache[key]

    def dense(self, bases):
        """The values of matrices `bases` stacked by output rows, FP32 on the device, whatever each is stored as (the
        last stack asked is kept until load() makes a matrix of it)."""
        from crit_plugins import encodings
        held = self.__dict__.get("_dense")
        if held is None or held[0] != tuple(bases):
            self._dense = None   # freed before the next is read
            found = []
            for base in bases:
                fmt, tensors = self.stored(base)
                found.append(tensors["weight"].float() if fmt == "bf16" else encodings.values(
                    tensors, fmt, self.device, 0, tensors["weight"].shape[0]).float())
            held = self._dense = (tuple(bases), found[0] if len(found) == 1 else self.torch.cat(found))
        return held[1]

    def _load_made(self, bases, role, made, encode=None):
        """load() of a matrix `made` makes from the values of `bases`: a 16-bit target matrix to the projections slot,
        which re-encodes it as any other and keeps what it encoded under the tensors it is made from and how; a
        drafter's own (encode) re-encoded to that at every load."""
        torch = self.torch

        def make():
            return {"weight": made.make(self.dense(bases)).to(torch.bfloat16).contiguous()}
        try:
            if encode is not None:
                return self.proj.load(make(), "bf16", role=role, encode=encode)
            key = self._key(bases, None, made)
            if key is not None and self._takes("fetch"):
                shapes = [self._matrix(base).shape for base in bases]
                meta = torch.empty(sum(s[0] for s in shapes), shapes[0][1], dtype=torch.bfloat16, device="meta")
                return self.proj.load({"weight": meta}, "bf16", role=role, key=key, fetch=make)
            return self.proj.load(make(), "bf16", role=role, **({} if key is None else {"key": key}))
        finally:
            self._dense = None

    def _takes(self, name):
        """Whether the projections slot's load() takes the argument `name`."""
        import inspect
        found = self.__dict__.setdefault("_load_takes", {})
        if name not in found:
            try:
                found[name] = name in inspect.signature(self.proj.load).parameters
            except (TypeError, ValueError):
                found[name] = False
        return found[name]

    def _load(self, bases, role, encode=None, rows=None):
        if encode is not None and any(self.format(b) == "fp8:block" for b in bases):
            # The slot loads no FP8 blocks: the matrices re-encode here, to what is asked where its kernels take the
            # shape, else to their BF16 values, which the slot keeps as stored and reports (encoding_problem).
            want = encode if encode != "fp8" else "fp8:channel"
            problem = getattr(self.proj, "encoding_problem", None)
            rows = sum(self.ck.shape(b + ".weight")[0] for b in bases) if hasattr(self.ck, "shape") else None
            columns = self.ck.shape(bases[0] + ".weight")[1] if hasattr(self.ck, "shape") else None
            if problem is not None and rows is not None and problem(want, rows, columns):
                fmt, tensors = self._stack([self.reformat(b, "bf16") for b in bases], bases)
                return self.proj.load(tensors, fmt, role=role, encode=encode)
            fmt, tensors = self._stack([self.reformat(b, want) for b in bases], bases)
            return self.proj.load(tensors, fmt, role=role)
        if encode is None:
            lazy = self._lazy(bases, rows)
            if lazy is not None:   # a slot that reads the stored tensors only where it needs them (a kept matrix)
                return self.proj.load(lazy[1], "bf16", role=role, key=lazy[0],
                                      fetch=lambda: self._fetched(bases, rows)[1])
        fmt, tensors = self._fetched(bases, rows)
        if fmt == "fp8:block" and "fp8:block" not in getattr(self.proj, "formats", ()):   # a slot's stated formats
            raise ValueError(f"model-template: {bases[0]} is FP8 in blocks of {tensors['block']}, which this "
                             "projections slot does not load; a draft layer's matrix re-encodes (option mtp_encode)")
        if encode is not None:
            return self.proj.load(tensors, fmt, role=role, encode=encode)
        key = self._key(bases, rows)
        if key is not None:   # a slot that keeps what it re-encodes (quantized-projections) knows the matrix again
            return self.proj.load(tensors, fmt, role=role, key=key)
        return self.proj.load(tensors, fmt, role=role)

    def _fetched(self, bases, rows):
        """(format, tensors) of matrices `bases` stacked, the first `rows` alone where given."""
        fmt, tensors = self.stacked(bases)
        if rows is not None and tensors["weight"].shape[0] > rows:   # each row's tensors: its codes and scales
            tensors = {k: (v[:rows].contiguous() if hasattr(v, "dim") and v.dim() >= 1 and v.shape[0] ==
                           tensors["weight"].shape[0] else v) for k, v in tensors.items()}
        return fmt, tensors

    def _lazy(self, bases, rows):
        """(key, tensors on the meta device) of 16-bit matrices `bases` for a slot whose load() takes fetch= (and
        key=): their shapes from the headers alone, so a matrix the slot kept re-encoded is never read; None where
        the slot takes no fetch or a matrix is stored otherwise."""
        if not self._takes("fetch") or not hasattr(self.ck, "shape") or any(self.format(b) != "bf16" for b in bases):
            return None
        key = self._key(bases, rows)
        if key is None:
            return None
        shapes = [self._matrix(b).shape for b in bases]
        if any(len(shape) != 2 or shape[1] != shapes[0][1] for shape in shapes):
            return None
        total = sum(shape[0] for shape in shapes)
        total = min(total, rows) if rows is not None else total
        torch = self.torch
        return key, {"weight": torch.empty(total, shapes[0][1], dtype=torch.bfloat16, device="meta")}

    def _key(self, bases, rows, made=None):
        """What matrices `bases` are read from (Checkpoint.identity_of: each stored tensor's file and span), the rows
        taken and what is made of them, for a projections slot whose load() takes key=; None where it takes none or the checkpoint cannot say."""
        identity = getattr(self.ck, "identity_of", None)
        if not self._takes("key") or identity is None:
            return None
        names = []
        for base in bases:
            p = self._matrix(base)
            names += [n for n in (p.codes, p.scales, p.global_scale, p.global_denominator, p.input_scale) if n]
        found = {"tensors": identity(names), "rows": rows}
        if made is None:
            return found
        return {**found, "made": made.identity, "code": made.code, "of": identity(list(made.names))}

    def together(self, bases, role, encode=None):
        """The matrices `bases` (one input) as the fewest loaded matrices whose rows side by side are theirs in order:
        one stacked matrix where they are stored in one format, else each alone."""
        if len({self.format(b) for b in bases}) == 1:
            return [self.load(list(bases), role, encode)]
        return [self.load([b], role, encode) for b in bases]

    def bias(self, bases):
        """The stacked biases of `bases` as FP32 on the device, or None when none of them stores one."""
        names = [b + ".bias" for b in bases]
        if not any(n in self.ck for n in names):
            return None
        if not all(n in self.ck for n in names):
            raise ValueError(f"model-template: only some of {bases} store a bias")
        return self.torch.cat([self.ck.get(n, self.device).float() for n in names])

    def rows(self, base):
        """The output rows of matrix `base`."""
        return self._matrix(base).shape[0]

    def stacked_expert(self, gate_up, down, index, interleaved=False, device=None):
        """(format, gate_up, down) of expert `index` of experts stored as two stacks, gate_up [experts][2 * inter][in]
        and down [experts][hidden][inter] (any format stored(): BF16, MXFP8, NVFP4), as the experts slot's load() takes
        them: the gate's rows, then the up projection's. `interleaved`: the stack keeps each gate row beside its up
        row (gate rows at even, up rows at odd places), moved apart here as whole rows with their scales."""
        fmt, gu = self.stored(gate_up, device, index)
        _, dn = self.stored(down, device, index)
        if interleaved:
            torch = self.torch
            for key in ("weight", "scale"):
                if key in gu and gu[key].dim() >= 2:
                    rows = gu[key]
                    gu[key] = torch.cat([rows[0::2], rows[1::2]]).contiguous()
        if fmt == "bf16":
            return fmt, gu["weight"], dn["weight"]
        return fmt, gu, dn

    def expert(self, gate, up, down, want=None, device=None):
        """(format, gate_up, down) of one routed expert as the experts slot's load() takes it: bfloat16 matrices, or the
        stored tensors as the projections slot's load takes them. want: the format the experts slot was begun with,
        which a draft layer's experts stored otherwise are re-encoded to (on the model's device). device: where an
        expert read as stored is handed over (the model's by default; the host for an experts plugin that packs its
        bundles there, so no expert passes through the device on its way to host memory)."""
        if want is not None and self.format(gate) != want:
            fmt, gate_up = self._stack([self.reformat(gate, want), self.reformat(up, want)], [gate, up])
            _, down_t = self.reformat(down, want)
        else:
            fmt, gate_up = self.stacked([gate, up], device)
            _, down_t = self.stacked([down], device)
        if fmt == "bf16":
            return fmt, gate_up["weight"], down_t["weight"]
        return fmt, gate_up, down_t

    def expert_parts(self, gate, up, down, device=None):
        """(format, (gate, up), down) of one routed expert as stored, gate and up apart: expert()'s matrices (read as
        stored, no `want`) before they are stacked by rows, for an experts plugin that stacks them as it packs them
        (load_layer: one copy of each byte where the stack here was one more)."""
        (fmt, gate_t), (up_fmt, up_t) = self.stored(gate, device), self.stored(up, device)
        if up_fmt != fmt:
            raise ValueError(f"model-template: {[gate, up]} are stored in different formats; stack only one")
        _, down_t = self.stored(down, device)
        if fmt == "bf16":
            return fmt, (gate_t["weight"], up_t["weight"]), down_t["weight"]
        return fmt, (gate_t, up_t), down_t
