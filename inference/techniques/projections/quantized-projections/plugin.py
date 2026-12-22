"""Quantized weights in the projections slot: quantized-projections' grouped integer quantize, dequantize and project
(implementation.py) or its NVFP4 codec and projection (nvfp4.py), as the `format` option chooses, as the host form;
on the device, a checkpoint's stored BF16, FP8 or NVFP4 matrices on the engine's device, multiplied through cuBLASLt
(device_matrices.py), NVFP4 ones with NVFP4 or 16-bit activations as `activations` says (device_nvfp4.py: crit's
kernels that plugin.json declares, built on this machine's GPU, or torch fallbacks)."""
import json
import weakref
from pathlib import Path

from .quantized import device_matrices, implementation as grouped, nvfp4

HERE = Path(__file__).resolve().parent

device_matrices.KERNEL_FOLDER = HERE   # its plugin.json declares crit's kernels


_ENCODERS = []


def _encoders_code():
    """The encoders' code (device_matrices.py and crit_plugins.encodings), read once: part of a kept matrix's key."""
    if not _ENCODERS:
        from crit_plugins import encodings
        _ENCODERS.append(b"".join(path.name.encode() + path.read_bytes()
                                  for path in (HERE / "code" / "device_matrices.py", Path(encodings.__file__))))
    return _ENCODERS[0]


STAGING_BYTES = 256 << 20  # the least a locked buffer _read_kept reads a kept matrix into holds
WRITES_QUEUED = 64         # kept matrices copied to the host and not yet written, at most (a trunk matrix: MBs)


def _kept_bytes(encoded, encoded_format):
    """An encoded matrix's tensors as _write_kept writes them: (what _read_kept needs to read them back: their names,
    dtypes, shapes, places in the file and devices; [(offset, bytes on the host)]), each 256-byte aligned. The copies
    to the host are made here, on the loading thread, before anything else can write the tensors."""
    import torch
    items, pieces, at = {}, [], 0
    for name, value in encoded.items():
        at = -(-at // 256) * 256
        data = value.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
        items[name] = {"dtype": str(value.dtype).removeprefix("torch."), "shape": list(value.shape),
                       "offset": at, "bytes": int(data.nbytes), "device": str(value.device)}
        pieces.append((at, data))
        at += int(data.nbytes)
    return {"format": encoded_format, "bytes": at, "tensors": items}, pieces


def _write_kept(path, described, pieces):
    """_kept_bytes' pieces written into `path` (on disk_cache.Writes' thread)."""
    with open(path, "wb") as out:
        for at, data in pieces:
            out.seek(at)
            out.write(data.tobytes() if not data.flags.c_contiguous else memoryview(data))
        out.truncate(described["bytes"])


class DeviceMatrices:
    """The device form, whatever the host form's format: load(tensors, format) and matmul(x, matrix). Matrices land
    on the engine's device whatever device the given tensors are on."""

    device, activations, prompt, gemm, gemv, loaded, roles = None, "nvfp4", "bf16", "auto", "auto", frozenset(), {}
    decode, decode_rows, rows, tile_rows, invariant = "prompt", None, device_matrices.GEMV_ROWS, "auto", None
    fp8_activations = "fp8"
    formats = device_matrices.FORMATS   # the stored formats load() takes (model-template reads it: fp8:block)
    decode_formats = {}   # decode_formats: a format's decode activations where they differ from decode_activations
    head, head_by, head_encoding = "stored", None, None   # the `head` option as create() resolved it (asked_head)
    head_kept = None   # why an FP8 head stayed as stored (a shape cuBLASLt does not take), for facts()
    trunk, trunk_by, trunk_encoding = "stored", None, None   # the `trunk` option as create() resolved it (asked_trunk)
    trunk_keep = frozenset()   # the roles `trunk_keep` names: held as stored whatever `trunk` says
    trunk_kept = {}   # role -> why its 16-bit matrices stayed as stored under trunk fp8 or nvfp4, for facts()
    nvfp4_stored = False   # whether a target matrix the checkpoint stores in NVFP4 is loaded (nvfp4_activations)
    nvfp4_encoded = {}   # role -> the prompt arithmetic of the target matrices re-encoded to NVFP4 (weight only)
    # the roles of target NVFP4 matrices the checkpoint stores weight only (no calibrated activation scale: a mixed
    # checkpoint's W4A16 group beside W4A4 matrices), which multiply 16-bit activations as stored (facts'
    # nvfp4_weight_only)
    nvfp4_weight_only = frozenset()
    stored_copies = ()   # (weak reference, device) of each stored 16-bit target matrix re-encoded here, until
    # release_dropped()
    scratch = None        # the engine's scratch (context.scratch), which the calls on its device compute in
    cache = None          # the host's cache folder (context.cache), where re-encoded target matrices are kept
    kept_encodings = {}   # "restored" / "kept" / a reason not kept -> how many re-encoded target matrices came so
    _writes = None        # _encoded()'s writes of the matrices it keeps (disk_cache.Writes), from the first

    def kept_written(self):
        """Waits until every matrix _encoded() kept is written (close() does too)."""
        if self._writes is not None:
            self._writes.close()
            self._writes = None

    def close(self):
        self.kept_written()
        self._drop_staging()
        if self.scratch is not None:   # the engine closes: its scratch is used no more
            device_matrices.use_scratch(self.device, self.scratch, use=False)
            self.scratch = None

    def encoding_problem(self, encode, rows, columns):
        """Why a draft-only matrix of rows x columns stays as stored where `encode` is asked (a shape the encoded
        format's kernels do not take), or None: load() keeps such a matrix as stored and facts() name it."""
        return device_matrices.encoding_problem(encode, rows, columns)

    def load(self, tensors, format, role=None, encode=None, key=None, fetch=None):
        """role: the matrix's role in the model, as the model plugin names it (qkv, gate_up, ...), which picks its
        prompt arithmetic where prompt_roles names it. Role "head" (HEAD_ROLE) is the model's output head, the
        vocabulary-wide matrix that makes the logits: with head fp8 (the `head` option, or its auto in quality mode
        speed: asked_head) a head stored in 16 bits is re-encoded to FP8 rows at load (fp8:channel, one FP32 scale a
        row: device_matrices.reencode) and is from then on an FP8 target matrix like a stored one, which facts()
        records under head_encoding; a head stored quantized stays as stored. Every other target matrix stored in 16
        bits is re-encoded the same way with trunk fp8 (the `trunk` option, or its auto in quality mode speed:
        asked_trunk), but those of a role trunk_keep names (the matrices whose outputs pick: a router's experts, an
        indexer's keys), recorded under trunk_encoding; one whose rows alone the FP8 kernels do not take (not a
        multiple of 16: a stacked product with a sink's 24 rows) is padded with zero rows first (row_padding; its
        products its own rows, a view); another shape the FP8 kernels do not take stays as stored, under trunk_kept
        (head_kept for the head). With head or trunk nvfp4 (their auto in quality mode speed with exactness
        relaxed) the same matrices are re-encoded to NVFP4 instead (device_matrices.reencode: E2M1 codes, an E4M3
        scale per 16 values, one FP32 global scale; no padding, a matrix whose columns are not a multiple of 16 kept),
        weight only: no activation scale is calibrated for them, so their rows multiply 16-bit activations, the prompt
        rows in their role's `prompt` arithmetic (nvfp4_activations). encode: for a matrix only a drafter
        reads (an MTP layer, a draft head; the model plugin passes it only for draft-only roles), the format to
        re-encode the stored one to at load (device_matrices.ENCODINGS: nvfp4, fp8); an nvfp4 one multiplies 16-bit
        activations (no calibrated activation scale), and facts() records the group under draft_encoding (a matrix
        already stored in the encode format stays as stored and is recorded the same way: draft-only all the
        same). key: what the stored tensors are (the model plugin's JSON-able identity of them: their files and
        spans), under which a target matrix re-encoded here is kept in the host's cache and read back at the next
        load instead of encoded again (_encoded); None: encoded every load. fetch: with `tensors` on the meta device
        (their shapes and dtypes alone), what reads them: called only where they are needed, so a matrix kept for
        `key` is read back without its stored tensors ever leaving the checkpoint."""
        self.release_dropped()
        activations, draft, encoded_on = self.activations, encode is not None, None
        kept = None   # why a matrix asked to re-encode stays as stored: a shape the encoded format does not take
        target = None if draft or format not in device_matrices.ENCODINGS["fp8"] else self.target_encoding(role)
        out_rows = None   # a trunk matrix padded with zero rows to a shape FP8 takes: its own rows
        # A format stored without a 16-bit weight (int4's qweight) has no target, so no shape to read
        rows, columns = tensors["weight"].shape[:2] if target else (0, 0)
        pad = device_matrices.row_padding(target, rows, columns) if target and role != HEAD_ROLE else 0
        problem = target and device_matrices.encoding_problem(target, rows + pad, columns)
        if fetch is not None and not (target and not problem and not pad and
                                      self._kept_file(key and {"stored": key, "pad": pad}, format, target, tensors)):
            tensors, fetch = fetch(), None   # the stored tensors themselves: encoded, or held as stored
        if problem and role == HEAD_ROLE:
            self.head_kept = problem
        elif problem:
            self.trunk_kept = {**self.trunk_kept, role or format: problem}
        elif target:
            stored, before = format, device_matrices.stored_bytes(tensors, format)
            if fetch is None:   # a stored copy on the device, dropped once the model plugin lets it go
                self.stored_copies = (*self.stored_copies, (weakref.ref(tensors["weight"]), tensors["weight"].device))
            if pad:   # zero rows up to the shape FP8 takes, encoded with the rest (matmul returns its own rows)
                weight, out_rows = tensors["weight"], rows
                tensors = {**tensors, "weight": weight.new_zeros(rows + pad, columns)}
                tensors["weight"][:rows] = weight
            tensors, format = self._encoded(tensors, format, target, key and {"stored": key, "pad": pad}, fetch)
            encoded_on = tensors["weight"].device
            if format == "nvfp4":
                # No calibrated activation scale: weight only (W4A16), its prompt rows in the `prompt` arithmetic of
                # its role, as a stored weight-only NVFP4 matrix's (nvfp4_activations, facts' nvfp4_by_role).
                activations = "bf16"
                self.nvfp4_encoded = {**self.nvfp4_encoded, role or "trunk": self.roles.get(role, self.prompt)}
            head = role == HEAD_ROLE
            option, by = ("head", self.head_by) if head else ("trunk", self.trunk_by)
            group = (self.head_encoding if head else self.trunk_encoding) or {
                "stored": stored, "encoded": format, "matrices": 0, "stored_bytes": 0, "encoded_bytes": 0,
                "chosen": f"the {option} option" if by is None else f"{option} auto in quality mode {by}"}
            group = {**group, "matrices": group["matrices"] + 1, "stored_bytes": group["stored_bytes"] + before,
                     "encoded_bytes": group["encoded_bytes"] + device_matrices.stored_bytes(tensors, format)}
            if head:
                self.head_encoding = group
            else:
                self.trunk_encoding = {**group, "roles": sorted({*group.get("roles", ()), role or stored})}
        elif format == "nvfp4" and not draft and activations == "nvfp4" and "input_scale" not in tensors:
            # Stored without a calibrated activation scale (a mixed checkpoint's W4A16 group, ModelOpt's W4A16_NVFP4
            # under MIXED_PRECISION): weight only, the activations the checkpoint stores it for, so its prompt rows
            # still take the stored format's activations ("stored"), named apart under nvfp4_weight_only.
            activations = "bf16"
            self.nvfp4_stored = True
            self.nvfp4_weight_only = self.nvfp4_weight_only | {role or "trunk"}
        elif format == "nvfp4" and not draft:
            self.nvfp4_stored = True
        if draft:
            stored, before = format, device_matrices.stored_bytes(tensors, format)
            if encode != format.split(":")[0]:
                # A matrix whose shape the encoded format does not take stays as stored (a draft layer's 324 x 10240
                # matrix in FP8): the rest of its role re-encodes, and the facts name it (draft_encoding's kept).
                kept = (device_matrices.encoding_problem(encode, *tensors["weight"].shape[:2])
                        if format in device_matrices.ENCODINGS.get(encode, ()) else None)
                if kept is None:
                    tensors, format = device_matrices.reencode(tensors, format, encode, self.device)
                    activations = "bf16"
            elif format == "nvfp4" and "input_scale" not in tensors:
                # Stored in the encode format without a calibrated activation scale (a published W4A16 NVFP4
                # drafter's matrices): weight only, its rows multiply 16-bit activations as a re-encoded one's do.
                activations = "bf16"
            # One group per role and stored format: a role whose matrices are stored in two formats (a draft layer's
            # BF16 and FP8 matrices) records each apart, under role:stored for the second; a matrix kept as stored,
            # under role:kept.
            key = role or "draft"
            if kept is not None:
                key = f"{key}:kept"
            elif key in self.encodings and self.encodings[key]["stored"] != stored:
                key = f"{key}:{stored}"
            group = self.encodings.setdefault(key, {"stored": stored, "encoded": format, "matrices": 0,
                                                    "stored_bytes": 0, "encoded_bytes": 0,
                                                    **({"asked": encode, "kept": kept} if kept else {})})
            if group["encoded"] != format:
                raise ValueError(f"quantized-projections: draft-only role {role or 'draft'} re-encodes "
                                 f"{group['stored']} to {group['encoded']}, not {stored} to {format}")
            group["matrices"] += 1
            group["stored_bytes"] += before
            group["encoded_bytes"] += device_matrices.stored_bytes(tensors, format)
        prompt = self.roles.get(role, self.prompt)
        decode = self.decode_formats.get(format.split(":")[0], self.decode)
        found = device_matrices.load(tensors, format, self.device, activations, prompt,
                                     self.gemm if self.gemm in ("pinned", "pinned_cublaslt", "tile", "native", "auto") or prompt == "bf16" or
                                     format in ("bf16", "mxfp8") or
                                     (format.startswith("fp8") and self.fp8_activations == "bf16") else "provider",
                                     self.gemv, decode, self.rows, self.tile_rows, self.fp8_activations,
                                     self.mx_activations, self.fp8_block_layout)
        found.out_rows = out_rows
        format = "int4_zp" if found.format == "int4_zp" else format   # awq, gptq: crit's INT4 rows
        # Every matrix shape as loaded (stacked ones as the model plugin stacked them), for crit kernels sweep.
        self.shapes = self.shapes | {(found.rows, found.columns, format.split(":")[0])}
        rows = found.decode_rows
        self.decode_rows = rows if self.decode_rows is None else min(self.decode_rows, rows)
        self.invariant = found.invariant_rows if self.invariant is None else min(self.invariant, found.invariant_rows)
        if not draft and format != "bf16":
            self.paths = {**self.paths, format.split(":")[0]: sorted({*self.paths.get(format.split(":")[0], ()),
                                                                     found.path})}
        # Which decode kernel each role's matrices run and on which activations (the model plugin's role names, or
        # the format's).
        name = role or format.split(":")[0]
        acts = found.mma_acts["decode"] if getattr(found, "mma", None) is not None else \
            "bf16" if found.decode == "bf16" or found.activations in (None, "bf16") else found.activations
        if found.format == "mxfp8" and found.activations == "mxfp8" and found.decode == "prompt":
            acts = "mxfp8"   # the MXFP8 values, as 16-bit rows
        acts = {"fp8_rows": "fp8", "nvfp4_mma": "nvfp4"}.get(acts, acts)
        entry = self.kernels.get(name, {"kernels": [], "activations": []})
        self.kernels = {**self.kernels, name: {"kernels": sorted({*entry["kernels"], found.path}),
                                               "activations": sorted({*entry["activations"], acts})}}
        if getattr(found, "gemv_rows", 0):   # gemv crossover: the calls of up to these rows on the GEMV
            self.crossovers = {**self.crossovers, name: min(self.crossovers.get(name, found.gemv_rows),
                                                            found.gemv_rows)}
        # The formats of the target's matrices (crit-eval prices prefill by them; draft-only ones are not the target's).
        self.loaded = self.loaded | ({"draft"} if draft else {format.split(":")[0]})
        # Prompt rows keep their bits whatever rows share a call through the fixed-tile GEMM (BF16 matrices and
        # weight-only ones with BF16 prompts), the pinned GEMMs (every format: crit's in one configuration a shape, or
        # cuBLASLt's pinned algorithms) or the prompt tile, not through
        # cuBLAS(Lt)'s choice by the row count; through the prompt tile they have the decode rows' bits too (exact),
        # where every target matrix runs it.
        self.prompt_invariant = getattr(self, "prompt_invariant", True) and found.prompt_invariant
        if not draft:
            self.prompt_exact = getattr(self, "prompt_exact", True) and found.prompt_exact
        # The kernel each format's (each role's) prompt rows go through: native GEMMs are not row invariant.
        entry = self.prompt_kernels.get(name, [])
        self.prompt_kernels = {**self.prompt_kernels, name: sorted({*entry, found.prompt_kernel})}
        if encoded_on is not None:
            # What the re-encoded matrix's load left in torch's cache (its warm-up) goes back to the device before a
            # next matrix is cut from those blocks.
            device_matrices.release(encoded_on)
        return found

    # A target matrix re-encoded at load (head, trunk) is a function of the stored tensors and of the encoders' code:
    # the model plugin names the first (`key`), _kept_path adds the second. Bytes as encoded: a restored matrix is the
    # matrix the encoders would make, read back instead of encoded in FP64 again at every load.
    def _kept_path(self, key, format, target, tensors):
        if not self.cache or key is None:
            return None
        import hashlib
        h = hashlib.sha256(json.dumps([key, format, target, list(tensors["weight"].shape)], sort_keys=True,
                                      default=str).encode())
        h.update(_encoders_code())
        return Path(self.cache) / "quantized-projections" / f"{h.hexdigest()[:32]}.bin"

    def _kept_file(self, key, format, target, tensors):
        """Whether a matrix of `tensors` re-encoded to `target` is kept for `key` (_encoded reads it back)."""
        path = self._kept_path(key, format, target, tensors)
        return path is not None and path.is_file()

    def _encoded(self, tensors, format, target, key, fetch=None):
        """(tensors, format) of a target matrix re-encoded to `target` (device_matrices.reencode): read back from the
        host's cache where it was kept for `key`, else encoded and kept there (where the cache takes it)."""
        from crit_plugins import disk_cache
        path = self._kept_path(key, format, target, tensors)
        if path is not None and path.is_file():
            try:
                encoded, encoded_format = self._read_kept(path)
                disk_cache.touch(path, [path.with_suffix(".json")])
                self._count("restored")
                return encoded, encoded_format
            except (OSError, RuntimeError, KeyError, ValueError):
                pass   # a file that does not read whole: encoded again
        if fetch is not None:
            tensors = fetch()
        encoded, encoded_format = device_matrices.reencode(tensors, format, target, self.device)
        if path is None:
            return encoded, encoded_format
        path.parent.mkdir(parents=True, exist_ok=True)
        size = sum(value.numel() * value.element_size() for value in encoded.values())
        meta = path.with_suffix(".json")
        admitted, reason = disk_cache.admit(path, size, [meta])
        if not admitted:
            self._count(reason)
            return encoded, encoded_format
        described, pieces = _kept_bytes(encoded, encoded_format)

        def write(temporary):
            _write_kept(temporary, described, pieces)
            meta.write_text(json.dumps(described), encoding="utf-8")

        def failed(error):
            self._count(f"not written: {error}")
            self._count("kept", -1)
        # written on a thread of their own, the load going on meanwhile (2.5 s of a MoE model's first start)
        if self._writes is None:
            self._writes = disk_cache.Writes("quantized-projections-keep", WRITES_QUEUED)
        self._count("kept")
        self._writes.put(path, write, failed=failed)
        return encoded, encoded_format

    def _read_kept(self, path):
        """A kept matrix's (tensors, format), as _write_kept wrote them: the file read whole into locked host memory
        (crit_plugins.files.read_into, several reads at once) and sent to the device from there in one transfer per
        tensor, where reading it mapped faulted each page in and copied it through the driver's own staging. Two
        locked buffers take turns, so a file is read while the one before it still crosses the link; they go at
        facts() (the model's load is done)."""
        import torch
        from crit_plugins.files import read_into
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        size = meta["bytes"]
        if path.stat().st_size != size:
            raise ValueError(f"{path} holds {path.stat().st_size} bytes, not {size}")
        device = self.device
        buffer = self._staged(size) if device is not None and torch.device(device).type == "cuda" else None
        host = buffer[0][:size] if buffer is not None else torch.empty(size, dtype=torch.uint8)
        read_into([(str(path), 0, size)], host.numpy(), cached=False)   # not held twice: its bytes are copied out
        encoded = {}
        for name, item in meta["tensors"].items():
            raw = host[item["offset"]:item["offset"] + item["bytes"]]
            value = raw.view(getattr(torch, item["dtype"])).view(item["shape"])
            # each tensor where the encoders left it (a scale the matrix's load reads on the host stays there)
            if item["device"] == "cpu":
                encoded[name] = value.clone() if buffer is not None else value
            else:
                encoded[name] = value.to(device or item["device"], non_blocking=buffer is not None)
        if buffer is not None:
            buffer[1].record()
        return encoded, meta["format"]

    def _staged(self, size):
        """One of two locked host buffers of at least `size` bytes, once the copies out of it are done; None where the
        driver locks none (the read then goes to pageable memory)."""
        import torch
        from crit_plugins.memory import lock_host, unlock_host
        staging = self.__dict__.setdefault("staging", [])
        buffer = staging.pop(0) if len(staging) == 2 else None
        buffer_bytes = buffer[0].numel() if buffer is not None else None
        if buffer is not None:
            buffer[1].synchronize()
            if buffer[0].numel() < size:
                unlock_host(buffer[0])
                buffer = None
        if buffer is None:
            # at least twice the buffer it replaces: a load's growing matrices lock a few buffers, not one each
            tensor = torch.empty(max(size, STAGING_BYTES, 2 * (buffer_bytes or 0)), dtype=torch.uint8)
            if not lock_host(tensor):
                return None
            buffer = [tensor, torch.cuda.Event()]
        staging.append(buffer)
        return buffer

    def _drop_staging(self):
        from crit_plugins.memory import unlock_host
        for tensor, event in self.__dict__.pop("staging", []):
            event.synchronize()
            unlock_host(tensor)

    def _count(self, how, by=1):
        self.kept_encodings = {**self.kept_encodings, how: self.kept_encodings.get(how, 0) + by}

    def target_encoding(self, role):
        """The format a target matrix of `role` stored in 16 bits is re-encoded to at load (fp8, nvfp4), or None to
        hold it as stored: the `head` option for the output head (HEAD_ROLE), the `trunk` option for every other role
        but those trunk_keep names."""
        if role == HEAD_ROLE:
            return self.head if self.head in device_matrices.ENCODINGS else None
        return self.trunk if self.trunk in device_matrices.ENCODINGS and role not in self.trunk_keep else None

    def held_bytes(self, format, rows, columns, stored, role=None):
        """The device bytes load() holds a target matrix of `rows` x `columns` in that is stored in `format` and takes
        `stored` bytes so, loaded with `role`: re-encoded where target_encoding says (FP8 codes and one FP32 scale a
        row, after row_padding's zero rows; the head is never padded), else as stored, as load() decides it, a shape
        the encoded format does not take included. For a model plugin's device plan, made before its matrices load.
        role None: a target matrix whose role the plan does not know, priced as one of a role trunk_keep does not
        name (the kept roles are the small matrices whose outputs pick, a few MiB of a pass)."""
        target = self.target_encoding(role) if format in device_matrices.ENCODINGS["fp8"] else None
        if target is None:
            return int(stored)
        pad = device_matrices.row_padding(target, rows, columns) if role != HEAD_ROLE else 0
        if device_matrices.encoding_problem(target, rows + pad, columns):
            return int(stored)
        if target == "nvfp4":   # two codes a byte, an E4M3 scale per 16 values, one FP32 global scale
            return rows * columns // 2 + rows * columns // 16 + 4
        return (rows + pad) * columns + 4 * (rows + pad)   # fp8:channel: a byte a code, an FP32 scale a row

    def release_dropped(self):
        """The stored 16-bit copy of a re-encoded target matrix (the head, a trunk matrix), once the model plugin
        dropped it: its device block goes back to the device instead of staying in torch's cache, where the next
        matrices would be cut from it and keep it reserved for the engine's lifetime; what sizes itself by the
        device's free memory (an expert cache) then gets the bytes the FP8 matrices gave up. A tensor's block is
        free only once the tensor is gone, so nothing can hand it back at the drop itself: load() and facts() call
        this, the next calls a model plugin makes. A copy something still holds (embeddings that share the head's
        tensor) is waited for."""
        held = tuple((stored, device) for stored, device in self.stored_copies if stored() is not None)
        for device in {device for stored, device in self.stored_copies if stored() is None}:
            device_matrices.release(device)
        self.stored_copies = held

    shapes = frozenset()
    paths = {}
    kernels = {}
    prompt_kernels = {}
    fp8_block_layout = "plain"            # the `fp8_block_layout` option
    mx_activations, mx_by = "bf16", None   # the `mxfp8_activations` option as create() resolved it (asked_mx)
    crossovers = {}

    def arithmetic(self, format):
        """A format's prompt rows' arithmetic class, for a model plugin to declare per group: the weights' values
        (exact: the stored values, or what the prompt GEMM multiplies them as), the activations' (bf16: 16-bit, as
        given; fp8: each row in E4M3 by its own scale; nvfp4: E2M1 blocks of 16 under the input scale) and the sums'
        (fp32, or fp16 for fp16_acc). With prompt_gemm tile, prompt rows multiply the decode rows' activations."""
        if format == "mxfp8":
            return {"weights": "exact", "activations": self.mx_activations, "sums": "fp32"}
        if format in ("bf16", "int4_zp"):
            return {"weights": "exact", "activations": "bf16", "sums": "fp32"}
        if self.exact():
            return {"weights": "exact", "activations": self.decode_arithmetic(format), "sums": "fp32"}
        if format == "fp8":
            return {"weights": "exact", "activations": self.fp8_activations, "sums": "fp32"}
        if self.nvfp4_activations() == "nvfp4":
            return {"weights": "exact", "activations": "nvfp4", "sums": "fp32"}
        return {"bf16": {"weights": "exact", "activations": "bf16", "sums": "fp32"},
                "fp16_acc": {"weights": "exact", "activations": "fp16", "sums": "fp16"},
                "fp8": {"weights": "fp8_rows", "activations": "fp8", "sums": "fp32"}}[self.prompt]

    def exact(self):
        """Whether every target matrix loaded so far runs its prompt rows on the prompt tile (prompt_gemm tile, the
        decode rows on the tile, the kernel's prompt tile here): each prompt row's output then has the bits of the
        same row decoded, so a scored token's log-probability is the served one's."""
        return bool(self.loaded - {"draft"}) and getattr(self, "prompt_exact", False)

    def decode_arithmetic(self, format):
        """The activations a format's decode rows multiply: bf16 for weight-only matrices and with decode_activations
        bf16 (decode_formats' for the formats it names), else the prompt rows' quantization (fp8 rows, nvfp4
        blocks)."""
        weight_only = {"mxfp8": self.mx_activations == "bf16", "bf16": True, "int4_zp": True,
                       "nvfp4": self.nvfp4_activations() == "bf16", "fp8": self.fp8_activations == "bf16"}
        return "bf16" if weight_only[format] or self.decode_formats.get(format, self.decode) == "bf16" else format

    def nvfp4_activations(self):
        """The activations the target's NVFP4 matrices multiply: the `activations` option's where the checkpoint
        stores any of them in NVFP4 (or none is loaded yet), else bf16: matrices this plugin re-encoded to NVFP4 from
        16 bits (head or trunk nvfp4) carry no calibrated activation scale and multiply weight only. Where both are
        loaded the facts name each re-encoded role's own under nvfp4_by_role."""
        return self.activations if self.nvfp4_stored or not self.nvfp4_encoded else "bf16"

    @property
    def encodings(self):
        if "_encodings" not in self.__dict__:
            self._encodings = {}
        return self._encodings

    def matmul(self, x, matrix, out_dtype=None, *, prompt, prologue=None, epilogue=None):
        """y = x W^T (device_matrices.matmul). prompt (required, the rows' phase): True, a prompt chunk of any length;
        False, decode rows, at most the facts' row_invariance rows a call (at least DECODE_ROWS). prologue, epilogue:
        a fused hook (projections:fused, crit_plugins.fused) where fuses() says the call takes it."""
        if not prompt:
            from crit_plugins.device import DECODE_ROWS, decode_call
            decode_call(x.shape[0], max(DECODE_ROWS, self.invariant or device_matrices.GEMV_ROWS),
                        "quantized-projections")
        if prologue is not None or epilogue is not None:
            hook = prologue if prologue is not None else epilogue[0]
            if hook == "stream_sum" and len(epilogue) > 1 and hasattr(epilogue[1], "shape"):
                hook = (hook, epilogue[1].shape[1])   # asked with its streams (crit_plugins.fused.SHAPED)
            if not self.fuses(matrix, hook, x.shape[0], prompt) or (prologue is not None and epilogue is not None):
                raise ValueError(f"quantized-projections: this call takes no fused {hook} (ask fuses() first)")
            if out_dtype not in (None, getattr(__import__("torch"), "bfloat16")):
                raise ValueError("quantized-projections: a fused call writes BF16 rows")
            return device_matrices.fused_matmul(x, matrix, prologue, epilogue)
        return device_matrices.matmul(x, matrix, out_dtype, prompt=prompt)

    def fuses(self, matrix, hook, rows, prompt):
        """Whether a matmul of `rows` rows in that phase takes the fused hook `hook` (crit_plugins.fused.HOOKS: NAME
        or (NAME, *shape)) in its own launch, with the bits of the separate calls (projections:fused): FP8 decode rows
        on decode-gemv's dot GEMV, unless the option fusion is off."""
        return getattr(self, "fusion", True) and device_matrices.fuses(matrix, hook, rows, prompt)

    def activation_form(self, matrix, rows, prompt):
        """The form a matmul of `rows` rows in that phase reads its rows in where they carry it
        (crit_plugins.quantized: written by the kernel that made the rows, so the call launches no quantizing
        pre-pass), or None (device_matrices.activation_form). The product's bits are the same either way."""
        return device_matrices.activation_form(matrix, rows, prompt)

    def exactness(self):
        """The level the loaded matrices' rows keep (crit_plugins.exactness; Core's facts carry it and its loader
        compares it with the level the configuration asks). Decode rows are row-exact: in a call of up to the
        facts' row_invariance rows each row has the bits of the row alone. Prompt rows are exact where every target
        matrix runs the prompt tile (the bits of the same row decoded), row-exact through the fixed-tile and pinned
        GEMMs (the same bits at every prompt length), and repeatable through the native GEMMs and the provider,
        whose sums follow the tile or the row count. None for both phases before a matrix is loaded."""
        if not self.loaded:
            return {"decode": None, "prompt": None}   # no rows computed yet
        prompt = "exact" if self.exact() else "row-exact" if getattr(self, "prompt_invariant", False) else "repeatable"
        return {"decode": "row-exact", "prompt": prompt}

    def round_problems(self):
        """Why this plugin's matmul cannot run inside a captured round, [] when it can (rounds:projections): every
        decode and prompt path is device work on buffers sized at load, without host synchronization. The Triton
        kernels (the Triton GEMV, the decoders, the fixed-tile GEMM) compile on their first call for a shape: a round
        runs once eagerly before it is captured, and a first call inside a capture raises with that reason."""
        return []

    def facts(self):
        """The engine facts of the matrices loaded so far: each quantized format's prompt activations, as crit-eval
        prices prefill by them (stored: the format's own, W4A4 or W8A8), their rows' invariance (calls of up to
        `rows` rows keep each row's bits, the fewest any loaded matrix keeps: its decode rows (device_matrices.GEMV_ROWS,
        TRITON_ROWS on the Triton GEMV) or, on mma-rows' tile with the same arithmetic for both, its tile rows
        (tile_rows), so a padded prompt bucket of up to `rows` rows gives the unpadded chunk's bits; longer calls keep
        them through prompt_gemm fixed_tiles, pinned or pinned_cublaslt: prompt_rows, a row's bits the same at every
        prompt length,
        chunk and padded bucket), the decode rows'
        activations per quantized format (decode_activations: the activations they multiply, the prompt rows' or bf16,
        decode_formats' for the formats it names, else decode_activations')
        and their path (decode_paths: mma, mma_fp4, dot, gemv, triton, cublaslt one row a call, torch; gemv_mma and
        gemv_mma_fp4 with gemv crossover, decode_crossover naming per role the most rows a call sends through the
        GEMV before the tile;
        decode_kernels: the kernels and the decode activations (bf16, fp8, nvfp4) by the role the model plugin loaded
        each matrix with, or by format), the kernels each role's (format's) prompt rows go through (prompt_kernels:
        fp8-block-rows gemm-native and int-block-experts gemm-native with prompt_gemm native, accumulated in the
        tensor cores, so row_invariance prompt_rows is false; the same "pinned" with prompt_gemm pinned, one
        configuration a matrix shape, row invariant; mma-rows prompt-tile, pinned-gemm, fixed-tile-gemm,
        provider, torch), and
        each draft-only role re-encoded at load (draft_encoding: stored and encoded format, matrices, bytes), and the
        output head where it was re-encoded to FP8 or NVFP4 at load (head_encoding: the same, and what chose it), the
        other 16-bit target matrices re-encoded so (trunk_encoding: the same, and their roles) and the roles whose
        matrices trunk left as stored for their shape (trunk_kept), and the roles of the target NVFP4 matrices the
        checkpoint stores weight only (nvfp4_weight_only)."""
        self._drop_staging()   # the model's load is done: the kept matrices' locked buffers go
        self.release_dropped()
        exact = self.exact()
        chosen = {}   # what an option left to choose became, and by what
        found = {"row_invariance": {"rows": self.invariant or device_matrices.GEMV_ROWS,
                                    "prompt_rows": bool(self.loaded) and getattr(self, "prompt_invariant", False),
                                    "prompt_exact": exact}}
        if "nvfp4" in self.loaded:
            acts = self.nvfp4_activations()
            found["nvfp4"] = ("stored" if self.decode_arithmetic("nvfp4") == "nvfp4" else "bf16") if exact else \
                "stored" if acts == "nvfp4" else self.prompt
            by_role = dict(self.roles) if acts != "nvfp4" and self.roles and not exact else {}
            if acts == "nvfp4" and self.nvfp4_encoded:   # stored W4A4 beside re-encoded weight-only matrices
                by_role = {role: "bf16" if exact else prompt for role, prompt in self.nvfp4_encoded.items()}
            if by_role:
                found["nvfp4_by_role"] = by_role
        if "fp8" in self.loaded:
            found["fp8"] = ("stored" if self.decode_arithmetic("fp8") == "fp8" else "bf16") if exact else \
                "stored" if self.fp8_activations == "fp8" else "bf16"
        if "mxfp8" in self.loaded:   # its prompt rows multiply 16-bit rows or MXFP8 ones (mxfp8_activations)
            found["mxfp8"] = "stored" if self.mx_activations == "mxfp8" else "bf16"
            if self.mx_by is not None:
                chosen["mxfp8_activations"] = f"mxfp8_activations auto by {self.mx_by}"
        if "int4_zp" in self.loaded:
            found["int4_zp"] = "bf16"   # weight only (W4A16)
        prompt = {k: v for k, v in found.items() if k != "row_invariance"}
        draft = {role: dict(group) for role, group in self.encodings.items()}
        decode = {f: self.decode_arithmetic(f) for f in sorted(self.loaded & {"fp8", "mxfp8", "nvfp4", "int4_zp"})}
        arithmetic = {f: self.arithmetic(f) for f in sorted(self.loaded & {"bf16", "fp8", "mxfp8", "nvfp4",
                                                                           "int4_zp"})}
        return {"row_invariance": found["row_invariance"], **({"prompt_activations": prompt} if prompt else {}),
                **({"chosen": chosen} if chosen else {}),
                **({"prompt_arithmetic": arithmetic} if arithmetic else {}),
                **({"decode_activations": decode, "decode_paths": dict(self.paths)} if decode else {}),
                **({"decode_kernels": dict(self.kernels)} if self.kernels else {}),
                **({"decode_crossover": dict(self.crossovers)} if self.crossovers else {}),
                **({"prompt_kernels": dict(self.prompt_kernels)} if self.prompt_kernels else {}),
                **({"draft_encoding": draft} if draft else {}),
                **({"head_encoding": dict(self.head_encoding)} if self.head_encoding else {}),
                **({"head_kept": self.head_kept} if self.head_kept else {}),
                **({"trunk_encoding": dict(self.trunk_encoding)} if self.trunk_encoding else {}),
                **({"kept_encodings": dict(self.kept_encodings)} if self.kept_encodings else {}),
                **({"trunk_kept": dict(self.trunk_kept)} if self.trunk_kept else {}),
                **({"nvfp4_weight_only": sorted(self.nvfp4_weight_only)} if self.nvfp4_weight_only else {}),
                **({"matrices": [{"N": n, "K": k, "format": f} for n, k, f in sorted(self.shapes)]} if self.shapes else {}),
                "fusion": {"on": getattr(self, "fusion", True), "hooks": sorted(device_matrices.HOOKS)}}


class GroupedIntProjections(DeviceMatrices):
    def __init__(self, bits, group):
        self.bits, self.group = bits, group

    def prepare(self, rows):
        return grouped.quantize(rows, self.group, self.bits)

    def project(self, weight, activations):
        return [list(grouped.project(weight, x)) for x in activations]

    def dense(self, weight):
        return [list(row) for row in grouped.dequantize(weight)]


class NVFP4Projections(DeviceMatrices):
    def __init__(self, four_over_six):
        self.four_over_six = four_over_six

    def prepare(self, rows):
        return nvfp4.Matrix.quantize([[float(v) for v in row] for row in rows], self.four_over_six)

    def project(self, weight, activations):
        return nvfp4.project(weight, [list(x) for x in activations])

    def dense(self, weight):
        return [weight.row(n) for n in range(weight.rows)]


HEAD_ROLE = "head"   # the role a model plugin loads its output head with
HEADS = ("auto", "stored", "fp8", "nvfp4")


def speed_encoding(mode, setting):
    """The format auto re-encodes a 16-bit target matrix to under the quality mode and the exactness setting the
    engine states (crit_plugins.kernels.quality_mode, exactness_setting), and what chose it: nvfp4 in speed with
    exactness relaxed, a build for the most tokens a second, whose head starts from 4-bit weights (half the bytes FP8
    reads every decode step; the trunk stays FP8 there, asked_trunk); fp8 in speed otherwise; None (as stored) in
    preserve or where no mode is stated (an engine built outside a run, or before the option)."""
    if mode != "speed":
        return None, None
    return ("nvfp4", "speed with exactness relaxed") if setting == "relaxed" else ("fp8", "speed")


def asked_head(head, mode, setting=None, asked=None):
    """The `head` option under the quality mode and exactness setting the engine states (speed_encoding): auto is
    nvfp4 in speed with exactness relaxed, fp8 in speed otherwise, stored in preserve or where no mode is stated. A
    head re-encoded to NVFP4 from 16 bits is weight only, so where the configuration asks stored activations of NVFP4
    (`asked`, crit_plugins.kernels.activation("nvfp4"): W4A4, which no re-encoded matrix serves) auto keeps it in FP8
    rows instead. A head set to one way is that way. Returns (head, what chose it or None)."""
    if head not in HEADS:
        raise ValueError(f"quantized-projections: head is one of {', '.join(HEADS)}, not {head!r}")
    if head != "auto":
        return head, None
    encoded, by = speed_encoding(mode, setting)
    if encoded == "nvfp4" and asked == "stored":
        return "fp8", ("the configuration's prompt_activations (stored of nvfp4: a head re-encoded to NVFP4 is weight "
                       "only)")
    return (encoded, by) if encoded else ("stored", None)


PROMPT_CHOICES = ("auto", *device_matrices.PROMPTS)


def asked_prompt(prompt, asked=None):
    """The `prompt` option (weight-only NVFP4 matrices' prompt arithmetic) under what the configuration asks of
    NVFP4 (`asked`): auto takes an arithmetic asked (fp8, fp16_acc, bf16), else bf16. Returns the arithmetic."""
    if prompt not in PROMPT_CHOICES:
        raise ValueError(f"quantized-projections: prompt is one of {', '.join(PROMPT_CHOICES)}, not {prompt!r}")
    if prompt != "auto":
        return prompt
    return asked if asked in device_matrices.PROMPTS else "bf16"


TRUNKS = ("auto", "stored", "fp8", "nvfp4")


def asked_trunk(trunk, mode, setting=None):
    """The `trunk` option under the quality mode and exactness setting the engine states: auto is fp8 in speed, with
    exactness relaxed too, stored in preserve or where no mode is stated. A trunk set to one way is that way. Returns
    (trunk, what chose it or None).

    Relaxed keeps the trunk in FP8, where the head goes to NVFP4, because a measurement justifies it (AGENTS.md: wider
    than 4 bits only for a quality failure or a speed loss). Drafter-off greedy decode, 35B hybrid MoE NVFP4, RTX 5090,
    2026-12-08, two loads a side: weight-only NVFP4 trunk matrices took the step 3.6-4.3 % longer than FP8 ones (head
    NVFP4 both sides; 4,277/4,227 against 4,103/4,082 us), and the build's ablation had them -16 % at prefill; on the
    27B hybrid the two measured the same (+0.3 %)."""
    if trunk not in TRUNKS:
        raise ValueError(f"quantized-projections: trunk is one of {', '.join(TRUNKS)}, not {trunk!r}")
    if trunk != "auto":
        return trunk, None
    encoded, by = speed_encoding(mode, setting)
    return ("fp8", "speed") if encoded else ("stored", None)


def role_names(text):
    """'role,role,...' (trunk_keep) as a frozenset of role names."""
    return frozenset(filter(None, (r.strip() for r in text.split(","))))


MX_ACTIVATIONS = ("auto", "bf16", "mxfp8")


# The MXFP8 prompt activation each asked activation (crit_plugins.kernels.activation) is served by.
MX_ASKED = {"stored": "mxfp8", "bf16": "bf16"}


def asked_mx(activations, mode, asked=None):
    """The `mxfp8_activations` option under what the engine is asked: auto serves the prompt activation the
    configuration asks for MXFP8 matrices (`asked`, crit_plugins.kernels.activation("mxfp8"): what the build plan
    declared; stored is mxfp8, W8A8), and where nothing is asked follows the quality mode: mxfp8 in speed, where a
    quantized format's prompt rows start at its stored activations, and bf16 in preserve or where no mode is stated.
    An option set to one way is that way (Core's loader refuses it where it is not what is asked). Returns
    (activations, what chose them or None)."""
    if activations not in MX_ACTIVATIONS:
        raise ValueError(f"quantized-projections: mxfp8_activations is one of {', '.join(MX_ACTIVATIONS)}, not "
                         f"{activations!r}")
    if activations != "auto":
        return activations, None
    if asked in MX_ASKED:
        return MX_ASKED[asked], f"the configuration's prompt_activations ({asked})"
    return ("mxfp8", f"quality mode {mode}") if mode == "speed" else ("bf16", None)


def asked_gemm(gemm, gemv, asked):
    """prompt_gemm auto and gemv auto under the level the engine asks of its prompt rows (crit_plugins.kernels.asks):
    the fastest prompt GEMM that keeps it. exact (and declared, which no GEMM here keeps: the loader then says so):
    the prompt tile, each prompt row the bits of the row decoded, with the decode rows on the tile (gemv auto as fp4:
    the FP4 MMA where it is, the tile elsewhere); row-exact: the pinned GEMMs, one configuration a matrix shape;
    repeatable, or nothing asked: auto as it was, crit's native GEMMs. A prompt_gemm set to one way is that way.
    Returns (prompt_gemm, gemv, the level that chose them or None)."""
    if gemm != "auto" or asked in (None, "repeatable"):
        return gemm, gemv, None
    if asked == "row-exact":
        return "pinned", gemv, asked
    return "tile", "fp4" if gemv == "auto" else gemv, asked


def create(context, options, parts):
    from crit_plugins.kernels import activation, asks, exactness_setting, quality_mode
    if options["format"] == "nvfp4":
        found = NVFP4Projections(options["four_over_six"])
    else:
        found = GroupedIntProjections(int(options["format"][3:]), options["group"])
    found.device = getattr(context, "device", None)
    found.cache = getattr(context, "cache", None)
    found.activations, found.prompt = options["activations"], asked_prompt(options["prompt"], activation("nvfp4"))
    found.gemm, gemv, asked = asked_gemm(options["prompt_gemm"], options["gemv"], asks("prompt"))
    how = f"prompt_gemm {found.gemm}" + (f" (auto, for the {asked} prompt rows the configuration's exactness asks)"
                                         if asked else "")
    if found.gemm == "fixed_tiles" and found.prompt != "bf16":
        raise ValueError("quantized-projections: prompt_gemm fixed_tiles runs bf16 prompts, not " + found.prompt)
    if found.gemm in ("pinned", "pinned_cublaslt", "tile") and found.activations == "bf16" and found.prompt != "bf16":
        raise ValueError(f"quantized-projections: {how} runs weight-only NVFP4 prompts in bf16, "
                         f"not {found.prompt}")
    if found.gemm == "tile" and gemv not in ("mma", "fp4"):
        raise ValueError(f"quantized-projections: {how} gives prompt rows the decode tile's bits: gemv mma "
                         "or fp4, not " + gemv)
    found.roles = prompt_roles(options["prompt_roles"])
    found.head, found.head_by = asked_head(options["head"], quality_mode(), exactness_setting(), activation("nvfp4"))
    found.trunk, found.trunk_by = asked_trunk(options["trunk"], quality_mode(), exactness_setting())
    found.trunk_keep = role_names(options["trunk_keep"])
    found.gemv = gemv
    found.fusion = options["fusion"] == "auto"
    found.decode = options["decode_activations"]
    found.decode_formats = decode_formats(options["decode_formats"])
    found.rows = options["decode_rows"]
    found.tile_rows = options["tile_rows"] if options["tile_rows"] == "auto" else int(options["tile_rows"])
    found.fp8_activations = options["fp8_activations"]
    found.fp8_block_layout = options["fp8_block_layout"]
    found.mx_activations, found.mx_by = asked_mx(options["mxfp8_activations"], quality_mode(), activation("mxfp8"))
    if found.device is not None and str(found.device).startswith("cuda"):
        device_matrices.buffers(found.device)   # the shared buffers memory() declares: each made at its first use
        found.scratch = getattr(context, "scratch", None)
        if found.scratch is not None:   # the engine's scratch: a call's activations and partial sums are taken there
            device_matrices.use_scratch(found.device, found.scratch)
    return found


# The tensors a projections slot never holds for the target model: routed experts (the experts slot's), lookup tables
# (the embeddings slot's) and a multimodal tower's (by the names checkpoints give them, safetensors' and GGUF's).
NOT_TARGET = (".experts.", "_exps.", "embed_tokens.", "token_embd.", "vision", "visual")
HEADS_NAMED = ("lm_head.weight", "output.weight")   # the output head's stored name


def resolve(context, options, dry):
    """Prices of the engine before any matrix loads (crit_plugins.assemble.PRICES, the EngineSpec's resolved values
    crit Eval sizes an engine by): every target matrix stored in 16 bits (two dimensions, under a .weight name, not
    a routed expert, a lookup table or a multimodal tower's) at its stored bytes (stored_matrix_bytes) and at the
    bytes load() holds it in (held_matrix_bytes: held_bytes under the head and trunk options the quality mode
    resolves, the head by its role, every other matrix as a role the plan does not know, as the models core's plan
    prices it before its blocks load). Quantized matrices are held as stored and priced in neither. A checkpoint with
    no head tensor ties its head to the token embeddings, and a model plugin loads that table through the slot as
    the head, a matrix beside the table (the models core does): its held bytes count, its stored bytes do not (the
    table stays a lookup table)."""
    from crit_core.model import open_model
    from crit_plugins.kernels import activation, exactness_setting, quality_mode
    pricer = DeviceMatrices()
    pricer.head, _ = asked_head(options["head"], quality_mode(), exactness_setting(), activation("nvfp4"))
    pricer.trunk, _ = asked_trunk(options["trunk"], quality_mode(), exactness_setting())
    pricer.trunk_keep = role_names(options["trunk_keep"])
    tensors = getattr(open_model(context.model).weights, "tensors", None) or {}
    stored = held = 0
    if not any(name.endswith(HEADS_NAMED) for name in tensors):   # a tied head: the embeddings loaded as the head
        tables = [info for name, info in tensors.items() if name.endswith("embed_tokens.weight")
                  and len(tuple(getattr(info, "shape", ()))) == 2 and str(info.dtype).upper() in ("BF16", "F16")]
        if tables:
            table = max(tables, key=lambda info: int(info.nbytes))
            rows, columns = (int(n) for n in table.shape)
            held += pricer.held_bytes("bf16", rows, columns, int(table.nbytes), HEAD_ROLE)
    for name, info in tensors.items():
        shape = tuple(getattr(info, "shape", ()))
        if (not name.endswith(".weight") or len(shape) != 2 or str(info.dtype).upper() not in ("BF16", "F16")
                or any(part in name for part in NOT_TARGET)):
            continue
        role = HEAD_ROLE if name.endswith(HEADS_NAMED) else None
        stored += int(info.nbytes)
        held += pricer.held_bytes("bf16", int(shape[0]), int(shape[1]), int(info.nbytes), role)
    encoded = {pricer.head, pricer.trunk} & {"fp8", "nvfp4"} if held != stored else set()
    refused = tile_activation_problems(options, tensors, encoded)
    if refused:
        raise ValueError("quantized-projections: " + "; ".join(refused))
    return {"stored_matrix_bytes": stored, "held_matrix_bytes": held}


def stored_formats(tensors):
    """The quantized formats the checkpoint stores target matrices in, from their headers: fp8 (an E4M3 weight) and
    nvfp4 (packed bytes beside a block scale)."""
    found = set()
    for name, info in tensors.items():
        if not name.endswith(".weight") or len(tuple(getattr(info, "shape", ()))) != 2 \
                or any(part in name for part in NOT_TARGET):
            continue
        dtype = str(info.dtype).upper()
        if dtype.startswith("F8_E4M3"):
            found.add("fp8")
        elif dtype == "U8" and name + "_scale" in tensors:
            found.add("nvfp4")
    return found


# The manifest's defaults of the options tile_activation_problems reads (a resolve() may be given fewer).
ACTIVATION_DEFAULTS = {"prompt_gemm": "auto", "gemv": "auto", "decode_activations": "prompt", "decode_formats": "",
                       "fp8_activations": "fp8", "activations": "nvfp4"}


def tile_activation_problems(options, tensors, encoded=()):
    """Why the engine would not serve the prompt activations its configuration asks, known before a load: with the
    prompt tile (prompt_gemm tile, or its auto where exact prompt rows are asked: asked_gemm) every prompt row has the
    bits of the row decoded, so a stored format's prompt rows multiply what its decode rows do, 16-bit activations
    where decode_activations (or decode_formats for the format) or the format's own activation option says bf16. A
    format the plan asks "stored" of then fails the loader's check (crit_core.engine.activation_problems) after a
    whole build: a candidate asking exact prompt rows of an FP8 checkpoint with decode_activations bf16 did.
    encoded: the formats head or trunk re-encode 16-bit matrices to (an NVFP4 one weight only, its rows 16-bit)."""
    from crit_plugins.kernels import activation, asks
    options = {**ACTIVATION_DEFAULTS, **options}
    gemm, _, level = asked_gemm(options["prompt_gemm"], options["gemv"], asks("prompt"))
    if gemm != "tile":
        return []
    by = f"prompt_gemm tile ({'auto for the ' + level + ' prompt rows the configuration asks' if level else 'set'})"
    decode, named = options["decode_activations"], decode_formats(options["decode_formats"])
    own = {"fp8": options["fp8_activations"], "nvfp4": options["activations"]}
    problems, kept = [], stored_formats(tensors)
    for format in sorted(kept | set(encoded)):
        if activation(format) != "stored":
            continue
        if format == "nvfp4" and format not in kept:
            why = "re-encoded at load (head or trunk nvfp4), its matrices carry no activation scale: weight only"
        elif own[format] == "bf16":
            why = f"the {'fp8_activations' if format == 'fp8' else 'activations'} option keeps them weight only"
        elif named.get(format, decode) == "bf16":
            why = (f"decode_formats names {format}=bf16" if format in named
                   else "decode_activations bf16 has its decode rows multiply 16-bit activations")
        else:
            continue
        problems.append(f"the configuration asks the {format} matrices' prompt rows to multiply {format} "
                        f"activations (prompt_activations stored), and with {by} they multiply what their decode "
                        f"rows do, 16-bit activations: {why}. Set decode_activations (or decode_formats) to prompt, "
                        f"ask bf16 of {format} in the plan, or set prompt_gemm to a GEMM that keeps the level asked")
    return problems


def memory(context, options):
    """The device bytes the plugin's shared buffers take at most (device_matrices.buffers: a prompt GEMM's decode
    workspace, mma-rows' activations, partial sums and counters, the pinned GEMMs' cuBLASLt workspace; each made
    when a matrix first uses it), and a branch lane's counters (projections:lanes), on a CUDA device. Matrices are the
    model's tensors and go through its plan."""
    device = getattr(context, "device", None)
    if device is None or not str(device).startswith("cuda"):
        return {}
    return {"device": device_matrices.BUFFER_BYTES + device_matrices.LANE_BYTES}


def decode_formats(text):
    """'format=activations,...' (decode_formats) as {format: activations}: fp8 or nvfp4, each prompt or bf16 (the
    formats whose decode rows can take either: MXFP8, BF16 and weight-only NVFP4 decode rows multiply 16-bit
    activations whatever the option)."""
    found = {}
    for pair in filter(None, (p.strip() for p in text.split(","))):
        format, _, activations = (x.strip() for x in pair.partition("="))
        if format not in ("fp8", "nvfp4") or activations not in ("prompt", "bf16") or format in found:
            raise ValueError("quantized-projections: decode_formats takes format=activations pairs (formats fp8, "
                             f"nvfp4, each once; activations prompt, bf16), not {pair!r}")
        found[format] = activations
    return found


def prompt_roles(text):
    """'role=arithmetic,...' (prompt_roles) as {role: arithmetic}, each arithmetic one of device_matrices.PROMPTS."""
    found = {}
    for pair in filter(None, (p.strip() for p in text.split(","))):
        role, _, arith = (x.strip() for x in pair.partition("="))
        if not role or arith not in device_matrices.PROMPTS:
            raise ValueError(f"quantized-projections: prompt_roles takes role=arithmetic pairs "
                             f"({', '.join(device_matrices.PROMPTS)}), not {pair!r}")
        found[role] = arith
    return found
