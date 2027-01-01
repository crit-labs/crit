"""Quantized weights in the projections slot: quantized-projections' grouped integer quantize, dequantize and project
(implementation.py) or its NVFP4 codec and projection (nvfp4.py), as the `format` option chooses, as the host form;
on the device, a checkpoint's stored BF16, FP8 or NVFP4 matrices on the engine's device, multiplied through cuBLASLt
(device_matrices.py), NVFP4 ones with NVFP4 or 16-bit activations as `activations` says (device_nvfp4.py: crit's
kernels that plugin.json declares, built on this machine's GPU, or torch fallbacks)."""
import weakref
from pathlib import Path

from .quantized import device_matrices, implementation as grouped, nvfp4, reencoding

from crit_plugins.arithmetic import row_invariance
from crit_plugins.exactness import keeps, lowest
from crit_plugins.prepared import Prepared

HERE = Path(__file__).resolve().parent

device_matrices.KERNEL_FOLDER = HERE   # its plugin.json declares crit's kernels


PLUGIN = "quantized-projections"
_ENCODERS = []


def _encoders_code():
    """A digest of the encoders' code (reencoding.py and crit_plugins.encodings), read once a process: part of the key
    a matrix they encoded is kept under."""
    if not _ENCODERS:
        import hashlib
        from crit_plugins import encodings
        code = b"".join(path.read_bytes() for path in (HERE / "code" / "reencoding.py", Path(encodings.__file__)))
        _ENCODERS.append(hashlib.sha256(code).hexdigest())
    return _ENCODERS[0]


class DeviceMatrices:
    """The device form, whatever the host form's format: load(tensors, format) and matmul(x, matrix). Matrices land
    on the engine's device whatever device the given tensors are on."""

    device, activations, prompt, gemm, gemv, loaded, roles = None, "nvfp4", "bf16", "auto", "auto", frozenset(), {}
    decode, rows, tile_rows, invariant = "prompt", device_matrices.TILE_ROWS, "auto", None
    levels = {"decode": None, "prompt": None}   # the level the target's matrices loaded so far keep in each phase
    fp8_activations = "fp8"
    formats = device_matrices.FORMATS   # the stored formats load() takes (model-template reads it: fp8:block)
    decode_formats = {}   # decode_formats: a format's decode activations where they differ from decode_activations
    head, head_by, head_encoding = "stored", None, None   # the `head` option as create() resolved it (asked_head)
    head_kept = None   # why an FP8 head stayed as stored (a shape cuBLASLt does not take), for facts()
    trunk, trunk_by, trunk_encoding = "stored", None, None   # the `trunk` option as create() resolved it (asked_trunk)
    trunk_keep = frozenset()   # the roles `trunk_keep` names: held as stored whatever `trunk` says
    trunk_kept = {}   # role -> why its 16-bit matrices stayed as stored under trunk fp8 or nvfp4, for facts()
    fp8_nvfp4 = frozenset()   # the roles `fp8_nvfp4` names: their stored FP8 matrices are re-encoded to NVFP4
    fp8_encoding = None   # those matrices, for facts()
    nvfp4_stored = False   # whether a target matrix the checkpoint stores in NVFP4 is loaded (nvfp4_activations)
    nvfp4_encoded = {}   # role -> the prompt arithmetic of the target matrices re-encoded to NVFP4 (weight only)
    # the roles of target NVFP4 matrices the checkpoint stores weight only (no calibrated activation scale: a mixed
    # checkpoint's W4A16 group beside W4A4 matrices), which multiply 16-bit activations as stored (facts'
    # nvfp4_weight_only)
    nvfp4_weight_only = frozenset()
    stored_copies = ()   # (weak reference, device) of each stored 16-bit target matrix re-encoded here, until
    # release_dropped()
    scratch = None        # the engine's scratch (context.scratch), which the calls on its device compute in

    def close(self):
        if self.scratch is not None:   # the engine closes: its scratch is used no more
            device_matrices.use_scratch(self.device, self.scratch, use=False)
            self.scratch = None

    def encoding_problem(self, encode, rows, columns):
        """Why a draft-only matrix of rows x columns stays as stored where `encode` is asked (a shape the encoded
        format's kernels do not take), or None: load() keeps such a matrix as stored and facts() name it."""
        return reencoding.encoding_problem(encode, rows, columns)

    def load(self, tensors, format, role=None, encode=None, key=None, fetch=None):
        """role: the matrix's role in the model, as the model plugin names it (qkv, gate_up, ...), which picks its
        prompt arithmetic where prompt_roles names it. Role "head" (HEAD_ROLE) is the model's output head, the
        vocabulary-wide matrix that makes the logits: with head fp8 (the `head` option, or its auto in quality mode
        speed: asked_head) a head stored in 16 bits is re-encoded to FP8 rows at load (fp8:channel, one FP32 scale a
        row: reencoding.reencode) and is from then on an FP8 target matrix like a stored one, which facts()
        records under head_encoding; a head stored quantized stays as stored. Every other target matrix stored in 16
        bits is re-encoded the same way with trunk fp8 (the `trunk` option, or its auto in quality mode speed:
        asked_trunk), but those of a role trunk_keep names (the matrices whose outputs pick: a router's experts, an
        indexer's keys), recorded under trunk_encoding; one whose rows alone the FP8 kernels do not take (not a
        multiple of 16: a stacked product with a sink's 24 rows) is padded with zero rows first (row_padding; its
        products its own rows, a view); another shape the FP8 kernels do not take stays as stored, under trunk_kept
        (head_kept for the head). With head or trunk nvfp4 (their auto in quality mode speed with exactness
        relaxed) the same matrices are re-encoded to NVFP4 instead (reencoding.reencode: E2M1 codes, an E4M3
        scale per 16 values, one FP32 global scale; no padding, a matrix whose columns are not a multiple of 16 kept),
        weight only: no activation scale is calibrated for them, so their rows multiply 16-bit activations, the prompt
        rows in their role's `prompt` arithmetic (nvfp4_activations). encode: for a matrix only a drafter
        reads (an MTP layer, a draft head; the model plugin passes it only for draft-only roles), the format to
        re-encode the stored one to at load (reencoding.ENCODINGS: nvfp4, fp8); an nvfp4 one multiplies 16-bit
        activations (no calibrated activation scale), and facts() records the group under draft_encoding (a matrix
        already stored in the encode format stays as stored and is recorded the same way: draft-only all the
        same). key: what the stored tensors are (the model plugin's JSON-able identity of them: their files and
        spans), under which a target matrix re-encoded here is kept for the engine's later starts
        (LoadContext.prepared); None: encoded at every load. fetch: with `tensors` on the meta device (their shapes
        and dtypes alone), what reads them: called only where they are needed, so a matrix kept for `key` comes
        without its stored tensors ever leaving the checkpoint."""
        self.release_dropped()
        activations, draft, encoded_on = self.activations, encode is not None, None
        kept = None   # why a matrix asked to re-encode stays as stored: a shape the encoded format does not take
        target = None if draft else self.target_encoding(role, format)
        out_rows = None   # a trunk matrix padded with zero rows to a shape FP8 takes: its own rows
        # A format stored without a 16-bit weight (int4's qweight) has no target, so no shape to read
        rows, columns = tensors["weight"].shape[:2] if target else (0, 0)
        pad = reencoding.row_padding(target, rows, columns) if target and role != HEAD_ROLE else 0
        problem = target and reencoding.encoding_problem(target, rows + pad, columns)
        made = encoded = None   # what names a target matrix re-encoded here, and the one an earlier start made
        if key is not None and target and not problem:
            made = {"stored": key, "format": format, "encoded": target, "shape": [rows, columns],
                    "code": _encoders_code()}
            encoded = self.prepared.find(PLUGIN, made)
        if fetch is not None and encoded is None:
            tensors, fetch = fetch(), None   # the stored tensors themselves: encoded, or held as stored
        if problem and role == HEAD_ROLE:
            self.head_kept = problem
        elif problem:
            self.trunk_kept = {**self.trunk_kept, role or format: problem}
        elif target:
            stored, before = format, reencoding.stored_bytes(tensors, format)
            if fetch is None:   # a stored copy on the device, dropped once the model plugin lets it go
                self.stored_copies = (*self.stored_copies, (weakref.ref(tensors["weight"]), tensors["weight"].device))
            if pad:   # zero rows up to the shape FP8 takes, encoded with the rest (matmul returns its own rows)
                out_rows = rows
            if encoded is not None:
                tensors, format = encoded[0], encoded[1]["format"]
            else:
                if pad:
                    weight = tensors["weight"]
                    tensors = {**tensors, "weight": weight.new_zeros(rows + pad, columns)}
                    tensors["weight"][:rows] = weight
                tensors, format = reencoding.reencode(tensors, format, target, self.device)
                if made is not None:   # each tensor for where the encoders left it: a scale the load reads, on the host
                    self.prepared.keep(PLUGIN, made, tensors, {"format": format}, host=[
                        name for name, value in tensors.items() if value.device.type == "cpu"])
            encoded_on = tensors["weight"].device
            if format == "nvfp4":
                # No calibrated activation scale: weight only (W4A16), its prompt rows in the `prompt` arithmetic of
                # its role, as a stored weight-only NVFP4 matrix's (nvfp4_activations, facts' nvfp4_by_role).
                activations = "bf16"
                self.nvfp4_encoded = {**self.nvfp4_encoded, role or "trunk": self.roles.get(role, self.prompt)}
            head = role == HEAD_ROLE
            fp8 = stored.startswith("fp8")
            option, by = (("fp8_nvfp4", None) if fp8 else ("head", self.head_by) if head else
                          ("trunk", self.trunk_by))
            group = (self.fp8_encoding if fp8 else self.head_encoding if head else self.trunk_encoding) or {
                "stored": stored, "encoded": format, "matrices": 0, "stored_bytes": 0, "encoded_bytes": 0,
                "chosen": f"the {option} option" if by is None else f"{option} auto in quality mode {by}"}
            group = {**group, "matrices": group["matrices"] + 1, "stored_bytes": group["stored_bytes"] + before,
                     "encoded_bytes": group["encoded_bytes"] + reencoding.stored_bytes(tensors, format)}
            if fp8:
                self.fp8_encoding = {**group, "roles": sorted({*group.get("roles", ()), role or stored})}
            elif head:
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
            stored, before = format, reencoding.stored_bytes(tensors, format)
            if encode != format.split(":")[0]:
                # A matrix whose shape the encoded format does not take stays as stored (a draft layer's 324 x 10240
                # matrix in FP8): the rest of its role re-encodes, and the facts name it (draft_encoding's kept).
                kept = (reencoding.encoding_problem(encode, *tensors["weight"].shape[:2])
                        if format in reencoding.ENCODINGS.get(encode, ()) else None)
                if kept is None:
                    tensors, format = reencoding.reencode(tensors, format, encode, self.device)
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
            group["encoded_bytes"] += reencoding.stored_bytes(tensors, format)
        prompt = self.roles.get(role, self.prompt)
        decode = self.decode_formats.get(format.split(":")[0], self.decode)
        found = device_matrices.load(tensors, format, self.device, activations, prompt,
                                     self.gemm if self.gemm in ("pinned", "pinned_cublaslt", "tile", "native", "auto") or prompt == "bf16" or
                                     format in ("bf16", "mxfp8") or
                                     (format.startswith("fp8") and self.fp8_activations == "bf16") else "provider",
                                     self.gemv, decode, self.rows, self.tile_rows, self.fp8_activations,
                                     self.mx_activations, self.fp8_block_layout, self.prompt_copy and not draft)
        found.out_rows = out_rows
        if found.copy is not None and found.prompt == "fp8":
            self.prompt_copies = {"matrices": self.prompt_copies.get("matrices", 0) + 1,
                                  "bytes": self.prompt_copies.get("bytes", 0) + found.rows * (found.columns + 4)}
        self._record(found, role, draft)
        if encoded_on is not None:
            # What the re-encoded matrix's load left in torch's cache (its warm-up) goes back to the device before a
            # next matrix is cut from those blocks.
            reencoding.release(encoded_on)
        return found

    def _record(self, found, role, draft):
        """What the facts say of a loaded matrix, read off its paths (device_matrices.Matrix)."""
        kind = found.format.split(":")[0]
        # Every matrix shape as loaded (stacked ones as the model plugin stacked them), for crit kernels sweep.
        self.shapes = self.shapes | {(found.rows, found.columns, kind)}
        self.invariant = min(self.invariant or found.invariant_rows, found.invariant_rows)
        # The formats of the target's matrices (crit-eval prices prefill by them; draft-only ones are not the target's).
        self.loaded = self.loaded | {"draft" if draft else kind}
        if not draft:
            self.levels = lowest([self.levels, found.levels])
            if kind != "bf16":
                self.paths = {**self.paths, kind: sorted({*self.paths.get(kind, ()), found.path})}
        # By the model plugin's role, or the format: the decode kernels with the activations they multiply, the prompt
        # rows' kernels, and under gemv crossover the most rows a call sends the GEMV.
        name, acts = role or kind, found.paths["decode"][-1].arithmetic.activations
        entry = self.kernels.get(name, {"kernels": [], "activations": []})
        self.kernels = {**self.kernels, name: {"kernels": sorted({*entry["kernels"], found.path}),
                                               "activations": sorted({*entry["activations"], acts})}}
        self.prompt_kernels = {**self.prompt_kernels,
                               name: sorted({*self.prompt_kernels.get(name, ()), found.prompt_kernel})}
        if found.gemv_rows:
            self.crossovers = {**self.crossovers, name: min(self.crossovers.get(name, found.gemv_rows),
                                                            found.gemv_rows)}

    def target_encoding(self, role, format="bf16"):
        """The format a target matrix of `role` stored in `format` is re-encoded to at load (fp8, nvfp4), or None to
        hold it as stored. In 16 bits: the `head` option for the output head (HEAD_ROLE), the `trunk` option for every
        other role but those trunk_keep names. In FP8 with a scale a row or a matrix: nvfp4 for the roles the
        `fp8_nvfp4` option names (all: every role but the head and trunk_keep's). Other formats stay as stored."""
        if format in reencoding.ENCODINGS["nvfp4"] and format != "bf16":
            named = role in self.fp8_nvfp4 or ("all" in self.fp8_nvfp4 and role != HEAD_ROLE and
                                               role not in self.trunk_keep)
            return "nvfp4" if named else None
        if format not in reencoding.ENCODINGS["fp8"]:
            return None
        if role == HEAD_ROLE:
            return self.head if self.head in reencoding.ENCODINGS else None
        return self.trunk if self.trunk in reencoding.ENCODINGS and role not in self.trunk_keep else None

    def held_bytes(self, format, rows, columns, stored, role=None):
        """The device bytes load() holds a target matrix of `rows` x `columns` in that is stored in `format` and takes
        `stored` bytes so, loaded with `role`: re-encoded where target_encoding says (FP8 codes and one FP32 scale a
        row, after row_padding's zero rows; the head is never padded), else as stored, as load() decides it, a shape
        the encoded format does not take included. For a model plugin's device plan, made before its matrices load.
        role None: a target matrix whose role the plan does not know, priced as one of a role trunk_keep does not
        name (the kept roles are the small matrices whose outputs pick, a few MiB of a pass)."""
        target = self.target_encoding(role, format)
        if target is None:
            return int(stored)
        pad = reencoding.row_padding(target, rows, columns) if role != HEAD_ROLE else 0
        if reencoding.encoding_problem(target, rows + pad, columns):
            return int(stored)
        if target == "nvfp4":   # two codes a byte, an E4M3 scale per 16 values, one FP32 global scale
            prompt, scales = self.roles.get(role, self.prompt), rows * columns // 16
            # and what the prompt rows read beside it: an FP8 copy, or the block scales tiled for the W4A4 GEMM
            copy = rows * (columns + 4) if self.prompt_copy and prompt == "fp8" else scales if prompt == "nvfp4" else 0
            return rows * columns // 2 + scales + 4 + copy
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
            reencoding.release(device)
        self.stored_copies = held

    shapes = frozenset()
    paths = {}
    kernels = {}
    prompt_kernels = {}
    fp8_block_layout = "plain"            # the `fp8_block_layout` option
    prompt_copy, prompt_copies = False, {}   # the `prompt_copy` option, and the FP8 copies loaded, for facts()
    mx_activations, mx_by = "bf16", None   # the `mxfp8_activations` option as create() resolved it (asked_mx)
    crossovers = {}

    def operands(self, format):
        """What the target's matrices of a stored format multiply under the options, {phase: Arithmetic}
        (device_matrices.operands, which each matrix's paths multiply); the decode rows' operands in prompt rows too
        where those have the decode rows' bits (exact)."""
        activations = {"fp8": self.fp8_activations, "mxfp8": self.mx_activations, "nvfp4": self.nvfp4_activations()}
        return device_matrices.operands(format, activations.get(format, "bf16"),
                                        self.decode_formats.get(format, self.decode), self.prompt, self.exact())

    def arithmetic(self, format):
        """A format's prompt rows' arithmetic class, for a model plugin to declare per group: the weights' values
        (exact: the stored values, or what the prompt GEMM multiplies them as), the activations' (bf16: 16-bit, as
        given; fp8: each row in E4M3 by its own scale; nvfp4: E2M1 blocks of 16 under the input scale) and the sums'
        (fp32, or fp16 for fp16_acc)."""
        rows = self.operands(format)["prompt"]
        return {"weights": rows.weights, "activations": rows.activations, "sums": rows.sums}

    def decode_arithmetic(self, format):
        """The activations a format's decode rows multiply: bf16 for weight-only matrices and with decode_activations
        bf16 (decode_formats' for the formats it names), else the prompt rows' quantization (fp8 rows, nvfp4
        blocks)."""
        return self.operands(format)["decode"].activations

    def exact(self):
        """Whether every target matrix loaded so far gives a prompt row the bits of the same row decoded (prompt_gemm
        tile: the decode tile's operands and order), so a scored token's log-probability is the served one's."""
        return self.levels["prompt"] is not None and keeps("prompt", self.levels["prompt"], "exact")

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
        False, decode rows, at most call_rows(matrix) a call. prologue, epilogue: a fused hook (projections:fused,
        crit_plugins.fused) where fuses() says the call takes it."""
        if not prompt:
            from crit_plugins.device import DECODE_ROWS, decode_call
            decode_call(x.shape[0], max(DECODE_ROWS, matrix.invariant_rows), "quantized-projections")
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

    def call_rows(self, matrix):
        """The most rows a decode call of the matrix takes, each row's bits those of the row alone (projections:call-rows):
        what its kernel computes in one launch (64 on mma-rows' tile, 16 on the GEMVs, 8 on the Triton one; the option
        decode_rows at most), or under gemv crossover the rows that stay on the GEMV."""
        return matrix.call_rows

    def weights(self, matrix):
        """The tensors a decode product of the matrix reads from end to end (projections:weights): its codes or values,
        and with block scales those (device_matrices.weights)."""
        return device_matrices.weights(matrix)

    def fuses(self, matrix, hook, rows, prompt):
        """Whether a matmul of `rows` rows in that phase takes the fused hook `hook` (crit_plugins.fused.HOOKS: NAME
        or (NAME, *shape)) in its own launch, with the bits of the separate calls (projections:fused): decode rows on
        mma-rows' tiles and FP8 ones on decode-gemv's dot GEMV, unless the option fusion is off."""
        return getattr(self, "fusion", True) and device_matrices.fuses(matrix, hook, rows, prompt)

    def activation_form(self, matrix, rows, prompt):
        """The form a matmul of `rows` rows in that phase reads its rows in where they carry it
        (crit_plugins.quantized: written by the kernel that made the rows, so the call launches no quantizing
        pre-pass), or None (device_matrices.activation_form). The product's bits are the same either way."""
        return device_matrices.activation_form(matrix, rows, prompt)

    def prepass(self, matrix, rows, prompt):
        """Whether a matmul of `rows` rows in that phase that carry nothing quantizes them in a launch of its own
        (crit_plugins.quantized; device_matrices.prepass): what a neighbour's launch can save it by handing them over
        quantized. False where it reads the rows as they are or quantizes them inside the product's launch."""
        return device_matrices.prepass(matrix, rows, prompt)

    def exactness(self):
        """The level the target's rows keep (crit_plugins.exactness; Core's facts carry it and its loader compares it
        with the level the configuration asks): the lowest of the loaded matrices', each read off what its paths
        multiply and in what order (crit_plugins.arithmetic.levels). None for both phases before a matrix is loaded."""
        return dict(self.levels)

    def round_problems(self):
        """Why this plugin's matmul cannot run inside a captured round, [] when it can (rounds:projections): every
        decode and prompt path is device work on buffers sized at load, without host synchronization. The Triton
        kernels (the Triton GEMV, the decoders, the fixed-tile GEMM) compile on their first call for a shape: a round
        runs once eagerly before it is captured, and a first call inside a capture raises with that reason."""
        return []

    def facts(self):
        """The engine facts of the matrices loaded so far (docs/PLUGINS.md):

        - row_invariance, off the matrices' paths (crit_plugins.arithmetic): calls of up to `rows` rows keep each row's
          bits, the fewest any loaded matrix keeps, so a padded prompt bucket of so many gives the unpadded chunk's;
          prompt_rows, whether a prompt row keeps them at every length, chunk and bucket; prompt_exact, whether it has
          those of the row decoded.
        - prompt_activations, by quantized format, as crit-eval prices prefill by them: stored (the format's own, W4A4
          or W8A8), pair (each row as the sum of two of the format's own) or what the option names; nvfp4_by_role where NVFP4 matrices' roles differ. chosen: what an option
          left to choose became, and by what. prompt_arithmetic: what the prompt rows are multiplied as.
        - prompt_kernels, by role (else format): the kernels of the prompt rows. The native GEMMs (fp8-block-rows
          gemm-native, int-block-experts gemm-native) with prompt_gemm native, one pinned configuration a matrix shape
          with pinned, else mma-rows' prompt-tile, pinned-gemm, fixed-tile-gemm, provider or torch.
        - decode_activations, by quantized format: decode_formats' for the formats it names, else
          decode_activations'. decode_paths: mma, mma_fp4, mma_fp8 (gemv_ before them where a GEMV takes the short
          calls), dot, gemv, triton, cublaslt (one row a call) or torch. decode_crossover, by role: the most rows a
          call sends through that GEMV. decode_kernels, by role (else format): the kernels and their activations.
        - what was re-encoded at load, with the stored and encoded format, matrices and bytes: draft_encoding (by
          draft-only role), head_encoding (with what chose it), trunk_encoding and fp8_encoding (stored FP8 matrices
          to NVFP4, option fp8_nvfp4), both with the roles; head_kept, why an
          FP8 head stayed as stored, and trunk_kept, the roles left as stored for their shape. nvfp4_weight_only: the
          roles of the target NVFP4 matrices the checkpoint stores weight only.
        - prompt_copies: the FP8 copies the prompt rows of weight-only NVFP4 matrices multiply (prompt_copy), and
          their bytes.
        - matrices: their shapes and formats. fusion: whether the hooks of the row kernels are offered, and which."""
        self.release_dropped()
        chosen = {}   # what an option left to choose became, and by what
        if "mxfp8" in self.loaded and self.mx_by is not None:
            chosen["mxfp8_activations"] = f"mxfp8_activations auto by {self.mx_by}"
        arithmetic = {f: self.arithmetic(f) for f in sorted(self.loaded - {"draft"})}
        # a format's prompt activations as a configuration asks them: stored (the format's own), or 16-bit ones, by
        # the name of a weight-only NVFP4 matrix's prompt arithmetic
        names = {"fp16": "fp16_acc", **dict.fromkeys(device_matrices.PAIRS.values(), "pair")}
        prompt = {f: "stored" if how["activations"] == f else names.get(how["activations"], how["activations"])
                  for f, how in arithmetic.items() if f != "bf16"}
        decode = {f: self.decode_arithmetic(f) for f in prompt}
        named = lambda arithmetic: "stored" if arithmetic == "nvfp4" else arithmetic
        if "nvfp4" in prompt:
            exact, by_role = self.exact(), {}
            if self.nvfp4_activations() != "nvfp4":
                by_role = {} if exact else {role: named(prompt) for role, prompt in self.roles.items()}
            elif self.nvfp4_encoded:   # stored W4A4 beside re-encoded weight-only matrices
                # (a role stored in FP8 whose prompt rows multiply FP8 activations serves those the checkpoint stores)
                served = dict.fromkeys((self.fp8_encoding or {}).get("roles", ()), "fp8")
                by_role = {role: "bf16" if exact else named(prompt) for role, prompt in self.nvfp4_encoded.items()
                           if exact or served.get(role) != prompt}
            if set(by_role.values()) - {prompt["nvfp4"]}:   # a role apart from the format's own (all alike: not named)
                prompt["nvfp4_by_role"] = by_role
        draft = {role: dict(group) for role, group in self.encodings.items()}
        return {"row_invariance": row_invariance(self.invariant or device_matrices.GEMV_ROWS, self.levels["prompt"]),
                **({"prompt_activations": prompt} if prompt else {}),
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
                **({"fp8_encoding": dict(self.fp8_encoding)} if self.fp8_encoding else {}),
                **({"trunk_kept": dict(self.trunk_kept)} if self.trunk_kept else {}),
                **({"prompt_copies": dict(self.prompt_copies)} if self.prompt_copies else {}),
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
    NVFP4 (`asked`): auto takes an arithmetic asked (fp8, fp16_acc, bf16), else bf16 (stored activations are those of
    the matrices that carry an input scale; prompt nvfp4 has the others serve them too). Returns the arithmetic."""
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
    W4A4 on the FP4 MMA where it is, else the BF16 tile); row-exact: the pinned GEMMs, one configuration a matrix shape;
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
    found.prepared = getattr(context, "prepared", None) or Prepared()   # where re-encoded target matrices are kept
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
    found.fp8_nvfp4 = role_names(options["fp8_nvfp4"])
    found.gemv = gemv
    found.fusion = options["fusion"] == "auto"
    found.decode = options["decode_activations"]
    found.decode_formats = decode_formats(options["decode_formats"])
    found.rows = options["decode_rows"]
    found.tile_rows = options["tile_rows"] if options["tile_rows"] == "auto" else int(options["tile_rows"])
    found.fp8_activations = options["fp8_activations"]
    found.fp8_block_layout = options["fp8_block_layout"]
    found.prompt_copy = options["prompt_copy"]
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
# The output head and the token embeddings by the last part of their stored matrices' names.
HEADS_NAMED, TABLES_NAMED = ("lm_head", "output"), ("embed_tokens", "token_embd")


def resolve(context, options, dry):
    """Prices of the engine before any matrix loads (crit_plugins.assemble.PRICES, the EngineSpec's resolved values
    crit Eval sizes an engine by): every target matrix stored as plain floats (two dimensions, not a routed expert, a
    lookup table or a multimodal tower's) at its stored bytes (stored_matrix_bytes) and at the bytes load() holds it
    in (held_matrix_bytes: 16 bits a value, or held_bytes under the head and trunk options the quality mode resolves,
    the head by its role, every other matrix as a role the plan does not know, as the models core's plan prices it
    before its blocks load). Quantized matrices are held as stored and priced in neither. A checkpoint with no head
    tensor ties its head to the token embeddings, and a model plugin loads that table through the slot as the head, a
    matrix beside the table (the models core does): its held bytes count, its stored bytes do not (the table stays a
    lookup table)."""
    from crit_core.model import open_model, schemes
    from crit_plugins.kernels import activation, exactness_setting, quality_mode
    pricer = DeviceMatrices()
    pricer.head, _ = asked_head(options["head"], quality_mode(), exactness_setting(), activation("nvfp4"))
    pricer.trunk, _ = asked_trunk(options["trunk"], quality_mode(), exactness_setting())
    pricer.trunk_keep = role_names(options["trunk_keep"])
    pricer.fp8_nvfp4 = role_names(options.get("fp8_nvfp4", ""))
    pricer.prompt = asked_prompt(options.get("prompt", "auto"), activation("nvfp4"))
    pricer.roles, pricer.prompt_copy = prompt_roles(options.get("prompt_roles", "")), options.get("prompt_copy", False)
    source = open_model(context.model)
    tensors = source.tensors

    def matrices(keep):   # the stored matrices of two dimensions under the tensors `keep` takes by name
        kept = {name: tensor for name, tensor in tensors.items() if keep(name)}
        return [m for m in schemes.matrices(kept, source.quantization).values() if m.shape and len(m.shape) == 2]

    def held_as(matrix, role):
        rows, columns = matrix.shape
        return pricer.held_bytes("bf16", rows, columns, 2 * rows * columns, role)
    target = matrices(lambda name: not any(part in name for part in NOT_TARGET))
    heads = {matrix.base for matrix in target if matrix.base.rpartition(".")[2] in HEADS_NAMED}
    dense = [matrix for matrix in target if matrix.format == "bf16"]
    stored = sum(tensors[matrix.codes].nbytes for matrix in dense)
    held = sum(held_as(matrix, HEAD_ROLE if matrix.base in heads else None) for matrix in dense)
    if not heads:   # a tied head: the embeddings loaded as the head
        tables = matrices(lambda name: name.rpartition(".")[0].rpartition(".")[2] in TABLES_NAMED)
        held += max((held_as(table, HEAD_ROLE) for table in tables if table.format == "bf16"), default=0)
    encoded = {pricer.head, pricer.trunk} & {"fp8", "nvfp4"} if held != stored else set()
    encoded |= {"nvfp4"} if pricer.fp8_nvfp4 else set()
    refused = tile_activation_problems(options, {(matrix.format or "").split(":")[0] for matrix in target}, encoded)
    if refused:
        raise ValueError("quantized-projections: " + "; ".join(refused))
    return {"stored_matrix_bytes": stored, "held_matrix_bytes": held}


# The manifest's defaults of the options tile_activation_problems reads (a resolve() may be given fewer).
ACTIVATION_DEFAULTS = {"prompt_gemm": "auto", "gemv": "auto", "decode_activations": "prompt", "decode_formats": "",
                       "fp8_activations": "fp8", "activations": "nvfp4", "mxfp8_activations": "auto"}


def tile_activation_problems(options, stored, encoded=()):
    """Why the engine would not serve the prompt activations its configuration asks, known before a load: with the
    prompt tile (prompt_gemm tile, or its auto where exact prompt rows are asked: asked_gemm) every prompt row has the
    bits of the row decoded, so a stored format's prompt rows multiply what its decode rows do, 16-bit activations
    where decode_activations (or decode_formats for the format) or the format's own activation option says bf16. A
    format the plan asks "stored" of then fails the loader's check (crit_core.engine.activation_problems) after a
    whole build: a candidate asking exact prompt rows of an FP8 checkpoint with decode_activations bf16 did.
    stored: the formats the checkpoint stores target matrices in; encoded: the formats head or trunk re-encode 16-bit
    matrices to (an NVFP4 one weight only, its rows 16-bit)."""
    from crit_plugins.kernels import activation, asks
    options = {**ACTIVATION_DEFAULTS, **options}
    gemm, _, level = asked_gemm(options["prompt_gemm"], options["gemv"], asks("prompt"))
    if gemm != "tile":
        return []
    by = f"prompt_gemm tile ({'auto for the ' + level + ' prompt rows the configuration asks' if level else 'set'})"
    decode, named = options["decode_activations"], decode_formats(options["decode_formats"])
    own = {"fp8": "fp8_activations", "nvfp4": "activations", "mxfp8": "mxfp8_activations"}
    problems = []
    for format in sorted(own.keys() & (set(stored) | set(encoded))):
        if activation(format) != "stored":
            continue
        multiplied = "16-bit activations"
        if format == "nvfp4" and format not in stored:
            why = "re-encoded at load (head or trunk nvfp4), its matrices carry no activation scale: weight only"
        elif options[own[format]] == device_matrices.PAIRS.get(format, ""):
            why, multiplied = f"the {own[format]} option says so", "pairs of quantized rows"
        elif options[own[format]] == "bf16":
            why = f"the {own[format]} option keeps them weight only"
        elif named.get(format, decode) == "bf16":
            why = (f"decode_formats names {format}=bf16" if format in named
                   else "decode_activations bf16 has its decode rows multiply 16-bit activations")
        else:
            continue
        problems.append(f"the configuration asks the {format} matrices' prompt rows to multiply {format} "
                        f"activations (prompt_activations stored), and with {by} they multiply what their decode "
                        f"rows do, {multiplied}: {why}. Set decode_activations (or decode_formats) to prompt, "
                        f"ask what they multiply of {format} in the plan (bf16, pair), or set prompt_gemm to a GEMM that keeps the level asked")
    return problems


def memory(context, options):
    """The device bytes the plugin's shared buffers take at most (device_matrices.buffers: a prompt GEMM's decode
    workspace, mma-rows' activations, the partial sums and counters of the dot GEMV and the prompt tile, the pinned
    GEMMs' cuBLASLt workspace; each made when a matrix first uses it), and a branch lane's counters (projections:lanes),
    on a CUDA device. Matrices are the
    model's tensors and go through its plan."""
    device = getattr(context, "device", None)
    if device is None or not str(device).startswith("cuda"):
        return {}
    return {"device": device_matrices.BUFFER_BYTES + device_matrices.LANE_BYTES}


def decode_formats(text):
    """'format=activations,...' (decode_formats) as {format: activations}: fp8 or nvfp4, each prompt or bf16. MXFP8
    decode rows follow decode_activations; BF16 and weight-only ones multiply 16-bit activations whatever it says."""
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
