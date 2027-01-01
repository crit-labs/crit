"""The attention slot's device form over attention-state's KV pool (pages.py), which the library's attention plugins
share: each token attends its sequence's positions up to its own, read where the pool keeps them.

Arithmetic comes from crit's paged-kv-attention kernels (crit_plugins.kernels: built on this GPU with the engine's
tuned knobs or the defaults), then from torch where they do not load; FlashInfer serves nothing unless the plugins'
option flashinfer is "auto" (a yardstick to compare with: its paged prefill for eager prompt rows of 16-bit and FP8
pages, and with decode "flashinfer" a step's window rows). A row's phase is the batch's (StepBatch.prompt_row), never
its length: a decode row (a decode token, a verify window) is a window row, a prompt chunk however short a prompt
row (its rows keep the bits of the same rows in a longer chunk):

- prompt rows: with prompt_reader "decode", as window rows of up to 64 columns through crit's split-KV reader, each
  program folding its partitions as the merge does (fused, no partials): a prompt token's bits are those of the same
  position decoded or in a round; else crit's prompt reader over every page kind (16-bit, FP8, fp8:row, INT8; int8_qk:
  INT8 queries on integer tensor cores), one row a launch, with log-sum-exps where asked; FlashInfer's paged prefill
  over 16-bit and FP8 pages only with option flashinfer "auto" (planned once per step, no KV split, rows planned in
  groups of one query-tile class); else the row's KV gathered and torch's scaled dot product attention;
- window rows: crit's split-KV reader, in a step (decode "split", the default) as in a captured round (a
  RoundBatch) and in a pool with step buffers, which reads every page type with no host work, its partitions walking
  each row's own length, its partials packed by the rows' tokens; else a capture-safe torch fallback over the same
  page tables. So a row a step decodes (plain decoding, log-probabilities, a replay) has the bits of the same row in a
  round. decode "flashinfer": a step's window rows through FlashInfer's decode and prefill over 16-bit and FP8 pages
  instead (another reduction than a round's: for engines that decode in steps only);
- tree masks (`parents`), block-sparse lists (`blocks`) and log-sum-exp outputs (`lse`): the split-KV reader, else
  torch's masked softmax over the gathered rows;
- reader "flash" (the plugins' option): every launch above that goes to crit's split-KV reader (block lists aside)
  takes the kernel's flash structures instead (contiguous splits of one chunk per pool, one tile shape per pool: one
  reduction for decode rows, windows, rounds and fused prompt pieces), and crit's prompt reader is the flash prompt
  chunk (not row-invariant: its splits follow the chunk's length); reader "cuda": the same launches through the
  kernel's CUDA flash tile instead (cuda-window, cuda-fused, cuda-prefill: queries in shared memory, 16 rows a warp,
  each warp's softmax in registers; one chunk and block per pool, its own reduction).

Every split-KV launch over a pool takes one partition count and one piece size per pool (block-sparse lists
PIECE_PARTITIONS in every launch: prompt pieces, steps and rounds), and the kernel's tile for its columns (tiles every
GPU multiplies with mma.sync, one summation order whatever the tile): so a column's bits are the same in a step and in
a round, alone and in a verify window, on every GPU, and a block-sparse row's the same as a prompt's. The torch fallbacks are the plain arithmetic the kernels are tested against (FP32 masked softmax), and serve
correctly where crit's kernel is not there; in a capture the fallback reads every position its
page tables hold (its cost follows the pool's capacity), in an eager step only the positions its rows reach.

What the device form allocates it allocates when it is made, as memory() declares it (device_memory): the split-KV
reader's partials where crit's kernel loads, and where FlashInfer serves its scheduling workspace and its wrappers
(each with FlashInfer's own int workspace and as much pinned host memory). Nothing it plans or copies from the host
runs under a capture: a capture reaching a FlashInfer plan or a host row's metadata is an error.

SPLIT_TOKENS, CHUNK, PIECE_TOKENS, PIECE_ROWS and PIECE_PARTITIONS are defaults measured on one sm_120 GPU (an RTX
5090), as the kernel's own partitions, piece and tiles are where the engine has not tuned it (crit kernels sweep).
"""
from crit_plugins.arithmetic import ALONE, CALL, kept
from crit_plugins.device import capturing
from crit_plugins.memory import lasting
import itertools
import math
import sys

from . import low_precision
from . import pages as kv_pages

SPLIT_TOKENS = 1024     # positions per KV split of FlashInfer's decode, whatever the batch
CHUNK = 1024            # positions per pass of the torch fallback over page tables
PIECE_TOKENS = 64       # block-sparse prompt rows: tokens per launch row,
PIECE_ROWS = 8          # launch rows per launch,
PIECE_PARTITIONS = 4    # and KV partitions (each token is a program of its own), for every block-sparse launch
# FlashInfer 0.7.3's wrappers: each allocates an int workspace of this many bytes on the device, and as many pinned on
# the host, when it is made, and a prefill wrapper a KV-length buffer too. Its prefill picks one of these query tiles
# per plan; one prefill wrapper serves each.
FLASHINFER_INT_BYTES = 8 << 20
FLASHINFER_PREFILL_BYTES = 32768 * 4
PREFILL_TILES = (16, 64, 128)


def engine_device(context):
    """The device the engine runs on: the load context's, or CUDA when torch has it (a plugin's own tests)."""
    device = getattr(context, "device", None)
    if device is None:
        try:
            import torch
        except ImportError:
            return "cpu"
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def device_memory(device, mode, kernels_loaded, kernels_mib, flashinfer, flashinfer_mib, decode,
                  prompt_reader="prefill"):
    """(device bytes, host bytes) the device form allocates when it is made: where FlashInfer serves (mode auto,
    option flashinfer auto, FlashInfer installed) its scheduling workspace (flashinfer_mib) and its wrappers (one per
    prefill tile class, and a decode wrapper with decode "flashinfer"), each FLASHINFER_INT_BYTES on the device and
    on the host (pinned), a prefill wrapper FLASHINFER_PREFILL_BYTES more on the device; none with prompt_reader
    "decode" (every row the split-KV reader's). A plugin's memory() declares them. The split-KV reader's partials
    are none of it: each launch takes them from the engine's scratch (kernels_mib at most)."""
    if mode == "torch" or not str(device).startswith("cuda"):
        return 0, 0
    found = host = 0
    if _flashinfer_serves(mode, flashinfer) and prompt_reader != "decode":
        wrappers = len(PREFILL_TILES) + (decode == "flashinfer")
        found += (int(flashinfer_mib) << 20) + wrappers * FLASHINFER_INT_BYTES
        found += len(PREFILL_TILES) * FLASHINFER_PREFILL_BYTES
        host += wrappers * FLASHINFER_INT_BYTES
    return found, host


def _flashinfer_serves(mode, flashinfer):
    return mode != "torch" and flashinfer == "auto" and _flashinfer_installed()


def asked_prompt_reader(prompt_reader, reader="split", flashinfer="off", kernels_loaded=True, int8_qk=False):
    """The plugins' prompt_reader option as the device form takes it, prefill or decode. auto follows the level the
    engine asks of its prompt rows (crit_plugins.kernels.asks, the configuration's exactness) with the fastest
    reader that keeps it: repeatable, or nothing asked, the prompt reader (prefill); row-exact, the prompt reader
    where it is crit's own of reader split (a token's bits follow its own positions, whatever the chunk) and the
    decode's reduction where the prompt reader would be a flash prompt chunk, FlashInfer's or torch's (their sums
    follow the chunk); exact (and declared, which no reader keeps: the loader then says so), the decode's reduction, a
    prompt row the bits of the same token decoded. In torch (no kernel loaded) decode rows asked above repeatable take
    the decode's reduction too: beside a prompt reader torch reads a window's tokens in one product (exactness()). An
    option set to prefill or decode is that reader."""
    if prompt_reader != "auto":
        return prompt_reader
    from crit_plugins.kernels import asks
    asked, rows = asks("prompt"), "prompt"
    if asked in (None, "repeatable"):
        asked, rows = asks("decode"), "decode"
        if kernels_loaded or asked in (None, "repeatable"):
            return "prefill"
    elif asked == "row-exact" and reader in ("split", "auto") and flashinfer == "off" and kernels_loaded:
        return "prefill"
    if int8_qk:
        raise ValueError(f"prompt_reader decode (auto, for the {asked} {rows} rows the configuration's exactness "
                         "asks) reads prompt rows as decode rows, and int8_qk is the prompt reader's (INT8 query-key "
                         f"products): turn int8_qk off or ask repeatable {rows} rows")
    return "decode"


def plugin_prompt_reader(options, kernels_loaded, device):
    """asked_prompt_reader for a plugin's options, on the engine's `device`: crit's kernel reads pages on a GPU alone,
    so an engine on the CPU reads them in torch also where the kernel builds."""
    return asked_prompt_reader(options["prompt_reader"], options.get("reader", "split"), options["flashinfer"],
                               kernels_loaded and str(device).startswith("cuda"), options.get("int8_qk", False))


class Windows:
    """Window rows of one launch, as device tensors: each row's table row (`rows`, into `tables`), first token
    (`starts`), column count (`counts`, None: `columns` each) and column 0's position (`firsts`); `columns` the widest
    row. With `offsets` (each row's first partial row, its tokens packed after the rows before it) the partials follow
    the tokens: `bounds` (host) holds the most partial rows each row takes and `total` (host) the most all of them take
    (a capture's rows may take any count up to the window, and no more than the step's tokens together)."""

    def __init__(self, tables, rows, starts, counts, firsts, columns, offsets=None, bounds=None, total=None):
        self.tables, self.rows, self.starts, self.counts, self.firsts = tables, rows, starts, counts, firsts
        self.columns, self.offsets, self.bounds, self.total = int(columns), offsets, bounds, total

    def launches(self, capacity):
        """[(rows, partial rows)]: the rows of each launch (a slice: consecutive rows) whose partials fit `capacity`
        partial rows (None: any), and the partial rows it takes (None without offsets: rows x columns). The capacity
        bounds how many rows share a launch: a row whose partials alone exceed it (a verify window at a long context)
        is a launch of its own and takes what it needs."""
        count = int(self.starts.shape[0])
        if self.offsets is None:
            step = count if capacity is None else max(1, capacity // self.columns)
            return [(slice(a, min(count, a + step)), None) for a in range(0, count, step)]
        found, first, used = [], 0, 0
        for r, bound in enumerate(self.bounds):
            if capacity is not None and r > first and min(used + bound, self.total) > capacity:
                found.append((slice(first, r), min(used, self.total)))
                first, used = r, 0
            used += bound
        found.append((slice(first, count), min(used, self.total)))
        return found


_OWNERS = itertools.count(1)
_POOLS = itertools.count(1)


def pool_identity(pool):
    """A number of the pool's own that no other pool of the process ever has: what a step's cached metadata and the
    warmed launches are keyed by. pool_identity(pool) is not one: a new pool Python allocates at a freed pool's address has the
    old one's id, and with the same step count it would read the old pool's metadata."""
    found = pool.__dict__.get("_crit_identity")
    if found is None:
        found = pool._crit_identity = next(_POOLS)
    return found


class OwnedKernels:
    """A kernel module (crit's paged-kv-attention, latent-attention) for one DeviceAttention or KV cache: every call of
    a module function runs inside the module's owner() of this reader, so its partials, its fused launches' ring and
    sync words, its prompt chunks' state, its dummies and its ragged plans are never another reader's (two engines of a
    process may launch and replay their graphs side by side) and go with the reader's close (release()). Constants and
    classes are the module's."""

    def __init__(self, kernels):
        self._kernels, self._key = kernels, ("attention-state", next(_OWNERS))

    def __getattr__(self, name):
        found = getattr(self._kernels, name)
        if not callable(found) or isinstance(found, type) or name in ("owner", "release"):
            return found
        kernels, key = self._kernels, self._key

        def owned(*args, **kwargs):
            with kernels.owner(key, lasting):
                return found(*args, **kwargs)
        return owned

    def release(self):
        self._kernels.release(self._key)


def check_prompt_precision(precision, prompt_reader="prefill"):
    """ValueError unless `precision` is one of low_precision.PRECISIONS that the engine may take: a low one only in
    quality mode speed (crit_plugins.kernels.quality_mode(): preserve, or no mode stated, measures each precision
    change first, and nothing picks one by itself) and never with prompt_reader decode (whose prompt rows are decode
    rows, exact)."""
    if precision not in low_precision.PRECISIONS:
        raise ValueError(f"prompt_precision is one of {', '.join(low_precision.PRECISIONS)}, not {precision!r}")
    if precision == "16-bit":
        return
    from crit_plugins.kernels import quality_mode
    if quality_mode() != "speed":
        raise ValueError(f"prompt_precision {precision} is quality mode speed's (its prompt rows' attention drifts "
                         "from the 16-bit one's): state quality speed, or keep prompt_precision 16-bit")
    if prompt_reader == "decode":
        raise ValueError(f"prompt_precision {precision} is a prompt chunk's: prompt_reader decode reads prompt rows as "
                         "decode rows (exact); keep prompt_precision 16-bit or ask repeatable or row-exact prompt rows")


class DeviceAttention:
    _sinks = None   # forward()'s sinks, sliding window and distance bias for the call it is in
    _sliding = 0
    _bias = None
    _gate = None    # forward()'s output gate where a round's launch takes it (epilogue=), None once it took it

    def __init__(self, kernels=None, mode="auto", int8_qk=False, decode="split", partitions=0, piece=0, device=None,
                 kernels_mib=128, flashinfer="off", flashinfer_mib=128, prompt_reader="prefill", reader="split",
                 latent=None, scratch=None, sparse_partitions=0, fusion="auto",
                 prompt_precision="16-bit"):
        """decode: what reads a step's window rows: "split" (the split-KV reader, as captured rounds read them: a
        decode row's bits the same in a step and in a round) or "flashinfer" (FlashInfer's decode and prefill over
        16-bit and FP8 pages where it serves, another reduction than a round's). prompt_reader: "prefill" (prompt rows
        through a prompt reader, FlashInfer's or crit's: fastest, another reduction than decode rows') or
        "decode" (prompt rows in the decode's reduction: a scored token's bits are the same token's served; window rows
        through the split-KV reader too, no FlashInfer). reader: which of crit's kernel structures read the pages:
        "split" (the split-KV launch, piece i of a row's positions to partition i mod P, and crit's prompt reader) or
        "flash" (the flash structures: a row's positions in contiguous splits of one chunk per pool, its columns times
        a KV head's query heads packed into tensor-core tiles, and the flash prompt chunk; partitions and piece do not
        apply; block lists stay on the split launch) or "cuda" (the same through the CUDA flash tile: cuda-window,
        cuda-fused and cuda-prefill, one chunk and block per pool, cuda_chunk(); int8_qk prompt chunks stay on the
        Triton flash prompt chunk). latent: a callable giving crit's latent-attention module (built on first use), or
        None: latent attention (forward's latent) in torch. kernels_mib: the most partials a launch of the split-KV
        reader takes from `scratch`, the engine's (crit_plugins.memory's Scratch; one of the form's own without).
        fusion: "auto", forward takes the output gate's epilogue where fuses() says so (attention:fused); "off", never
        (the model launches the norms' sigmoid_mul apart: the same bits, an ablation).
        prompt_precision: "16-bit" (the default: the prompt readers above) or a low-precision prompt chunk of
        low_precision.FORMS ("int8", "int8-fp8", "fp4-fp8": paged-kv-attention's low-prefill; "fp8-fp8" and "fp8x1-fp8": its
        cuda-low-prefill, the codes of FP8 pages multiplied as they are; quality mode speed only)
        for each pool and call it serves (_low_form: the kernel's feature check, no sliding window or distance bias),
        the 16-bit prompt reader for the others."""
        if fusion not in ("auto", "off"):
            raise ValueError(f"fusion is auto or off, not {fusion!r}")
        self.fusion = fusion
        if decode not in ("split", "flashinfer"):
            raise ValueError(f"decode is split or flashinfer, not {decode!r}")
        if prompt_reader not in ("prefill", "decode"):
            raise ValueError(f"prompt_reader is prefill or decode, not {prompt_reader!r}")
        if reader not in ("split", "flash", "cuda", "auto"):
            raise ValueError(f"reader is split, flash, cuda or auto, not {reader!r}")
        if prompt_reader == "decode" and int8_qk:
            raise ValueError("int8_qk is the prompt reader's (INT8 query-key products): prompt_reader decode reads "
                             "prompt rows as decode rows")
        check_prompt_precision(prompt_precision, prompt_reader)
        self.prompt_precision = prompt_precision
        self._lows = {}                 # (head width, value width, query dtype, page kind, device) -> low form or why
        # crit's paged-kv-attention module (launching in this reader's own workspaces where the build has owners), or
        # None
        self.kernels = OwnedKernels(kernels) if hasattr(kernels, "owner") else kernels
        self._latent_loader, self._latent_kernels = latent, False
        # flash: False (reader split), True (the Triton flash structures) or "cuda" (the CUDA flash tile), as the
        # kernel's attend and prefill take it; "auto" (reader auto): "cuda" for each pool the CUDA tile takes, False
        # for the others (_flash_of).
        self.prompt_reader = prompt_reader
        self.flash = {"split": False, "flash": True, "cuda": "cuda", "auto": "auto"}[reader]
        self._readers = {}
        if prompt_reader == "decode":
            decode, flashinfer = "split", "off"
        self.mode, self.int8_qk, self.decode = mode, int8_qk, decode
        self.partitions, self.piece, self.device = int(partitions), int(piece), device
        # KV partitions of the block-sparse launches of decode and verify rows (prompt rows keep PIECE_PARTITIONS:
        # their launches hold hundreds of tokens, which fill the GPU at 4 and slow down at more): 0 takes
        # PIECE_PARTITIONS, a decoded row then keeping the bits of the same row in a prompt
        self.sparse_partitions = int(sparse_partitions) or PIECE_PARTITIONS
        if not 1 <= self.sparse_partitions <= 64:
            raise ValueError(f"sparse_partitions is 1 to 64 (0: {PIECE_PARTITIONS}), not {sparse_partitions}")
        if self.piece and not (_power_of_two(self.piece) and 16 <= self.piece <= 128):
            raise ValueError(f"a piece is a power of two of 16 to 128 positions (0: the kernel's own), not {piece}")
        self._steps = {}                # what a step plans at its first layer, by kind: kind -> (key, plan)
        self._parts, self._prompt_rows, self._widths, self._warmed = {}, {}, {}, set()
        self._prompt_kernels = {}       # (head width, value width, query dtype, page kind, device) -> CUDA prompt chunk
        self._decode_buffer = None      # nvfp4 prompt chunks' decoded rows (the kernel's DecodeBuffer), one an attention
        # The split-KV reader's partials are scratch: a launch writes and merges them and nothing reads them after.
        # Each launch takes what its rows need, partial_bytes at most, so a launch reads as many rows as those hold.
        self.partial_bytes, self.scratch, self._own_scratch = 0, scratch, False
        # Everything allocated now, as memory() declares it (device_memory): FlashInfer's scheduling workspace and
        # wrappers.
        self.flashinfer_workspace = None
        self._wrappers = {}
        if mode != "torch" and device is not None and str(device).startswith("cuda"):
            torch = _torch()
            if kernels is not None and kernels_mib:
                self.partial_bytes = int(kernels_mib) << 20
                if scratch is None:
                    from crit_plugins.memory import of as memory_of
                    self.scratch, self._own_scratch = memory_of(device).scratch("attention-state"), True
            if _flashinfer_serves(mode, flashinfer):
                import flashinfer as fi
                self.flashinfer_workspace = torch.empty(int(flashinfer_mib) << 20, dtype=torch.uint8, device=device)
                # One wrapper per kind (decode, each prefill tile class), planned again each step: they share the
                # scheduling workspace (they run one after another on one stream), each keeps its own int workspace.
                if decode == "flashinfer":
                    self._wrappers[True] = fi.BatchDecodeWithPagedKVCacheWrapper(self.flashinfer_workspace, "NHD",
                                                                                 use_tensor_cores=True)
                for tile in PREFILL_TILES:
                    self._wrappers[tile] = fi.BatchPrefillWithPagedKVCacheWrapper(self.flashinfer_workspace, "NHD")

    def facts(self):
        """The engine facts of the split-KV reader on its GPU (where crit's kernel loads): the tile of a window
        past 32 query rows. On GPUs whose tensor cores take four warps over 64 rows as warpgroup MMA (sm_90's wgmma,
        sm_100's and sm_110's tcgen05), another summation order than the decode tiles' mma.sync, such windows are read in
        32-row two-warp tiles, each reading the row's pages again: wide windows keep that cost there, so a column's bits
        stay the decode's."""
        if self.prompt_reader == "decode":
            found = {"prompt_reads": "in the decode's reduction (prompt_reader decode): a step's prompt rows and a "
                                     "captured chunk as window rows of up to 64 columns through the split-KV reader with "
                                     "the pool's partitions and piece, each program folding its partitions as the merge "
                                     "does (its torch fallback over the page tables the same way): a scored token's "
                                     "bits equal the same token's served (served == scored), over every page type; a "
                                     "prompt chunk's own fresh keys and values aside (attention-state's fresh_mib)",
                     "served_vs_scored": "exact"}
        else:
            found = {"prompt_reads": "through a prompt reader (prompt_reader prefill): FlashInfer's prefill or "
                                     "crit's, another reduction than decode rows' (FP32 row sums in one pass over the "
                                     "positions, where the split-KV reader sums on the tensor cores per partition and "
                                     "merges): attention outputs apart by up to 1.6e-2 (BF16 outputs; 2.4e-4 at 12K "
                                     "positions, at two dense models' shapes), so a scored token's log-probability may "
                                     "differ from the served one's by more than 0.001 nats: prompt_reader decode for "
                                     "served == scored",
                     "served_vs_scored": "within the readers' rounding"}
        if self.prompt_precision != "16-bit":
            qk, pv = low_precision.FORMS[self.prompt_precision]
            how = ("cuda-low-prefill (the FP8 keys and values the pages store on FP8 tensor cores as they are, queries "
                   f"as {'two FP8 terms' if qk == 'fp8' else 'one FP8 term'}, P V summed a group)"
                   if qk in low_precision.PAGES_ONLY else
                   f"low-prefill ({qk} Q K^T over each {low_precision.GROUP}-position group's smoothed keys, {pv} P V, "
                   "the group holding a row's own position in 16 bits; SageAttention2's method)")
            found["prompt_precision"] = (
                f"{self.prompt_precision} (quality mode speed): prompt chunks through paged-kv-attention's {how}, "
                "row-exact, where the kernel "
                "serves the pool's heads, query dtype and page kind on this GPU (its low_prompt feature check) and the "
                "call has no sliding window or distance bias; the 16-bit prompt reader for the others"
                + ("" if self.kernels is not None else ": crit's kernel is not loaded, so every prompt chunk reads in "
                   "16 bits"))
            if self._lows:
                structure = "cuda-low-prefill" if qk in low_precision.PAGES_ONLY else "low-prefill"
                found["prompt_precision_pools"] = {f"{key[3]} d{key[0]}": (structure if isinstance(form, dict) else form)
                                                   for key, form in self._lows.items()}
        if self.flash == "auto":
            found["reader"] = ("auto (reader auto): each pool through crit's CUDA flash tile where it takes the pool's "
                               "heads, query dtype and page kind on this GPU (as reader cuda, faster than the split-KV "
                               "reader on the decode rows measured and much faster on exact prompt rows), the split-KV "
                               "reader for the others (as reader split); one reader a pool, so a column's bits the same "
                               "alone, in any window, in a step and in a round); prompt chunks through reader split's "
                               "prompt reader (row-invariant)")
        elif self.flash == "cuda":
            found["reader"] = ("cuda (reader cuda): window rows (decode tokens, verify windows, trees, captured rounds, "
                               "prompt_reader decode's prompt pieces) through crit's CUDA flash tile (16 query rows a "
                               "warp, each warp's softmax in registers), a row's positions in contiguous splits of one "
                               "chunk per pool merged in split order: a column's bits the same alone, in any window, in "
                               "a step and in a round (another reduction than reader split's and flash's); block lists "
                               "through the split launch")
            if self.prompt_reader != "decode":
                found["prompt_rows"] = ("not row-invariant (reader cuda): crit's prompt reader is the CUDA flash "
                                        "prompt chunk, which splits a chunk's positions by its length, so a prompt "
                                        "token's bits follow the chunk it is read in (as FlashInfer's prefill, another "
                                        "reduction than decode rows'); reader split keeps a row-invariant prompt "
                                        "reader")
        elif self.flash:
            found["reader"] = ("flash (reader flash): window rows (decode tokens, verify windows, trees, captured rounds, "
                               "prompt_reader decode's prompt pieces) through crit's flash structures, a row's positions "
                               "in contiguous splits of one chunk per pool merged in split order: a column's bits the "
                               "same alone, in any window, in a step and in a round (another reduction than reader "
                               "split's); block lists through the split launch")
            if self.prompt_reader != "decode":
                found["prompt_rows"] = ("not row-invariant (reader flash): crit's prompt reader is the flash prompt "
                                        "chunk, which splits a chunk's positions by its length, so a prompt token's "
                                        "bits follow the chunk it is read in (as FlashInfer's prefill, another "
                                        "reduction than decode rows'); reader split keeps a row-invariant prompt "
                                        "reader")
        if self.kernels is None or self.device is None or not str(self.device).startswith("cuda"):
            return found
        torch = _torch()
        capability = torch.cuda.get_device_capability(torch.device(self.device))
        if self.flash and self.flash != "auto":
            return found     # one flash tile per pool (the kernel's flash_tile), whatever the window
        rows, warps, _ = self.kernels.tile_for(64, 1, capability)
        wide = f"{rows}-row {warps}-warp tiles"
        if rows < 64:
            wide += (" (this GPU takes four warps over 64 rows as warpgroup MMA: windows past 32 query rows read their "
                     "pages once a 32-row tile)")
        found["split_kv_wide_windows"] = wide
        return found

    def _partials(self, floats=None):
        """A launch's partials: `floats` FP32 of the engine's scratch (None: as many as partial_bytes holds), taken
        by every launch: within partial_bytes, but for a row whose partials alone exceed it (Windows.launches)."""
        nbytes = self.partial_bytes if floats is None else 4 * int(floats)   # a lone row may take more (launches)
        return self.scratch.take(nbytes).view(_torch().float32)

    def exactness(self):
        """The level this reader's rows keep (crit_plugins.exactness; a plugin's exactness() returns it, and Core
        compares it with the level the configuration asks). With prompt_reader decode a prompt row has the bits of
        the same token decoded, on the kernel and in torch: exact, beside row-exact decode rows. Through a prompt
        reader, where crit's kernel reads the pages: decode rows row-exact (the split-KV reader, or a flash tile:
        a column's bits the same alone, in any window, in a step and in a round) unless FlashInfer decodes them
        (another reduction than a round's: repeatable); prompt rows row-exact through reader split's prompt reader
        and repeatable through a flash prompt chunk or FlashInfer's prefill, whose sums follow the chunk. Beside a
        prompt reader in torch (no kernel, mode torch, or the CPU) a step reads a row's tokens in one product, whose
        sums may follow their number, a decode window's as a prompt chunk's, and a round reads them in another
        reduction (windows_torch): repeatable. sparse_partitions other than PIECE_PARTITIONS reads a decode row's
        listed blocks in another partition count than a prompt row's: a prompt row then keeps its own bits
        (row-exact), not the decoded token's."""
        if self.prompt_reader == "decode":
            return kept(ALONE, ALONE if self.sparse_partitions == PIECE_PARTITIONS else ALONE._replace(order="the prompt rows'"))
        if self.kernels is None or self.mode == "torch" or not str(self.device).startswith("cuda"):
            return kept(CALL, CALL)
        library = self.flashinfer_workspace is not None
        return kept(CALL if library and self.decode == "flashinfer" else ALONE,
                    CALL if library or self.flash not in (False, "auto") else ALONE._replace(order="the prompt rows'"))

    def close(self):
        self.flashinfer_workspace = None
        self._decode_buffer = None   # the nvfp4 prompt chunks' decoded rows go with the engine
        if self._own_scratch:
            self.scratch.close()
        self.scratch, self._own_scratch = None, False
        if isinstance(self.kernels, OwnedKernels):
            self.kernels.release()
        if isinstance(self._latent_kernels, OwnedKernels):
            self._latent_kernels.release()
        self._wrappers.clear()
        self._steps.clear()
        self._warmed.clear()

    # -- the device form -------------------------------------------------------------------------------------------------
    def fuses(self, hook, prompt):
        """attention:fused: whether forward() takes the epilogue `hook` (crit_plugins.fused's ATTENTION_HOOKS) on the
        calls of this phase: sigmoid_mul (a gated attention's output times sigmoid of its gate) on decode rows and
        rounds where crit's paged-kv-attention serves with output gates, unless the option fusion is off. A round's
        split-KV or block-list launch takes the gate in its merge's launch; every other launch gates its output in a
        launch of the kernel's own (sigmoid_gate): the norms' sigmoid_mul's bits either way."""
        return (hook == "sigmoid_mul" and not prompt and self.fusion == "auto" and self.mode != "torch"
                and self.device is not None and str(self.device).startswith("cuda")
                and "sigmoid_mul" in getattr(self.kernels, "EPILOGUES", ()))

    def forward(self, layer, queries, pool, batch, scale=None, blocks=None, block_size=None, parents=None, lse=False,
                sinks=None, sliding=0, latent=0, bias=None, epilogue=None):
        """See _forward; sinks: FP32 [heads] on the queries' device, each query head's sink logit (natural log, in
        the scaled scores' units; -inf: none), one more position with no value in every token's softmax (crit's
        kernels take it on every reader; FlashInfer and torch's SDPA do not, so a call with sinks reads through the
        split-KV reader or the masked softmax in torch). sliding: a sliding window, the positions a token sees, its
        own included (0: all), on crit's kernels and the torch fallbacks, never with block lists; a sliding pool
        (kv:sliding) is read with its own window unless a narrower one is given. latent: the rank R of latent
        attention (attention:latent, _latent): a pool of keys only with one KV head, each position's row its latent
        then its rotary key, the latent its value too, with block lists or a sliding window as softmax rows take them.
        bias (attention:distance-bias): FP32 [tokens][heads][extent] on the queries' device, each token's additive
        score for the positions 0 .. extent - 1 behind its own (bias[t][h][d] joins head h's scaled score of the
        position d before token t; nothing further back): window rows and rounds
        through crit's split-KV reader; prompt rows and captured prompt chunks, with prompt_reader prefill, through
        crit's CUDA flash prompt chunk where it takes the pool (cuda_prompt: one range a token, row-invariant), else
        as pieces of up to 64 tokens in the split-KV reader's fused launch (prompt_reader decode: a token's bits the
        same in a step, a round and a prompt chunk); the masked softmax in torch over the same page tables where the
        kernels do not load. FlashInfer, SDPA and the flash structures take no bias. epilogue (attention:fused, where
        fuses() takes it): ("sigmoid_mul", gate [tokens][heads][value dim], unit stride in a head's row), the output
        times sigmoid(gate) in the queries' dtype, the norms' sigmoid_mul's bits (fuses())."""
        if epilogue is not None:
            name, gate = epilogue
            if not self.fuses(name, bool(getattr(batch, "prompt", False))) or latent:
                raise ValueError(f"attention-state: this call takes no fused {name} (ask fuses() first)")
            self._gate = gate
            try:
                found = self.forward(layer, queries, pool, batch, scale, blocks, block_size, parents, lse, sinks,
                                     sliding, latent, bias)
                if self._gate is not None:   # no round launch took it: a launch of its own
                    self.kernels.sigmoid_gate(found[0] if lse else found, gate)
                return found
            finally:
                self._gate = None
        if bias is not None:
            torch = _torch()
            if bias.dtype != torch.float32 or bias.dim() != 3 or tuple(bias.shape[:2]) != tuple(queries.shape[:2]) \
                    or not bias.is_contiguous() or bias.device != queries.device or not bias.shape[2]:
                raise ValueError(f"bias is contiguous FP32 [{queries.shape[0]}][{queries.shape[1]}][extent] on the "
                                 "queries' device")
            if latent or blocks is not None:
                raise ValueError("a distance bias reads causal rows of softmax attention: no latent rows or block "
                                 "lists")
        if latent:
            if parents is not None:
                raise ValueError("latent attention reads causal rows: no draft trees")
            if blocks is not None and not block_size:
                raise ValueError("block-sparse attention takes the blocks' size in positions (block_size)")
            return self._latent(layer, queries, pool, batch, int(latent), scale, lse, sinks,
                                self._window_of(pool, sliding, blocks), blocks, block_size)
        if sinks is not None:
            torch = _torch()
            if sinks.dtype != torch.float32 or tuple(sinks.shape) != (queries.shape[1],) or not sinks.is_contiguous() \
                    or sinks.device != queries.device:
                raise ValueError(f"sinks are contiguous FP32 [{queries.shape[1]}] on the queries' device")
        sliding = self._window_of(pool, sliding, blocks)
        self._sinks, self._sliding, self._bias = sinks, sliding, bias
        try:
            return self._forward(layer, queries, pool, batch, scale, blocks, block_size, parents, lse)
        finally:
            self._sinks, self._sliding, self._bias = None, 0, None

    @staticmethod
    def _window_of(pool, sliding, blocks):
        """The sliding window a call reads its pool with (0: none): its own, else a sliding pool's."""
        sliding = int(sliding or 0)
        ring = int(getattr(pool, "sliding", 0) or 0)   # a pool of sliding layers (kv:sliding) holds only their window
        if ring:
            if sliding > ring:
                raise ValueError(f"a window of {sliding} positions over a sliding pool that keeps {ring}")
            sliding = sliding or ring
        if sliding < 0 or (sliding and blocks is not None):
            raise ValueError("a sliding window is 0 (none) or a number of positions, without block lists")
        return sliding

    def forward_span(self, layer, queries, keys, values, pool, batch, scale=None, sliding=0):
        """attention:span: a row's tokens attend its sequence's positions before the row, in the pool, and every
        token of the row itself, whichever side it lies on, from `keys` and `values` ([tokens][kv_heads][dim], a
        token's own and not written to the pool). sliding: the window (0: none; a sliding pool's own where none is
        given), which ends at the row's first position and covers it: every token of the row sees the same last
        sliding - 1 positions before the row, and the whole row however wide. Returns out [tokens][heads][value dim]
        in the queries' dtype. A row's bits are its own: one softmax a row over its gathered positions (torch's SDPA)
        on every device and page type. A SpanBatch (one span over the pool's prompt table) runs crit's prompt
        reader instead where it serves the pool (captures_span), which a captured graph replays at any position."""
        torch = _torch()
        if keys.shape != (queries.shape[0], pool.kv_heads, pool.head_dim) or \
                values.shape != (queries.shape[0], pool.kv_heads, pool.value_dim):
            raise ValueError(f"a span's keys and values are one row a query token, [{queries.shape[0]}]"
                             f"[{pool.kv_heads}][{pool.head_dim} and {pool.value_dim}]")
        ring = int(getattr(pool, "sliding", 0) or 0)
        sliding = int(sliding or 0) or ring
        if sliding < 0 or (ring and sliding > ring):
            raise ValueError(f"a window of {sliding} positions over a pool that keeps {ring or 'every position'}")
        scale = scale if scale is not None else queries.shape[-1] ** -0.5
        heads = queries.shape[1]
        out = queries.new_empty(queries.shape[0], heads, pool.value_dim)
        if batch.prompt and self.captures_span(pool, heads, queries.dtype):
            q = self._queries(queries, pool)
            fresh = tuple(self._queries(rows, pool) for rows in (keys, values))
            pages = pool.layer_pages(layer)
            scaled = len(pages) == 4
            return self.kernels.prefill(
                q, pages[0], pages[1], pool.dtype, pool.prompt_table[0], batch.frontier_t, pool.page,
                key_scales=pages[2] if scaled else None, value_scales=pages[3] if scaled else None,
                multipliers=pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0), scale=scale,
                out=out, fresh=fresh, sliding=sliding, visible=True, **self._prompt_kernel(pool, q, out))
        if capturing():
            raise RuntimeError("a span is gathered on the host here: it runs outside a capture (captures_span)")
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            k, v = keys[first:first + count], values[first:first + count]
            start = max(0, position - sliding + 1) if sliding else 0
            if start < position:
                before = pool.gather(layer, sequence, position, start)
                k, v = torch.cat([before[0], k.to(before[0].dtype)]), torch.cat([before[1], v.to(before[1].dtype)])
            q = queries[first:first + count].transpose(0, 1).unsqueeze(0).to(k.dtype)
            found = torch.nn.functional.scaled_dot_product_attention(
                q, k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0).to(k.dtype), scale=scale,
                enable_gqa=heads != k.shape[1])
            out[first:first + count] = found[0].transpose(0, 1).to(out.dtype)
        return out

    def captures_span(self, pool, heads, dtype):
        """Whether forward_span reads a SpanBatch over `pool` through crit's prompt reader, `heads` query heads of
        `dtype`: one launch over device tensors, capture-safe. Else the span is gathered on the host."""
        torch = _torch()
        if self.kernels is None or self.mode == "torch" or not str(self.device).startswith("cuda") or \
                getattr(pool, "prompt_table", None) is None or pool.dtype not in kv_pages.KERNEL_KINDS or \
                pool.value_dim != pool.head_dim or \
                dtype != (torch.float16 if pool.dtype == "fp16" else torch.bfloat16):
            return False
        q = torch.empty(0, heads, pool.head_dim, dtype=dtype, device=self.device)
        if not self._split_reads(pool, q):
            return False
        chosen = self._prompt_kernel(pool, q, q)
        return chosen["flash"] is False or (chosen["flash"] == "cuda" and chosen.get("splits") == 1)

    def _forward(self, layer, queries, pool, batch, scale=None, blocks=None, block_size=None, parents=None, lse=False):
        """queries [tokens][heads][dim] of a StepBatch or RoundBatch over the pool's KV (written for this step
        already); each token sees its sequence's positions up to its own. blocks [tokens][k] KV block ids (block_size
        positions each, -1 for none): a token sees only those blocks' positions; parents [tokens]: each token's parent
        column in its row (-1 for none), a verify window's draft tree, whose columns see their ancestors and
        themselves. lse: also return each token's log-sum-exp ([tokens][heads] FP32, natural log over the scaled
        scores). Returns out [tokens][heads][value dim] in the queries' dtype (and lse)."""
        torch = _torch()
        scale = scale if scale is not None else queries.shape[-1] ** -0.5
        if blocks is not None and not block_size:
            raise ValueError("block-sparse attention takes the blocks' size in positions (block_size)")
        paged = (queries.is_cuda and self.mode != "torch" and callable(getattr(pool, "layer_pages", None))
                 and getattr(pool, "dtype", None) in kv_pages.KERNEL_KINDS)
        if paged and (rows := self._queries(queries, pool)).dtype != queries.dtype:
            # The kernels write their output in the rows' 16-bit type (the pages'), so queries of the other one (a
            # product that accumulates in FP16 over FP8 pages) are read in it, and the output is theirs again here.
            found = self._forward(layer, rows, pool, batch, scale, blocks, block_size, parents, lse)
            return (found[0].to(queries.dtype), found[1]) if lse else found.to(queries.dtype)
        # prompt_reader "decode": every row over the pool's page tables in one reduction (the split-KV reader, or its
        # torch fallback over the same tables where it does not serve).
        tabled = paged or (self.prompt_reader == "decode" and callable(getattr(pool, "rows_at", None)))
        if paged and not capturing():
            self._warm(layer, queries, pool, lse)
            if blocks is not None:
                self._warm_blocks(layer, queries, pool, blocks, block_size, lse)
        if batch.prompt:
            return self._prompt(layer, queries, pool, batch, scale, blocks, block_size, parents, lse, paged)
        if batch.round:
            return self._round(layer, queries, pool, batch, scale, blocks, block_size, parents, lse, paged)
        tokens, heads = queries.shape[0], queries.shape[1]
        out = queries.new_empty(tokens, heads, pool.value_dim)
        found = queries.new_empty(tokens, heads, dtype=torch.float32) if lse else None
        if not tabled:
            self._eager(layer, queries, pool, batch, range(batch.rows), scale, blocks, block_size, parents, out, found,
                        _fresh(pool, layer, tokens, blocks, parents))
            return (out, found) if lse else out
        q = self._queries(queries, pool) if paged else queries
        special = blocks is not None or parents is not None or lse or self._sinks is not None or self._sliding > 0 \
            or self._bias is not None
        reader = self.reader(pool, q, special) if paged else "torch"
        if getattr(pool, "step_rows", 0):
            windows = pool.windows
            if windows:
                self._step_buffer_windows(layer, q, pool, batch, windows, scale, blocks, block_size, parents, out,
                                          found, reader == "split")
            chosen = set(windows)
            rest = [r for r in range(batch.rows) if r not in chosen]
        else:
            # Window rows: decode tokens and verify windows (a prompt chunk, however short, is a prompt row: its rows
            # the bits of the same rows in a longer chunk).
            short = [r for r in range(batch.rows) if not batch.prompt_row(r)]
            # decode "split" (the default): a step's window rows as a round reads them (the split-KV reader, else its
            # torch fallback), so a decode row's bits are the same in a step and in a round; else torch's gathered
            # SDPA.
            if short and (reader == "split" or self.decode == "split"):
                meta, extent, origin = self._step_windows(pool, batch, short, q.device)
                self._windows(layer, q, pool, meta, scale, blocks, block_size, parents, out, found,
                              reader == "split", extent, origin=origin)
                rest = [r for r in range(batch.rows) if batch.prompt_row(r)]
            else:
                rest = list(range(batch.rows))
        if rest:
            self._prompts(layer, q, pool, batch, rest, scale, blocks, block_size, parents, out, found, reader)
        return (out, found) if lse else out

    # -- latent attention (attention:latent) -------------------------------------------------------------------------
    def _latent(self, layer, queries, pool, batch, rank, scale, lse, sinks, sliding=0, blocks=None, block_size=None):
        """Latent attention (multi-head latent attention, absorbed): queries [tokens][heads][R + P] (the latent
        part, the key up-projection absorbed, then the rotary part) over a pool of keys only with one KV head whose
        rows are each position's latent then its rotary key -> out [tokens][heads][R] in the latent space (the value
        up-projection follows in the model), and lse. A row's phase is the batch's (StepBatch.prompt_row), never its
        length: decode rows (decode tokens, verify windows of up to 64 tokens) and captured rounds through crit's
        latent-attention decode reader (attend: split over KV partitions, merged); prompt rows of any length (a
        one-token chunk too) and captured prompt chunks through its prompt reader (prefill: the chunk's tokens times
        heads in tiles, its output written directly; another reduction than the decode reader's), or, with
        prompt_reader "decode", as window rows of up to 64 columns through the decode reader's fused launch (each
        program folding its partitions as the merge does: a prompt token's bits are those of the same position
        decoded). sliding: the positions a token sees (0: all); blocks: the KV blocks each token reads, its list read
        apart (the kernel's listed structures), in the same phases and launches. Pages BF16, FP16 or fp8:row (E4M3 with
        a scale a position); FP32 pools and a GPU without the kernel in torch."""
        torch = _torch()
        if pool.value_dim or pool.kv_heads != 1 or queries.shape[-1] != pool.head_dim:
            raise ValueError(f"latent attention reads a pool of keys only (value_dim 0) with one KV head of the queries' "
                             f"width ({queries.shape[-1]}): each position's latent then its rotary key")
        if not 0 < rank < pool.head_dim:
            raise ValueError(f"a latent rank of {rank} in rows of {pool.head_dim}")
        scale = scale if scale is not None else queries.shape[-1] ** -0.5
        tokens, heads = queries.shape[0], queries.shape[1]
        kernels = self._latent_module(pool, queries)
        dtype = torch.float16 if pool.dtype == "fp16" else torch.bfloat16
        if kernels is None:
            dtype = queries.dtype if pool.dtype == "fp32" else dtype
        q = queries if queries.dtype == dtype and queries.stride(-1) == 1 else queries.to(dtype).contiguous()
        out = q.new_empty(tokens, heads, rank)
        found = q.new_empty(tokens, heads, dtype=torch.float32) if lse else None
        if kernels is None:
            if batch.prompt or batch.round:
                raise ValueError("latent attention in a captured round or prompt chunk reads through crit's "
                                 "latent-attention kernel (a CUDA pool of BF16, FP16 or fp8:row pages)")
            self._latent_torch(layer, q, pool, batch, rank, scale, sinks, out, found, sliding, blocks, block_size)
            return (out, found) if lse else out
        i = pool.layers[layer]
        cache = pool.k[i].view(pool.pages + 1, pool.page, pool.head_dim)
        scales = pool.k_scales[i] if pool.dtype == "fp8:row" else None
        common = dict(rank=rank, scale=scale, sinks=sinks, scales=scales)
        if sliding:
            common["sliding"] = sliding
        if blocks is not None:
            common.update(blocks=blocks if blocks.stride(-1) == 1 else blocks.contiguous(), block_size=int(block_size))
        decode = self.prompt_reader == "decode"
        if batch.prompt:
            if decode:   # the bucket as window rows of up to 64 columns, in the decode's reduction
                meta = self._prompt_windows(pool.prompt_table, batch, q.device)
                kernels.attend(q, cache, meta.tables, meta.rows, meta.starts, meta.firsts, meta.columns, pool.page,
                               counts=meta.counts, out=out, lse=found, fused=True, **common)
            else:
                kernels.prefill(q, cache, pool.prompt_table[0], batch.frontier_t, pool.page, out=out, lse=found,
                                **common)
            return (out, found) if lse else out
        if batch.round:   # a packed round's rows (RoundBatch.fill_packed) of their own counts
            rows, cols = batch.rows, batch.width + 1
            kernels.attend(q, cache, pool.round_tables, batch.slots_t, batch.starts_t[:rows], batch.frontier_t, cols,
                           pool.page, counts=batch.counts_t, out=out, lse=found, **common)
            return (out, found) if lse else out
        windows = [r for r in range(batch.rows) if not batch.prompt_row(r)]
        if any(batch.row(r)[2] > kernels.MAX_COLUMNS for r in windows):
            raise ValueError(f"latent attention reads a decode row of up to {kernels.MAX_COLUMNS} tokens")
        if windows:
            meta = _windows_of(pool, [batch.row(r) for r in windows], q.device)
            kernels.attend(q, cache, meta.tables, meta.rows, meta.starts, meta.firsts, meta.columns, pool.page,
                           counts=meta.counts, out=out, lse=found, **common)
        pieces = []   # prompt_reader decode: a prompt row as pieces of up to 64 tokens, window rows of the fused launch
        prompts = []  # prompt_reader prefill: the step's prompt rows in one launch (prefill_rows: each row's bits)
        for r in range(batch.rows):
            if not batch.prompt_row(r):
                continue
            sequence, first, count, position = batch.row(r)
            if decode:
                pieces.extend((sequence, first + at, min(kernels.MAX_COLUMNS, count - at), position + at)
                              for at in range(0, count, kernels.MAX_COLUMNS))
                continue
            prompts.append((sequence, first, count, position))
        # (block lists: a launch a row, each token's list a program of its own whatever the launch)
        if len(prompts) == 1 or blocks is not None or (prompts and not hasattr(kernels, "prefill_rows")):
            for sequence, first, count, position in prompts:
                span = slice(first, first + count)
                table = pool.device_tables.get(sequence)
                if table is None:
                    table = pool.device_tables[sequence] = pool._to_device(pool.table(sequence))
                own = {"blocks": common["blocks"][span]} if blocks is not None else {}
                kernels.prefill(q[span], cache, table.to(torch.int32), position, pool.page, out=out[span],
                                lse=found[span] if found is not None else None, **{**common, **own})
        elif prompts:
            kernels.prefill_rows(q, cache, self._prompt_tables(pool, prompts, q.device),
                                 [first for _, first, _, _ in prompts], [count for _, _, count, _ in prompts],
                                 [position for _, _, _, position in prompts], pool.page, out=out, lse=found, **common)
        if pieces:
            meta = _windows_of(pool, pieces, q.device)
            kernels.attend(q, cache, meta.tables, meta.rows, meta.starts, meta.firsts, meta.columns, pool.page,
                           counts=meta.counts, out=out, lse=found, fused=True, **common)
        return (out, found) if lse else out

    def forward_latent_layers(self, layers, queries, pool, batch, rank, scale=None):
        """attention:latent-layers: latent attention over several of the pool's layers in one call. queries
        [tokens][len(layers) x group][R + P], layer i's `group` query heads at i x group -> out [tokens][len(layers) x
        group][R], each layer's heads with the bits _latent gives them alone. Where the layers lie consecutively in the
        pool (their pages one cache of len(layers) x the pages, each layer's windows reading it through its own table
        rows, page ids offset by the layers before it) and the step's prompt rows read as window pieces through the
        decode reader's fused launch (prompt_reader decode: an eager step of prompt rows only, or a captured prompt
        chunk), every layer's pieces go in ONE launch: the fused launch runs a program a tile, each walking every
        cached position, so one layer's launch costs about the same at 64 or 512 tokens; each window's bits are its
        own in any launch. Elsewhere (decode rows, rounds, the prompt reader prefill, torch) a _latent call a layer."""
        torch = _torch()
        layers = list(layers)
        if not layers or queries.shape[1] % len(layers):
            raise ValueError(f"{queries.shape[1]} query heads over {len(layers)} layers: a whole group each")
        group = queries.shape[1] // len(layers)
        parts = [queries[:, i * group:(i + 1) * group] for i in range(len(layers))]
        merged = self._latent_merged(layers, parts, pool, batch, int(rank), scale)
        if merged is not None:
            return merged
        return torch.cat([self._latent(layer, part.contiguous(), pool, batch, int(rank), scale, False, None)
                          for layer, part in zip(layers, parts)], dim=1)

    def _latent_merged(self, layers, parts, pool, batch, rank, scale):
        """forward_latent_layers' one launch, or None where it does not apply (forward_latent_layers)."""
        from crit_plugins.device import capturing
        torch = _torch()
        q0 = parts[0]
        kernels = self._latent_module(pool, q0)
        captured = bool(getattr(batch, "prompt", False))   # a captured prompt chunk (Core's prompt graphs)
        if (kernels is None or self.prompt_reader != "decode" or len(layers) < 2 or getattr(batch, "round", False)
                or (capturing() and not captured)):
            return None
        if pool.value_dim or pool.kv_heads != 1 or q0.shape[-1] != pool.head_dim or not 0 < rank < pool.head_dim:
            return None   # _latent refuses it, naming why
        first = pool.layers[layers[0]]
        if [pool.layers[i] for i in layers] != list(range(first, first + len(layers))):
            return None
        if captured:   # the bucket's windows over the prompt table, positions from the device (capture-safe)
            meta = self._prompt_windows(pool.prompt_table, batch, q0.device)
        else:
            rows = list(range(batch.rows))
            if not rows or not all(batch.prompt_row(r) for r in rows):
                return None
            pieces = []
            for r in rows:
                sequence, start, count, position = batch.row(r)
                pieces.extend((sequence, start + at, min(kernels.MAX_COLUMNS, count - at), position + at)
                              for at in range(0, count, kernels.MAX_COLUMNS))
            meta = _windows_of(pool, pieces, q0.device)
        groups, tokens, stored = len(layers), q0.shape[0], pool.pages + 1
        dtype = torch.float16 if pool.dtype == "fp16" else torch.bfloat16
        q = torch.cat(parts).to(dtype).contiguous()                               # [layers x tokens][group][R + P]
        width = meta.tables.shape[0]
        tables = torch.cat([meta.tables + g * stored for g in range(groups)])    # layer g's pages, its dump page too
        rows_of = torch.cat([meta.rows + g * width for g in range(groups)])      # each window row's table row
        starts = torch.cat([meta.starts + g * tokens for g in range(groups)])
        counts = meta.counts.repeat(groups) if meta.counts is not None else None
        cache = pool.k[first:first + groups].reshape(groups * stored, pool.page, pool.head_dim)
        scales = (pool.k_scales[first:first + groups].reshape(groups * stored, pool.page, 1)
                  if pool.dtype == "fp8:row" else None)
        scale = scale if scale is not None else q0.shape[-1] ** -0.5
        out = kernels.attend(q, cache, tables, rows_of, starts, meta.firsts.repeat(groups), meta.columns, pool.page,
                             counts=counts, rank=rank, scale=scale, scales=scales, fused=True)
        return torch.cat(out.split(tokens), dim=1)

    def _latent_module(self, pool, q):
        """crit's latent-attention module where it reads this pool (a CUDA pool of 16-bit or fp8:row pages), else None."""
        if self.mode == "torch" or not q.is_cuda or pool.dtype not in ("bf16", "fp16", "fp8:row"):
            return None
        if self._latent_kernels is False:
            found = self._latent_loader() if self._latent_loader is not None else None
            self._latent_kernels = OwnedKernels(found) if hasattr(found, "owner") else found
        return self._latent_kernels

    def _latent_torch(self, layer, q, pool, batch, rank, scale, sinks, out, found, sliding=0, blocks=None,
                      block_size=None):
        """Latent attention in FP32 torch from each row's gathered rows: a row's tokens in one product, or, with
        prompt_reader "decode", each in one of its own over the positions up to it (from its sliding window's first):
        the same bits alone, in a window and in a prompt chunk."""
        torch = _torch()
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            many = 1 if self.prompt_reader == "decode" else count                       # the tokens of a product
            start = max(0, position + 1 - sliding) if sliding else 0                    # the first position a token sees
            rows, _ = pool.gather(layer, sequence, position + count, start)
            for at in range(0, count, many):
                span = slice(first + at, first + at + many)
                low = max(0, position + at + 1 - sliding) if sliding else 0
                c = rows[low - start:position + at + many - start, 0].float()           # [n][R + P]
                s = torch.einsum("thd,nd->thn", q[span].float(), c) * scale             # [many][heads][n]
                n = low + torch.arange(c.shape[0], device=q.device)
                own = position + at + torch.arange(many, device=q.device)[:, None]
                seen = n[None, :] <= own
                if sliding:
                    seen = seen & (n[None, :] > own - sliding)
                if blocks is not None:
                    seen = seen & _listed(blocks[span], block_size, n)
                s = s.masked_fill(~seen[:, None, :], float("-inf"))
                if sinks is not None:
                    s = torch.cat([s, sinks.float().view(1, -1, 1).expand(many, -1, 1)], dim=-1)
                total = torch.logsumexp(s, dim=-1)
                p = torch.exp(s - total[..., None])
                if sinks is not None:
                    p = p[..., :-1]
                p = torch.where(total[..., None] == float("-inf"), 0.0, p)               # a token that sees nothing: 0
                out[span] = torch.einsum("thn,nr->thr", p, c[:, :rank]).to(out.dtype)
                if found is not None:
                    found[span] = total

    def reader(self, pool, q, special=False):
        """What reads a step's window rows over this pool: "flashinfer" (its decode and prefill over 16-bit and FP8
        pages, decode "flashinfer", a pool without step buffers, no trees, block lists or log-sum-exps), "split" (crit's
        split-KV reader) or "torch" (the capture-safe fallback over the page tables)."""
        if not special and self.decode == "flashinfer" and not getattr(pool, "step_rows", 0) and \
                self._flashinfer_reads(pool, q):
            return "flashinfer"
        return "split" if self._split_reads(pool, q) else "torch"

    # -- captured rounds -------------------------------------------------------------------------------------------------
    def _round(self, layer, queries, pool, batch, scale, blocks, block_size, parents, lse, paged):
        torch = _torch()
        rows, cols = batch.rows, batch.width + 1
        tables = getattr(pool, "round_tables", None)
        if tables is None:
            raise ValueError("a round reads the KV pool's round tables (rounds:kv_cache): this pool has none")
        q = self._queries(queries, pool) if paged else queries
        # In the queries' dtype, as a step's rows are: a round's column equals the step's row bit for bit. A packed
        # round's rows (RoundBatch.fill_packed) are window rows of their own counts, in launches of the round's width.
        out = queries.new_empty(queries.shape[0], queries.shape[1], pool.value_dim)
        found = queries.new_empty(queries.shape[0], queries.shape[1], dtype=torch.float32) if lse else None
        split = paged and self._split_reads(pool, q)
        # A visible batch (RoundBatch.visible: a draft block that sees itself whole, SoloSpec's draft pass): every column
        # reaches the block's last position. The CUDA tile reads it as the verify's window rows, the cache once a row
        # (kernels' attend visible=); elsewhere each column is a window row of its own reaching that position.
        visible = bool(getattr(batch, "visible", False))
        if visible and not (split and blocks is None and parents is None and self._bias is None and not self._sliding
                            and self._flash_of(pool, q, out) == "cuda"):
            visible, n = False, rows * cols
            meta = Windows(tables, batch.slots_t[:rows].repeat_interleave(cols),
                           torch.arange(n, dtype=batch.starts_t.dtype, device=queries.device), None,
                           (batch.frontier_t[:rows] + (cols - 1)).repeat_interleave(cols), 1)
        else:
            meta = Windows(tables, batch.slots_t, batch.starts_t[:rows], batch.counts_t, batch.frontier_t, cols)
        gate, self._gate = (self._gate, None) if split else (None, self._gate)   # the kernel's launches take it
        self._windows(layer, q, pool, meta, scale, blocks, block_size, parents, out, found, split, gate=gate,
                      visible=visible)
        return (out, found) if lse else out

    # -- captured prompt chunks -----------------------------------------------------------------------------------------
    def _prompt(self, layer, queries, pool, batch, scale, blocks, block_size, parents, lse, paged):
        """A PromptBatch (prompts:attention): the bucket's tokens over the pages stage_prompt put in the pool's prompt
        table, causal from batch.frontier_t, read on the device (capture-safe, no FlashInfer plan): crit's prompt
        reader (its position read on the device), or, with block lists or without crit's kernel, the bucket as window
        rows of up to 64 columns through the split-KV reader or its torch fallback. The padding's rows see positions past the chunk, which hold nothing a sequence keeps (their own KV went to the dump page)."""
        torch = _torch()
        table = getattr(pool, "prompt_table", None)
        if table is None:
            raise ValueError("a prompt batch reads the KV pool's prompt table (prompts:kv_cache): this pool has none")
        if parents is not None:
            raise ValueError("a prompt chunk is causal: it has no draft tree")
        q = self._queries(queries, pool) if paged else queries
        out = queries.new_empty(queries.shape[0], queries.shape[1], pool.value_dim)
        found = queries.new_empty(queries.shape[0], queries.shape[1], dtype=torch.float32) if lse else None
        fresh = _fresh(pool, layer, q.shape[0], blocks)
        if fresh is not None:   # from the pool's first fresh position (the chunk's frontier), on the device
            fresh = (fresh[0], fresh[1], pool.prompt_fresh_first)
        given = (fresh[0], fresh[1], batch.frontier_t, fresh[2]) if fresh is not None else None
        biased = self._bias is not None and paged and self._bias_prompts(pool, q, out)
        if blocks is None and (self.prompt_reader == "decode" or (self._bias is not None and not biased)):
            # In the decode's reduction: the bucket as window rows of up to 64 columns, through a fused split-KV launch
            # (or its torch fallback over the same tables); fresh rows from the chunk's frontier (their shift) and its
            # first fresh position.
            meta = self._prompt_windows(table, batch, q.device)
            if paged and self._split_reads(pool, q):
                self._fused(layer, q, pool, meta, scale, out, found, given)
            else:
                windows_torch(layer, q, pool, meta, scale, None, None, None, out, found,
                              None if capturing() else batch.frontier + batch.bucket, given, sinks=self._sinks,
                              sliding=self._sliding, bias=self._bias, origin=batch.frontier)
            return (out, found) if lse else out
        if paged and blocks is None and self._split_reads(pool, q) and pool.value_dim == pool.head_dim \
                and (self._bias is None or biased):
            self._chunk(layer, q, pool, table[0], batch.frontier_t, scale, out, found, fresh,
                        bias=self._bias if biased else None)
            return (out, found) if lse else out
        if blocks is not None and paged and fresh is None and \
                self.shares_prompt_blocks(pool, q.shape[1], q.dtype):
            self._shared_blocks(layer, q, pool, table[0], batch.frontier_t, scale, blocks, block_size, out, found,
                                live=batch.count_t)
            return (out, found) if lse else out
        meta = self._prompt_windows(table, batch, q.device)
        extent = None if capturing() else batch.frontier + batch.bucket
        split = paged and self._split_reads(pool, q) and fresh is None
        self._windows(layer, q, pool, meta, scale, blocks, block_size, None, out, found, split, extent,
                      partitions=PIECE_PARTITIONS, fresh=given, origin=0 if capturing() else batch.frontier)
        return (out, found) if lse else out

    def _prompt_windows(self, table, batch, device):
        """The bucket as window rows of up to 64 columns over the prompt table, their first positions from
        batch.frontier_t on the device (made once a bucket)."""
        torch = _torch()
        key = (batch.bucket, str(device))
        found = self._prompt_rows.get(key)
        if found is None:
            columns = min(64, batch.bucket)
            count = -(-batch.bucket // columns)
            with lasting():
                starts = torch.arange(count, dtype=torch.int32, device=device) * columns
                counts = torch.tensor([min(columns, batch.bucket - r * columns) for r in range(count)],
                                      dtype=torch.int32, device=device)
                rows, offsets = torch.zeros(count, dtype=torch.int32, device=device), starts.long()
            found = self._prompt_rows[key] = (rows, starts, counts, offsets, columns)
        rows, starts, counts, offsets, columns = found
        return Windows(table, rows, starts, counts, batch.frontier_t + offsets, columns)

    # -- window rows -----------------------------------------------------------------------------------------------------
    def _step_buffer_windows(self, layer, q, pool, batch, windows, scale, blocks, block_size, parents, out, found,
                             split):
        """A step's window rows through the pool's step buffers: in a capture every row may take up to the pool's
        window and every position its table holds (a replay's rows are not known yet), else what the rows take."""
        n = len(windows)
        if capturing():
            bounds, total, extent, origin = [pool.window] * n, q.shape[0], None, 0
        else:
            rows = [batch.row(r) for r in windows]
            bounds = [count for _, _, count, _ in rows]
            total, extent = sum(bounds), max(position + count for _, _, count, position in rows)
            origin = min(position for _, _, _, position in rows)
        meta = Windows(pool.d_tables, pool.d_rows[:n], pool.d_starts[:n], pool.d_counts[:n], pool.d_firsts[:n],
                       pool.window, offsets=pool.d_offsets[:n], bounds=bounds, total=total)
        self._windows(layer, q, pool, meta, scale, blocks, block_size, parents, out, found, split, extent,
                      origin=origin)

    def _windows(self, layer, q, pool, meta, scale, blocks, block_size, parents, out, found, split, extent=None,
                 partitions=None, fresh=None, gate=None, visible=False, origin=0):
        """Window rows through the split-KV reader, or the torch fallback over the same tables (extent: the positions
        the rows reach, None: every position the tables hold; fresh: a prompt chunk's own keys and values, the torch
        fallback's; gate: the output gate the kernel's launches take, split only; visible: every column of a row sees
        the whole row, through the CUDA tile only)."""
        if not split:
            windows_torch(layer, q, pool, meta, scale, blocks, block_size, parents, out, found, extent, fresh,
                          sinks=self._sinks, sliding=self._sliding, bias=self._bias, origin=origin)
            return
        pages = pool.layer_pages(layer)
        scaled = len(pages) == 4
        multipliers = pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0)
        # Block-sparse rows read a few blocks each: the prompt pieces' partitions in steps and rounds too, so a decoded
        # row has the bits of the same row in a prompt. The flash structures (reader flash): the pool's chunk, its
        # splits over the launch's page tables.
        flash = self._flash_of(pool, q, out) if blocks is None and self._bias is None else False
        chunk = self._flash_chunk(pool, q) if flash else None
        if flash:
            # cuda: the pool's chunk and ramp (cuda_parts); flash: the chunk's splits
            parts = (self.kernels.cuda_parts(pool.head_dim, pool.value_dim, q.shape[1], pool.kv_heads, pool.page,
                                             pool.dtype, meta.tables.shape[1] * pool.page, chunk)
                     if flash == "cuda" else self.kernels.flash_parts(meta.tables.shape[1] * pool.page, chunk))
        else:
            parts = partitions or (self.sparse_partitions if blocks is not None else self._partitions(pool, q.device))
        capacity = workspace = None
        if self.partial_bytes:
            per = self.kernels.workspace_floats(1, q.shape[1], parts, pool.value_dim)   # floats a partial row
            capacity = self.partial_bytes // 4 // per
        columns = self._launch_columns(q, pool, meta, flash=flash)
        launches = meta.launches(capacity)
        if self.partial_bytes:   # the largest launch's partials: the launches run one after another in them
            workspace = self._partials(per * max((cut.stop - cut.start) * columns if tokens is None else tokens
                                                 for cut, tokens in launches))
        for cut, tokens in launches:
            # A later launch's slices start inside the tensors: copied, they keep the alignment the kernel was
            # compiled for at load (Triton specializes a pointer by its 16-byte alignment).
            part = (lambda t: t[cut]) if not cut.start else (lambda t: t[cut].clone())
            self.kernels.attend(q, pages[0], pages[1], pool.dtype, meta.tables, part(meta.rows), part(meta.starts),
                                part(meta.firsts), columns, pool.page,
                                counts=part(meta.counts) if meta.counts is not None else None,
                                offsets=part(meta.offsets) if meta.offsets is not None else None, tokens=tokens,
                                key_scales=pages[2] if scaled else None, value_scales=pages[3] if scaled else None,
                                multipliers=multipliers, scale=scale, partitions=parts, piece=self.piece or None,
                                parents=parents, blocks=blocks, block_size=block_size, out=out, lse=found,
                                workspace=workspace, flash=flash, chunk=chunk, sinks=self._sinks,
                                sliding=self._sliding, **({"bias": self._bias} if self._bias is not None else {}),
                                **({"gate": gate} if gate is not None and not flash else {}),
                                **({"visible": True} if visible else {}))
        if gate is not None and flash:   # the flash structures have no merge to take it: once, over every launch's rows
            self.kernels.sigmoid_gate(out, gate)

    def _step_windows(self, pool, batch, chosen, device):
        """The chosen short rows' metadata, extent and first position for one step (made at its first layer, kept for
        the others)."""
        key = (pool_identity(pool), pool.steps, tuple(chosen))
        cached = self._steps.get("windows")
        if cached is not None and cached[0] == key:
            return cached[1]
        rows = [batch.row(r) for r in chosen]
        found = (_windows_of(pool, rows, device), max(position + count for _, _, count, position in rows),
                 min(position for _, _, _, position in rows))
        self._steps["windows"] = (key, found)
        return found

    # -- prompt rows -----------------------------------------------------------------------------------------------------
    def _prompts(self, layer, q, pool, batch, rows, scale, blocks, block_size, parents, out, found, reader):
        fresh = _fresh(pool, layer, q.shape[0], blocks, parents)
        if self._bias is not None and not (blocks is None and parents is None and self._bias_prompts(pool, q, out)):
            # a distance bias the prompt reader does not take: prompt rows in the decode's reduction, through the
            # kernel (torch's with draft trees or block lists)
            if blocks is None and parents is None:
                self._decode_rows(layer, q, pool, batch, rows, scale, out, found, fresh, reader == "split")
            else:
                self._eager(layer, q, pool, batch, rows, scale, blocks, block_size, parents, out, found, fresh)
            return
        if blocks is None and parents is None and self.prompt_reader == "decode":
            self._decode_rows(layer, q, pool, batch, rows, scale, out, found, fresh, reader == "split")
            return
        if fresh is not None:
            # Prompt rows (prompt chunks, however short): their own chunk's keys and values as the projections gave
            # them, the earlier positions from the pages. The other rows (decode rows a decode "flashinfer" step reads
            # here) read the pages.
            own = [r for r in rows if batch.prompt_row(r)]
            if self._split_reads(pool, q) and q.shape[-1] == pool.value_dim:
                self._prefill_rows(layer, q, pool, batch, own, scale, out, found, fresh)
            else:
                self._eager(layer, q, pool, batch, own, scale, None, None, None, out, found, fresh)
            rows = [r for r in rows if not batch.prompt_row(r)]
            if not rows:
                return
        # crit's prompt reader reads every page kind its split-KV reader does (16-bit, FP8, fp8:row, INT8), with or
        # without log-sum-exps.
        prefill = self._split_reads(pool, q) and q.shape[-1] == pool.value_dim
        if blocks is not None or parents is not None or (found is not None and not prefill):
            planned = [batch.row(r) for r in rows]
            if blocks is not None and parents is None and self.shares_prompt_blocks(
                    pool, q.shape[1], q.dtype):
                for table, (_, first, count, position) in zip(self._prompt_tables(pool, planned, q.device), planned):
                    span = slice(first, first + count)
                    self._shared_blocks(layer, q[span], pool, table, position, scale, blocks[span], block_size, out[span],
                                        None if found is None else found[span])
                return
            if blocks is not None and self._split_reads(pool, q) and parents is None:
                self._sparse_pieces(layer, q, pool, batch, rows, scale, blocks, block_size, out, found)
                return
            self._eager(layer, q, pool, batch, rows, scale, blocks, block_size, parents, out, found)
            return
        if self._flashinfer_reads(pool, q) and found is None and self._sinks is None and not self._sliding \
                and self._bias is None and (not prefill or self._low_form(pool, q, out) is None):
            self._flashinfer_rows(layer, q, pool, batch, rows, scale, out)
            return
        if prefill:
            self._prefill_rows(layer, q, pool, batch, rows, scale, out, found, None)
            return
        self._eager(layer, q, pool, batch, rows, scale, None, None, None, out, found)

    def _decode_rows(self, layer, q, pool, batch, rows, scale, out, found, fresh, split):
        """Prompt rows in the decode's reduction (prompt_reader "decode"): pieces of up to 64 tokens as window rows,
        through a fused split-KV launch with the pool's partitions and piece (each program folding its partitions as
        the merge does: no partials) where it serves, else the torch fallback over the same page tables; a prompt
        token's bits are those of the same position decoded. With `fresh` a prompt row's own positions from the
        step's keys and values as write() got them."""
        torch = _torch()
        planned = [(*batch.row(r), batch.prompt_row(r)) for r in rows]
        # The step's pieces, made at its first layer and kept for the others (their page tables and metadata cross
        # to the device once a step, not once a layer).
        key = (pool_identity(pool), getattr(pool, "steps", None), tuple(planned), fresh is not None, str(q.device))
        cached = self._steps.get("pieces")
        if cached is not None and cached[0] == key and key[1] is not None:
            meta, marks, extent, origin = cached[1]
        else:
            pieces, shifts, firsts = [], [], []
            for sequence, first, count, position, prompt in planned:
                own = fresh is not None and prompt
                for at in range(0, count, 64):
                    pieces.append((sequence, first + at, min(64, count - at), position + at))
                    shifts.append(position - first)              # a fresh row's index: its position - shift
                    firsts.append(position if own else 1 << 62)  # its first position read fresh (none: past every one)
            meta = _windows_of(pool, pieces, q.device)
            # Host values cross with the metadata (a step's rows are planned on the host).
            marks = torch.tensor([shifts, firsts], dtype=torch.int64).to(q.device) if fresh is not None else None
            extent = max(position + count for _, _, count, position in pieces)
            origin = min(position for _, _, _, position in pieces)
            self._steps["pieces"] = (key, (meta, marks, extent, origin))
        given = (fresh[0], fresh[1], marks[0], marks[1]) if fresh is not None else None
        if split:
            self._fused(layer, q, pool, meta, scale, out, found, given)
        else:
            windows_torch(layer, q, pool, meta, scale, None, None, None, out, found, extent, given, sinks=self._sinks,
                          sliding=self._sliding, bias=self._bias, origin=origin)

    def _warm(self, layer, queries, pool, lse):
        """Compile at load what a step's rows launch. The first eager call over a pool and query geometry (one of
        Core's warm requests: a score, a prompt past the captured buckets) launches the split-KV reader once for each
        query tile a window row of 1 .. pool.window columns gets (_launch_columns), and with prompt_reader decode each
        tile a prompt piece of 1 .. 64 tokens gets in its fused launch, one row over the dump page; with crit's prompt
        reader, the launch a prompt row gets (_prefill_rows: one token over the dump page, and again with fresh rows
        where the pool keeps them), which compiles the kernel for every tuned block size a row's length can read. A
        request's window rows of any width and length and its prompt rows of any length then compile nothing (draft
        trees aside, whose launches compile at their first step; block lists have _warm_blocks)."""
        q = self._queries(queries, pool)
        bias = self._bias
        key = (str(q.device), tuple(q.shape[1:]), q.dtype, pool_identity(pool), bool(lse), self._sinks is not None,
               self._sliding, None if bias is None else int(bias.shape[2]))
        if key in self._warmed or not self._split_reads(pool, q):
            return
        self._warmed.add(key)
        if bias is not None:   # the warm launches' one row: its own bias row
            self._bias = bias[:1].contiguous()
        try:
            self._warm_launches(layer, q, pool, lse)
        finally:
            self._bias = bias

    def _warm_launches(self, layer, q, pool, lse):
        torch = _torch()
        device = q.device
        one = lambda value, dtype: torch.tensor([value], dtype=dtype, device=device)
        q = q[:1]
        out = q.new_empty(1, q.shape[1], pool.value_dim)
        found = q.new_empty(1, q.shape[1], dtype=torch.float32) if lse else None
        scale = q.shape[-1] ** -0.5
        # The tables a step's rows launch over: _windows_of's (TABLE_WIDTH pages a row, or a multiple), and the
        # pool's step buffers' where it keeps them (their row 0's positions read, nothing written).
        tables = [torch.full((1, TABLE_WIDTH), pool.dump, dtype=torch.int32, device=device),
                  torch.full((1, 2 * TABLE_WIDTH), pool.dump, dtype=torch.int32, device=device)]
        if getattr(pool, "step_rows", 0) and getattr(pool, "d_tables", None) is not None:
            tables.append(pool.d_tables)

        def rows(table, columns):
            return Windows(table, one(0, torch.int32), one(0, torch.int32), one(1, torch.int32), one(0, torch.int64),
                           columns, offsets=one(0, torch.int32), bounds=[1], total=1)

        widest = 1 << (max(1, min(64, int(pool.window))) - 1).bit_length()
        for table in tables:
            launched = set()
            for columns in (1 << i for i in range(widest.bit_length())):
                meta = rows(table, columns)
                width = self._launch_columns(q, pool, meta, flash=self._flash_of(pool, q))
                if width not in launched:
                    launched.add(width)
                    self._windows(layer, q, pool, meta, scale, None, None, None, out, found, True)
            if self.prompt_reader == "decode" or (self._bias is not None and not self._bias_prompts(pool, q, out)):
                launched = set()
                for columns in (1 << i for i in range(7)):
                    meta = rows(table, columns)
                    width = self._launch_columns(q, pool, meta, fused=True, flash=self._flash_of(pool, q))
                    if width not in launched:
                        launched.add(width)
                        self._fused(layer, q, pool, meta, scale, out, found, None)
        if self.prompt_reader != "decode" and q.shape[-1] == pool.value_dim and \
                (self._bias is None or self._bias_prompts(pool, q, out)):
            table = torch.full((1,), pool.dump, dtype=torch.int64, device=device)
            given = []
            if not (self._flashinfer_reads(pool, q) and found is None and self._sinks is None and not self._sliding
                    and self._bias is None):
                given.append(None)   # rows without fresh keys and values that FlashInfer does not take (_prompts)
            if getattr(pool, "fresh_k", None) is not None:
                given.append((pool.fresh_k[:1], pool.fresh_v[:1]))
            for fresh in given:
                self._chunk(layer, q, pool, table, 0, scale, out, found, fresh, bias=self._bias)

    def _warm_blocks(self, layer, queries, pool, blocks, block_size, lse):
        """Compile at load what a step's block-sparse rows launch. The first eager call with block lists over a pool,
        query geometry and list width (one of Core's warm requests) launches the block-list reader and its merge once
        for each query tile a window row of 1 .. 64 columns gets (_launch_columns), one row over the dump page with no
        block: the tiles a prompt piece or a decode row of any width takes past the budget then compile nothing on a
        request (a long prompt's first steps past the budget launched the kernel at widths no short prompt had)."""
        q = self._queries(queries, pool)
        k = int(blocks.shape[-1])
        key = ("blocks", str(q.device), tuple(q.shape[1:]), q.dtype, pool_identity(pool), bool(lse), self._sinks is not None, k,
               int(block_size))
        if key in self._warmed or not self._split_reads(pool, q):
            return
        self._warmed.add(key)
        torch = _torch()
        device = q.device
        one = lambda value, dtype: torch.tensor([value], dtype=dtype, device=device)
        q = q[:1]
        out = q.new_empty(1, q.shape[1], pool.value_dim)
        found = q.new_empty(1, q.shape[1], dtype=torch.float32) if lse else None
        scale = q.shape[-1] ** -0.5
        none = torch.full((1, k), -1, dtype=blocks.dtype, device=device)   # a row that sees no block
        tables = [torch.full((1, TABLE_WIDTH), pool.dump, dtype=torch.int32, device=device),
                  torch.full((1, 2 * TABLE_WIDTH), pool.dump, dtype=torch.int32, device=device)]
        for table in tables:
            launched = set()
            for columns in (1 << i for i in range(7)):   # 1 .. 64 columns: every query tile a row's width gets
                meta = Windows(table, one(0, torch.int32), one(0, torch.int32), one(1, torch.int32),
                               one(0, torch.int64), columns, offsets=one(0, torch.int32), bounds=[1], total=1)
                width = self._launch_columns(q, pool, meta)
                if width not in launched:
                    launched.add(width)
                    # decode rows' partitions and prompt rows' (Triton specializes a count divisible by 16 apart)
                    for parts in sorted({self.sparse_partitions, PIECE_PARTITIONS}):
                        self._windows(layer, q, pool, meta, scale, none, int(block_size), None, out, found, True,
                                      partitions=parts)

    def _launch_columns(self, q, pool, meta, fused=False, flash=False):
        """The width a launch of window rows takes: rows packed by their tokens (meta.offsets) take their widest row's
        power of two raised to the columns of the query tile it gets (tile_for), so every width up to those shares
        one kernel variant and a request whose rows are wider or narrower than any before compiles nothing after
        load. The tile, the programs and a column's bits are those of the narrower launch (the columns past a row's
        count do nothing). Rows laid out by columns (no offsets) keep their own width, and so do flash launches (one
        tile per pool whatever the width)."""
        if meta.offsets is None or flash:
            return meta.columns
        key = (str(q.device), q.shape[1], pool.kv_heads, meta.columns, fused)
        found = self._widths.get(key)
        if found is None:
            torch = _torch()
            group = q.shape[1] // pool.kv_heads
            rows = self.kernels.tile_for(meta.columns, group, torch.cuda.get_device_capability(q.device), fused)[0]
            found = self._widths[key] = min(self.kernels.MAX_COLUMNS, max(meta.columns, rows // group))
        return found

    def _fused(self, layer, q, pool, meta, scale, out, found, fresh):
        """Window rows (Windows) through one fused split-KV launch with the pool's partitions and piece."""
        pages = pool.layer_pages(layer)
        scaled = len(pages) == 4
        multipliers = pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0)
        reader = self._flash_of(pool, q, out) if self._bias is None else False   # the flash structures take no bias
        flash = {"flash": reader, "chunk": self._flash_chunk(pool, q)} if reader else {}
        if self._bias is not None:
            flash["bias"] = self._bias
        self.kernels.attend(q, pages[0], pages[1], pool.dtype, meta.tables, meta.rows, meta.starts, meta.firsts,
                            self._launch_columns(q, pool, meta, fused=True, flash=reader), pool.page,
                            counts=meta.counts, key_scales=pages[2] if scaled else None,
                            value_scales=pages[3] if scaled else None, multipliers=multipliers, scale=scale,
                            partitions=self._partitions(pool, q.device), piece=self.piece or None, out=out, lse=found,
                            fused=True, fresh=fresh, sinks=self._sinks, sliding=self._sliding, **flash)

    def _bias_prompts(self, pool, q, out):
        """Whether prompt rows and chunks with a distance bias read crit's prompt reader: its CUDA flash prompt chunk
        (the one that adds a bias) over the pool's pages, with prompt_reader prefill; else the decode's reduction."""
        return self.prompt_reader != "decode" and self._split_reads(pool, q) and pool.value_dim == pool.head_dim \
            and q.shape[-1] == pool.value_dim and self._prompt_kernel(pool, q, out).get("flash") == "cuda"

    def _prompt_kernel(self, pool, q, out):
        """crit's prompt reader for a pool: reader split's is the CUDA flash prompt chunk in one range where the
        kernel serves the pool's heads, query dtype and page kind on this GPU (cuda_prompt; a token's bits follow its
        own positions, whatever the chunk) and the outputs are in the queries' dtype (the tile writes that type),
        else the Triton prompt chunk; int8_qk chunks stay on the Triton one. Readers flash and cuda keep their own
        prompt chunks."""
        reader = self._flash_of(pool, q) if self.flash != "auto" else False   # auto: reader split's prompt reader
        if reader is not False:
            return {"flash": reader, **self._decoded(pool, reader)}
        if (self.int8_qk and pool.dtype == "int8") or out.dtype != q.dtype:
            return {"flash": False}
        key = (pool.head_dim, pool.value_dim, q.dtype, pool.dtype, str(q.device))
        found = self._prompt_kernels.get(key)
        if found is None:
            serves = getattr(self.kernels, "cuda_prompt", None)
            found = bool(serves and serves(pool.head_dim, pool.value_dim, q.dtype, pool.dtype, q.device))
            self._prompt_kernels[key] = found
        if not found:
            return {"flash": False}
        # A chunk's passes over 8-bit pages with fresh rows keep their state in the split-KV reader's partials
        # (the engine's scratch, free between launches); without them, the chunk reads in one pass (the same bits).
        workspace = self._partials() if self.partial_bytes else q.new_empty(0, dtype=_torch().float32)
        return {"flash": "cuda", "splits": 1, "workspace": workspace, **self._decoded(pool, "cuda")}

    def _decoded(self, pool, reader):
        """An nvfp4 pool's CUDA prompt chunks decode the rows they read once into the engine's scratch, the split-KV
        reader's planned partials (partial_bytes: the memory plan's, kernels_mib), and read them in segments where a
        range is longer (the kernel's decode_nvfp4 and DecodeBuffer: within a segment the bits of the tile's nvfp4
        form); nothing for other pools, readers, kernels without it, or without the planned scratch."""
        if reader != "cuda" or pool.dtype not in kv_pages.PACKED or not hasattr(self.kernels, "DecodeBuffer") or                 not self.partial_bytes or self.scratch is None:
            return {}
        if self._decode_buffer is None:
            scratch = self.scratch
            self._decode_buffer = self.kernels.DecodeBuffer(self.partial_bytes, lambda kb, vb: scratch.take(kb, vb))
        return {"decoded": self._decode_buffer}

    def _low_form(self, pool, q, out, fresh=None):
        """The low-precision arguments ({qk, pv, group}) for a prompt chunk over `pool` (prompt_precision), or None: the
        16-bit prompt reader, where none is asked, crit's kernel has no prefill_low, the call has a sliding window or a
        distance bias, or fresh 16-bit rows the form does not read (low_precision.PAGES_ONLY), the outputs are not in
        the queries' dtype, or the kernel's low_prompt() refuses the pool's heads, query dtype and page kind on this
        GPU (the reason kept for the facts)."""
        if self.prompt_precision == "16-bit" or self._sliding or self._bias is not None or out.dtype != q.dtype:
            return None
        if fresh is not None and low_precision.FORMS[self.prompt_precision][0] in low_precision.PAGES_ONLY:
            return None
        serves = getattr(self.kernels, "low_prompt", None)
        if serves is None:
            return None
        key = (pool.head_dim, pool.value_dim, q.dtype, pool.dtype, str(q.device))
        form = self._lows.get(key)
        if form is None:
            qk, pv = low_precision.FORMS[self.prompt_precision]
            group = low_precision.group_of(qk, pool.head_dim)
            why = serves(pool.head_dim, pool.value_dim, q.dtype, pool.dtype, qk, pv, q.device, group)
            form = self._lows[key] = why or {"qk": qk, "pv": pv, "group": group}
        return form if isinstance(form, dict) else None

    def _chunk(self, layer, q, pool, table, position, scale, out, lse, fresh, reader=None, bias=None):
        """One sequence's prompt chunk q at `position` (an int or a device tensor) over its page table: through
        low-prefill where _low_form() serves it, else crit's 16-bit prompt reader (reader: _prompt_kernel()'s, which
        it computes where not given; bias: a distance bias, which only the 16-bit reader takes)."""
        pages = pool.layer_pages(layer)
        scaled = len(pages) == 4
        common = dict(key_scales=pages[2] if scaled else None, value_scales=pages[3] if scaled else None,
                      multipliers=pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0),
                      scale=scale, out=out, lse=lse, fresh=fresh, sinks=self._sinks)
        low = self._low_form(pool, q, out, fresh) if bias is None else None
        if low is not None:
            if low["qk"] in low_precision.PAGES_ONLY and self.partial_bytes:   # a deep chunk's ranges keep their states in the partials
                common["workspace"] = self._partials()
            return self.kernels.prefill_low(q, pages[0], pages[1], pool.dtype, table, position, pool.page, **low,
                                            **common)
        return self.kernels.prefill(q, pages[0], pages[1], pool.dtype, table, position, pool.page,
                                    int8_qk=self.int8_qk and pool.dtype == "int8", sliding=self._sliding,
                                    **(self._prompt_kernel(pool, q, out) if reader is None else reader),
                                    **({"bias": bias} if bias is not None else {}), **common)

    def _prefill_rows(self, layer, q, pool, batch, rows, scale, out, found, fresh):
        """Prompt rows through crit's prompt reader: reader split's Triton prompt chunk takes every row in one launch
        (prefill_rows: each token the bits its row's own launch gives it), the CUDA and flash prompt chunks a row a
        launch; with `fresh` (the step's keys and values as write() got them) each row's own positions from them, the
        earlier ones from the pages."""
        pages = pool.layer_pages(layer)
        scaled = len(pages) == 4
        multipliers = pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0)
        reader = self._prompt_kernel(pool, q, out)
        ragged = getattr(self.kernels, "prefill_rows", None)
        if reader.get("flash") is False and ragged is not None and not capturing() and self._bias is None and \
                self._low_form(pool, q, out, fresh) is None:
            # crit's Triton prompt reader: every row in one launch (each token the bits its row's own launch gives
            # it), the rows' page tables made once a step.
            planned = [batch.row(r) for r in rows]
            tables = self._prompt_tables(pool, planned, q.device)
            ragged(q, pages[0], pages[1], pool.dtype, tables, [first for _, first, _, _ in planned],
                   [count for _, _, count, _ in planned], [position for _, _, _, position in planned], pool.page,
                   key_scales=pages[2] if scaled else None, value_scales=pages[3] if scaled else None,
                   multipliers=multipliers, scale=scale, out=out, lse=found,
                   int8_qk=self.int8_qk and pool.dtype == "int8", fresh=(fresh[0], fresh[1]) if fresh is not None
                   else None, sinks=self._sinks, sliding=self._sliding)
            return
        for r in rows:
            sequence, first, count, position = batch.row(r)
            span = slice(first, first + count)
            self._chunk(layer, q[span], pool, pool.device_tables.get(sequence), position, scale, out[span],
                        found[span] if found is not None else None,
                        (fresh[0][span], fresh[1][span]) if fresh is not None else None, reader,
                        self._bias[span] if self._bias is not None else None)

    def _prompt_tables(self, pool, rows, device):
        """The page tables of a step's prompt rows (sequence, first token, count, first position) as one int32
        [rows][width] tensor, made at the step's first layer and kept for the others (_windows_of's tables)."""
        key = (pool_identity(pool), getattr(pool, "steps", None), tuple(rows), str(device))
        cached = self._steps.get("prompt_tables")
        if cached is not None and cached[0] == key and key[1] is not None:
            return cached[1]
        found = _windows_of(pool, rows, device).tables
        self._steps["prompt_tables"] = (key, found)
        return found

    def shares_prompt_blocks(self, pool, heads, dtype):
        """Whether prompt rows with block lists read the blocks neighbouring tokens list once for all of them
        (paged-kv-attention's prefill_blocks): where the kernel takes the pool's pages and the engine asks its prompt
        rows no more than repeatable, through a prompt reader (a row's sums follow the lists of the tokens beside it);
        else each token's list is read apart, in the decode's reduction."""
        from crit_plugins.kernels import asks
        shares = getattr(self.kernels, "shares_blocks", None)
        if shares is None or self.mode == "torch" or self.prompt_reader == "decode" or self._sliding \
                or asks("prompt") not in (None, "repeatable") or not str(self.device).startswith("cuda"):
            return False
        key = ("shares", pool_identity(pool), heads, dtype)
        found = self._widths.get(key)
        if found is None:
            found = self._widths[key] = shares(pool.dtype, pool.head_dim, pool.value_dim, heads, pool.kv_heads,
                                               pool.page, dtype, _torch().device(self.device))
        return found

    def _shared_blocks(self, layer, q, pool, table, position, scale, blocks, block_size, out, found, live=None):
        """One prompt chunk with block lists through prefill_blocks, its merged lists in the engine's scratch."""
        pages = pool.layer_pages(layer)
        scaled = len(pages) == 4
        need = self.kernels.prefill_blocks_bytes(q.shape[0], int(blocks.shape[1]), q.shape[1], pool.kv_heads, pool.dtype,
                                                 pool.head_dim, pool.page, q.dtype, q.device,
                                                 table.shape[0] * pool.page, block_size)
        self.kernels.prefill_blocks(
            q, pages[0], pages[1], pool.dtype, table, position, pool.page, blocks, block_size,
            key_scales=pages[2] if scaled else None, value_scales=pages[3] if scaled else None,
            multipliers=pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (1.0, 1.0), scale=scale,
            out=out, lse=found, sinks=self._sinks, live=live, workspace=self.scratch.take(need))

    def _sparse_pieces(self, layer, q, pool, batch, rows, scale, blocks, block_size, out, found):
        """Prompt rows with block lists through the sparse reader: pieces of up to PIECE_TOKENS tokens, PIECE_ROWS
        pieces a launch, few partitions (each token is a program of its own already). The launches' metadata (the
        pieces' page tables, copied to the device) is made at the step's first layer and kept for the others: it
        holds the step's sequences and positions, nothing of a layer."""
        pieces = []
        for r in rows:
            sequence, first, count, position = batch.row(r)
            for at in range(0, count, PIECE_TOKENS):
                pieces.append((sequence, first + at, min(PIECE_TOKENS, count - at), position + at))
        key = (pool_identity(pool), getattr(pool, "steps", None), tuple(pieces), str(q.device))
        cached = self._steps.get("sparse_pieces")
        if cached is not None and cached[0] == key and key[1] is not None:
            metas = cached[1]
        else:
            metas = [_windows_of(pool, pieces[at:at + PIECE_ROWS], q.device) for at in range(0, len(pieces), PIECE_ROWS)]
            self._steps["sparse_pieces"] = (key, metas)
        for meta in metas:
            self._windows(layer, q, pool, meta, scale, blocks, block_size, None, out, found, True,
                          partitions=PIECE_PARTITIONS)

    def _eager(self, layer, q, pool, batch, rows, scale, blocks, block_size, parents, out, found, fresh=None):
        """Rows in torch from the pool's gathered KV: SDPA, or the masked softmax for trees, blocks and lse; with
        `fresh` (the step's keys and values as write() got them) each prompt row's own positions from them."""
        if blocks is None and parents is None and found is None and self._sinks is None and not self._sliding \
                and self._bias is None:
            _gathered(layer, q, pool, batch, rows, scale, out, fresh)
            return
        for r in rows:
            sequence, first, count, position = batch.row(r)
            own = fresh if batch.prompt_row(r) else None
            keys, values = _with_fresh(pool.gather(layer, sequence, position + count), own, first, count)
            span = slice(first, first + count)
            windows_dense(q[span], keys, values, position, scale, blocks[span] if blocks is not None else None,
                          block_size, parents[span] if parents is not None else None, out[span],
                          found[span] if found is not None else None, sinks=self._sinks, sliding=self._sliding,
                          bias=self._bias[span] if self._bias is not None else None)

    # -- FlashInfer ------------------------------------------------------------------------------------------------------
    def _flashinfer_rows(self, layer, q, pool, batch, rows, scale, out):
        plans = self._flashinfer_plan(pool, batch, rows, q, scale)
        pages = pool.layer_pages(layer)
        k_scale, v_scale = pool.scale_values[pool.layers[layer]] if pool.dtype == "fp8" else (None, None)
        for index, wrapper in plans:
            got = wrapper.run(_take(q, index).contiguous(), pages[:2], k_scale=k_scale, v_scale=v_scale)
            _place(out, got, index)
        _flashinfer_kept(q.device)

    def _flashinfer_plan(self, pool, batch, chosen, q, scale):
        """The step's FlashInfer plans for the chosen rows, made at its first layer (a step is one reserve())."""
        torch = _torch()
        key = (pool_identity(pool), pool.steps, q.shape[1], tuple(chosen))
        cached = self._steps.get("flashinfer")
        if cached is not None and cached[0] == key:
            return cached[1]
        if capturing():
            raise RuntimeError("FlashInfer plans a step on the host: a captured step reads its window rows through "
                               "the split-KV reader (a pool with step buffers, or decode \"split\") and keeps prompt "
                               "rows out of the capture")
        rows = {r: batch.row(r) for r in chosen}
        one = [r for r in chosen if rows[r][2] == 1] if True in self._wrappers else []
        # FlashInfer's prefill picks its query tile from the average (query rows x query heads per KV head) of the
        # rows it plans together: rows planned in groups that would each get the same tile alone keep their own bits.
        group_size = q.shape[1] // pool.kv_heads
        classes = {}
        for r in chosen:
            if r not in one:
                classes.setdefault(_prefill_tile(rows[r][2] * group_size, pool.head_dim), []).append(r)
        plans = []
        for group, kind in [(one, True)] + [(classes[c], c) for c in sorted(classes)]:
            if not group:
                continue
            index = [t for r in group for t in range(rows[r][1], rows[r][1] + rows[r][2])]
            index = (index[0], index[0] + len(index)) if index == list(range(index[0], index[0] + len(index))) else \
                torch.tensor(index, dtype=torch.int64, device=q.device)
            tables = [(rows[r][3] + rows[r][2], pool.table(rows[r][0])[:math.ceil((rows[r][3] + rows[r][2]) / pool.page)])
                      for r in group]
            plans.append((index, self._flashinfer(pool, group, tables, rows, q.shape[1], q.dtype, scale, q.device,
                                                  kind)))
        self._steps["flashinfer"] = (key, plans)
        return plans

    def _flashinfer(self, pool, group, found, rows, heads, dtype, scale, device, kind):
        """The wrapper of `kind` (True: decode, else a prefill tile class) planned for the group's rows."""
        torch = _torch()
        wrapper = self._wrappers[kind]
        indptr, indices, last = [0], [], []
        for length, table in found:
            indices += table
            indptr.append(len(indices))
            last.append(length - (len(table) - 1) * pool.page)
        indptr = torch.tensor(indptr, dtype=torch.int32)
        last = torch.tensor(last, dtype=torch.int32)
        indices = torch.tensor(indices, dtype=torch.int32).to(device)
        storage = pool.k.dtype
        if kind is True:
            wrapper.plan(indptr, indices, last, heads, pool.kv_heads, pool.head_dim, pool.page,
                         pos_encoding_mode="NONE", q_data_type=dtype, kv_data_type=storage, sm_scale=scale,
                         fixed_split_size=max(1, SPLIT_TOKENS // pool.page))
        else:
            qo = [0]
            for r in group:
                qo.append(qo[-1] + rows[r][2])
            # Prompt rows bring their own parallelism: no KV split (batch invariant, and no partial-result buffers
            # that outgrow the workspace on long chunks).
            wrapper.plan(torch.tensor(qo, dtype=torch.int32), indptr, indices, last, heads, pool.kv_heads,
                         pool.head_dim, pool.page, causal=True, pos_encoding_mode="NONE", sm_scale=scale,
                         q_data_type=dtype, kv_data_type=storage, disable_split_kv=True)
        return wrapper

    # -- what reads what -------------------------------------------------------------------------------------------------
    def _queries(self, queries, pool):
        torch = _torch()
        dtype = torch.float16 if pool.dtype == "fp16" else torch.bfloat16
        return queries if queries.dtype == dtype and queries.stride(-1) == 1 else queries.to(dtype).contiguous()

    def _split_reads(self, pool, q):
        """crit's split-KV reader reads this pool: the widths its launches take (the kernel's head_chunk: powers of two
        of 16 to 512, a 512-wide head in four chunks of 128; a kernel without it, 16 to 256)."""
        if self.kernels is None or not q.is_cuda or pool.dtype not in kv_pages.KERNEL_KINDS \
                or q.shape[1] % pool.kv_heads:
            return False
        chunk = getattr(self.kernels, "head_chunk", None)
        if chunk is not None:
            return bool(chunk(pool.head_dim, pool.value_dim))
        return (_power_of_two(pool.head_dim) and _power_of_two(pool.value_dim)
                and 16 <= pool.head_dim <= 256 and 16 <= pool.value_dim <= 256)

    def _flashinfer_reads(self, pool, q):
        """FlashInfer serves (its wrappers were made) and reads this pool's pages."""
        if not self._wrappers or pool.dtype not in ("bf16", "fp16", "fp8") or pool.head_dim not in (64, 128, 256) \
                or pool.value_dim != pool.head_dim:
            return False
        return True

    def _flash_of(self, pool, q, out=None):
        """The reader of a pool's window rows: False (split), True (flash) or "cuda"; reader auto takes "cuda" where
        crit's CUDA flash tile takes the pool (the kernel's cuda_prompt: 64-, 128- or 256-wide heads, keys and values
        of one width, BF16 queries (FP16 over fp16 pages), compute capability 8.0 or newer) and the call's outputs are
        in the queries' dtype (the tile writes that type), the split-KV reader elsewhere: one reader for a pool's rows
        written in one dtype, which an engine keeps for a layer's steps and rounds. An nvfp4 pool reads through the CUDA
        tile as the other kinds do (its packed rows staged and converted a block at a time), never through the Triton
        flash structures (they read byte-wide codes): reader flash takes the split reader for it."""
        if pool.dtype in kv_pages.PACKED and self.flash is True:
            return False
        if self.flash != "auto":
            return self.flash
        if out is not None and out.dtype != q.dtype:
            return False
        key = (pool.head_dim, pool.value_dim, pool.dtype, str(q.device))
        found = self._readers.get(key)
        if found is None:
            torch = _torch()
            dtype = torch.float16 if pool.dtype == "fp16" else torch.bfloat16
            takes = (self.kernels is not None and q.is_cuda and pool.dtype in kv_pages.KERNEL_KINDS and
                     hasattr(self.kernels, "cuda_prompt") and
                     self.kernels.cuda_prompt(pool.head_dim, pool.value_dim, dtype, pool.dtype, q.device))
            found = self._readers[key] = "cuda" if takes else False
        return found

    def _flash_chunk(self, pool, q):
        """Positions a split of every flash launch over a pool (reader flash or cuda): the kernel's for the pool's
        geometry (its tuning's, else its rule: flash_chunk(), cuda_chunk()), fixed per pool, never by the batch."""
        reader = self._flash_of(pool, q)
        key = (reader, pool.kv_heads, pool.dtype, pool.head_dim, pool.value_dim, q.shape[1], pool.page)
        if key not in self._parts:
            chunks = self.kernels.cuda_chunk if reader == "cuda" else self.kernels.flash_chunk
            self._parts[key] = chunks(pool.head_dim, pool.value_dim, q.shape[1], pool.kv_heads, pool.page, pool.dtype)
        return self._parts[key]

    def _partitions(self, pool, device):
        """The KV partitions of every split-KV launch over a pool: fixed per pool and device, never by the batch (the
        option's, else the kernel's for the pool's geometry: its tuning's, else its rule)."""
        key = (str(device), pool.kv_heads, pool.dtype, pool.head_dim, pool.value_dim)
        if key not in self._parts:
            self._parts[key] = self.partitions or self.kernels.partitions(device, pool.kv_heads, pool.dtype,
                                                                          pool.head_dim, pool.value_dim)
        return self._parts[key]


# -- torch -------------------------------------------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def _power_of_two(n):
    return n > 0 and n & (n - 1) == 0


_FLASHINFER = []


def _flashinfer_installed():
    """Whether FlashInfer imports here. One that fails on import (OSError: its workspace folder under the user's
    cache cannot be made) serves as an absent one does: the engine's own readers."""
    if not _FLASHINFER:
        try:
            import flashinfer  # noqa: F401
            _FLASHINFER.append(True)
        except (ImportError, OSError):
            _FLASHINFER.append(False)
    return _FLASHINFER[0]


# The page tables of a step's window rows are this many pages wide or a multiple of it: a launch compiled at load
# reads them whatever their rows' lengths (the kernel specializes a stride of 1 and multiples of 16 apart).
TABLE_WIDTH = 16


def _flashinfer_kept(device):
    """FlashInfer's own process caches on `device` (flashinfer.utils' buffers by name: the ALiBi slopes its run makes
    whether a call reads them or not, its workspaces), named as the process's (crit_plugins.memory's process): they
    outlive every engine by FlashInfer's design, and a closed engine's close is measured without them."""
    utils = sys.modules.get("flashinfer.utils")
    if utils is None:
        return
    from crit_plugins.memory import of
    for cache in (getattr(utils, "_cache_buf", {}), getattr(utils, "_stream_cache_buf", {})):
        for key, buf in list(cache.items()):
            if getattr(buf, "device", None) == device:
                of(device).process("flashinfer", ".".join(str(k) for k in key), buf)


def _windows_of(pool, rows, device):
    """Windows of host rows (sequence, first token, count, first position), their tables and metadata in one copy to
    the device each, which waits for nothing the device still runs, their partials packed by their tokens. Not under a
    capture (host values)."""
    torch = _torch()
    if capturing():
        raise RuntimeError("window rows' metadata crosses from the host: a captured step reads its window rows "
                           "through the pool's step buffers, a captured round through its round tables")
    tables = [pool.table(sequence)[:math.ceil((position + count) / pool.page)] for sequence, _, count, position in rows]
    # The tables' width in multiples of TABLE_WIDTH (the dump page past each row's own): every launch's table stride
    # falls in one of the kernel's specializations, whatever the rows' lengths (DeviceAttention._warm compiles it).
    grid = torch.full((len(rows), -(-max(len(t) for t in tables) // TABLE_WIDTH) * TABLE_WIDTH), pool.dump,
                      dtype=torch.int32)
    for i, t in enumerate(tables):
        grid[i, :len(t)] = torch.tensor(t, dtype=torch.int32)
    counts = [count for _, _, count, _ in rows]
    offsets = [sum(counts[:i]) for i in range(len(rows))]
    meta = torch.tensor([[first, count, position, offset] for (_, first, count, position), offset in zip(rows, offsets)],
                        dtype=torch.int64)
    grid, meta = grid.to(device, non_blocking=True), meta.to(device, non_blocking=True)
    widest = max(counts)
    # Launch widths in powers of two (fewer kernel variants); a column's bits do not depend on its launch's width.
    return Windows(grid, torch.arange(len(rows), dtype=torch.int32, device=device), meta[:, 0].to(torch.int32),
                   meta[:, 1].to(torch.int32), meta[:, 2].contiguous(), 1 << (widest - 1).bit_length(),
                   offsets=meta[:, 3].to(torch.int32), bounds=counts, total=sum(counts))


def _prefill_tile(packed, head_dim):
    """The query tile FlashInfer's prefill plan gives rows of `packed` query rows (tokens x query heads per KV head)
    on average: 128 past 64 (head dims under 256), 64 past 16, else 16."""
    if packed > 64 and head_dim < 256:
        return 128
    return 64 if packed > 16 else 16


def _take(q, index):
    return q[index[0]:index[1]] if isinstance(index, tuple) else q.index_select(0, index)


def _place(out, found, index):
    if isinstance(index, tuple):
        out[index[0]:index[1]] = found
    else:
        out.index_copy_(0, index, found)


def _fresh(pool, layer, tokens, blocks=None, parents=None):
    """The step's keys and values as write() got them, where the pool keeps them (attention-state's FP8 and INT8
    pages, a prompt step) and the step's prompt rows read them (not with block lists or a draft tree), else None."""
    if blocks is not None or parents is not None:
        return None
    read = getattr(pool, "fresh_rows", None)
    return read(layer, tokens) if callable(read) else None


def _with_fresh(gathered, fresh, first, count):
    """A row's gathered keys and values, a prompt row's (`fresh` given: the caller passes it for prompt rows only) with
    its own last `count` positions from `fresh` (tokens first ..)."""
    if fresh is None:
        return gathered
    keys, values = gathered
    keys, values = keys.clone(), values.clone()
    keys[-count:] = fresh[0][first:first + count].to(keys.dtype)
    values[-count:] = fresh[1][first:first + count].to(values.dtype)
    return keys, values


def _gathered(layer, queries, pool, batch, rows, scale, out, fresh=None):
    """Each row's KV gathered from the pool (a prompt row's own positions from `fresh` where given), multiplied by
    torch's SDPA."""
    torch = _torch()
    heads = queries.shape[1]
    for r in rows:
        sequence, first, count, position = batch.row(r)
        own = fresh if batch.prompt_row(r) else None
        keys, values = _with_fresh(pool.gather(layer, sequence, position + count), own, first, count)
        q = queries[first:first + count].transpose(0, 1).unsqueeze(0).to(keys.dtype)
        k, v = keys.transpose(0, 1).unsqueeze(0), values.transpose(0, 1).unsqueeze(0)
        # One token sees every position held (no mask); a chunk from position 0 is plain causal; only a later chunk
        # needs the offset mask. Without a mask torch's fused kernels serve the row.
        mask, causal = None, count > 1 and position == 0
        if count > 1 and position > 0:
            seen = torch.arange(position + count, device=queries.device)
            mask = seen[None, :] <= (position + torch.arange(count, device=queries.device))[:, None]
        found = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                                                 scale=scale, enable_gqa=heads != keys.shape[1])
        out[first:first + count] = found[0].transpose(0, 1).to(out.dtype)


def ancestors(parents, live):
    """[rows][columns] parent columns (-1 for none) -> each column's ancestors and itself as a 64-bit mask (bit j:
    column j), by pointer jumping on the device (capture-safe)."""
    torch = _torch()
    rows, cols = parents.shape
    column = torch.arange(cols, device=parents.device)
    one = torch.ones((), dtype=torch.int64, device=parents.device)
    anc = torch.where(live, one << column[None, :], 0)
    par = torch.where(live, parents.long(), -1)
    for _ in range(cols):
        has = par >= 0
        anc = anc | torch.where(has, one << par.clamp(min=0), 0)
        par = torch.where(has, parents.long().gather(1, par.clamp(min=0)), -1)
    return anc


def _visible(n, first, counts, columns, anc, member):
    """[rows][columns][positions]: what each column sees of positions n ([rows][positions] or [positions])."""
    torch = _torch()
    n = n if n.dim() == 2 else n[None, :]
    col = torch.arange(columns, device=n.device)
    held = n < (first + counts)[:, None]                                       # [R, N]
    if anc is None:
        seen = n[:, None, :] <= (first[:, None] + col[None, :])[:, :, None]   # [R, C, N]
    else:
        w = n - first[:, None]
        inside = (w >= 0) & (w < counts[:, None])
        bit = (anc[:, :, None] >> w.clamp(0, 63)[:, None, :]) & 1
        seen = (n < first[:, None])[:, None, :] | (inside[:, None, :] & (bit != 0))
    seen = seen & held[:, None, :]
    if member is not None:
        seen = seen & member
    return seen


def windows_torch(layer, q, pool, meta, scale, blocks, block_size, parents, out, found, extent=None, fresh=None,
                  sinks=None, sliding=0, bias=None, origin=0):
    """Window rows (Windows) in FP32 torch over the pool's page tables, a masked online softmax over passes of CHUNK
    positions up to `extent` (the positions the rows reach, a host number; None: every position the tables hold, as a
    capture needs): no host work, the plain arithmetic the split-KV reader is tested against. fresh: (keys, values,
    shift, first) of prompt chunks: a row's positions from first on read from keys[position - shift] instead of the
    pages (shift and first int64 on the device, one a row or one for every row). sinks: FP32 [heads] sink logits,
    each one more position with no value, folded in after the passes. sliding: each column sees the sliding
    positions up to its own (0: all). bias: FP32 [tokens][heads][extent], each token's score added for the positions
    0 .. extent - 1 behind its own. origin: a host bound below every row's first position (0: none), from which a
    sliding window's passes start (a pass before every column's window sees nothing and leaves the sums as they were,
    so skipping it keeps the bits; in a capture every pass runs)."""
    torch = _torch()
    device = q.device
    R, C = int(meta.starts.shape[0]), meta.columns
    hq, d = q.shape[1], q.shape[2]
    hkv, dv = pool.kv_heads, pool.value_dim
    g = hq // hkv
    col = torch.arange(C, device=device)
    counts = meta.counts.long().clamp(max=C) if meta.counts is not None else \
        torch.full((R,), C, dtype=torch.int64, device=device)
    first = meta.firsts.long()
    live = col[None, :] < counts[:, None]
    tokens = q.shape[0]
    tok = torch.where(live, meta.starts.long()[:, None] + col[None, :], tokens)            # dead -> a scratch row
    qq = torch.cat([q, q.new_zeros(1, hq, d)]).index_select(0, tok.reshape(-1)).float().view(R, C, hkv, g, d)
    bb = None
    if bias is not None:   # each column's own rows of the bias (a dead column's zeros)
        bb = torch.cat([bias, bias.new_zeros(1, hq, bias.shape[2])]).index_select(0, tok.reshape(-1)) \
            .view(R, C, hkv, g, bias.shape[2])
    anc = None
    if parents is not None:
        flat = torch.cat([parents.reshape(-1).long(), parents.new_full((1,), -1).long()])
        anc = ancestors(flat.index_select(0, tok.reshape(-1)).view(R, C), live)
    tables = meta.tables.index_select(0, meta.rows.long())
    width = tables.shape[1]
    if extent is None or capturing():
        extent = width * pool.page
    extent = max(CHUNK, math.ceil(min(extent, width * pool.page) / CHUNK) * CHUNK)
    bitmap = None
    if blocks is not None:
        nblk = math.ceil(extent / block_size)
        listed = torch.cat([blocks, blocks.new_full((1, blocks.shape[1]), -1)]).index_select(0, tok.reshape(-1)).long()
        bitmap = torch.zeros(R * C, nblk + 1, dtype=torch.bool, device=device).view(R, C, nblk + 1)
        bitmap.view(R * C, nblk + 1).scatter_(1, torch.where((listed >= 0) & (listed < nblk), listed + 1, 0), True)
    outs, sums = [], []
    # Row by row and column by column, each pass the same shapes whatever the rows and columns beside it: a column's
    # bits are its own. A pass past a column's positions sees nothing and leaves its sums as they were.
    begin = max(0, origin - sliding + 1) // CHUNK * CHUNK if sliding and not capturing() else 0
    for r in range(R):
        m = [torch.full((hkv, g), float("-inf"), device=device) for _ in range(C)]
        l = [torch.zeros(hkv, g, device=device) for _ in range(C)]
        acc = [torch.zeros(hkv, g, dv, device=device) for _ in range(C)]
        for s0 in range(min(begin, extent - CHUNK), extent, CHUNK):
            n = torch.arange(s0, s0 + CHUNK, device=device)
            page = tables[r, (n // pool.page).clamp(max=width - 1)]
            keys, values = pool.rows_at(layer, page.long() * pool.page + n % pool.page)        # [N, hkv, d]
            if fresh is not None:
                own = r if fresh[2].numel() > 1 else 0
                at = n - fresh[2][own]
                inside = ((n >= fresh[3][own]) & (at >= 0) & (at < fresh[0].shape[0]))[:, None, None]
                at = at.clamp(0, fresh[0].shape[0] - 1)
                keys = torch.where(inside, fresh[0].index_select(0, at).float(), keys)
                values = torch.where(inside, fresh[1].index_select(0, at).float(), values)
            member = bitmap[r][:, 1 + n // block_size][None] if bitmap is not None else None
            seen = _visible(n, first[r:r + 1], counts[r:r + 1], C, anc[r:r + 1] if anc is not None else None,
                            member)[0] & live[r][:, None]
            if sliding:
                seen = seen & (n[None, :] > (first[r] + col)[:, None] - sliding)
            for c in range(C):
                s = torch.einsum("kgd,nkd->kgn", qq[r, c], keys) * scale
                if bb is not None:
                    s = s + _distance(torch, bb[r, c], (first[r] + c) - n)
                s = s.masked_fill(~seen[c][None, None, :], float("-inf"))
                top = torch.maximum(m[c], s.amax(-1))
                sub = torch.where(top == float("-inf"), 0.0, top)
                p = torch.exp(s - sub[..., None])
                alpha = torch.exp(m[c] - sub)
                l[c] = l[c] * alpha + p.sum(-1)
                acc[c] = acc[c] * alpha[..., None] + torch.einsum("kgn,nkd->kgd", p, values)
                m[c] = top
        for c in range(C):
            if sinks is not None:
                m[c], l[c], acc[c] = _sink_fold(m[c], l[c], acc[c], sinks.view(hkv, g))
            outs.append(torch.where(l[c][..., None] > 0, acc[c] / l[c].clamp(min=1e-30)[..., None], 0.0))
            sums.append(torch.where(l[c] > 0, m[c] + torch.log(l[c].clamp(min=1e-30)), float("-inf")))
    o = torch.stack(outs).view(R * C, hq, dv)
    index = tok.reshape(-1)
    target = torch.cat([out, out.new_zeros(1, hq, dv)])
    target.index_copy_(0, index, o.to(out.dtype))
    out.copy_(target[:tokens])
    if found is not None:
        target = torch.cat([found, found.new_zeros(1, hq)])
        target.index_copy_(0, index, torch.stack(sums).view(R * C, hq))
        found.copy_(target[:tokens])


def _sink_fold(m, l, acc, sink):
    """A sink logit (one a head, shaped as m) into an online softmax's final state (m, l, acc[..., dv]) as one more
    position with no value."""
    torch = _torch()
    top = torch.maximum(m, sink)
    sub = torch.where(top == float("-inf"), 0.0, top)
    keep = torch.exp(m - sub)
    return top, l * keep + torch.exp(sink - sub), acc * keep[..., None]


def _distance(torch, rows, behind):
    """[.., n]: each position's score from a token's bias rows [.., extent] by how far behind the token it is
    (behind [n]; 0 outside 0 .. extent - 1)."""
    extent = rows.shape[-1]
    inside = (behind >= 0) & (behind < extent)
    index = behind.clamp(0, extent - 1).expand(*rows.shape[:-1], -1)
    return torch.where(inside, rows.gather(-1, index), 0.0)


def _listed(blocks, block_size, n):
    """[tokens][positions] bool: which of the ascending positions n lie in a token's listed blocks (-1: none)."""
    torch = _torch()
    listed, last = blocks.long(), int(n[-1]) // block_size + 1
    held = torch.zeros(blocks.shape[0], last + 1, dtype=torch.bool, device=n.device)       # a token's blocks, past 0
    held.scatter_(1, torch.where((listed >= 0) & (listed < last), listed + 1, 0), True)
    return held[:, 1 + n // block_size]


def windows_dense(q, keys, values, position, scale, blocks, block_size, parents, out, found, sinks=None, sliding=0,
                  bias=None):
    """One row of tokens at positions position.. over its gathered keys [n][kv_heads][dim] and values, in FP32: causal,
    or within the row's draft tree (parents), and within each token's listed blocks."""
    torch = _torch()
    count, hq, d = q.shape
    hkv = keys.shape[1]
    g = hq // hkv
    n = torch.arange(keys.shape[0], device=q.device)
    first = torch.tensor([position], device=q.device)
    counts = torch.tensor([count], device=q.device)
    anc = None
    if parents is not None:
        anc = ancestors(parents.reshape(1, count), torch.ones(1, count, dtype=torch.bool, device=q.device))
    member = None
    if blocks is not None:
        member = _listed(blocks, block_size, n)[None]                                      # [1, count, n]
    seen = _visible(n, first, counts, count, anc, member)[0]                               # [count, n]
    if sliding:
        seen = seen & (n[None, :] > (position + torch.arange(count, device=q.device))[:, None] - sliding)
    qq = q.float().view(count, hkv, g, d)
    s = torch.einsum("ckgd,nkd->ckgn", qq, keys.float()) * scale
    if bias is not None:   # bias [count][heads][extent]: each token's own rows by how far behind it a position is
        behind = (position + torch.arange(count, device=q.device))[:, None] - n[None, :]          # [count, n]
        rows = bias.float().view(count, hkv, g, -1)
        s = s + torch.stack([_distance(torch, rows[c], behind[c]) for c in range(count)])
    s = s.masked_fill(~seen[:, None, None, :], float("-inf"))
    top = s.amax(-1)
    if sinks is not None:   # one more position with no value a head
        top = torch.maximum(top, sinks.view(1, hkv, g))
    sub = torch.where(top == float("-inf"), 0.0, top)
    p = torch.exp(s - sub[..., None])
    total = p.sum(-1)
    if sinks is not None:
        total = total + torch.exp(sinks.view(1, hkv, g) - sub)
    o = torch.einsum("ckgn,nkd->ckgd", p, values.float()) / total.clamp(min=1e-30)[..., None]
    out.copy_(torch.where(total[..., None] > 0, o, 0.0).view(count, hq, -1).to(out.dtype))
    if found is not None:
        found.copy_(torch.where(total > 0, top + torch.log(total.clamp(min=1e-30)), float("-inf")).view(count, hq))
