"""Paged KV of many sequences on a device, in torch: the kv_cache slot's device form (crit_plugins.device).

A pool keeps every layer's keys and values in pages of `page` tokens ([layers][pages][page][kv_heads][dim]) and each
sequence's page table. reserve(batch) gives each of a step's tokens its slot (page * page_size + offset) at its
position, taking free pages as a sequence grows and copying a page a fork still shares before it is written
(copy on write), so a forked prefix stays shared until one of them diverges. write() stores a layer's keys and values
at their slots, keep() sets a sequence's valid length after a step (a verify window's accepted rows kept, the rest
rolled back) and frees the pages past it, and gather() returns a sequence's first n positions as contiguous rows for an
attention kernel that reads them so.

Page types: BF16, FP16, FP32; FP8 E4M3 with the layer's key and value scales ("fp8", stored = value / scale); FP8 E4M3
with one FP32 scale per position and KV head ("fp8:row", its absolute maximum over 448, the quotient rounded to the
nearest E4M3 value: fp8_rows); INT8 with one FP32 scale per position and KV head ("int8", its absolute maximum over 127,
rounded to the nearest code, ties to even: int8_rows); NVFP4 with one FP32 scale per position and KV head ("nvfp4",
quality mode speed's: a row of dim values stored in dim / 2 + dim / 16 bytes, its E2M1 codes two a byte and an E4M3
scale per 16 values, under the row's FP32 scale, crit_plugins.encodings.nvfp4_kv_rows, the NVFP4 host codec's block
rule at a global scale of the row's own; dim a multiple of 16). A pool given crit's paged-kv-attention kernels writes
through them (one launch for keys and values, the same codes and scales as the torch rules here), else in torch.

Captured decode rounds (crit_plugins.device DEVICE_EXTENSIONS "rounds:kv_cache"): bind(slot, sequence, capacity) takes
the sequence's pages up to `capacity` positions and puts its page table in round_tables[slot], a device tensor at a
fixed address; reserve(RoundBatch) then computes every token's slot on the device from those tables and the batch's
positions, write() stores there, and commit_round(view) sets each slot's valid length to the round's frontier on the
device (round_lengths; a held row, n_emitted 0, keeps the length start_round(view) found). A token no bound sequence
holds (an unbound slot, a position past the capacity) and a write's slot below 0 land on the dump page, one page past
the sequences' (index `pages`), which no table holds for a sequence and no borrower is lent; every unused entry of a
round's or a step's page table points there. unbind(slot) reads the length back and frees the pages past it.

Every sequence's arithmetic depends only on its own pages, so a step's rows decode the same batched as alone.

Sliding windows (sliding=W, the layers of a pool whose tokens see only their last W positions): each sequence keeps a
ring of `ring` = ceil((W + span) / page) + 1 pages, span the most positions a row writes in one step (a prompt chunk, a
verify window), and logical page p (positions p * page ..) lives in ring page p mod ring. The page tables the
attention reads (device_tables, the step buffers', the rounds', the prompt chunk's) are the ring expanded to the
logical pages, `table_pages` = ceil(positions / page) wide: a position older than the window aliases a newer one's
page, which the window never shows (the attention reads such a pool with its sliding window). So a sequence holds at
most `ring` pages whatever its length, and a captured round (bind) needs no page past the ring. keep() frees no page
of a sequence that has wrapped its ring (its pages hold the window), and a fork shares the ring until either writes.

Lending: the pool's page tensors and `spare` bytes after them are one allocation (`memory`), pages are taken lowest
first, and every page at or past the floor (one past the highest page in use) holds no KV. A device expert cache
borrows that memory (lendable(): the allocation, each page tensor's place in it, the spare bytes, the floor) and hears of
the floor through on_reserve(callback): before a page at or past the bound it last returned is handed out, and after the
floor falls to its low bound, so it reclaims a slot before the pages under it are written.

Room: a pool whose pages are all in use asks on_exhausted(callback)'s callback for some before it fails: Core's
prompt cache (crit_plugins.prompt_cache) closes the sequence it kept longest ago, so kept sequences never cost a
request its pages.
"""
from crit_plugins.device import capturing
import heapq
import math

DTYPES = ("bf16", "fp16", "fp32", "fp8", "fp8:row", "int8", "nvfp4")
# Page types whose codes carry an FP32 scale per position and KV head beside them.
ROW_SCALED = ("fp8:row", "int8", "nvfp4")
# Page types crit's paged-kv-attention kernels read and write (FP32 pages are torch's).
KERNEL_KINDS = ("bf16", "fp16", "fp8", "fp8:row", "int8", "nvfp4")
# Page types that store keys and values at a lower precision than the projections gave them: a prompt chunk's own
# keys and values are kept fresh beside them for its attention (fresh_rows).
QUANTIZED = ("fp8", "fp8:row", "int8", "nvfp4")
# Page types that pack a row's values below a byte each: a row is stored_width(dim) bytes, not dim values.
PACKED = ("nvfp4",)
ELEMENT = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8": 1, "fp8:row": 1, "int8": 1, "nvfp4": 1}   # bytes a stored element


def stored_width(dim, dtype):
    """The elements a row of `dim` values takes in a page of `dtype`: dim, or for nvfp4 dim / 2 code bytes and dim / 16
    block scales."""
    dim = int(dim)
    if dtype in PACKED:
        if dim % 16:
            raise ValueError(f"nvfp4 pages hold rows of a multiple of 16 values, not {dim}")
        return dim // 2 + dim // 16
    return dim


def position_bytes(layers, kv_heads, head_dim, dtype="bf16", value_dim=None):
    """The device bytes one position takes in a pool of `layers` layers (KVPool's arguments): its keys and values at
    the page type's width and, for a row-scaled type, their FP32 scales: what the plugin's facts() count a token,
    priced without making the pool (a model plugin's resolve()). value_dim 0: a pool of keys only."""
    if dtype not in DTYPES:
        raise ValueError(f"a KV pool stores {', '.join(DTYPES)}, not {dtype!r}")
    values = head_dim if value_dim is None else int(value_dim)
    found = int(layers) * int(kv_heads) * (stored_width(head_dim, dtype) + stored_width(values, dtype)) * ELEMENT[dtype]
    if dtype in ROW_SCALED:
        found += 2 * int(layers) * int(kv_heads) * 4
    return found


# An elastic pool backs its pages BACK at a time (4,096 tokens of 16-token pages).
BACK = 256


class FreshBuffer:
    """A prompt chunk's keys and values as the projections gave them, one buffer for a plugin's pools: `data` the
    uint8 device buffer, `tag` (pool, layer, tokens, reserve) of the write that holds it now, so a pool reads it only
    while its own write of that layer and step is the last one."""

    def __init__(self, data):
        self.data, self.tag = data, None


TABLE_FLOOR = 256    # the least entries of a sequence's kept device table
TABLE_SPARES = 64    # closed sequences' table buffers kept for the next ones


class KVPool:
    """window: the most tokens of a window row (a decode row: a decode token or a verify window, which the attention
    plugins' split-KV reader reads) the step buffers hold; a row's phase is the batch's (StepBatch.prompt_row), so a
    prompt chunk of any length is a prompt row. step_rows > 0 keeps a step's buffers at fixed
    addresses (step buffers): reserve() writes the slots of up to step_tokens tokens, and the first token, column
    count, first position, first partial row and page table of up to step_rows window rows (`windows`, in row order),
    into the same device tensors every step, so a model can capture a decode step in a CUDA graph and replay it after
    the next reserve(). round_rows: the round slots bind() may use (DEVICE_EXTENSIONS "rounds:kv_cache"). kernels:
    crit's paged-kv-attention module, or None (torch)."""

    def __init__(self, layers, kv_heads, head_dim, tokens, device, dtype="bf16", *, page=16, value_dim=None,
                 step_rows=0, step_tokens=0, window=16, round_rows=8, kernels=None, spare=0, fresh=None, sliding=0,
                 span=None, positions=None, elastic=False, host_bytes=0, stride=1):
        """spare: bytes after the pages, in the same allocation, that no page uses: a borrower's own (lendable()).
        elastic: the pages in one elastic range of the device's memory (crit_plugins.memory) of which only the pages
        sequences hold are backed, BACK pages of every layer at a time: a pool sized for the longest context takes
        device memory as its sequences grow and gives it back as they close, asking the device's givers (an expert
        cache) for the bytes first (the device memory's need()); a device that has none left refuses the page as a
        pool whose pages are all in use does. Such a pool lends nothing (spare is 0): what it does not hold is the
        device's. Where the driver has no virtual memory API it is one allocation as before.
        fresh: a FreshBuffer (the kv_cache plugin's, declared in its memory()) a pool of FP8 or INT8 pages keeps a
        prompt chunk's keys and values in, in the compute dtype, as write() was given them (fresh_rows). sliding: the
        layers' sliding window (0: none), which makes each sequence a ring of pages (the module's description); span:
        the most positions a row writes in one step (default: max(window, 64)); positions: the most positions a
        sequence reaches, the page tables' width (default: the pool's tokens; required with sliding). stride
        (kv:stride): the positions a stored row stands for, a divisor of the page: a pool of keys only that keeps one
        row for each block of `stride` positions (an indexer's block keys). Sequences, lengths, page tables and the
        slots reserve() and slots_at() give are of positions as in every pool; a page holds page / stride rows, and
        write(), rows_at() and layer_pages() take the rows stored_rows() makes of the slots."""
        import torch
        if dtype not in DTYPES:
            raise ValueError(f"a KV pool stores {', '.join(DTYPES)}, not {dtype!r}")
        if kv_heads < 1 or head_dim < 1 or tokens < 1 or page < 1 or spare < 0 or window < 1:
            raise ValueError("a KV pool has heads, a head dimension, tokens, a page size and a window of a token or more")
        self.stride = int(stride)
        if self.stride < 1 or page % self.stride or (self.stride > 1 and (value_dim != 0 or sliding)):
            raise ValueError(f"a pool of one row every {stride} positions keeps keys only (value_dim 0) over pages of a "
                             f"multiple of them ({page}), and no sliding window")
        self.torch = torch
        self.layers = {layer: i for i, layer in enumerate(layers)}
        # value_dim 0: a pool of keys only (an indexer's keys, a per-block row cache).
        self.kv_heads, self.head_dim = kv_heads, head_dim
        self.value_dim = head_dim if value_dim is None else int(value_dim)
        # The elements a stored key and value row take (stored_width): the dims, but for nvfp4's packed bytes.
        self.k_width, self.v_width = stored_width(head_dim, dtype), stored_width(self.value_dim, dtype)
        self.page, self.device, self.dtype = page, torch.device(device), dtype
        self.storage = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
                        "fp8": torch.float8_e4m3fn, "fp8:row": torch.float8_e4m3fn, "int8": torch.int8,
                        "nvfp4": torch.uint8}[dtype]
        self.compute = torch.float32 if dtype == "fp32" else (torch.float16 if dtype == "fp16" else torch.bfloat16)
        self.pages = math.ceil(tokens / page)
        self.sliding = int(sliding or 0)
        if self.sliding < 0:
            raise ValueError("a sliding window is 0 (none) or a number of positions")
        if self.sliding and not positions:
            raise ValueError("a sliding pool's page tables cover `positions`: give the most positions a sequence reaches")
        self.span = int(span or max(int(window), 64))
        self.ring = math.ceil((self.sliding + self.span) / page) + 1 if self.sliding else 0
        # The logical pages a sequence's table covers: the page tables' width (the pool's pages without a window).
        self.table_pages = math.ceil(int(positions) / page) if positions else self.pages
        if not self.sliding:
            self.table_pages = max(self.table_pages, self.pages)
        self.reached = {}   # a sliding pool's sequences: the logical pages each has written up to
        # One allocation: the page tensors (keys, values, a row-scaled pool's scales), then `spare` bytes for a borrower.
        # Each tensor holds the sequences' pages and the dump page after them (index `pages`), which lies past every
        # region lendable() gives.
        n, stored = len(self.layers), self.pages + 1
        self.page_rows = rows = page // self.stride                 # the rows a page stores
        self.dump, self.stored_slots = self.pages, stored * rows    # the dump page; the rows each layer stores
        shapes = [((n, stored, rows, kv_heads, self.k_width), self.storage),
                  ((n, stored, rows, kv_heads, self.v_width), self.storage)]
        if dtype in ROW_SCALED:
            shapes += [((n, stored, rows, kv_heads), torch.float32)] * 2
        offsets, end, tensors = [], 0, []
        for shape, kind in shapes:
            offsets.append(end)
            end = -(-(end + math.prod(shape) * torch.empty(0, dtype=kind).element_size()) // 256) * 256
        self.spare = (end, end + int(spare))
        # Each page tensor of each layer in memory: (first byte, bytes per page, pages), page p at first + p * bytes.
        self.regions, sizes = [], []
        for first, (shape, kind) in zip(offsets, shapes):
            sizes.append(math.prod(shape) * torch.empty(0, dtype=kind).element_size())
            per_page = sizes[-1] // (n * stored)
            self.regions += [(first + i * stored * per_page, per_page, self.pages) for i in range(n)]
        # An elastic pool (the device memory's paged range, crit_plugins.memory): pages [0, backed) of every layer's
        # tensors are backed, and each tensor's dump page, which every page table names for the positions a sequence
        # does not hold.
        self.elastic = None
        if elastic:
            if spare:
                raise ValueError("an elastic pool lends nothing: the pages no sequence holds are not backed (spare 0)")
            from crit_plugins.memory import of
            memory = of(self.device)
            if memory.elastic_ranges:
                dumps = [(first + pages * per_page, first + (pages + 1) * per_page)
                         for first, per_page, pages in self.regions if per_page]
                self.elastic = memory.paged("attention-state", "pages", end, self.regions, kept=dumps,
                                            host_bytes=host_bytes)
        self.memory = self.elastic.tensor if self.elastic is not None else torch.zeros(
            end + int(spare), dtype=torch.uint8, device=self.device)
        for first, size, (shape, kind) in zip(offsets, sizes, shapes):
            tensors.append(self.memory[first:first + size].view(kind).view(shape))
        self.k, self.v = tensors[0], tensors[1]
        # FP8 pools: per layer key and value scales (stored = value / scale), on the device and as numbers.
        self.scales = torch.ones(len(self.layers), 2, dtype=torch.float32, device=self.device)
        self.scale_values = [(1.0, 1.0)] * len(self.layers)
        # reserve() calls so far: an attention kernel that plans once per step keys its plan on it.
        self.steps = 0
        # fp8:row and INT8 pools: a key and a value scale per position and KV head ([layers][pages][page][kv_heads]).
        self.k_scales = self.v_scales = None
        if dtype in ROW_SCALED:
            self.k_scales, self.v_scales = tensors[2], tensors[3]
        self.free = list(range(self.pages))   # a heap: the lowest free page first
        self.refs = [0] * self.pages
        self.floor = 0                        # pages [floor, pages) hold no KV
        self._lender, self._bounds = None, (-1, None)
        self._room = None                     # on_exhausted's callback: frees pages when none is left
        self.tables, self.lengths = {}, {}
        self.kernels = kernels if self.device.type == "cuda" and dtype in KERNEL_KINDS else None
        # A round's KV slots in one launch (paged-kv-attention's round_slots; a kernel package without it: torch).
        self._round_slots = getattr(kernels, "round_slots", None) if self.device.type == "cuda" else None
        # A prompt chunk's keys and values as write() got them (pools of FP8 or INT8 pages with a fresh buffer): the
        # attention reads its chunk's own positions from them, the earlier ones from the pages.
        self.fresh_k = self.fresh_v = None
        self.fresh_tokens = 0
        self._staging, self._reserves = False, 0
        self._fresh_buffer = None
        width = kv_heads * (head_dim + self.value_dim) * torch.empty(0, dtype=self.compute).element_size()
        if fresh is not None and dtype in QUANTIZED and self.value_dim and fresh.data.device.type == self.device.type:
            self.fresh_tokens = fresh.data.numel() // width
        if self.fresh_tokens:
            self._fresh_buffer, data = fresh, fresh.data
            cap, size = self.fresh_tokens, torch.empty(0, dtype=self.compute).element_size()
            keys = cap * kv_heads * head_dim * size
            self.fresh_k = data[:keys].view(self.compute).view(cap, kv_heads, head_dim)
            self.fresh_v = data[keys:keys + cap * kv_heads * self.value_dim * size].view(self.compute).view(
                cap, kv_heads, self.value_dim)
        # Each sequence's page table on the device as of its last reserve(), which gather() reads (no copy per layer),
        # and the pinned staging buffer the step's ids cross in one asynchronous copy, free again once _copied passed.
        self.device_tables, self._host, self._copied = {}, None, None
        # A sequence's device table in a buffer of its own, reused while it fits (power-of-two sizes), so a table a
        # step made does not hold a segment of Core's step pool past the step (crit_plugins.memory retire_pool:
        # a retired pool's segment a live tensor holds stays until torch empties its cache, one a chunk).
        self._table_store, self._table_spare = {}, []
        # Step buffers (step_rows > 0): fixed addresses for the step's slots and its window rows' metadata.
        self.window, self.step_rows, self.step_tokens = int(window), int(step_rows), int(step_tokens)
        self.windows, self.window_tokens = [], 0   # the step's window rows (batch rows) and their tokens
        if self.step_rows:
            if self.device.type != "cuda" or self.step_tokens < self.step_rows:
                raise ValueError("step buffers are a CUDA pool's, for at least one token per row")
            long, int32 = dict(dtype=torch.int64), dict(dtype=torch.int32)
            self.d_slots = torch.zeros(self.step_tokens, device=self.device, **long)
            self.d_starts = torch.zeros(self.step_rows, device=self.device, **int32)
            self.d_counts = torch.zeros(self.step_rows, device=self.device, **int32)
            self.d_firsts = torch.zeros(self.step_rows, device=self.device, **long)
            # Each window row's first partial row in the split-KV reader's workspace: its tokens' rank among the
            # step's window tokens (so the partials a launch needs follow its tokens).
            self.d_offsets = torch.zeros(self.step_rows, device=self.device, **int32)
            self.d_rows = torch.arange(self.step_rows, device=self.device, **int32)
            self.d_tables = torch.full((self.step_rows, self.table_pages), self.dump, device=self.device, **int32)
            self._h_slots = torch.zeros(self.step_tokens, pin_memory=True, **long)
            self._h_meta = torch.zeros(self.step_rows, 4, pin_memory=True, **long)
            self._h_tables = torch.full((self.step_rows, self.table_pages), self.dump, pin_memory=True, **int32)
        # Captured rounds: each round slot's page table, capacity and valid length at fixed device addresses, and the
        # lengths start_round found (a held row keeps its own).
        self.round_rows = int(round_rows)
        self.bound, self.slot_of = {}, {}
        slots = max(1, self.round_rows)
        self.round_tables = torch.full((slots, self.table_pages), self.dump, dtype=torch.int32, device=self.device)
        self.round_capacity = torch.zeros(slots, dtype=torch.int64, device=self.device)
        self.round_lengths = torch.zeros(slots, dtype=torch.int64, device=self.device)
        # The lengths start_round found and whether a round's tree path moved already, two rows of one buffer:
        # start_round sets both in one launch: the lengths times _round_start's [2][1] factors (1, then 0).
        self._round = torch.zeros(2, slots, dtype=torch.int64, device=self.device)
        self._start, self._moved = self._round[0], self._round[1]
        self._round_start = torch.tensor([[1], [0]], dtype=torch.int64, device=self.device)
        # Captured prompt chunks (prompts:kv_cache): the staged chunk's KV slots (made for the largest bucket at the
        # first stage_prompt) and its sequence's page table, at fixed addresses.
        self.prompt_slots, self._prompt_host = None, None   # stage_prompt's buffer and its staging in host memory
        self.prompt_table = torch.full((1, self.table_pages), self.dump, dtype=torch.int32, device=self.device)
        # With a fresh buffer: the staged chunk's first position its attention reads fresh (its frontier, a chunk past
        # the window, a prompt row; else past the bucket: a chunk of up to `window` tokens reads its pages, as the same
        # chunk in a StepBatch does), [1] int64.
        self.prompt_fresh_first = torch.zeros(1, dtype=torch.int64, device=self.device) if self.fresh_tokens else None

    # -- sequences -----------------------------------------------------------------------------------------------------
    def open(self, sequence):
        if sequence in self.tables:
            raise ValueError(f"sequence {sequence!r} is open already")
        self.tables[sequence], self.lengths[sequence] = [], 0
        self.reached[sequence] = 0

    def discard(self):
        """The pool is over (its engine closes): an elastic pool's range goes back to the device now. The device's
        registry of ranges (crit_plugins.memory.DeviceMemory.ranges) holds a range until it is closed, so without this
        the pool's backed pages would outlive the engine and an engine opened next in the process would start with
        less free device memory. Nothing reads the pool afterwards."""
        elastic, self.elastic = self.elastic, None
        if elastic is not None:
            elastic.close()

    def close(self, sequence):
        if sequence in self.slot_of:
            self._release(self.slot_of[sequence])
        for page in self.tables.pop(sequence, []):
            self._drop(page)
        self.lengths.pop(sequence, None)
        self.reached.pop(sequence, None)
        self.device_tables.pop(sequence, None)
        kept = self._table_store.pop(sequence, None)
        if kept is not None and len(self._table_spare) < TABLE_SPARES:
            self._table_spare.append(kept)

    def fork(self, sequence, new):
        """A new sequence sharing `sequence`'s pages up to its valid length (copied when either writes into one). A
        sequence a round slot holds writes its tail page without the host: the new sequence gets its own copy of it."""
        if new in self.tables:
            raise ValueError(f"sequence {new!r} is open already")
        length = self.length(sequence)
        table = self._table(sequence)[:self._held(math.ceil(length / self.page))]
        for page in table:
            self.refs[page] += 1
        self.tables[new], self.lengths[new] = list(table), length
        self.reached[new] = min(self.reached.get(sequence, 0), math.ceil(length / self.page)) if not self._wrapped(
            sequence) else self.reached[sequence]
        if sequence in self.slot_of and length % self.page:
            tail = self._index((length - 1) // self.page)
            self.tables[new][tail] = self._copy(table[tail])

    def length(self, sequence):
        self._table(sequence)
        if sequence in self.slot_of:   # rounds keep it on the device
            self.lengths[sequence] = int(self.round_lengths[self.slot_of[sequence]])
        return self.lengths[sequence]

    def resumes_from(self, sequence):
        """The least length a fork of `sequence` may be kept to and resume from with every position its window reads
        still held: 0, or for a ring that has wrapped, its oldest position held plus the window (positions before
        that were written over by later ones, which keep() cannot take back)."""
        if not self._wrapped(sequence):
            return 0
        return (self.reached[sequence] - self.ring) * self.page + self.sliding

    def keep(self, sequence, length):
        """The sequence's valid KV is its first `length` positions; pages past them are freed (a sequence a round slot
        holds keeps its pages up to its capacity)."""
        table = self._table(sequence)
        held = self._covered(sequence)
        if not 0 <= length <= held * self.page:
            raise ValueError(f"sequence {sequence!r} holds {held * self.page} reserved positions, not {length}")
        self.lengths[sequence] = length
        if sequence in self.slot_of:   # between rounds: the next round starts from it (start_round)
            self.round_lengths[self.slot_of[sequence]] = length
            return
        if self._wrapped(sequence):    # its ring holds the window: no page is past it
            return
        needed = math.ceil(length / self.page)
        for page in table[needed:]:
            self._drop(page)
        del table[needed:]
        if self.sliding:
            self.reached[sequence] = min(self.reached[sequence], needed)

    # -- host and disk tiers (crit_plugins.prompt_tiers.PromptTiers) ----------------------------------------------------
    def export_identity(self):
        """The storage format of the rows tier_stores() holds: a copy restores only into a pool of the same one."""
        scales = ",".join(f"{k!r}:{v!r}" for k, v in self.scale_values)
        return (f"kv:{self.dtype}:{self.page}:{len(self.k)}:{self.kv_heads}:{self.head_dim}:{self.value_dim}:"
                f"{self.sliding or 0}:{scales}" + (f":{self.stride}" if self.stride > 1 else ""))

    def tier_rows(self, start, stop):
        """The rows of this pool that hold prefix positions [start, stop): the same ones, or with a stride the blocks
        that end in them (a block's row is written at its last position)."""
        return int(start) // self.stride, int(stop) // self.stride

    def tier_stores(self):
        """Every stored tensor as the tiers copy rows of it: uint8 [layers][slots][a row's bytes] views of the keys,
        the values and, for the row-scaled pools (fp8:row, INT8, NVFP4), their scales (the dump page's slots last), so
        a row's stored bytes (codes and scales) move as they are."""
        torch, n = self.torch, len(self.layers)
        stores = [self.k, self.v] + ([self.k_scales, self.v_scales] if self.dtype in ROW_SCALED else [])
        return [s.view(torch.uint8).view(n, self.stored_slots, -1) for s in stores if s.numel()]

    def tier_slots(self, sequence, start, stop):
        """The slots of `sequence`'s rows [start, stop) (tier_rows') in tier_stores(), as a host int64 tensor. Not a
        sliding pool's (a ring holds no prefix)."""
        if self.sliding:
            raise ValueError("a sliding pool's ring holds no prefix to copy")
        torch = self.torch
        table = self._table(sequence)
        if stop > len(table) * self.page_rows:
            raise ValueError(f"sequence {sequence!r} holds {len(table) * self.page_rows} rows, not {stop}")
        rows = torch.arange(int(start), int(stop), dtype=torch.int64)
        return torch.tensor(table, dtype=torch.int64)[rows // self.page_rows] * self.page_rows + rows % self.page_rows

    def tier_take(self, sequence, length):
        """An open, empty `sequence` takes pages for a prefix of `length` positions, whose rows the tiers then copy in:
        its valid length is `length` from now."""
        table = self._table(sequence)
        if table or self.lengths[sequence]:
            raise ValueError(f"sequence {sequence!r} is not empty")
        count = math.ceil(int(length) / self.page)
        for _ in range(count):
            table.append(self._take())
        self.lengths[sequence] = int(length)
        self.reached[sequence] = count
        self.device_tables.pop(sequence, None)

    def tier_reuse(self):
        """Where a freed page's memory goes next: "device" (work on the engine's stream writes it) or "host" (an
        elastic pool gives its backing back, a borrower takes it): what a copy still reading it must be waited on
        by."""
        return "host" if self.elastic is not None or self._lender is not None else "device"

    def set_scales(self, layer, key_scale, value_scale):
        """An fp8 pool's scales for a layer (stored = value / scale)."""
        self.scales[self.layers[layer]] = self.torch.tensor([key_scale, value_scale], dtype=self.torch.float32)
        self.scale_values[self.layers[layer]] = (float(key_scale), float(value_scale))

    def fresh_rows(self, layer, tokens):
        """The keys and values the last write() of `layer` stored for this step's `tokens` tokens, as it got them
        ([tokens][kv_heads][dim] each, the compute dtype), where the pool keeps them (FP8 and INT8 pages, a step with
        prompt rows, a chunk the fresh buffer holds), else None: a prompt row (a StepBatch's prompt chunk however short, a
        PromptBatch's chunk from prompt_fresh_first on) attends its own chunk from them and the earlier positions
        from the pages."""
        if self.fresh_k is None or self._fresh_buffer.tag != (id(self), layer, tokens, self._reserves):
            return None
        return self.fresh_k[:tokens], self.fresh_v[:tokens]

    def layer_pages(self, layer):
        """A layer's pages as they are stored, for a kernel that reads them in place: (keys [pages][page][kv_heads]
        [head_dim], values [pages][page][kv_heads][value_dim]); an fp8:row or int8 pool adds their scales ([pages][page]
        [kv_heads] each). With a stride a page holds its page_rows rows."""
        i = self.layers[layer]
        if self.dtype in ROW_SCALED:
            return self.k[i], self.v[i], self.k_scales[i], self.v_scales[i]
        return self.k[i], self.v[i]

    def stored_rows(self, slots):
        """The stored rows of position slots (integers of any shape, reserve()'s or slots_at()'s; below 0 stays below
        0): the slots themselves, or with a stride the row of the block each lies in. Device work only."""
        return slots if self.stride == 1 else self.torch.div(slots, self.stride, rounding_mode="floor")

    # -- a step ----------------------------------------------------------------------------------------------------------
    def reserve(self, batch):
        """Each token's slot at its position, pages taken as the sequences grow ([tokens] int64 on the device). The
        slots and the rows' page tables reach the device in one asynchronous copy, so the step's kernels queue behind
        it without the host waiting. A RoundBatch's slots are computed on the device from the bound page tables; a
        PromptBatch's are the ones stage_prompt staged (device work only)."""
        self._reserves += 1
        # Prompt tokens' keys and values are kept fresh for the step's attention: a PromptBatch's, a StepBatch's
        # with a prompt row (a prompt chunk, however short); never a round's.
        self._staging = bool(getattr(batch, "prompt", False)) or (
            not batch.round and any(batch.prompt_row(r) for r in range(batch.rows)))
        if getattr(batch, "prompt", False):
            if self.prompt_slots is None:
                raise ValueError("a prompt batch reads the slots stage_prompt(batch) staged: stage it first")
            return self.prompt_slots[:batch.bucket]
        if batch.round:
            return self._reserve_round(batch)
        self.steps += 1
        self._lend_ahead(batch)
        slots, tables = [], []
        for r in range(batch.rows):
            sequence, first, count, position = batch.row(r)
            table = self._table(sequence)
            last = position + count - 1
            self._grow(sequence, table, count, last)
            for p in self._indices(position // self.page, last // self.page + 1):
                if self.refs[table[p]] > 1:   # shared with a fork: copy before writing
                    table[p] = self._copy(table[p])
            slots += [self._slot(table, q) for q in range(position, last + 1)]
            tables.append((sequence, self._logical(table, max(self._covered(sequence), last // self.page + 1))))
        self._refresh_bound(tables)
        if self.step_rows:
            return self._step_buffers(batch, slots, tables)
        found = self._to_device(slots + [page for _, table in tables for page in table])
        offset = len(slots)
        for sequence, table in tables:
            self.device_tables[sequence] = self._kept_table(sequence, found[offset:offset + len(table)])
            offset += len(table)
        return found[:len(slots)]

    def _step_buffers(self, batch, slots, tables):
        """The step's slots, and its window rows' first tokens, counts, first positions, first partial rows and page
        tables (unused entries at the dump page), into the step buffers in one asynchronous copy each; every row's table
        also as device_tables (for gather())."""
        torch = self.torch
        windows = [r for r in range(batch.rows) if not batch.prompt_row(r)]
        if any(batch.row(r)[2] > self.window for r in windows):
            raise ValueError(f"a decode row of more than the pool's window ({self.window} tokens) does not fit its "
                             "step buffers")
        if len(slots) > self.step_tokens or len(windows) > self.step_rows:
            raise ValueError(f"a step of {len(slots)} tokens and {len(windows)} rows of up to {self.window} "
                             f"tokens is larger than the pool's step buffers ({self.step_tokens} tokens, "
                             f"{self.step_rows} rows)")
        if self._copied is not None:
            self._copied.synchronize()
        k, n = len(slots), len(windows)
        self._h_slots[:k] = torch.tensor(slots, dtype=torch.int64)
        offset = 0
        for i, r in enumerate(windows):
            table = tables[r][1]
            _, first, count, position = batch.row(r)
            self._h_meta[i] = torch.tensor([first, count, position, offset], dtype=torch.int64)
            self._h_tables[i, :len(table)] = torch.tensor(table, dtype=torch.int32)
            self._h_tables[i, len(table):] = self.dump
            offset += count
        self.d_slots[:k].copy_(self._h_slots[:k], non_blocking=True)
        if n:
            meta = self._h_meta[:n]
            self.d_starts[:n].copy_(meta[:, 0], non_blocking=True)
            self.d_counts[:n].copy_(meta[:, 1], non_blocking=True)
            self.d_firsts[:n].copy_(meta[:, 2], non_blocking=True)
            self.d_offsets[:n].copy_(meta[:, 3], non_blocking=True)
            self.d_tables[:n].copy_(self._h_tables[:n], non_blocking=True)
        self._copied = torch.cuda.Event()
        self._copied.record()
        found = self._to_device([page for _, table in tables for page in table]) if tables else None
        offset = 0
        for sequence, table in tables:
            self.device_tables[sequence] = self._kept_table(sequence, found[offset:offset + len(table)])
            offset += len(table)
        self.windows, self.window_tokens = windows, sum(batch.row(r)[2] for r in windows)
        return self.d_slots[:k]

    def _kept_table(self, sequence, values):
        """values (a device table made in this step) copied into the sequence's own buffer, returned as its view."""
        n = int(values.numel())
        buffer = self._table_store.get(sequence)
        if buffer is None or buffer.numel() < n:
            at = next((k for k, b in enumerate(self._table_spare) if b.numel() >= n and b.dtype == values.dtype), None)
            if at is not None:   # by position: list.remove compares tensors elementwise
                spare = self._table_spare.pop(at)
            else:
                spare = self.torch.empty(max(TABLE_FLOOR, 1 << max(0, n - 1).bit_length()), dtype=values.dtype,
                                         device=values.device)
            if buffer is not None and len(self._table_spare) < TABLE_SPARES:
                self._table_spare.append(buffer)
            buffer = self._table_store[sequence] = spare
        view = buffer[:n]
        view.copy_(values)
        return view

    def _to_device(self, values):
        """values (ints) as an int64 tensor on the pool's device: on CUDA through a pinned buffer, asynchronously."""
        torch = self.torch
        if self.device.type != "cuda":
            return torch.tensor(values, dtype=torch.int64, device=self.device)
        if self._copied is not None:
            self._copied.synchronize()
        n = len(values)
        if self._host is None or self._host.numel() < n:
            self._host = torch.empty(max(n, 4096), dtype=torch.int64, pin_memory=True)
        self._host[:n] = torch.tensor(values, dtype=torch.int64)
        out = torch.empty(n, dtype=torch.int64, device=self.device)
        out.copy_(self._host[:n], non_blocking=True)
        self._copied = torch.cuda.Event()
        self._copied.record()
        return out

    def _values(self, stored, dim):
        """Stored rows [..., stored width] as their values before a row scale: nvfp4's bytes decoded (e2m1 * e4m3,
        FP32), every other kind's elements as they are."""
        if self.dtype in PACKED:
            from crit_plugins.encodings import nvfp4_kv_values
            return nvfp4_kv_values(stored, dim)
        return stored

    def _rows(self, store, i, dim):
        """Layer i of `store` as [slots][kv_heads][dim] (dim 0 too: a pool of keys only), the dump page's slots last."""
        return store[i].view(self.stored_slots, self.kv_heads, dim)

    def write(self, layer, slots, keys, values):
        """Store a layer's keys [tokens][kv_heads][head_dim] and values at their slots (values None in a pool of keys
        only, value_dim 0). A slot below 0 is skipped: nothing a sequence reads changes (the kernel writes nowhere,
        torch writes the dump page). With a stride the slots are stored_rows()."""
        i = self.layers[layer]
        if self.fresh_k is not None and self._staging and keys.shape[0] <= self.fresh_tokens:
            tokens = keys.shape[0]
            self.fresh_k[:tokens].copy_(keys)
            self.fresh_v[:tokens].copy_(values)
            self._fresh_buffer.tag = (id(self), layer, tokens, self._reserves)
        parts = [(keys, self.k, self.k_scales, self.k_width, 0)]
        if self.value_dim:
            parts.append((values, self.v, self.v_scales, self.v_width, 1))
        if self.kernels is not None:
            row = self.dtype in ROW_SCALED
            self.kernels.write(keys, values if self.value_dim else None, slots, self.k[i],
                               self.v[i] if self.value_dim else None, self.dtype, self.k_scales[i] if row else None,
                               self.v_scales[i] if row and self.value_dim else None, multipliers=self.scale_values[i])
            return
        slots = self.torch.where(slots >= 0, slots, self.dump * self.page_rows)
        for rows, store, scales, dim, which in parts:
            target = self._rows(store, i, dim)
            if self.dtype == "fp8":
                # E4M3 has no index_copy kernel: its bytes are copied as uint8.
                codes = (rows.float() / self.scales[i, which]).clamp(-448, 448).to(self.storage)
                target.view(self.torch.uint8).index_copy_(0, slots, codes.view(self.torch.uint8))
            elif self.dtype in ROW_SCALED:
                codes, scale = {"fp8:row": fp8_rows, "int8": int8_rows, "nvfp4": nvfp4_rows}[self.dtype](rows)
                if codes.dtype == self.torch.float8_e4m3fn:
                    target, codes = target.view(self.torch.uint8), codes.view(self.torch.uint8)
                target.index_copy_(0, slots, codes)
                scales[i].view(self.stored_slots, self.kv_heads).index_copy_(0, slots, scale)
            else:
                target.index_copy_(0, slots, rows.to(self.storage))

    def gather(self, layer, sequence, count, start=0):
        """The sequence's first `count` positions of a layer: keys [count][kv_heads][head_dim] and values, in the
        compute dtype (dequantized from an fp8, fp8:row or int8 pool). start: a position to begin at, in [0, count):
        the positions start .. count - 1 alone (all a sliding pool's ring still holds of a long sequence)."""
        if self.stride > 1:
            raise ValueError(f"the pool keeps one row every {self.stride} positions: read them through rows_at")
        table = self._table(sequence)
        held = self._covered(sequence)
        if count > held * self.page:
            raise ValueError(f"sequence {sequence!r} holds {held * self.page} positions, not {count}")
        if start and not 0 < start < count:
            raise ValueError(f"positions {start} .. {count - 1} are no rows of a sequence")
        i = self.layers[layer]
        needed, skipped = math.ceil(count / self.page), start // self.page
        index = self.device_tables.get(sequence)
        if index is None or index.numel() < needed:   # not reserved since it was opened, forked or bound
            index = self.device_tables[sequence] = self._kept_table(sequence, self._to_device(self._logical(table, held)))
        index = index[skipped:needed]
        n, rows = (needed - skipped) * self.page, slice(start - skipped * self.page, count - skipped * self.page)
        k = self._values(self.k[i].index_select(0, index).reshape(n, self.kv_heads, self.k_width)[rows], self.head_dim)
        v = self._values(self.v[i].index_select(0, index).reshape(n, self.kv_heads, self.v_width)[rows], self.value_dim)
        if self.dtype == "fp8":
            return (k.float() * self.scales[i, 0]).to(self.compute), (v.float() * self.scales[i, 1]).to(self.compute)
        if self.dtype in ROW_SCALED:
            ks = self.k_scales[i].index_select(0, index).reshape(n, self.kv_heads)[rows]
            vs = self.v_scales[i].index_select(0, index).reshape(n, self.kv_heads)[rows]
            return (k.float() * ks[..., None]).to(self.compute), (v.float() * vs[..., None]).to(self.compute)
        return k.to(self.compute), v.to(self.compute)

    def rows_at(self, layer, slots, dtype=None):
        """The keys and values at `slots` (any shape of int64 slots) of a layer, dequantized to FP32, or to `dtype`
        (the FP32 values rounded to it; a pool storing that dtype gives its rows with no conversion): [..., kv_heads,
        dim] each (values [..., kv_heads, 0] in a pool of keys only). Device work only, so a captured round reads
        rows through it (kv:keys). With a stride the slots are stored_rows()."""
        i = self.layers[layer]
        flat = slots.reshape(-1)
        k = self._values(self._rows(self.k, i, self.k_width).index_select(0, flat), self.head_dim)
        v = self._values(self._rows(self.v, i, self.v_width).index_select(0, flat), self.value_dim)
        if self.dtype == "fp8":
            k, v = k.float() * self.scales[i, 0], v.float() * self.scales[i, 1]
        elif self.dtype in ROW_SCALED:
            k = k.float() * self.k_scales[i].view(self.stored_slots, self.kv_heads).index_select(0, flat)[..., None]
            v = v.float() * self.v_scales[i].view(self.stored_slots, self.kv_heads).index_select(0, flat)[..., None]
        to = dtype or self.torch.float32
        k, v = k.to(to), v.to(to)
        shape = tuple(slots.shape)
        return k.view(*shape, self.kv_heads, self.head_dim), v.view(*shape, self.kv_heads, self.value_dim)

    def slots_at(self, round_slots, positions, rows=None):
        """The KV slots of `positions` of the sequences bound to `round_slots` (both int64 tensors of one shape, or
        round_slots of positions' leading dimensions: each position takes the slot at its leading index; with rows,
        int64 of the leading dimensions, the slot at a leading index i is round_slots[rows[i]]): a captured round's
        own reservation for rows it places itself (a per-block row cache's block numbers); a position outside its
        slot's capacity gets the dump page's slot, which no sequence reads. One launch on CUDA, with no slot repeated
        for the positions that share it. round_slots None:
        the positions of the sequence stage_prompt staged, from its prompt table (a captured prompt chunk's own
        reservation: the chunk's positions and the ones before it; a position the table does not hold gets the dump
        page's slot). Device work only (kv:keys)."""
        shape = tuple(positions.shape)
        flat = positions.reshape(-1).long()
        if round_slots is None:
            page = self.prompt_table[0, (flat // self.page).clamp(0, self.table_pages - 1)]
            inside = (flat >= 0) & (flat < self.table_pages * self.page)
            return self.torch.where(inside, page.long() * self.page + flat % self.page,
                                    self.dump * self.page).view(shape)
        index = round_slots if rows is None else rows
        if tuple(index.shape) != shape[:index.dim()]:
            raise ValueError(f"{'rows' if rows is not None else 'round slots'} of shape {list(index.shape)} for "
                             f"positions of shape {list(shape)}: give positions' shape or its leading dimensions")
        return self._slots_at(round_slots.reshape(-1).long(), flat,
                              rows=None if rows is None else rows.reshape(-1).long()).view(shape)

    def table(self, sequence):
        """The sequence's page ids, in order: one a logical page it is reserved through (a sliding pool's ring
        expanded: page p is ring page p mod ring)."""
        return self._logical(self._table(sequence), self._covered(sequence))

    def held(self, sequence):
        """The pages the sequence holds (a sliding pool: at most its ring)."""
        return len(self._table(sequence))

    def free_pages(self):
        return len(self.free)

    # -- captured prompt chunks (DEVICE_EXTENSIONS "prompts:kv_cache") -------------------------------------------------
    def stage_prompt(self, batch):
        """A captured prompt chunk's sequence (batch.sequence; None: padding only, a capture's runs) in the pool's
        prompt buffers, outside the graph: its pages taken up to batch.frontier + batch.count (a page a fork shares in
        that range copied first), its real tokens' KV slots in prompt_slots and the padding's at the dump page, its page
        table in prompt_table (unused entries at the dump page). reserve(batch) inside the graph returns those slots."""
        torch = self.torch
        if self.prompt_slots is None or self.prompt_slots.numel() < batch.tokens_max:
            if capturing():
                raise RuntimeError("stage_prompt runs outside the graph, before each replay")
            self.prompt_slots = torch.full((batch.tokens_max,), self.dump * self.page, dtype=torch.int64,
                                           device=self.device)
            pinned = self.prompt_slots.is_cuda
            self._prompt_host = (torch.empty(batch.tokens_max, dtype=torch.int64, pin_memory=pinned),
                                 torch.empty(self.table_pages, dtype=torch.int32, pin_memory=pinned),
                                 torch.cuda.Event() if pinned else None)
        frontier, count = batch.frontier, batch.count
        table = []
        if batch.sequence is not None:
            sequence = batch.sequence
            if sequence in self.slot_of:
                raise ValueError(f"sequence {sequence!r} decodes in round slot {self.slot_of[sequence]}: its prompt "
                                 "chunks run before it is bound")
            table = self._table(sequence)
            if count:
                last = frontier + count - 1
                self._lend_rows([(sequence, count, frontier)])
                self._grow(sequence, table, count, last)
                for p in self._indices(frontier // self.page, last // self.page + 1):
                    if self.refs[table[p]] > 1:   # shared with a fork: copy before writing
                        table[p] = self._copy(table[p])
            table = self._logical(table, max(self._covered(sequence), math.ceil((frontier + count) / self.page)))
            self.device_tables.pop(sequence, None)
        host, row, copied = self._prompt_host
        if copied is not None:
            copied.synchronize()   # the last chunk's copies out of the staging
        host[:batch.bucket] = self.dump * self.page
        row.fill_(self.dump)
        if table:
            row[:len(table)] = torch.tensor(table, dtype=torch.int32)
        if table and count:
            at = torch.arange(frontier, frontier + count)
            host[:count] = row[at // self.page].long() * self.page + at % self.page
        self.prompt_slots[:batch.bucket].copy_(host[:batch.bucket], non_blocking=True)
        self.prompt_table[0].copy_(row, non_blocking=True)
        if copied is not None:
            copied.record()
        if self.prompt_fresh_first is not None:
            self.prompt_fresh_first.fill_(frontier)   # a prompt chunk however short: its own positions fresh

    def commit_prompt(self, batch):
        """After a captured prompt chunk: its sequence's valid length becomes batch.frontier + batch.count."""
        if batch.sequence is not None:
            self.lengths[batch.sequence] = batch.frontier + batch.count

    # -- captured rounds (DEVICE_EXTENSIONS "rounds:kv_cache") ---------------------------------------------------------
    def bind(self, slot, sequence, capacity):
        """Round slot `slot` holds `sequence`, whose pages are taken now up to `capacity` positions (its prompt, its
        output limit and the widest verify window), so a captured round reserves and writes without the host; a page
        the round could write that a fork shares is copied first. Outside a capture."""
        torch = self.torch
        if not 0 <= slot < self.round_rows:
            raise ValueError(f"round slot {slot} is outside the pool's {self.round_rows} round slots")
        if slot in self.bound:
            raise ValueError(f"round slot {slot} holds {self.bound[slot]!r} already")
        if sequence in self.slot_of:
            raise ValueError(f"sequence {sequence!r} is in round slot {self.slot_of[sequence]} already")
        table, length = self._table(sequence), self.lengths[sequence]
        capacity = int(capacity)
        if capacity < max(length, 1):
            raise ValueError(f"sequence {sequence!r} holds {length} positions: a capacity of {capacity} is too small")
        if capacity > self.table_pages * self.page:
            raise ValueError(f"a capacity of {capacity} positions is past the pool's page tables "
                             f"({self.table_pages * self.page} positions: KVPool positions)")
        logical = math.ceil(capacity / self.page)
        wanted = max(0, self._held(logical) - len(table))
        if wanted > len(self.free):
            raise MemoryError(f"binding {sequence!r} up to {capacity} positions takes {wanted} pages; "
                              f"{len(self.free)} of the KV pool's {self.pages} are free")
        while len(table) < self._held(logical):
            table.append(self._take())
        reach = logical if self.sliding else max(logical, len(table))   # the logical pages the round may write
        for p in self._indices(length // self.page, reach):
            if self.refs[table[p]] > 1:
                table[p] = self._copy(table[p])
        if self.sliding:
            self.reached[sequence] = max(self.reached[sequence], logical)
        row = torch.full((self.table_pages,), self.dump, dtype=torch.int32)
        expanded = self._logical(table, reach)
        row[:len(expanded)] = torch.tensor(expanded, dtype=torch.int32)
        self.round_tables[slot].copy_(row)
        self.round_capacity[slot] = capacity
        self.round_lengths[slot] = length
        self._start[slot] = length
        self.bound[slot], self.slot_of[sequence] = sequence, slot
        self.device_tables.pop(sequence, None)

    def grow(self, slot, capacity):
        """Round slot `slot`'s sequence takes its pages up to `capacity` positions now, past bind's (crit_plugins.rounds
        Rounds.grow: a model that admits on actual use grows its slots between rounds as their rows do); a capacity
        below the slot's leaves it. The pages added are new, so none is shared. Outside a capture."""
        if slot not in self.bound:
            raise ValueError(f"round slot {slot} holds no sequence")
        sequence = self.bound[slot]
        table, capacity = self._table(sequence), int(capacity)
        if capacity > self.table_pages * self.page:
            raise ValueError(f"a capacity of {capacity} positions is past the pool's page tables "
                             f"({self.table_pages * self.page} positions: KVPool positions)")
        logical = math.ceil(capacity / self.page)
        while len(table) < self._held(logical):
            table.append(self._take())
        reach = logical if self.sliding else max(logical, len(table))
        if self.sliding:
            self.reached[sequence] = max(self.reached[sequence], logical)
        expanded = self._logical(table, reach)
        self.round_tables[slot, :len(expanded)].copy_(self.torch.tensor(expanded, dtype=self.torch.int32))
        self.round_capacity[slot:slot + 1].clamp_(min=capacity)   # on the device: no wait for the slot's capacity
        self.device_tables.pop(sequence, None)

    def unbind(self, slot):
        """Round slot `slot` holds no sequence; its sequence's valid length is read back from the device (one wait) and
        the pages past it are freed. Outside a capture."""
        if slot not in self.bound:
            raise ValueError(f"round slot {slot} holds no sequence")
        sequence = self.bound[slot]
        length = int(self.round_lengths[slot])
        self._release(slot)
        self.keep(sequence, length)

    def move(self, source, target):
        """The sequence in round slot `source` moves to slot `target` (the round driver keeps its rows at the front)."""
        if source not in self.bound or target in self.bound or not 0 <= target < self.round_rows:
            raise ValueError(f"round slot {source} must hold a sequence and slot {target} none")
        for tensor in (self.round_tables, self.round_capacity, self.round_lengths, self._start):
            tensor[target] = tensor[source]
        sequence = self.bound.pop(source)
        self.round_capacity[source] = 0
        self.round_tables[source].fill_(self.dump)
        self.bound[target], self.slot_of[sequence] = sequence, target

    def start_round(self, view):
        """A round begins: each row's valid length as the round finds it (a held row keeps it), and no row's draft-tree
        path moved yet (commit_round moves it once). Capture-safe."""
        rows = view.rows
        self.torch.mul(self.round_lengths[:rows], self._round_start, out=self._round[:, :rows])

    def commit_round(self, view):
        """After a round's acceptance, from what start_round(view) found: each row's valid length becomes its frontier
        (view.frontier, the first position without KV) where it emitted (view.n_emitted > 0) and stays as the round
        found it where it emitted nothing (a held row), on the device. With a draft tree (view.tree_path [rows]
        [width + 1]: node 0, then the accepted nodes in order, -1 past them), the accepted nodes' keys and values move
        from their nodes' positions to consecutive ones first, once a round. Idempotent from the round's start: a
        truncation's second commit finds the path moved and sets the lengths from the same start. Capture-safe."""
        torch = self.torch
        rows = view.rows
        emitted = view.n_emitted[:rows]
        path = getattr(view, "tree_path", None)
        if path is not None:
            self._compact(rows, emitted, path[:rows])
        torch.where(emitted > 0, view.frontier[:rows], self._start[:rows], out=self.round_lengths[:rows])

    def _reserve_round(self, batch):
        if batch.rows > self.round_rows:
            raise ValueError(f"a round of {batch.rows} rows reads round slots 0 .. {batch.rows - 1}; this KV pool has "
                             f"{self.round_rows} (attention-state's round_rows)")
        return self._slots_at(batch.slots_t, batch.positions_t, rows=batch.rows_t)

    def _slots_at(self, slot, positions, rows=None):
        """The KV slots of `positions` of the sequences in round slots `slot` (both [n] int64; with rows [n], the
        round slot of each position's row: slot[rows]; slot, or rows, of [n / k] entries: one a group of k consecutive
        positions), the dump page's first slot where a position lies outside its slot's capacity: in one launch of
        paged-kv-attention's round_slots on CUDA, else through torch, the same slots."""
        if self._round_slots is not None:
            return self._round_slots(self.round_capacity, self.round_tables, slot, positions, self.page, self.dump,
                                     rows=rows)
        torch = self.torch
        if rows is not None:
            slot = slot.index_select(0, rows)
        if slot.numel() != positions.numel():
            slot = slot.repeat_interleave(positions.numel() // slot.numel())
        capacity = self.round_capacity.index_select(0, slot)
        page = self.round_tables[slot, (positions // self.page).clamp(0, self.table_pages - 1)]
        inside = (positions >= 0) & (positions < capacity)
        return torch.where(inside, page.long() * self.page + positions % self.page, self.dump * self.page)

    def _compact(self, rows, emitted, path):
        """The accepted tree path's KV (node path[j] at start + path[j]) to positions start + j, j < n_emitted."""
        if self.stride > 1:
            raise ValueError(f"the pool keeps one row every {self.stride} positions: a draft tree's nodes have none")
        torch = self.torch
        width = path.shape[1]
        columns = torch.arange(width, device=self.device)
        start = self._start[:rows]
        keep = (columns[None, :] < emitted[:, None]) & (columns[None, :] > 0) & (path >= 0) & \
            (self._moved[:rows, None] == 0)
        slot = torch.arange(rows, device=self.device)[:, None].expand(rows, width).reshape(-1)
        # Columns not kept go from the dump page to itself (position -1 lies outside every slot).
        source = self._slots_at(slot, torch.where(keep, start[:, None] + path.long(), -1).reshape(-1))
        target = self._slots_at(slot, torch.where(keep, start[:, None] + columns[None, :], -1).reshape(-1))
        n, held = len(self.layers), self.stored_slots
        stores = [store.view(n, held, self.kv_heads, self.k_width) for store in (self.k,)]
        if self.value_dim:
            stores.append(self.v.view(n, held, self.kv_heads, self.v_width))
        if self.k_scales is not None:
            stores += [scales.view(n, held, self.kv_heads) for scales in (self.k_scales, self.v_scales)]
        for flat in stores:
            if flat.dtype == torch.float8_e4m3fn:
                flat = flat.view(torch.uint8)
            flat.index_copy_(1, target, flat.index_select(1, source))
        self._moved[:rows] = 1

    def _release(self, slot):
        sequence = self.bound.pop(slot)
        del self.slot_of[sequence]
        self.round_capacity[slot] = 0
        self.round_tables[slot].fill_(self.dump)

    def _refresh_bound(self, tables):
        """A bound sequence's page table after a step reserved through it on the host (a copied page)."""
        for sequence, table in tables:
            slot = self.slot_of.get(sequence)
            if slot is not None:
                self.round_tables[slot, :len(table)].copy_(self.torch.tensor(table, dtype=self.torch.int32))

    # -- sliding rings ---------------------------------------------------------------------------------------------------
    def _index(self, p):
        """The table index of logical page p: p, or its ring page p mod ring."""
        return p % self.ring if self.sliding else p

    def _held(self, logical):
        """The pages a sequence holds to cover `logical` logical pages: all of them, or at most its ring."""
        return min(logical, self.ring) if self.sliding else logical

    def _indices(self, lo, hi):
        """The table indices of logical pages lo .. hi - 1, each once."""
        if not self.sliding:
            return range(lo, hi)
        return sorted({p % self.ring for p in range(lo, hi)})

    def _wrapped(self, sequence):
        return bool(self.sliding) and self.reached.get(sequence, 0) > self.ring

    def _covered(self, sequence):
        """The logical pages a sequence's positions are reserved through."""
        return self.reached.get(sequence, 0) if self.sliding else len(self._table(sequence))

    def _slot(self, table, q):
        return table[self._index(q // self.page)] * self.page + q % self.page

    def _logical(self, table, n):
        """The sequence's page ids for logical pages 0 .. n - 1 (a ring expanded, the table's prefix without one)."""
        if not self.sliding:
            return list(table[:n])
        return [table[p % self.ring] for p in range(n)] if table else []

    def _grow(self, sequence, table, count, last):
        """The pages a row's positions up to `last` need, taken; a sliding pool checks its span and records them."""
        if self.sliding:
            if count > self.span:
                raise ValueError(f"a row of {count} positions in one step is past the sliding pool's span "
                                 f"({self.span}: KVPool span)")
            if last >= self.table_pages * self.page:
                raise ValueError(f"position {last} is past the pool's page tables ({self.table_pages * self.page} "
                                 "positions: KVPool positions)")
            self.reached[sequence] = max(self.reached[sequence], last // self.page + 1)
        while len(table) < self._held(last // self.page + 1):
            table.append(self._take())

    # -- pages -----------------------------------------------------------------------------------------------------------
    def _table(self, sequence):
        try:
            return self.tables[sequence]
        except KeyError:
            raise ValueError(f"sequence {sequence!r} is not open") from None

    def on_exhausted(self, callback):
        """callback() -> whether it freed anything: called while a page is needed and none is free, so whatever
        keeps sequences it can do without (Core's prompt cache) closes one before the pool refuses the page."""
        self._room = callback

    def _take(self):
        while not self.free and self._room is not None and self._room():
            pass
        if not self.free:
            raise MemoryError(f"the KV pool's {self.pages} pages of {self.page} tokens are all in use")
        # An elastic pool backs the page before it is handed out: the device's givers make room first, and where the
        # device has none, what keeps sequences it can do without closes one, as when no page is free.
        while self.elastic is not None and self.free[0] >= self.backed and not self._back(self.free[0] + 1):
            if self._room is None or not self._room():
                # Nothing left to close: host memory holds the pages the device cannot (host_pages_mib), read
                # through the pool's addresses over the link.
                if self._back(self.free[0] + 1, host=True):
                    break
                raise MemoryError(f"the device has no memory to back more of the KV pool's pages ({self.backed} of "
                                  f"{self.pages} pages of {self.page} tokens are backed)")
        page = self.free[0]
        if page >= self.floor:
            high = self._bounds[1]
            if self._lender is not None and (high is None or page >= high):
                self._bounds = self._lender(page + 1)   # the borrower gives the memory back before KV lands there
            self.floor = page + 1
        heapq.heappop(self.free)
        self.refs[page] = 1
        return page

    @property
    def backed(self):
        """The pages of every layer's tensors an elastic pool has backed (0 for a pool of one allocation)."""
        return self.elastic.backed if self.elastic is not None else 0

    def _back(self, pages, host=False):
        """An elastic pool backs pages [0, pages) of every layer's tensors, rounded up to BACK pages: the givers of the
        device release what its free memory lacks first (and keep free what the step in flight still takes), so the
        pool's growth never overcommits the device. False when the device has no memory for it: nothing is backed
        then. host: from host memory instead, within the pool's host bytes. Host work between steps (reserve, bind,
        stage_prompt), never captured."""
        return self.elastic.back(min(self.pages, -(-int(pages) // BACK) * BACK), host=host)

    @property
    def host_bytes(self):
        """The bytes of the pool's pages that lie in host memory (an elastic pool that ran out of device memory)."""
        return self.elastic.range.host_mapped if self.elastic is not None else 0

    def _unback(self):
        """An elastic pool whose sequences closed gives the backing of the pages past its floor back (keeping BACK
        pages of room), and the device's givers grow into it."""
        keep = min(self.pages, -(-self.floor // BACK) * BACK + BACK)
        if self.elastic is not None and keep + BACK <= self.backed:
            self.elastic.trim(keep)
        elif self.host_bytes:   # pages in host memory are no room worth keeping: the next ones try the device again
            keep = min(self.pages, -(-self.floor // BACK) * BACK)
            if keep < self.backed:
                self.elastic.trim(keep)

    def _drop(self, page):
        self.refs[page] -= 1
        if self.refs[page] == 0:
            heapq.heappush(self.free, page)
            if page == self.floor - 1:
                while self.floor and self.refs[self.floor - 1] == 0:
                    self.floor -= 1
                if self._lender is not None and self.floor <= self._bounds[0]:
                    self._bounds = self._lender(self.floor)
                self._unback()

    def _lend_ahead(self, batch):
        """The borrower hears once of the floor a reserve will reach (the pages it takes are the lowest free ones):
        grown tables and copied shared pages, before any is handed out."""
        self._lend_rows([(batch.row(r)[0], batch.row(r)[2], batch.row(r)[3]) for r in range(batch.rows)])

    def _lend_rows(self, rows):
        """_lend_ahead for rows of (sequence, token count, first position)."""
        if self._lender is None:
            return
        need = 0
        for sequence, count, position in rows:
            table = self._table(sequence)
            last = position + count - 1
            grow = max(0, self._held(last // self.page + 1) - len(table))
            shared = sum(1 for p in self._indices(position // self.page, last // self.page + 1)
                         if p < len(table) and self.refs[table[p]] > 1)
            need += grow + shared
        if need and self.free:
            top = max(heapq.nsmallest(min(need, len(self.free)), self.free))
            high = self._bounds[1]
            if top >= self.floor and (high is None or top >= high):
                self._bounds = self._lender(top + 1)

    # -- lending -------------------------------------------------------------------------------------------------------
    def backed_bytes(self):
        """The device bytes the pool's pages take now: an elastic pool's backing, else its whole allocation."""
        return self.elastic.bytes if self.elastic is not None else self.memory.numel()

    def lendable(self):
        """What a borrower may use: {"memory": the pool's one uint8 allocation, "regions": [(first byte, bytes per page,
        pages)] of each page tensor of each layer, "spare": (first, end) bytes no page ever uses, "floor": pages
        [floor, pages) hold no KV}."""
        return {"memory": self.memory, "regions": list(self.regions), "spare": self.spare, "floor": self.floor}

    def on_reserve(self, callback):
        """callback(floor) -> (low, high): called now, before a page at or past `high` is handed out (the new floor:
        reclaim what lies under it before returning), and after the floor falls to `low` or below (pages freed). None
        removes it."""
        self._lender = callback
        self._bounds = callback(self.floor) if callback is not None else (-1, None)

    def _copy(self, page):
        new = self._take()
        self.k[:, new].copy_(self.k[:, page])
        self.v[:, new].copy_(self.v[:, page])
        if self.k_scales is not None:
            self.k_scales[:, new].copy_(self.k_scales[:, page])
            self.v_scales[:, new].copy_(self.v_scales[:, page])
        self._drop(page)
        return new


def _row_scales(x, top):
    """The FP32 scale of each row: its absolute maximum over `top` (an IEEE division, never a multiply by the
    reciprocal, which torch does for a Python number on CUDA), at least 1e-30."""
    amax = x.abs().amax(dim=-1)
    return (amax / amax.new_full(amax.shape, top)).clamp(min=1e-30)


def int8_rows(rows):
    """Rows [tokens][kv_heads][dim] as INT8 codes and one FP32 scale per token and head: the scale is the row's
    absolute maximum over 127 (at least 1e-30), each value its quotient rounded to the nearest code, ties to even."""
    import torch
    x = rows.float()
    scale = _row_scales(x, 127.0)
    return torch.round(x / scale[..., None]).clamp(-127, 127).to(torch.int8), scale


def nvfp4_rows(rows):
    """Rows [tokens][kv_heads][dim] as nvfp4 pages store them: (bytes [tokens][kv_heads][dim / 2 + dim / 16], one FP32
    scale per token and head), the NVFP4 host codec's rule (crit_plugins.encodings.nvfp4_kv_rows)."""
    from crit_plugins.encodings import nvfp4_kv_rows
    return nvfp4_kv_rows(rows)


def fp8_rows(rows):
    """Rows [tokens][kv_heads][dim] as E4M3 codes and one FP32 scale per token and head: the scale is the row's
    absolute maximum over 448 (at least 1e-30), each value its quotient rounded to the nearest E4M3 value, ties to
    even."""
    import torch
    x = rows.float()
    scale = _row_scales(x, 448.0)
    return (x / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale
