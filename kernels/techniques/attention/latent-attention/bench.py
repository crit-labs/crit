"""latent-attention's sweep bench (crit_kernels.sweep): the model's latent geometry (kv_lora_rank, qk_rope_head_dim,
num_attention_heads), one decode row of `rows` columns (a verify window) whose first column sees N cached positions
and each later one a position more (so row 0's call is the same at every row count), against attention-state's float64 reference (latent_attention.py) within BF16 probability
rounding; FlashInfer's MLA wrapper as the yardstick. A configuration that cannot hold its tiles (shared memory) fails
its build or launch and the sweep drops it."""
import importlib.util
from pathlib import Path

import torch

from crit_kernels import contracts

PAGE = 64
LENGTH = 8192
_spec = importlib.util.spec_from_file_location(
    "latent_reference", Path(__file__).resolve().parents[4] / "inference" / "techniques" / "attention" / "attention-state" / "code" /
    "latent_attention.py")
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)


def model_shapes(model):
    rank = model.get("kv_lora_rank") or 0
    rope = model.get("qk_rope_head_dim") or 0
    heads = model.get("num_attention_heads") or 0
    if not (rank and rope and heads) or rank & (rank - 1) or rope & (rope - 1):
        return []
    return [{"R": int(rank), "P": int(rope), "H": int(heads), "PAGE": PAGE, "N": LENGTH, "KIND": kind,
             "scale": float((model.get("qk_nope_head_dim") or rank) + rope) ** -0.5} for kind in (0, 1)]


class Window:
    structure = "window"
    lengths = None
    MOST = 64   # the rows whose queries and positions are made at once: row 0's stay the same up to them

    def __init__(self):
        self._shape, self._state, self._refs = None, {}, {}

    def shapes(self, model):
        return model_shapes(model)

    def _cache(self, shape, rows, device):
        key = tuple(sorted(shape.items()))
        if key != self._shape or rows > self._state["q"].shape[0]:
            self._shape, self._state, self._refs = key, {}, {}
            most = max(rows, self.MOST)
            R, P, H, n = int(shape["R"]), int(shape["P"]), int(shape["H"]), int(shape.get("N", LENGTH))
            g = torch.Generator(device=device).manual_seed(1)
            pages = -(-(n - 1 + most) // PAGE)
            cache = (torch.randn(pages, PAGE, R + P, generator=g, device=device) * 0.3).to(torch.bfloat16)
            self._state["cache"], self._state["scales"] = cache, None
            if int(shape.get("KIND", 0)):   # the same rows in an E4M3 cache (write()'s rule)
                from crit_kernels.build import load
                fp8 = torch.empty(pages, PAGE, R + P, dtype=torch.float8_e4m3fn, device=device)
                scales = torch.empty(pages, PAGE, 2, device=device)
                rows = cache.view(-1, R + P)
                load("latent-attention").write(rows[:, :R], rows[:, R:], torch.arange(rows.shape[0], device=device),
                                               fp8, scales)
                self._state["cache"], self._state["scales"] = fp8, scales
            self._state["tables"] = torch.randperm(pages, generator=g, device=device).to(torch.int32)[None, :]
            self._state["q"] = (torch.randn(most, H, R + P, generator=g, device=device) * 0.3).to(torch.bfloat16)
        return self._state

    def inputs(self, shape, rows, device):
        s = self._cache(shape, rows, device)
        at = int(shape.get("N", LENGTH)) - 1   # row 0's position, whatever the rows after it
        zero = torch.zeros(1, dtype=torch.int32, device=device)
        return dict(shape=shape, rows=rows, q=s["q"][:rows], cache=s["cache"], scales=s["scales"], tables=s["tables"],
                    zero=zero, at=at, first=torch.full((1,), at, dtype=torch.int64, device=device), n=at + rows)

    def run(self, module, st):
        shape = st["shape"]
        return module.attend(st["q"], st["cache"], st["tables"], st["zero"], st["zero"], st["first"], st["rows"], PAGE,
                             rank=int(shape["R"]), scale=shape.get("scale"), scales=st["scales"])

    def reference(self, st):
        key = (self.structure, st["rows"])
        if key not in self._refs:
            R, n, rows = int(st["shape"]["R"]), st["n"], st["rows"]
            flat = st["cache"].view(-1, st["cache"].shape[-1])
            slots = (st["tables"][0][torch.arange(n, device=flat.device) // PAGE].long() * PAGE
                     + torch.arange(n, device=flat.device) % PAGE)
            rows_ = flat[slots].double()
            if st["scales"] is not None:   # the stored values: codes times their part's scale
                sc = st["scales"].view(-1, 2)[slots].double()
                rows_ = torch.cat([rows_[:, :R] * sc[:, :1], rows_[:, R:] * sc[:, 1:]], dim=-1)
            seen = torch.arange(n, device=flat.device)[None, :] <= (st["at"] + torch.arange(rows, device=flat.device))[:, None]
            scale = st["shape"].get("scale") or (st["cache"].shape[-1]) ** -0.5
            out, _ = ref.latent_attention(st["q"][:, :, :R], st["q"][:, :, R:], rows_[:, :R], rows_[:, R:], seen, scale)
            self._refs[key] = out
        return self._refs[key]

    def check(self, got, want, st):
        return contracts.check("latent-attention", got, want)

    def first_row(self, out):
        return out[0]

    def bytes(self, shape, rows):
        return (int(shape.get("N", LENGTH)) - 1 + rows) * (int(shape["R"]) + int(shape["P"])) * 2

    def yardstick(self, st):
        if st["scales"] is not None:
            return None   # the yardstick reads 16-bit caches
        try:
            import flashinfer
        except ImportError:
            return None
        R = int(st["shape"]["R"])
        cache, tables, rows, n = st["cache"], st["tables"], st["rows"], st["n"]
        device = cache.device
        ckv, kpe = cache[..., :R].contiguous(), cache[..., R:].contiguous()
        wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(torch.empty(128 << 20, dtype=torch.uint8, device=device))
        used = -(-n // PAGE)
        wrapper.plan(torch.tensor([0, rows], dtype=torch.int32, device=device),
                     torch.tensor([0, used], dtype=torch.int32, device=device), tables[0][:used].contiguous(),
                     torch.tensor([n], dtype=torch.int32, device=device), int(st["shape"]["H"]), R,
                     cache.shape[-1] - R, PAGE, rows > 1, st["shape"].get("scale") or cache.shape[-1] ** -0.5,
                     torch.bfloat16, torch.bfloat16)
        qn, qp = st["q"][:, :, :R].contiguous(), st["q"][:, :, R:].contiguous()
        return lambda: wrapper.run(qn, qp, ckv, kpe)


class Prompt(Window):
    """The prompt reader (structure prompt): a chunk of `rows` tokens, the first of them seeing N cached positions,
    against the same float64 reference; FlashInfer's MLA wrapper with causal prompt rows as the yardstick."""
    structure = "prompt"
    MOST = 2048

    def run(self, module, st):
        shape = st["shape"]
        return module.prefill(st["q"], st["cache"], st["tables"][0], st["at"], PAGE, rank=int(shape["R"]),
                              scale=shape.get("scale"), scales=st["scales"])


class Fused(Prompt):
    """The exact prompt reader (structure fused): the same chunk of `rows` tokens as windows of up to MAX_COLUMNS
    columns through attend(fused=True), against the same float64 reference: each token the bits of its position
    decoded (the window structure's; tests/test_latent_attention.py holds them equal); FlashInfer's MLA wrapper with
    causal prompt rows as the yardstick."""
    structure = "fused"

    @staticmethod
    def windows(at, rows, device):
        """A chunk of `rows` tokens from position `at` on as window rows of one sequence."""
        width = 64   # the module's MAX_COLUMNS
        starts = torch.arange(0, rows, width, dtype=torch.int32, device=device)
        return dict(rows_t=torch.zeros_like(starts), starts=starts, firsts=(at + starts).to(torch.int64),
                    counts=torch.clamp(rows - starts, max=width).to(torch.int32), columns=min(width, rows))

    def inputs(self, shape, rows, device):
        st = super().inputs(shape, rows, device)
        st.update(self.windows(st["at"], rows, device))
        return st

    def run(self, module, st):
        shape = st["shape"]
        return module.attend(st["q"], st["cache"], st["tables"], st["rows_t"], st["starts"], st["firsts"],
                             st["columns"], PAGE, counts=st["counts"], rank=int(shape["R"]), scale=shape.get("scale"),
                             scales=st["scales"], fused=True)


def listed_shapes(model):
    """The model's shapes where an indexer picks its tokens' positions: K the picks, and the token's own block."""
    top = int(model.get("index_topk") or 0)
    return [{**shape, "N": max(LENGTH, 4 * top), "K": top + 1} for shape in model_shapes(model)] if top else []


class Listed(Window):
    """Decode rows over block lists (structure listed): `rows` columns, each token its own K positions of N (blocks of
    one: random picks ascending, its own position last), against the float64 reference over the positions it lists; as
    the yardstick FlashInfer's MLA wrapper over each token's listed rows gathered into pages of their own."""
    structure = "listed"

    def shapes(self, model):
        return listed_shapes(model)

    def _lists(self, shape, rows, device):
        """The first `rows` tokens' lists, each token's drawn from a seed of its own."""
        n, k = int(shape["N"]), int(shape["K"])
        lists = self._state.setdefault("lists", [])
        for t in range(len(lists), rows):
            own, g = n - 1 + t, torch.Generator(device=device).manual_seed(3 + t)
            picks = torch.randperm(own, generator=g, device=device)[:k - 1].sort().values
            lists.append(torch.cat([picks, picks.new_tensor([own])]).to(torch.int32))
        return torch.stack(lists[:rows])

    def inputs(self, shape, rows, device):
        st = super().inputs(shape, rows, device)
        st["blocks"] = self._lists(shape, rows, device)
        return st

    def run(self, module, st):
        shape = st["shape"]
        return module.attend(st["q"], st["cache"], st["tables"], st["zero"], st["zero"], st["first"], st["rows"], PAGE,
                             rank=int(shape["R"]), scale=shape.get("scale"), scales=st["scales"], blocks=st["blocks"],
                             block_size=1)

    def _slots(self, st):
        at = st["blocks"].long()
        return st["tables"][0][at // PAGE].long() * PAGE + at % PAGE

    def reference(self, st):
        key = (self.structure, st["rows"])
        if key not in self._refs:
            R, slots, found = int(st["shape"]["R"]), self._slots(st), []
            flat = st["cache"].view(-1, st["cache"].shape[-1])
            seen = torch.ones(1, slots.shape[1], dtype=torch.bool, device=flat.device)
            for t in range(st["rows"]):
                rows = flat[slots[t]].double()
                if st["scales"] is not None:
                    sc = st["scales"].view(-1, 2)[slots[t]].double()
                    rows = torch.cat([rows[:, :R] * sc[:, :1], rows[:, R:] * sc[:, 1:]], dim=-1)
                q = st["q"][t:t + 1]
                found.append(ref.latent_attention(q[:, :, :R], q[:, :, R:], rows[:, :R], rows[:, R:], seen,
                                                  st["shape"].get("scale") or flat.shape[-1] ** -0.5)[0])
            self._refs[key] = torch.cat(found)
        return self._refs[key]

    def bytes(self, shape, rows):
        return rows * int(shape["K"]) * (int(shape["R"]) + int(shape["P"])) * 2

    def yardstick(self, st):
        if st["scales"] is not None:
            return None   # the yardstick reads 16-bit caches
        try:
            import flashinfer
        except ImportError:
            return None
        R, rows, k = int(st["shape"]["R"]), st["rows"], int(st["shape"]["K"])
        flat, slots = st["cache"].view(-1, st["cache"].shape[-1]), self._slots(st)
        device, width = flat.device, flat.shape[-1]
        pages = -(-k // PAGE)
        own = torch.zeros(rows, pages * PAGE, width, dtype=flat.dtype, device=device)
        wrapper = flashinfer.mla.BatchMLAPagedAttentionWrapper(torch.empty(128 << 20, dtype=torch.uint8, device=device))
        count = lambda step: torch.arange(rows + 1, dtype=torch.int32, device=device) * step
        wrapper.plan(count(1), count(pages), torch.arange(rows * pages, dtype=torch.int32, device=device),
                     torch.full((rows,), k, dtype=torch.int32, device=device), int(st["shape"]["H"]), R, width - R,
                     PAGE, False, st["shape"].get("scale") or width ** -0.5, torch.bfloat16, torch.bfloat16)
        qn, qp = st["q"][:, :, :R].contiguous(), st["q"][:, :, R:].contiguous()

        def run():
            own[:, :k] = flat[slots]
            paged = own.view(rows * pages, PAGE, width)
            return wrapper.run(qn, qp, paged[..., :R].contiguous(), paged[..., R:].contiguous())
        return run


class ListedPrompt(Listed):
    """A prompt chunk of `rows` tokens over block lists (structure listed-prompt), the same reference."""
    structure = "listed-prompt"
    MOST = Prompt.MOST

    def run(self, module, st):
        shape = st["shape"]
        return module.prefill(st["q"], st["cache"], st["tables"][0], st["at"], PAGE, rank=int(shape["R"]),
                              scale=shape.get("scale"), scales=st["scales"], blocks=st["blocks"], block_size=1)

    def yardstick(self, st):
        return None


class ListedFused(ListedPrompt):
    """The exact prompt reader over block lists (structure listed-fused): the chunk as windows of up to MAX_COLUMNS
    columns through attend(blocks=, fused=True), each token the bits of its position decoded."""
    structure = "listed-fused"

    def inputs(self, shape, rows, device):
        st = super().inputs(shape, rows, device)
        st.update(Fused.windows(st["at"], rows, device))
        return st

    def run(self, module, st):
        shape = st["shape"]
        return module.attend(st["q"], st["cache"], st["tables"], st["rows_t"], st["starts"], st["firsts"],
                             st["columns"], PAGE, counts=st["counts"], rank=int(shape["R"]), scale=shape.get("scale"),
                             scales=st["scales"], fused=True, blocks=st["blocks"], block_size=1)
