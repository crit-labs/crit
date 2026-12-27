"""latent-attention's bench gives row 0 one input at every row count (the sweep compares its bits alone and batched)."""
import importlib.util
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location("latent_bench", Path(__file__).resolve().parents[1] / "bench.py")
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SHAPE = {"R": 16, "P": 8, "H": 2, "PAGE": 64, "N": 300, "K": 33, "KIND": 0, "scale": 0.2}


@pytest.mark.parametrize("name", ["Window", "Prompt", "Fused", "Listed", "ListedPrompt", "ListedFused"])
def test_row_zero_has_one_input_at_every_row_count(name):
    made = getattr(bench, name)()

    def first(rows):
        st = made.inputs(SHAPE, rows, "cpu")
        assert st["q"].shape[0] == st["rows"] == rows and st["n"] == st["at"] + rows
        assert st["n"] <= st["tables"].shape[1] * bench.PAGE
        if "blocks" in st:
            assert st["blocks"].shape == (rows, SHAPE["K"])
            assert (st["blocks"][:, -1] == st["at"] + torch.arange(rows)).all()   # each token's own position last
            assert (st["blocks"].diff(dim=1) > 0).all()
        at = st["firsts"][0] if "firsts" in st else st["first"][0]
        return [st["q"][0], at, st["cache"], st["tables"]] + ([st["blocks"][0]] if "blocks" in st else [])

    alone = first(1)
    for rows in (2, 8, 64) if made.MOST == 64 else (64, 512, 2048):
        assert all(torch.equal(a, b) for a, b in zip(alone, first(rows), strict=True)), rows
    assert all(torch.equal(a, b) for a, b in zip(alone, first(1), strict=True))
    assert int(alone[1]) == SHAPE["N"] - 1
