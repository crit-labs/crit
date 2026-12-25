"""The decode kernels' sweep benches find their shapes on a model without a GPU: every structure's shapes() over the
model's matrices, AWQ's and GPTQ's too, keyed by crit_kernels.weight_formats."""
import importlib.util
from pathlib import Path
import sys

import pytest

from crit_kernels import weight_formats
from crit_kernels.model import Model

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "tests"))
from support import layouts  # noqa: E402


def _bench(kernel):
    path = Path(__file__).resolve().parents[2] / kernel / "bench.py"
    spec = importlib.util.spec_from_file_location(f"{kernel.replace('-', '_')}_bench_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STRUCTURES = [("decode-gemv", "GemvCuda"), ("decode-gemv", "GemvTriton"), ("mma-rows", "DecodeTile"),
              ("mma-rows", "PromptTile")]


@pytest.mark.parametrize("kernel, structure", STRUCTURES)
def test_a_structure_for_every_format_keys_each_by_its_weights(tmp_path, kernel, structure):
    """The codes are one table's (weight_formats.WEIGHTS), and an INT4 matrix is one of its keys."""
    bench = getattr(_bench(kernel), structure)()
    shapes = bench.shapes(Model(layouts.write(tmp_path / "every format")))
    assert {(s["format"], s["weights"]) for s in shapes} == {("nvfp4", 0), ("fp8", 1), ("mxfp8", 2), ("bf16", 3)}
    (int4,) = bench.shapes(Model(layouts.write_integers(tmp_path / "awq", "awq")))
    assert int4 == {"name": "model.layers.0.mlp.up_proj", "N": 96, "K": 64, "group": 32,
                    "weights": weight_formats.WEIGHTS["int4_zp"]}
