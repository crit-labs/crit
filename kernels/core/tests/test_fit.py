"""crit_kcore.fit on the host: a launch out of shared memory steps down along the structure's rule until it fits,
once a geometry; a sweep's selection and other errors are raised as they are."""
import sys
from pathlib import Path

import pytest

triton = pytest.importorskip("triton")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from crit_kcore import fit   # noqa: E402


def _short(required):
    return triton.runtime.errors.OutOfResources(required, 101376, "shared memory")


def _launcher(limit, calls):
    def launch(knobs):
        calls.append(dict(knobs))
        need = knobs["BLOCK_M"] * 1024 * knobs["STAGES"]
        if need > limit:
            raise _short(need)
        return "ran"
    return launch


def _smaller(knobs):
    if knobs["STAGES"] > 1:
        return {**knobs, "STAGES": knobs["STAGES"] - 1}
    if knobs["BLOCK_M"] > 32:
        return {**knobs, "BLOCK_M": knobs["BLOCK_M"] // 2}
    return None


def test_a_launch_steps_down_until_it_fits_once_a_geometry():
    cache, calls = {}, []
    assert fit.fitted(_launcher(40 * 1024, calls), {"BLOCK_M": 64, "STAGES": 2}, _smaller, cache, "g") == "ran"
    assert calls == [{"BLOCK_M": 64, "STAGES": 2}, {"BLOCK_M": 64, "STAGES": 1}, {"BLOCK_M": 32, "STAGES": 1}]
    calls.clear()
    fit.fitted(_launcher(40 * 1024, calls), {"BLOCK_M": 64, "STAGES": 2}, _smaller, cache, "g")
    assert calls == [{"BLOCK_M": 32, "STAGES": 1}]   # the knobs found are kept for the geometry
    calls.clear()
    fit.fitted(_launcher(1 << 30, calls), {"BLOCK_M": 64, "STAGES": 2}, _smaller, cache, "other")
    assert calls == [{"BLOCK_M": 64, "STAGES": 2}]


def test_a_selection_or_no_smaller_step_raises():
    with pytest.raises(triton.runtime.errors.OutOfResources):
        fit.fitted(_launcher(1, []), {"BLOCK_M": 64, "STAGES": 2}, _smaller, {}, "g", selected=True)
    with pytest.raises(triton.runtime.errors.OutOfResources):
        fit.fitted(_launcher(1, []), {"BLOCK_M": 64, "STAGES": 2}, _smaller, {}, "g")


def test_other_errors_are_not_stepped_down():
    def launch(knobs):
        raise triton.runtime.errors.OutOfResources(10, 5, "registers")
    with pytest.raises(triton.runtime.errors.OutOfResources):
        fit.fitted(launch, {"BLOCK_M": 64, "STAGES": 2}, _smaller, {}, "g")
