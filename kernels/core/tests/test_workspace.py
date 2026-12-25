"""crit_kcore.workspace: one buffer a device and owner, which grows and keeps the one it outgrew until its owner's
release; a captured launch makes it in the owner's lasting() block, or raises without one."""
import contextlib
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from crit_kcore.workspace import Workspace, current, owner   # noqa: E402


def test_each_owner_takes_a_buffer_of_its_own_until_its_release():
    kept = Workspace(torch.float32, 8)
    outside = kept.take("cpu", 3)
    assert outside.numel() == 8 and kept.take("cpu", 8) is outside
    with owner("a"):
        a = kept.take("cpu", 4)
        with owner("b"):
            b = kept.take("cpu", 4)
        assert current() == "a" and kept.take("cpu", 4) is a
    assert current() is None
    assert len({t.data_ptr() for t in (outside, a, b)}) == 3
    kept.release("a")
    assert [key for _, key in kept.held] == [None, "b"]


def test_an_outgrown_buffer_stays_and_a_zeroed_one_is_zero():
    kept = Workspace(torch.int32, zeros=True)
    first = kept.take("cpu", 2)
    larger = kept.take("cpu", 5)
    assert first.numel() == 2 and larger.tolist() == [0] * 5
    assert kept.take("cpu", 1) is larger
    assert kept.held[("cpu", None)][0] is first


def test_the_owners_lasting_block_makes_it():
    entered = []

    @contextlib.contextmanager
    def lasting():
        entered.append("in")
        yield
        entered.append("out")
    kept = Workspace(torch.float32)
    with owner("a", lasting):
        kept.take("cpu", 2)
        kept.take("cpu", 1)
    assert entered == ["in", "out"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs")
def test_a_captured_launch_without_a_lasting_block_raises():
    kept = Workspace(torch.float32)
    held = kept.take("cuda:0", 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        assert kept.take("cuda:0", 4) is held
        with pytest.raises(RuntimeError, match=r"owner\(key, lasting\)"):
            kept.take("cuda:0", 5)
