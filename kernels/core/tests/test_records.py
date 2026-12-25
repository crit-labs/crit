"""crit_kcore.records: a kernel's packed records reach the device whole, without a wait for the work queued before them,
and never from inside a capture."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from crit_kcore.records import device_bytes   # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


def test_records_are_the_packed_bytes():
    assert device_bytes(b"\x01\x02\xff", "cpu").tolist() == [1, 2, 255]


@cuda
def test_the_host_does_not_wait_for_the_streams_work():
    stream, busy = torch.cuda.current_stream(), torch.randn(8192, 8192, device="cuda")
    device_bytes(b"warm", "cuda")   # its first copy makes what later ones reuse
    torch.cuda.synchronize()
    for size in (56, 4096, 60000):
        packed = bytes(i * 7 % 256 for i in range(size))
        for _ in range(8):
            busy = busy @ busy * 1e-4
        found = device_bytes(packed, "cuda")
        assert not stream.query(), "the products queued before the copy still run"
        assert bytes(found.cpu().tolist()) == packed


@cuda
def test_a_capture_is_refused():
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with pytest.raises(RuntimeError, match="make them before the capture"):
            device_bytes(b"1234", "cuda")
