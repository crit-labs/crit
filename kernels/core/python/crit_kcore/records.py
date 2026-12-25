"""The records a kernel reads its work from (a table of matrices, of jobs): packed on the host, read on the device."""
import torch


def device_bytes(packed, device):
    """`packed` (bytes) as a uint8 tensor on `device`, copied behind the work its stream has queued and without a wait
    for it: the driver takes the bytes of pageable memory at the call. Refused while the stream captures a graph, whose
    copy would read the host's bytes again at every replay, when they are gone: records are made before a capture, or in
    a block outside it (crit_plugins.memory.lasting)."""
    if torch.device(device).type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("a kernel's records are copied from the host: make them before the capture that reads them")
    return torch.frombuffer(bytearray(packed), dtype=torch.uint8).to(device, non_blocking=True)
