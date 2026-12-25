"""The buffers a kernel module's launches share, one set an owner. A launch writes its partials, a ring of states or a
prompt chunk's state and reads them back, so two launches in flight over one buffer (two engines of a process on two
streams, their captured graphs replayed side by side) would read each other's. An owner's launches run one at a time;
owners never share a buffer."""
import contextlib
import threading

import torch

_OWNER = threading.local()   # .key, .lasting: the owner() block this thread is in


@contextlib.contextmanager
def owner(key, lasting=None):
    """Launches inside this block take buffers of their own, apart from every other owner's and from the launches outside
    any block. key: any hashable. lasting: the block in which they are made, one that makes tensors outside the capture it
    is entered in (crit_plugins.memory.lasting), so that a launch may be captured before any ran; without one a captured
    launch that needs a new buffer raises."""
    before = current(), getattr(_OWNER, "lasting", None)
    _OWNER.key, _OWNER.lasting = key, lasting
    try:
        yield
    finally:
        _OWNER.key, _OWNER.lasting = before


def current():
    """The key of the owner() block this thread is in, None outside any."""
    return getattr(_OWNER, "key", None)


class Workspace:
    """A buffer of one use: one a device and owner, made at its first launch and again, larger, for a launch it does not
    hold. A graph captured over a buffer replays into it, so an outgrown one stays until its owner's release(): freed, its
    memory would go to other tensors, which a replay then reads and overwrites. zeros: made as zeros."""

    def __init__(self, dtype, least=1, zeros=False):
        self.dtype, self.least, self.zeros = dtype, least, zeros
        self.held = {}   # (device, owner) -> its buffers, the largest last

    def take(self, device, count):
        """The current owner's buffer on `device`: `count` elements or more."""
        held = self.held.setdefault((str(device), current()), [])
        if not held or held[-1].numel() < count:
            make = torch.zeros if self.zeros else torch.empty
            with _uncaptured():
                held.append(make(max(int(count), self.least), dtype=self.dtype, device=device))
        return held[-1]

    def release(self, key):
        """Drops an owner's buffers. Its captured graphs must be gone."""
        for at in [at for at in self.held if at[1] == key]:
            del self.held[at]


def _uncaptured():
    lasting = getattr(_OWNER, "lasting", None)
    if lasting is not None:
        return lasting()
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("a captured launch needs a buffer its kernel keeps, which lies outside the graph's memory: run "
                           "a launch of this size once before the capture, or capture it inside owner(key, lasting)")
    return contextlib.nullcontext()
