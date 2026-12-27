"""What a way of doing a piece of a step's work costs the device's stream (Host.price).

Host work inside a stream has no cost of its own: the host computes while the device does the step's other work, and
the stream pays for what is left when it comes to the answer, for the post and for the read. So a price is measured
where it is paid. Each way is a callable that puts the whole piece on torch's current stream as the engine does (its
own kernels, its handoff, its copies, and the work the device does meanwhile), and the prices are the stream's times
from the way's first operation to its last, taken by the device's own events.

The device is busy as it is in a step (busy=True): work goes ahead of every timed way, so the way's operations are all
queued before the device reaches the first and it runs them back to back, as a captured graph does, with its clocks
and its link up. Ways are timed in turns, so what the machine does meanwhile meets each of them alike.

    found = host.price(device, {"without": hit, "cpu": miss_on_the_cpu, "link": miss_over_the_link})
    found["cpu"]["us"] - found["without"]["us"]     # what the miss costs a step on the CPU

Each price is {"us": the median, "low", "high": the middle half of the trials, "trials": how many}.
"""

WARM = 3          # turns that are not counted: a way's first use builds its workspaces and brings its pages in
AHEAD_US = 1500   # the work ahead of a timed way: longer than the host takes to queue one


def price(device, ways, trials=24, busy=True):
    """The module's description; ways: {name: callable}. CUDA alone: a stream's events time it."""
    import torch
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"a price is a CUDA stream's time: {device} has none")
    if not ways or trials < 4:
        raise ValueError("a price takes ways to time and 4 trials or more")
    names, found = list(ways), {name: [] for name in ways}
    with torch.cuda.device(device):
        ahead = _Ahead(device) if busy else None
        for turn in range(WARM + trials):
            for at in range(len(names)):
                name = names[(turn + at) % len(names)]
                begun, ended = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if ahead is not None:
                    ahead.run()
                begun.record()
                ways[name]()
                ended.record()
                ended.synchronize()
                if turn >= WARM:
                    found[name].append(1e3 * begun.elapsed_time(ended))
    return {name: _spread(times) for name, times in found.items()}


def _spread(times):
    times = sorted(times)
    n = len(times)
    return {"us": round(times[n // 2], 1), "low": round(times[n // 4], 1), "high": round(times[(3 * n) // 4], 1),
            "trials": n}


class _Ahead:
    """AHEAD_US of device work on the current stream: a matrix product repeated as often as this device needs."""

    def __init__(self, device):
        import torch
        self.x = torch.zeros(1024, 1024, device=device)
        self.times = 1
        for _ in range(3):   # the first product's kernels load, then the clocks come up
            begun, ended = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begun.record()
            for _ in range(32):
                self.x @ self.x
            ended.record()
            ended.synchronize()
        self.times = max(1, round(AHEAD_US / max(1.0, 1e3 * begun.elapsed_time(ended) / 32)))

    def run(self):
        for _ in range(self.times):
            self.x @ self.x
