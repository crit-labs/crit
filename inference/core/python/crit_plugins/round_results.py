"""Where a round's results reach the host (crit_plugins.rounds): two halves of host memory which the rounds write by
turns, so that one round's results stand while the next round runs, each with the number of the round that wrote it."""
from .extensions import core_extension


class RoundResults:
    """`parts` {name: (shape, dtype)} of a round's results in pinned host memory, twice: halves[i][name], half 1
    half_bytes past half 0. The round numbered n (one more than the round's before it) writes its results into half n %
    2 and then n into that half's first word (words[n % 2][0]), all in one launch of Core's round_steps.cu, the round's
    last. So whoever sees a number may read that round's results, without a wait for the stream, until the round after
    the next writes there. Core's native rounds do (crit/step_engine.h's StepRounds::number, half_bytes), and newest()
    gives the half of the last round to end.

    The half's other two words are the round's times on the device's clock, in ns: how long the device stood still
    between the round before it and this one, and how long this one ran. The round's first launch (rounds.RoundSteps's
    start) notes when it begins in `last`, beside the number and the end of the round before; both are 0 for a round
    without that launch.

    Where that launch is not there (`numbered` False: off CUDA, ROCm included, or where the extension does not build)
    the rounds copy their results into the first half and count nothing: a round is then waited for before the next one
    is launched."""

    def __init__(self, torch, device, parts):
        self.torch, self.device = torch, device
        at, places = 24, {}   # the half's words first; every part at a whole multiple of 8 bytes
        for name, (shape, dtype) in parts.items():
            size = torch.empty(0, dtype=dtype).element_size()
            for extent in shape:
                size *= int(extent)
            places[name] = (at, size, shape, dtype)
            at += (size + 7) // 8 * 8
        self.half_bytes = (at + 63) // 64 * 64
        region = torch.zeros(2 * self.half_bytes, dtype=torch.uint8, pin_memory=device.type == "cuda")
        self.words = region.view(torch.long).view(2, -1)[:, :3]
        self.halves = tuple({name: region[half + start:half + start + size].view(dtype).view(shape)
                             for name, (start, size, shape, dtype) in places.items()}
                            for half in (0, self.half_bytes))
        self.last = torch.zeros(3, dtype=torch.long, device=device)   # round_steps.h's Last, kept between the rounds
        self._module = None

    @property
    def numbered(self):
        """Whether the rounds number their results (the class docstring)."""
        if self._module is None:
            hip = getattr(self.torch.version, "hip", None)
            self._module = core_extension("crit_round_steps") if self.device.type == "cuda" and not hip else None
            self._module = self._module or False
        return bool(self._module)

    def publish(self, results, beside):
        """A round's last launch: `results` {part: its device tensor, the part's first rows} into the round's half and
        `beside` [(device tensor, host tensor)] in place, for what a reader takes as of any round."""
        first = self.halves[0]
        pairs = [(source, first[name][:source.shape[0]]) for name, source in results.items()] + list(beside)
        if self.numbered:
            self._module.publish(self.last, self.words[0], self.half_bytes, len(results),
                                 [source for source, _ in pairs], [target for _, target in pairs])
            return
        for source, target in pairs:
            target.copy_(source, non_blocking=True)

    def newest(self):
        """The half holding the results of the last round that ended: {part: tensor}."""
        first, second = self.words[:, 0].tolist()
        return self.halves[second > first]


__all__ = ["RoundResults"]
