"""Weights read ahead: launches in a captured round that bring the matrices its next products multiply by into the
device's L2 cache, beside the launches that compute.

A decode step's product is bound by the reads of its matrix from the device's memory, and between two products, while the
step's small functions run, that memory idles. A reading launch (graph_reads.cu) uses that time: it follows a product,
reads the next matrices, writes nothing, and nothing of the round waits for it. The products after it find their weights
in the L2. The round computes the same bits.

    with Reads(device) as reads:   # a pass being captured, on this thread
        ...                        # crit_plugins.row_groups notes each product it launches: product()
    reads.launch(graph)            # after the capture, before the graph is instantiated

How far ahead (plan): a launch reads whole matrices until half the L2 holds weights that no product has used yet, and
the next one comes once less than a third of that is left. It takes a tenth of the device's multiprocessors, so the
step's own launches keep the rest.

It pays in a round whose small functions take a good part of the time, and it costs where the products alone keep the
memory busy (large matrices, many tokens), since what it reads displaces what the round reads. So the round driver times
rounds of several sizes both ways and records up to how many tokens a round reads ahead (crit_plugins.rounds, the
decision read-ahead:<mode>). It needs a projections plugin that names what its products read (projections:weights).
"""
import os
import threading

from .extensions import core_extension

READ_AHEAD = "CRIT_READ_AHEAD"      # "0": no round reads ahead; "1": every round does, whatever it costs (an ablation's)
LEAST, MOST = 512 << 10, 64 << 20   # the matrices read ahead, in bytes: a smaller one is no gain, a larger one no fit
_THREAD = threading.local()         # .reads: the Reads of the pass this thread captures


def product(projections, matrix):
    """A product of `matrix` was launched on the current stream: noted where this thread captures a pass that reads ahead."""
    reads = getattr(_THREAD, "reads", None)
    if reads is not None:
        reads.product(projections, matrix)


def available(facts, device):
    """Whether rounds can read ahead here: a CUDA device, Core's extension, and a projections plugin (its `facts`) that
    names what its products read."""
    return ("projections:weights" in facts and device.type == "cuda" and os.environ.get(READ_AHEAD, "") != "0"
            and core_extension("crit_graph_passes") is not None)


def forced():
    """Whether every round reads ahead, whatever it costs (READ_AHEAD)."""
    return os.environ.get(READ_AHEAD) == "1"


class Reads:
    """The products of one pass while it is captured, in the order it launches them, and the launches that read their
    matrices ahead."""

    def __init__(self, device):
        import torch
        self.device, self.module, self.products = device, core_extension("crit_graph_passes"), []
        found = torch.cuda.get_device_properties(device)
        self.budget, self.blocks = found.L2_cache_size // 2, max(1, found.multi_processor_count // 10)

    def __enter__(self):
        _THREAD.reads = self
        return self

    def __exit__(self, *_):
        _THREAD.reads = None

    def product(self, projections, matrix):
        import torch
        node = self.module.last_node(torch.cuda.current_stream(self.device).cuda_stream)
        self.products.append((node, [(t.data_ptr(), t.numel() * t.element_size()) for t in projections.weights(matrix)]))

    def launch(self, graph):
        """Adds the reading launches to the captured graph (its raw handle); returns how many."""
        before = []   # one reads after the other: the memory serves what the next product needs first
        found = plan([spans for _, spans in self.products], self.budget, self.module.SPANS)
        for at, spans in found:
            before = [self.module.add_read(graph, [self.products[at][0], *before], spans, self.blocks)]
        return len(found)


def plan(products, budget, most):
    """The reading launches of a pass whose products read `products` [[(address, bytes), ...], ...] in this order:
    [(the place of the product a launch follows, the spans it reads, at most `most`)]. At most `budget` bytes are read
    and not used yet, one matrix aside."""
    sizes = [sum(size for _, size in spans) for spans in products]
    sizes = [size if LEAST <= size <= MOST and len(spans) <= most else 0 for size, spans in zip(sizes, products)]
    found, upto, waiting = [], 0, 0   # upto: the products before it have their matrix read, by themselves or ahead
    for at in range(len(products)):
        if at < upto:
            waiting -= sizes[at]      # this product uses its own
        upto = max(upto, at + 1)
        if waiting >= budget / 3:
            continue
        spans = []
        while upto < len(products):
            if sizes[upto]:
                if len(spans) + len(products[upto]) > most or waiting and waiting + sizes[upto] > budget:
                    break
                spans += products[upto]
                waiting += sizes[upto]
            upto += 1
        if spans:
            found.append((at, spans))
    return found


__all__ = ["READ_AHEAD", "Reads", "available", "forced", "plan", "product"]
