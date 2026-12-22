"""Partitioned attention in the attention slot: partitioned-attention's partials and merge (implementation.py) as the
host form. On the device, the same technique on one GPU through attention-state's device form (device_attention.py):
crit's split-KV reader splits each row's keys into partitions (piece i of its positions to partition i mod P),
computes each partition's partial output with its log-sum-exp in parallel and merges them in partition order by their
log-sum-exps, so a long row's work spreads over the GPU and follows its length; merge() combines partials computed
elsewhere (a sequence's shards on other devices) the same way, in torch."""
from pathlib import Path

from .partitioned import implementation as partitioned
from .state import device_attention

KERNELS = "paged-kv-attention"


class PartitionedAttention:
    def __init__(self, kv, options, device_form):
        self.kv, self.device_form = kv, device_form
        self.ranks = [partitioned.SequencePartition(options["world"], rank, options["page_size"])
                      for rank in range(options["world"])]

    def attend(self, sequence, queries, positions, scale=None, pending=False):
        rows = self.kv.rows(sequence, pending)
        if not rows:
            raise ValueError("no rows to attend")
        width = len(rows[0][2])
        out = []
        for query, position in zip(queries, positions):
            partials = [partitioned.attention_partial(query, [row for row in rows if rank.owner(row[0]) == rank.rank],
                                                      value_width=width, query_position=position, scale=scale)
                        for rank in self.ranks]
            out.append(list(partitioned.merge_partials(partials).output))
        return out

    # -- the device form ---------------------------------------------------------------------------------------------------
    def forward(self, layer, queries, pool, batch, scale=None, blocks=None, block_size=None, parents=None, lse=False,
                epilogue=None):
        """As softmax-attention's device form (device_attention.DeviceAttention.forward): the rows' keys split over KV
        partitions merged by their log-sum-exps; lse=True also returns each token's log-sum-exp, the normalizer a
        merge across devices needs. epilogue: a hook fuses() took (attention:fused)."""
        return self.device_form.forward(layer, queries, pool, batch, scale, blocks, block_size, parents, lse,
                                        epilogue=epilogue)

    def fuses(self, hook, prompt):
        """attention:fused: whether forward() takes the epilogue `hook` on this phase's calls
        (device_attention.DeviceAttention.fuses; option fusion)."""
        return self.device_form.fuses(hook, prompt)

    def shares_prompt_blocks(self, pool, heads, dtype):
        """Whether prompt rows with block lists read the blocks their neighbours list too once for all of them
        (device_attention.DeviceAttention.shares_prompt_blocks)."""
        return self.device_form.shares_prompt_blocks(pool, heads, dtype)

    def facts(self):
        """The device form's engine facts (device_attention.DeviceAttention.facts)."""
        return self.device_form.facts()

    def exactness(self):
        """The level the device form's rows keep (device_attention.DeviceAttention.exactness)."""
        return self.device_form.exactness()

    def close(self):
        self.device_form.close()

    def merge(self, outs, lses):
        """Partials of the same queries over disjoint keys (outs [parts][tokens][heads][dim], lses [parts][tokens]
        [heads] FP32, -inf for a part with no key) -> (out, lse): merge_partials on the device, the parts weighted by
        exp(lse - max) in part order. A token no part saw gets zeros and -inf."""
        import torch
        outs, lses = torch.stack(list(outs)).float(), torch.stack(list(lses)).float()
        top = lses.amax(0)
        sub = torch.where(top == float("-inf"), 0.0, top)
        weights = torch.where(lses == float("-inf"), 0.0, torch.exp(lses - sub))
        total = weights.sum(0)
        out = (weights[..., None] * outs).sum(0) / total.clamp(min=1e-30)[..., None]
        out = torch.where(total[..., None] > 0, out, 0.0)
        return out, torch.where(total > 0, sub + torch.log(total.clamp(min=1e-30)), float("-inf"))


def _kernels(options):
    """crit's kernel paged-kv-attention, which the device form reads pages with (built on this GPU with the engine's
    tuned knobs or its defaults), or None (option kernels torch, or it does not build here)."""
    if options["kernels"] != "auto":
        return None
    from crit_plugins.kernels import load_kernel
    return load_kernel(KERNELS, folder=Path(__file__).parent)


def _prompt_reader(options, kernels_loaded):
    """The prompt_reader option as the device form takes it: auto follows the level the engine asks of its prompt
    rows (device_attention.asked_prompt_reader)."""
    return device_attention.asked_prompt_reader(options["prompt_reader"], options.get("reader", "split"),
                                                options["flashinfer"], kernels_loaded, options.get("int8_qk", False))


def memory(context, options):
    """What the device form allocates when it is made (device_attention.device_memory), exactly: FlashInfer's
    prompt workspaces where it serves, on a CUDA engine. The split-KV reader's partials are the engine's scratch."""
    loaded = _kernels(options) is not None
    found, host = device_attention.device_memory(device_attention.engine_device(context), options["kernels"],
                                                 loaded, options["workspace_mib"],
                                                 options["flashinfer"], options["flashinfer_mib"], "split",
                                                 _prompt_reader(options, loaded))
    return {"device": found, "host": host}


def create(context, options, parts):
    kernels = _kernels(options)
    form = device_attention.DeviceAttention(kernels, options["kernels"], decode="split",
                                            partitions=options["partitions"], piece=options["piece"],
                                            sparse_partitions=options["sparse_partitions"],
                                            device=device_attention.engine_device(context),
                                            kernels_mib=options["workspace_mib"], flashinfer=options["flashinfer"],
                                            flashinfer_mib=options["flashinfer_mib"],
                                            prompt_reader=_prompt_reader(options, kernels is not None),
                                            reader=options["reader"], scratch=getattr(context, "scratch", None),
                                            fusion=options.get("fusion", "auto"),
                                            prompt_precision=options["prompt_precision"])
    return PartitionedAttention(parts["kv_cache"], options, form)
