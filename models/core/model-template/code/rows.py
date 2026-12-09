"""Two serving contracts of a model plugin, kept here once so that no model plugin writes them again.

Exact rows (RowGroups). A batched engine's reply must not depend on the requests beside it, and a prompt row's bits
must follow from the prompt alone: every prompt chunk (a prefill row of the batch, however short) is multiplied alone
with `prompt=True` (the prompt rows' arithmetic at every length), and decode tokens (decode rows and verify windows
of any width, a round's columns, draft steps) in calls of at most `invariant_rows(projections)` rows, so each row has
the bits it has alone, in a step as in a captured round (docs/PLUGINS.md, row invariance). The phase is the batch's
(StepBatch.prompt_row), never a row's length.

Prompt spans' first guess (fit). Core cancels a request between steps, and crit serve retires the engine when a
cancel does not settle within its grace (one second): every prompt step must finish well inside it, at every context
the engine serves. The spans are Core's prompt-step budget (crit_plugins.steps.StepBudget): it times every prompt step
the engine runs and sizes each chunk by what such steps took at that depth. Its first guess is this model's
calibration at load: three timed prompt steps (a short and a full chunk at position 0, a full chunk at the deepest
position the engine serves, its KV pages written with zeros) and their peaks, fitted as

    seconds(rows, position) = c + a * rows + b * rows * (position + rows)
    bytes(rows)             = m * rows

a measured decision (crit_plugins.decisions.settle) that `crit plugins decisions` records in the package. Where the
engine asks its prompt rows below row-exact (a chunk's boundaries then change its rows' bits), Core keeps the
calibration's spans, so a prompt's chunk boundaries are the same in every process that replays the record.
"""

from crit_plugins.steps import GRACE, QUANTUM, SECONDS  # noqa: F401 - the spans' units, Core's (crit_plugins.steps)


class RowGroups:
    """The token ranges a step's matrices multiply apart, and the matmul over them."""

    def __init__(self, projections):
        from crit_plugins.device import invariant_rows
        self.proj = projections
        self.decode_rows = invariant_rows(projections)

    def of(self, batch):
        """[(first, end, prompt)] of a StepBatch, RoundBatch or PromptBatch, by each row's phase: a prompt chunk
        alone (a prefill row of any length: a one-token chunk, a prompt-cache hit's remainder, and a decode row of a
        request that asks decode_via_prompt, which the model builds a prefill row), decode tokens decode_rows at a
        time (decode rows and verify windows of any width, cut as a captured round cuts its columns: a window's tokens
        the bits they have in the round): Core's crit_plugins.device.row_groups."""
        from crit_plugins.device import row_groups
        return row_groups(batch, self.decode_rows)

    def rows(self, count):
        """Groups of `count` one-token rows (logits rows, draft steps)."""
        step = self.decode_rows
        return [(f, min(f + step, count), False) for f in range(0, count, step)]

    def matmul(self, x, matrix, groups, out_dtype=None, **hook):
        """The product over the groups; hook: a fused call's prologue= or epilogue= (crit_plugins.fused), which
        every group's call takes (fuses), an epilogue's tensors of x's rows cut with them and its outputs (a tuple
        each) joined over the groups."""
        if len(groups) == 1:
            first, end, prompt = groups[0]
            return self.proj.matmul(x, matrix, out_dtype=out_dtype, prompt=prompt, **hook)
        import torch
        from crit_plugins.quantized import rows
        found = [self.proj.matmul(rows(x, first, end), matrix, out_dtype=out_dtype, prompt=prompt,
                                  **_cut(hook, x.shape[0], first, end))
                 for first, end, prompt in groups]
        if not isinstance(found[0], tuple):
            return torch.cat(found)
        return tuple(None if parts[0] is None else torch.cat(parts) for parts in zip(*found))

    def fuses(self, matrix, hook, groups):
        """Whether every call of the groups' product with `matrix` takes the hook (the projections plugin's fuses,
        crit_plugins.fused); False where the plugin fuses nothing."""
        fuses = getattr(self.proj, "fuses", None)
        return fuses is not None and all(fuses(matrix, hook, end - first, prompt) for first, end, prompt in groups)

    def form(self, matrices, groups, forms):
        """The activation form the groups' calls of one of `matrices` read their rows in where the rows carry it
        (the projections plugin's activation_form: crit_plugins.quantized), among those the norms plugin writes
        (`forms`), or None: what the kernel that makes the matrices' input rows is asked to attach. A matrix whose
        groups disagree (decode rows on one path, a prompt chunk on another) asks for none."""
        ask = getattr(self.proj, "activation_form", None)
        if ask is None or not forms:
            return None
        for matrix in matrices:
            found = {ask(matrix, end - first, prompt) for first, end, prompt in groups}
            if len(found) == 1 and next(iter(found)) in forms:
                return next(iter(found))
        return None


def _cut(hook, tokens, first, end):
    """A fused call's hook for rows first .. end of `tokens`: an epilogue's tensors of those rows
    (crit_plugins.fused.ROW_ARGUMENTS) cut to them, its other arguments whole."""
    from crit_plugins.fused import ROW_ARGUMENTS
    epilogue = hook.get("epilogue")
    if epilogue is None:
        return hook
    at = ROW_ARGUMENTS.get(epilogue[0], ())
    return {**hook, "epilogue": tuple(a[first:end] if i in at else a for i, a in enumerate(epilogue))}


from crit_plugins.steps import fit  # noqa: E402,F401 - the spans' cost model, Core's (Steps.calibrated fits with it)
