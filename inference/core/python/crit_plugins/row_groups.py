"""Exact rows: the token ranges a step's matrices multiply apart, and the products over them.

A batched engine's reply must not depend on the requests beside it, and a prompt row's bits must follow from the
prompt alone: every prompt chunk (a prefill row of the batch, however short) is multiplied alone with `prompt=True` (the
prompt rows' arithmetic at every length), and decode tokens (decode rows and verify windows of any width, a round's
columns, draft steps) with `prompt=False` in calls of at most the rows a decode call of the matrix takes, each row with
the bits it has alone, in a step as in a captured round (docs/PLUGINS.md, row invariance). The phase is the batch's
(StepBatch.prompt_row), never a row's length.

A step has one list of groups, its rows' phases; a matrix's calls are cut from it for that matrix. A product costs
little more for many rows than for one, since either reads the whole matrix, so each matrix takes as many rows a call as
its own kernel does (projections:call-rows), whatever the others take.
"""
from .device import DECODE_ROWS, invariant_rows, row_groups
from .fused import ROW_ARGUMENTS
from .quantized import rows as _rows
from .read_ahead import product as launched


class RowGroups:
    """The projections slot over a step's row groups: [(first, end, prompt)]."""

    def __init__(self, projections):
        self.proj = projections
        self._call_rows = getattr(projections, "call_rows", None)
        # what a plugin that states no matrix's own takes for every matrix
        self._least = invariant_rows(projections) if self._call_rows is None else None

    def of(self, batch):
        """[(first, end, prompt)] of a StepBatch, RoundBatch or PromptBatch, by each row's phase: a prompt chunk
        alone (a prefill row of any length: a one-token chunk, a prompt-cache hit's remainder, and a decode row of a
        request that asks decode_via_prompt, which the model builds a prefill row), decode tokens (decode rows and
        verify windows of any width, a round's columns) in runs: crit_plugins.device.row_groups."""
        return row_groups(batch)

    def rows(self, count):
        """The group of `count` one-token rows (logits rows, draft steps)."""
        return [(0, count, False)]

    def each(self, groups, n):
        """The groups of n rows a token (its residual streams)."""
        return [(first * n, end * n, prompt) for first, end, prompt in groups]

    def most(self, matrix):
        """The most rows a decode call of `matrix` takes, each with the bits it has alone (projections:call-rows; without
        it, invariant_rows)."""
        return self._least if self._call_rows is None else max(DECODE_ROWS, self._call_rows(matrix))

    def calls(self, matrix, groups):
        """The calls the groups' product with `matrix` makes: a prompt chunk's rows in one, decode rows in calls of at
        most most(matrix)."""
        most = self.most(matrix)
        if all(prompt or end - first <= most for first, end, prompt in groups):
            return groups
        found = []
        for first, end, prompt in groups:
            step = end - first if prompt else most
            found += [(at, min(at + step, end), prompt) for at in range(first, end, step)]
        return found

    def matmul(self, x, matrix, groups, out_dtype=None, **hook):
        """The product over the groups; hook: a fused call's prologue= or epilogue= (crit_plugins.fused), which
        every call takes (fuses), an epilogue's tensors of x's rows cut with them and its outputs (a tuple each) joined
        over the calls."""
        groups = self.calls(matrix, groups)
        if len(groups) == 1:
            first, end, prompt = groups[0]
            found = self.proj.matmul(x, matrix, out_dtype=out_dtype, prompt=prompt, **hook)
            launched(self.proj, matrix)
            return found
        import torch
        found = [self.proj.matmul(_rows(x, first, end), matrix, out_dtype=out_dtype, prompt=prompt,
                                  **_cut(hook, first, end))
                 for first, end, prompt in groups]
        launched(self.proj, matrix)
        if not isinstance(found[0], tuple):
            return torch.cat(found)
        return tuple(None if parts[0] is None else torch.cat(parts) for parts in zip(*found))

    def fuses(self, matrix, hook, groups):
        """Whether every call of the groups' product with `matrix` takes the hook (the projections plugin's fuses,
        crit_plugins.fused); False where the plugin fuses nothing."""
        fuses = getattr(self.proj, "fuses", None)
        return fuses is not None and all(fuses(matrix, hook, end - first, prompt)
                                         for first, end, prompt in self.calls(matrix, groups))

    def prepass(self, matrix, groups):
        """Whether a call of the groups' product with `matrix` quantizes rows that carry nothing in a launch of its own
        (the projections plugin's prepass; without one, wherever it reads a quantized form)."""
        ask = getattr(self.proj, "prepass", None) or getattr(self.proj, "activation_form", None)
        return ask is not None and any(ask(matrix, end - first, prompt)
                                       for first, end, prompt in self.calls(matrix, groups))

    def form(self, matrix, groups):
        """The activation form every call of the groups' product with `matrix` reads its rows in where they carry it
        (the projections plugin's activation_form: crit_plugins.quantized), or None: calls that disagree (decode rows
        on one path, a prompt chunk on another) ask for none."""
        ask = getattr(self.proj, "activation_form", None)
        if ask is None:
            return None
        found = {ask(matrix, end - first, prompt) for first, end, prompt in self.calls(matrix, groups)}
        return next(iter(found)) if len(found) == 1 else None


def _cut(hook, first, end):
    """A fused call's hook for its rows first .. end: an epilogue's tensors of those rows (crit_plugins.fused's
    ROW_ARGUMENTS) cut to them, its other arguments whole."""
    epilogue = hook.get("epilogue")
    if epilogue is None:
        return hook
    at = ROW_ARGUMENTS.get(epilogue[0], ())
    return {**hook, "epilogue": tuple(a[first:end] if i in at else a for i, a in enumerate(epilogue))}
