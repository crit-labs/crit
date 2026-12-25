"""Core's row groups (crit_plugins.row_groups): which rows of a step are multiplied apart, what a product over them is asked
to do besides, and what each call's rows carry."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))

import torch  # noqa: E402

from crit_plugins import StepBatch, quantized  # noqa: E402
from crit_plugins.device import DECODE, PREFILL  # noqa: E402
from crit_plugins.row_groups import RowGroups, _cut  # noqa: E402

STEP, MIXED = [(0, 8, False), (8, 9, False)], [(0, 8, False), (8, 40, True)]


class Batch:
    """A step's rows: `lengths`, each a decode row unless its index is in `prompts`."""

    def __init__(self, lengths, prompts=()):
        self.round, self.rows, self._prompts = False, len(lengths), set(prompts)
        self.starts = [0]
        for n in lengths:
            self.starts.append(self.starts[-1] + n)
        self.tokens = self.starts[-1]

    def prompt_row(self, r):
        return r in self._prompts


class Projections:
    """A plugin that says of all its matrices together how many rows a decode call takes."""

    def facts(self):
        return {"row_invariance": {"rows": 8}}


class EachMatrix(Projections):
    """One that says it of each matrix (projections:call-rows): here a matrix is that number."""

    def call_rows(self, matrix):
        return matrix


class RowGroupTests(unittest.TestCase):
    def test_prompt_chunks_go_alone_and_decode_rows_in_runs(self):
        groups = RowGroups(Projections())
        # ten decode rows, a prompt chunk of 5, two decode rows (StepLayout puts decode rows first; this mixes them)
        found = groups.of(Batch([1] * 10 + [5] + [1] * 2, prompts={10}))
        self.assertEqual(found, [(0, 10, False), (10, 15, True), (15, 17, False)])
        self.assertEqual(groups.rows(17), [(0, 17, False)])
        # three rows a token
        self.assertEqual(groups.each([(0, 3, False), (3, 8, True)], 3), [(0, 9, False), (9, 24, True)])

    def test_each_matrix_cuts_the_decode_rows_by_what_its_calls_take(self):
        step = [(0, 20, False), (20, 60, True), (60, 63, False)]
        each = RowGroups(EachMatrix())
        self.assertIs(each.calls(64, step), step)   # nothing to cut
        self.assertEqual(each.calls(16, step), [(0, 16, False), (16, 20, False), (20, 60, True), (60, 63, False)])
        self.assertEqual(each.most(4), 8)           # the slot's least
        # a plugin that says it of all matrices together
        self.assertEqual(RowGroups(Projections()).calls(None, step),
                         [(0, 8, False), (8, 16, False), (16, 20, False), (20, 60, True), (60, 63, False)])

    def test_a_product_over_row_groups_is_the_products_of_its_calls(self):
        made = []

        class Multiplies(EachMatrix):
            def matmul(self, x, matrix, out_dtype=None, prompt=False, **hook):
                made.append((matrix, x.shape[0], prompt))
                return x + matrix

            def fuses(self, matrix, hook, count, prompt):
                return count <= 16

        groups, step, x = RowGroups(Multiplies()), [(0, 20, False), (20, 23, True)], torch.randn(23, 4)
        for matrix, calls in ((64, [(20, False), (3, True)]), (16, [(16, False), (4, False), (3, True)])):
            made.clear()
            self.assertTrue(torch.equal(groups.matmul(x, matrix, step), x + matrix))
            self.assertEqual(made, [(matrix, *call) for call in calls])
        # a question about the product is asked of the calls it makes
        self.assertEqual([groups.fuses(matrix, "silu_gates", step) for matrix in (64, 16)], [False, True])

    def test_a_one_token_prompt_chunk_is_a_prompt_row_and_a_verify_window_decode_rows(self):
        # A prompt-cache hit leaves a one-token remainder: a prefill row, multiplied alone with the prompt rows'
        # arithmetic (it was a decode row by its length, and a repeated request diverged after ~30 tokens). A verify
        # window outside a captured round is decode tokens, as a round's columns are, not a prompt chunk.
        groups = RowGroups(Projections())
        self.assertEqual(groups.of(Batch([1, 1, 1], prompts={1})), [(0, 1, False), (1, 2, True), (2, 3, False)])
        self.assertEqual(groups.of(Batch([1, 12, 3, 40], prompts={3})), [(0, 16, False), (16, 56, True)])

    def test_a_steps_prompt_chunks_are_its_prefill_rows_however_short(self):
        # The plugins read a row's phase from the batch: a 3-token chunk and a one-token row decode_via_prompt names
        # (the model builds it a prefill row) are prompt rows, so a short chunk keeps the bits of the same rows in a
        # longer one.
        batch = StepBatch.build([("a", 9, 1, DECODE), ("b", 0, 3, PREFILL), ("c", 4, 1, PREFILL), ("d", 0, 40, PREFILL)],
                                "cpu")
        self.assertEqual(batch.prompts, {1, 2, 3})
        self.assertEqual(RowGroups(Projections()).of(batch), [(0, 1, False), (1, 4, True), (4, 5, True), (5, 45, True)])

    def test_a_question_about_a_product_is_asked_of_every_call_of_its_groups(self):
        class Asked(Projections):
            def activation_form(self, matrix, count, prompt):
                return matrix.get("prompt" if prompt else "decode")

            def fuses(self, matrix, hook, count, prompt):
                return hook in matrix.get("fuses", ()) and not prompt

        class Launches(Asked):
            def prepass(self, matrix, count, prompt):
                return matrix.get("prepass", False)

        groups = RowGroups(Asked())
        both, one = {"decode": "fp8_rows", "prompt": "fp8_rows"}, {"decode": "fp8_rows"}
        self.assertEqual(groups.form(both, MIXED), "fp8_rows")
        self.assertEqual(groups.form(one, STEP), "fp8_rows")
        self.assertIsNone(groups.form(one, MIXED))   # its prompt rows read the rows as they are
        self.assertIsNone(groups.form({}, STEP))
        self.assertTrue(groups.fuses({"fuses": ["silu_gates"]}, "silu_gates", STEP))
        self.assertFalse(groups.fuses({"fuses": ["silu_gates"]}, "silu_gates", MIXED))
        self.assertTrue(groups.prepass(one, STEP))                           # no prepass: a form means one
        self.assertFalse(RowGroups(Launches()).prepass(one, STEP))
        self.assertTrue(RowGroups(Launches()).prepass({"prepass": True}, STEP))
        plain = RowGroups(Projections())                                     # a plugin that answers none of them
        self.assertEqual((plain.form(both, STEP), plain.fuses(both, "silu_gates", STEP), plain.prepass(both, STEP)),
                         (None, False, False))

    def test_a_calls_rows_keep_what_they_carry(self):
        seen = []

        class Carried(Projections):
            def matmul(self, x, matrix, out_dtype=None, prompt=False):
                seen.append((quantized.carried(x, "fp8_rows"), prompt))
                return x

        x = quantized.attach(torch.randn(12, 4), "fp8_rows", (torch.randn(12, 4), torch.rand(12)))
        RowGroups(Carried()).matmul(x, None, [(0, 8, False), (8, 12, True)])
        self.assertEqual([(tuple(found[0].shape), prompt) for found, prompt in seen], [((8, 4), False), ((4, 4), True)])
        self.assertTrue(torch.equal(seen[1][0][1], x.quantized["fp8_rows"][1][8:12]))

    def test_a_product_over_row_groups_cuts_only_an_epilogues_row_arguments(self):
        # softplus_decay's bias and rate are one value a column: whole in every group's call, even where the
        # columns are as many as the rows (32 value heads, 32 rows)
        from crit_plugins.fused import HOOKS, ROW_ARGUMENTS
        self.assertTrue(set(ROW_ARGUMENTS) <= set(HOOKS))
        bias, rate, streams = torch.arange(32.0), torch.arange(32.0) + 1, torch.zeros(32, 4, 8)
        hook = _cut({"epilogue": ("softplus_decay", bias, rate)}, 16, 32)
        self.assertIs(hook["epilogue"][1], bias)
        self.assertIs(hook["epilogue"][2], rate)
        cut = _cut({"epilogue": ("stream_sum", streams, "sigmoid", 0.25)}, 16, 32)["epilogue"]
        self.assertEqual((tuple(cut[1].shape), cut[2:]), ((16, 4, 8), ("sigmoid", 0.25)))
        self.assertEqual(_cut({"prologue": "silu_mul"}, 0, 16), {"prologue": "silu_mul"})


if __name__ == "__main__":
    unittest.main()
