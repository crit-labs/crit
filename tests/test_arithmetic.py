"""The paths a projections plugin multiplies a row on (crit_plugins.arithmetic), and what is read off them: the path a call
takes and where it is cut, the rows of a call whose bits are their own, and the level each phase's rows keep."""
from pathlib import Path as FilePath
import sys
import unittest

ROOT = FilePath(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "inference" / "core" / "python"), str(ROOT / "kernels"), str(ROOT / "cli")]

import torch  # noqa: E402

from crit_plugins import quantized  # noqa: E402
from crit_plugins.arithmetic import (ALONE, CALL, DECLARED, Arithmetic, Path, alike, compute, kept, levels,  # noqa: E402
                                     in_slabs, one_row_a_call, pick, row_invariance, slabs_a_call)
from crit_plugins.exactness import lowest  # noqa: E402
from crit_plugins.kernels import order  # noqa: E402

TILE, GEMV = Arithmetic("bf16", "tile"), Arithmetic("bf16", "gemv")
STAGED = Arithmetic("fp8", "staged", declared=True)
FOLLOWS = Arithmetic("bf16")   # its order follows the call


def path(arithmetic, rows=None, run=None):
    return Path("a kernel", arithmetic, run, rows)


class LevelTests(unittest.TestCase):
    def test_a_phases_level_follows_from_what_its_paths_compute(self):
        tile, gemm = path(TILE, 64), path(FOLLOWS)
        fp8 = path(TILE._replace(activations="fp8"))
        for decode, prompt, expected in (
                ([tile], [path(TILE)], ("row-exact", "exact")),             # the decode rows' operands and order
                ([tile], [path(GEMV)], ("row-exact", "row-exact")),         # an order of their own
                ([tile], [fp8], ("row-exact", "row-exact")),                # other operands in the same order
                ([tile], [gemm], ("row-exact", "repeatable")),
                ([tile], [tile, gemm], ("row-exact", "repeatable")),        # the chunk's length picks the path
                ([tile], [tile, path(TILE)], ("row-exact", "exact")),       # two kernels, one arithmetic
                ([path(STAGED, 8)], [path(STAGED)], ("declared", "declared")),
                ([tile], [path(STAGED)], ("row-exact", "row-exact")),       # a declared order the decode rows lack
                ([gemm], [gemm], ("repeatable", "repeatable")),
                ([path(GEMV, 2), tile], [path(TILE)], ("repeatable", "row-exact"))):   # a call's rows pick the path
            found = levels({"decode": decode, "prompt": prompt}, rows=64)
            self.assertEqual((found["decode"], found["prompt"]), expected, (decode, prompt))

    def test_rows_no_matrix_describes_are_judged_the_same_way(self):
        own = ALONE._replace(order="the prompt rows'")
        for decode, prompt, expected in (
                (ALONE, ALONE, ("row-exact", "exact")), (ALONE, own, ("row-exact", "row-exact")),
                (ALONE, CALL, ("row-exact", "repeatable")), (CALL, CALL, ("repeatable", "repeatable")),
                (DECLARED, DECLARED, ("declared", "declared")), (DECLARED, ALONE, ("declared", "row-exact")),
                (DECLARED, CALL, ("declared", "repeatable")), (ALONE, (ALONE, own), ("row-exact", "repeatable")),
                (ALONE, None, ("row-exact", None)), (None, CALL, (None, "repeatable")), (None, None, (None, None))):
            found = kept(decode, prompt)
            self.assertEqual((found["decode"], found["prompt"]), expected, (decode, prompt))

    def test_decode_rows_are_judged_on_the_paths_their_calls_reach(self):
        # a GEMV up to 8 rows, then the tile: calls of up to 8 rows take the GEMV alone, and Core makes none shorter
        paths = {"decode": [path(GEMV, 8), path(TILE, 64)], "prompt": [path(GEMV)]}
        self.assertEqual(alike(paths["decode"], 64), 8)
        self.assertEqual(levels(paths, rows=8), {"decode": "row-exact", "prompt": "exact"})
        self.assertEqual(levels(paths, rows=1), levels(paths, rows=8))
        self.assertEqual(levels(paths, rows=16), {"decode": "repeatable", "prompt": "row-exact"})

    def test_the_rows_of_a_call_that_keep_their_bits(self):
        self.assertEqual(alike([path(TILE, 64)], 16), 16)      # a path's last call is cut: any number of rows
        self.assertEqual(alike([path(TILE, 8)], 16), 16)
        self.assertEqual(alike([path(GEMV, 2), path(TILE, 64)], 64), 2)
        self.assertEqual(alike([path(TILE, 2), path(TILE, 64)], 64), 64)
        self.assertEqual(alike([path(FOLLOWS)], 16), 1)

    def test_a_row_a_call_gives_a_row_an_order_of_its_own(self):
        alone = one_row_a_call(path(FOLLOWS), "alone")
        self.assertEqual((alone.kernel, alone.rows), ("alone", 1))
        self.assertEqual(levels({"decode": [alone], "prompt": [alone]}), {"decode": "row-exact", "prompt": "exact"})
        self.assertEqual(one_row_a_call(path(TILE), "alone").arithmetic, TILE)   # which it has already

    def test_calls_of_one_row_count_give_a_row_the_bits_it_has_alone(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            calls, matrix = [], torch.randn(1024, 24, device=device)

            def product(x, matrix, out_dtype):
                calls.append(x.shape[0])
                return x @ matrix
            slabs = slabs_a_call(path(FOLLOWS, run=product), "slabs")
            self.assertEqual(levels({"decode": [slabs], "prompt": [slabs]}), {"decode": "row-exact", "prompt": "exact"})
            x = torch.randn(150, 1024, device=device)
            alone = torch.cat([compute([slabs], x[t:t + 1], matrix) for t in range(150)])
            for first, count in ((0, 150), (3, 2), (85, 65), (20, 64)):
                self.assertTrue(torch.equal(compute([slabs], x[first:first + count], matrix),
                                            alone[first:first + count]), (device, first, count))
            self.assertEqual(set(calls), {64 if device == "cuda" else 1})
            self.assertTrue(torch.allclose(in_slabs(lambda rows: rows @ matrix, x), x @ matrix, atol=1e-3))

    def test_the_facts_and_the_lowest_level(self):
        for level, chunks, decoded in ((None, False, False), ("repeatable", False, False), ("row-exact", True, False),
                                       ("exact", True, True), ("declared", True, True)):
            self.assertEqual(row_invariance(16, level), {"rows": 16, "prompt_rows": chunks, "prompt_exact": decoded})
        self.assertEqual(lowest([{"decode": "declared", "prompt": None}, {"decode": "row-exact"}]),
                         {"decode": "row-exact", "prompt": None})
        self.assertEqual(lowest([]), {"decode": None, "prompt": None})


class ComputeTests(unittest.TestCase):
    def test_a_call_takes_the_first_path_that_holds_it_and_the_last_is_cut(self):
        calls = []

        def run(name):
            def product(x, matrix, out_dtype):
                calls.append((name, x.shape[0], quantized.carried(x, "fp8_codes") is not None))
                return x @ matrix
            return product
        paths = [path(TILE, 4, run("short")), path(TILE, 16, run("long"))]
        self.assertEqual([pick(paths, rows).rows for rows in (1, 4, 5, 16, 40)], [4, 4, 16, 16, 16])
        x, matrix = torch.randn(40, 8), torch.randn(8, 3)
        quantized.attach(x, "fp8_codes", (torch.zeros(40, 8, dtype=torch.uint8), torch.ones(40)))
        self.assertTrue(torch.equal(compute(paths, x[:3], matrix), x[:3] @ matrix))
        self.assertTrue(torch.allclose(compute(paths, x, matrix), x @ matrix))
        # a long call's runs keep what its rows carry
        self.assertEqual(calls, [("short", 3, False), ("long", 16, True), ("long", 16, True), ("long", 8, True)])


class KernelOrderTests(unittest.TestCase):
    def test_a_structures_order_is_the_one_its_kernel_json_states(self):
        self.assertEqual(order("mma-rows", "prompt-tile", 2), order("mma-rows", "decode-tile", 2))   # its bits_of
        self.assertNotEqual(order("mma-rows", "decode-tile", 2), order("mma-rows", "decode-tile", 4))
        self.assertNotEqual(order("mma-rows", "fp8-tile", 2), order("mma-rows", "decode-tile", 2))
        self.assertEqual(order("fp8-block-rows", "gemm-staged"), order("fp8-block-rows", "rows"))    # both declared
        self.assertTrue(order("fp8-block-rows", "rows")["declared"])
        self.assertEqual(order("fixed-tile-gemm", "cuda-mm-split"), {"order": None, "declared": False})   # repeatable
        with self.assertRaises(KeyError):
            order("mma-rows", "no-such-structure")


if __name__ == "__main__":
    unittest.main()
