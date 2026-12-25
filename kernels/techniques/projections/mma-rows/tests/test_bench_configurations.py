"""The sweep's configurations of the tiles: no two that run the same kernel the same way (the row tiles' compiled knobs
are all rules or all values, and the prompt tile for long calls, which none of them moves, is one; the prompt tile's PR 2
runs with PF 0 whatever PF says), and the launch's own values (a row
tile's matrix rows a CTA, a prompt tile's parts of K) run-time knobs: configurations that differ in them alone share
their compiled code. Without a GPU."""
import pytest

from crit_kernels import build as kbuild
from crit_kernels import sweep as ksweep

ROW_TILES = ("decode-tile", "fp8-tile", "fp4-tile")


def _configurations(structure):
    folder, manifest = kbuild.find("mma-rows")
    bench = ksweep._bench_class(folder, manifest["structures"][structure]["bench"])
    return manifest, bench, ksweep.configurations(manifest, structure, bench)


@pytest.mark.parametrize("structure", ROW_TILES)
def test_a_row_tiles_compiled_knobs_are_all_rules_or_all_values(structure):
    manifest, bench, found = _configurations(structure)
    knobs = manifest["structures"][structure]["knobs"]
    assert not any(spec["default"] for spec in knobs.values())   # each knob's default its rule
    values = 1
    for name, spec in knobs.items():
        values *= 1 if name in bench.runtime else sum(0 < value < 8 for value in spec["values"])
    long = [c for c in found if c["COLS"] == 8]   # the prompt tile, which W8A8 rows on the FP8 MMA do not have
    assert long == ([] if structure == "fp8-tile" else [{"TILE": 0, "HOIST": 1, "READS": 1, "COLS": 8}])
    assert kbuild.defaults(manifest, structure) in found
    assert len(found) == (1 + values) * len(knobs["TILE"]["values"]) + len(long)


def test_prompt_tile_sweeps_pr_2_once_and_keeps_its_defaults():
    manifest, _, found = _configurations("prompt-tile")
    assert not [c for c in found if c["PR"] == 2 and c["PF"] == 1]
    assert [c for c in found if c["PR"] == 2 and c["PF"] == 0]
    assert kbuild.defaults(manifest, "prompt-tile") in found
    knobs = manifest["structures"]["prompt-tile"]["knobs"]
    raw = 1
    for spec in knobs.values():
        raw *= len(spec["values"])
    dropped = raw // len(knobs["PR"]["values"]) // len(knobs["PF"]["values"])   # PR 2 with PF 1, every other knob
    assert len(found) == raw - dropped


@pytest.mark.parametrize("structure, knob", [(name, "TILE") for name in ROW_TILES] +
                         [("prompt-tile", "PK"), ("fp4-prompt-tile", "PK")])
def test_a_launchs_values_are_run_time_knobs(structure, knob):
    _, bench, found = _configurations(structure)
    assert tuple(bench.runtime) == (knob,)
    compiled = [tuple((n, v) for n, v in c.items() if n != knob) for c in found]
    # consecutive: a build of consecutive configurations compiles each kernel once
    runs = [k for i, k in enumerate(compiled) if i == 0 or compiled[i - 1] != k]
    assert len(runs) == len(set(compiled))
