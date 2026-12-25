"""crit_kernels.gates: the planted controls fail exactly their gate (on a CUDA device), and the host parts (edge rows,
resource records, limits, the pdl gate's reading of SASS) need none."""
import re

import pytest

from crit_kernels import gates
from crit_kernels.build import manifests


def test_edge_rows_walk_every_power_of_two_edge():
    assert gates.edge_rows(1, 16) == [1, 2, 3, 4, 5, 7, 8, 9, 15, 16]
    assert gates.edge_rows(1, 17)[-3:] == [15, 16, 17]
    assert gates.edge_rows(4, 8) == [4, 5, 7, 8]


def test_resource_records_and_limits():
    records = gates.resource_usage(gates.LIMITS_CONTROL)
    assert [(r[0], r[1]) for r in records] == [("120", "control_too_many_registers"), ("120", "control_too_much_shared"),
                                              ("120", "control_fits")]
    failures, spills = gates.check_limits(records)
    assert len(failures) == 2 and len(spills) == 1
    assert gates.check_limits([("90a", "k", 255, 48 * 1024, 0)]) == ([], [])
    # From sm_90 cuobjdump counts the system's reserved 1 KiB in SHARED: a 48 KiB kernel reads 50176 and fits
    assert gates.check_limits([("90", "k", 64, 48 * 1024 + 1024, 0), ("120", "k", 64, 48 * 1024 + 1024, 0)]) == ([], [])
    assert len(gates.check_limits([("90", "k", 64, 48 * 1024 + 1025, 0)])[0]) == 1
    assert len(gates.check_limits([("80", "k", 64, 48 * 1024 + 1024, 0)])[0]) == 1


def test_function_names_from_symbols():
    assert gates.function_name("_ZN4crit7kernels8mma_rows43_GLOBAL__N__c48bccab_10_fp4_mma_cu_75ab771510fp4_kernelILi8E"
                               "Li2EEEvNS1_7ProblemE") == "fp4_kernel"
    assert gates.function_name("_Z20control_writes_earlyPfPKf") == "control_writes_early"
    assert gates.function_name("_ZL13select_kernelPKfPi") == "select_kernel"
    assert gates.function_name("select_kernel") == "select_kernel"   # extern "C"


def test_pdl_records_and_checks():
    records = gates.prewait(gates.PDL_CONTROL)
    assert [(r[0], gates.function_name(r[1]), r[2]) for r in records] == [
        ("120a", "control_writes_early", "0x0020"), ("120a", "control_loads_early", "0x0020"),
        ("120a", "control_declared", "0x0010"), ("120a", "control_lost", "0x0000"), ("120a", "control_holds_next", "0x0000"),
        ("120a", "control_never_waits", None)]
    assert records[1][3] == [("0x0010", "@P0 LDG.E.128 R4, desc[UR4][R2.64]")] and records[0][4][0][0] == "0x0010"
    failures, lost = gates.check_pdl(records, gates.PDL_CONTROL_DECLARED)
    assert [f.split(":")[0] for f in failures[:3]] == ["sm_120a control_writes_early", "sm_120a control_loads_early",
                                                       "sm_120a control_holds_next"]
    assert "control_gone" in failures[3] and len(failures) == 4
    assert len(lost) == 1 and lost[0].startswith("sm_120a control_lost")
    # A load before the wait passes only where the function is declared; a function with no wait is not read
    assert gates.check_pdl(records[2:3], {"control_declared": "weights"}) == ([], [])
    assert len(gates.check_pdl(records[2:3], {})[0]) == 1
    assert gates.check_pdl(records[5:], {}) == ([], [])
    # A function that waits lets the launch after it in, at its top or once its inputs are read
    assert [r[5] for r in records] == [True, True, True, True, False, False]
    assert "never lets the launch after it in" in gates.check_pdl(records[4:5], {})[0][0]
    # Template instances of one function make one line, with their count; each ELF's architecture is its own
    twice = gates.prewait(gates.PDL_CONTROL + gates.PDL_CONTROL.replace("sm_120a", "sm_90a"))
    failures, lost = gates.check_pdl(twice + twice, gates.PDL_CONTROL_DECLARED)
    assert len(failures) == 7 and "in 2 of its 2 builds" in failures[0] and failures[3].startswith("sm_90a")


def _with_includes(paths):
    """The text of the files `paths` and of the kernel's own headers they include (#include "..."), each once."""
    seen, texts, todo = set(), [], list(paths)
    while todo:
        path = todo.pop()
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        texts.append(text)
        todo += [path.parent / name for name in re.findall(r'^#include "([^"]+)"', text, re.M)]
    return "\n".join(texts)


def test_loads_before_wait_names_kernels_of_the_sources():
    """Every function a kernel.json's loads_before_wait names is a CUDA kernel of its sources or the headers they
    include (the pdl gate holds the build to it), and the declaration says what it reads."""
    for kernel, (folder, manifest) in manifests().items():
        declared = manifest.get("loads_before_wait") or {}
        text = _with_includes([folder / s for s in manifest.get("sources", []) if s.endswith((".cu", ".cuh"))])
        for name, reads in declared.items():
            assert re.search(r"__global__[^;{]*\b" + re.escape(name) + r"\s*\(", text), (kernel, name)
            assert isinstance(reads, str) and reads, (kernel, name)


def test_controls_fail_their_gates():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("the controls run on a CUDA device")
    report = gates.controls()
    assert all(c["ok"] for c in report.values()), report
