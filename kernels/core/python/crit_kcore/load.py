"""crit's kernel core for Triton: tile scheduling, loads and programmatic dependent launch (kernels/core/README.md,
"load")."""
import os

import triton
import triton.language as tl

try:   # programmatic dependent launch (9.0 on): griddepcontrol.wait / launch_dependents
    from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait
    HAS_GDC = True
except ImportError:   # an older Triton: kernels launch without it (their PDL 0), and these do nothing
    HAS_GDC = False

    @triton.jit
    def gdc_wait():
        pass

    @triton.jit
    def gdc_launch_dependents():
        pass


@triton.jit
def gdc_relay(PDL: tl.constexpr):
    """The start of a small kernel, one that loads nothing before its wait, as a programmatic dependent (PDL 1, launched
    with launch_pdl; PDL 0: nothing): it lets the next kernel start its programs, then waits for the kernel before it
    (its writes visible). A product behind a chain of such kernels so loads its first weights while they run. A kernel
    that loads ahead of its wait waits first (gdc_wait, then gdc_launch_dependents), or the next one's loads queue with
    its own. Speed only."""
    if PDL != 0:
        gdc_launch_dependents()
        gdc_wait()


def switch_on(name):
    """An ablation's switch: on unless the environment variable `name` is "0", read at each call so one process can
    capture a round each way (the CUDA launches read it too, load.cuh's switch_on). CRIT_PDL: programmatic launches;
    CRIT_FOLD: a split product's parts added in its own launch (decode-gemv); CRIT_MERGE: two launches' work
    merged into one (grouped-experts' plan beside its inputs); CRIT_PERSISTENT: a persistent launch's tasks
    (tasks.cuh) in place of the launches they replace (grouped-experts' FP4 layer)."""
    return os.environ.get(name, "1") != "0"


def programmatic_enabled():
    """Whether programmatic launches are on (CRIT_PDL)."""
    return switch_on("CRIT_PDL")


@triton.jit
def grouped_tile(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
    """Program pid's output tile (tm, tn) of an [M][N] output in BLOCK_M x BLOCK_N tiles, grouped: GROUP_M row tiles
    walk the column tiles together, so the programs running at once share the operand rows and columns they read in
    L2. Which tile a program takes, never what an output computes."""
    tiles_m, tiles_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    group = pid // (GROUP_M * tiles_n)
    first = group * GROUP_M
    size = tl.minimum(tiles_m - first, GROUP_M)
    tm = first + (pid % (GROUP_M * tiles_n)) % size
    tn = (pid % (GROUP_M * tiles_n)) // size
    return tm, tn
