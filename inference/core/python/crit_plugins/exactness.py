"""The exactness of an engine's rows, the exactness setting (strict, relaxed) and the quality modes: Core's, which
everything above Core imports.

An engine says how exact its rows are, per phase ("decode": its decode and verify rows; "prompt": its prompt rows),
on one scale of levels, from the most exact:

    declared    the kernel's declared order: the bits every implementation of that order gives (the CPU tier's rows,
                the decode rows and a prompt GEMM in the same order)
    exact       the bits of another computation of the same rows (a kernel structure's "bits_of", usually the decode
                one): a prompt row then has the bits of the same token decoded
    row-exact   an order of its own that follows the shape and the tuning only: a row's bits do not depend on the rows
                beside it, the row count or a prompt chunk's length
    repeatable  the same call gives the same bits again; a row's bits may follow the row count, the chunk's length or
                the tile

A level keeps what every level below it keeps, and none is below repeatable. For the decode rows exact and row-exact
are one level: they are the bits a prompt row is compared with, so a decode row's exact is written row-exact. A row's
bits follow the order of its sums and the operands summed: an exact prompt row has the bits of the same token decoded,
so it multiplies the operands the decode row multiplies (the same activations, quantized or not, at the same
precision) in the same order. A prompt path that multiplies other operands than the decode rows (FP8 prompt
activations over a 4-bit decode, a decode without the prompt's activation quantization) keeps repeatable or
row-exact, never exact, whatever its order.

The exactness setting is the user's choice of what the levels promise, independent of the quality mode
(EXACTNESS_SETTINGS, SETTING_LEVELS):

    strict      decode row-exact, prompt exact: a prompt row has the bits of the same token decoded, so the serving
                checks hold decoding against prefilling, a prefix against its prompt, the prompt cache, the request
                history and concurrency without a tolerance (crit smoke, Eval's honesty check). The checks are a bug
                detector: stale state and races fail hard instead of hiding in a drift budget.
    relaxed     both phases repeatable, the floor: every plugin left to choose takes its fastest way that keeps it
                (the arithmetic order other engines use: a chunked recurrence, a split of K, FP8 prompt operands),
                and the checks a level no longer promises judge by the run's drift budget. Real faults fail in both.

The default is relaxed. An engine's configuration states its exactness ("exactness": "strict", "relaxed", one level
for both phases, or a level per phase); a phase it leaves out takes the relaxed setting's level (setting()), so an
engine asks strict, or a level above repeatable, only where it says so. label() names the setting completed levels
keep, which the engine's facts state beside the levels asked and kept. A run record or a crit-hub card from before
the setting states none and was measured strict (UNRECORDED_EXACTNESS).

The quality mode is the trade a run makes between quality and speed in the operands' precision and the drift budget
(speed: the stored format's activations, FP8 KV and every 16-bit target matrix, the head among them, in FP8 are the
starting arithmetic; preserve: each precision change is measured first). It gives no level: an engine in either mode
keeps relaxed unless it states strict.

Who states a level. A plugin states the levels its rows keep as it is loaded (its optional exactness(): {phase:
level}), and None for a phase it computes none of the rows' numbers in (a KV cache whose pages hold the rows as
written, a plugin that computes no prompt rows). A plugin in a slot that computes the rows' numbers (projections,
attention, kv_cache, experts, norms, recurrence, router, a slot an engine defines, and the model, for the arithmetic
its own blocks do between the slots) states every phase: a phase it leaves out is unstated, which no level is proven
for, so the engine is labelled relaxed and an engine asked for more than relaxed is refused, the plugin named
(unstated()). The slots whose plugins compute none of the rows' numbers are COMPUTES_NO_ROWS, the one table of them;
a plugin there states nothing, or a level where it chooses to.

crit_kernels reads a kernel.json's structures against these levels (crit_kernels.exactness: a structure's level, the
structures a phase may run); the levels themselves are Core's (core/README.md#what-core-decides).
"""

LEVELS = ("repeatable", "row-exact", "exact", "declared")   # from the least exact
PHASES = ("decode", "prompt")
QUALITY_MODES = ("preserve", "speed")
DEFAULT_QUALITY_MODE = "speed"   # the mode a run, a plan or Eval judges in where it names none
EXACTNESS_SETTINGS = ("strict", "relaxed")
DEFAULT_EXACTNESS = "relaxed"   # the setting a run, a configuration or Eval keeps where it names none
UNRECORDED_EXACTNESS = "strict"   # the setting a run record or card from before the setting was measured in
# The levels each setting asks (the module's description): strict's are the floor of a strict engine.
SETTING_LEVELS = {"strict": {"decode": "row-exact", "prompt": "exact"},
                  "relaxed": {"decode": "repeatable", "prompt": "repeatable"}}

# The slots whose plugins compute none of the rows' numbers (the module's description: who states a level), and why.
# A plugin filling only these states no level; one in any other slot states each phase.
COMPUTES_NO_ROWS = {
    "placement": "decides where each tensor lives",
    "embeddings": "looks a token's row up: the stored row, or its one re-encoding at load (the rows option)",
    "expert_residency": "keeps and moves expert tensors between places",
    "expert_source": "reads expert tensors from their storage",
    "sampler": "chooses tokens from the logits, after the rows the phases compare",
    "drafter": "drafts tokens the target's verify rows, which are decode rows, accept or reject",
    "verifier": "accepts drafts by the target's verify rows, which are decode rows",
}


def computes_rows(slots):
    """Whether a plugin filling `slots` computes the rows' numbers: it fills a slot outside COMPUTES_NO_ROWS."""
    return any(slot not in COMPUTES_NO_ROWS for slot in slots)


def unstated(stated, slots):
    """The phases a plugin filling `slots` leaves unstated: those its exactness() (stated, {phase: level or None})
    names no level or None for, where it computes the rows' numbers (computes_rows); [] for one that does not."""
    stated = stated or {}
    return [phase for phase in PHASES if phase not in stated] if computes_rows(slots) else []


def rank(level):
    """The level's place in LEVELS (a higher rank keeps more); ValueError for another name."""
    if level not in LEVELS:
        raise ValueError(f"exactness {level!r} is not one of {', '.join(reversed(LEVELS))}")
    return LEVELS.index(level)


def phase_rank(phase, level):
    """The level's rank for a phase's rows: for the decode rows exact is row-exact (the one level it is there)."""
    return rank("row-exact" if phase == "decode" and level == "exact" else level)


def keeps(phase, level, asked):
    """Whether rows of `level` keep the `asked` level in the phase: their level is that one or a higher one."""
    return phase_rank(phase, level) >= phase_rank(phase, asked)


def lowest(stated):
    """The lowest level per phase that any of `stated` ({phase: level or None} each) names; None for a phase none
    does."""
    found = {phase: [levels[phase] for levels in stated if levels.get(phase) is not None] for phase in PHASES}
    return {phase: min(levels, key=LEVELS.index) if levels else None for phase, levels in found.items()}


def check_mode(mode):
    """The quality mode, or ValueError where it is not one of QUALITY_MODES."""
    if mode not in QUALITY_MODES:
        raise ValueError(f"quality mode {mode!r} is not one of {', '.join(QUALITY_MODES)}")
    return mode


def check_setting(name):
    """The exactness setting, or ValueError where it is not one of EXACTNESS_SETTINGS."""
    if name not in EXACTNESS_SETTINGS:
        raise ValueError(f"exactness setting {name!r} is not one of {', '.join(EXACTNESS_SETTINGS)}")
    return name


def setting(value=None, base=DEFAULT_EXACTNESS):
    """An engine's exactness as {"decode": level, "prompt": level}. value: a setting (strict, relaxed: its
    SETTING_LEVELS), one level for both phases, or a level per phase; a phase it leaves out, or all of them where it is
    None, takes the `base` setting's level (DEFAULT_EXACTNESS, relaxed, by default). The decode rows' exact is written row-exact, the one
    level it is there."""
    check_setting(base)
    if isinstance(value, str):
        value = dict(SETTING_LEVELS[value]) if value in EXACTNESS_SETTINGS else {phase: value for phase in PHASES}
    value = dict(value or {})
    unknown = set(value) - set(PHASES)
    if unknown:
        raise ValueError(f"exactness is set per phase ({', '.join(PHASES)}), not {', '.join(sorted(unknown))}")
    out = {}
    for phase in PHASES:
        if value.get(phase) is None:
            out[phase] = SETTING_LEVELS[base][phase]
        else:
            rank(value[phase])
            out[phase] = value[phase]
    if out["decode"] == "exact":
        out["decode"] = "row-exact"
    return out


def label(levels):
    """The setting completed levels ({"decode": level, "prompt": level}) keep: strict where the prompt rows keep exact
    and the decode rows row-exact (a prompt row has the bits of the same token decoded), relaxed otherwise."""
    if not isinstance(levels, dict) or set(levels) != set(PHASES):
        raise ValueError(f"a label is given to a level for each phase ({', '.join(PHASES)}), not {levels!r}")
    return "strict" if all(keeps(phase, levels[phase], SETTING_LEVELS["strict"][phase]) for phase in PHASES) \
        else "relaxed"


def short_of(levels, name):
    """Where levels ({"decode": level, "prompt": level}) keep less than the setting `name` asks, as {phase: level}
    ({}: they keep it)."""
    check_setting(name)
    return {phase: levels[phase] for phase in PHASES
            if not keeps(phase, levels[phase], SETTING_LEVELS[name][phase])}


__all__ = ["COMPUTES_NO_ROWS", "DEFAULT_EXACTNESS", "DEFAULT_QUALITY_MODE", "EXACTNESS_SETTINGS", "LEVELS", "PHASES",
           "QUALITY_MODES", "SETTING_LEVELS", "UNRECORDED_EXACTNESS", "check_mode", "check_setting", "computes_rows", "keeps", "label",
           "lowest", "phase_rank", "rank", "setting", "short_of", "unstated"]
