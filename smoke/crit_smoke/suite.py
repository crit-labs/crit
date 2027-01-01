"""The smoke tests: small checks of one quality component each, run against a served engine in seconds.

Each test compares two ways the engine computes the same thing (a prefix against the whole prompt, decode against
prefill, a reply against its score, a request against itself after another one), or checks a property any working
model has (finite, ranked log-probabilities; a low loss on plain prose; copying a repeated text). None needs a
reference model, so they run on any engine crit serves, and each failure names the component that broke. Given the
checkpoint's own reference (crit_smoke.reference, recorded by recon from crit Eval's), `fluent` is judged relative
to it instead of by an absolute perplexity.
"""
import math
import threading
import time

from crit_plugins.exactness import LEVELS, PHASES, SETTING_LEVELS, label

from .client import CONCURRENT, LOGPROBS, PLAIN, SCORE, TOKENIZE, Unsupported
from .compare import (DECODE, ROUNDING, TOLERANCES, compare, fault_shape, is_choice, lean, lean_summary, measure, nll,
                      same_tokens, summary, within)
from .reference import ABSOLUTE_PERPLEXITY, LIMITS, judge, validate
from .texts import PROMPTS, PROSE, recall_words

TESTS = []
# Prompt lengths for the prefix test, at the edges of the tiles, chunks and buckets engines often use.
PREFIXES = (17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513)
# The same past 1k tokens, where engines switch to sparse or windowed attention, other chunking or another bucket:
# one length just past each power of two and one between, so a few prefills reach every range up to `--long`.
LONG_PREFIXES = (1025, 2049, 3001, 4097, 6001, 8193)
# A long prefix is compared on its last rows: a fault past a threshold changes the rows there, and a mask that lets
# a row see later tokens shows only in a prefix's last rows, which the rows before them would dilute.
WINDOW = 64


# The levels (Core's, crit_plugins.exactness) at which a prompt row's bits follow nothing but the row, and at which
# they are the bits of the same token decoded: row-exact and every level above it, exact and every level above it.
KEEPS_ROWS, KEEPS_DECODE = LEVELS[LEVELS.index("row-exact"):], LEVELS[LEVELS.index("exact"):]


def asked_note(ctx, decode=False):
    """Why a comparison was judged strictly, for a failed item: the level the engine asks of its rows ("" when the
    profile judged it)."""
    level = ctx.asked["prompt"]
    if decode and ctx.decode_tolerance is DECODE["strict"] and ctx.profile != "strict":
        return (f"; judged strictly: the engine asks {level} prompt rows (configuration.exactness), the bits of the "
                "same token decoded; a lower level is judged by the drift decoding may round by")
    if not decode and ctx.prompt_tolerance is TOLERANCES["strict"] and ctx.profile != "strict":
        return (f"; judged strictly: the engine asks {level} prompt rows (configuration.exactness), whose bits no "
                "prompt length changes; repeatable prompt rows are judged by the drift a length may round by")
    return ""


def test(*needs):
    """Register a test that needs these capabilities."""
    def register(function):
        TESTS.append((function.__name__, needs, function))
        return function
    return register


class Context:
    def __init__(self, client, profile="loose", long=4096, reference=None, exactness=None):
        # exactness: the exactness setting the engine is judged in (strict, relaxed; None where the caller does not
        # know it): an engine that states no levels is held to the setting's, and in relaxed a decode gap that is
        # rounding is priced by Eval's drift budget (priced_by_drift)
        self.client, self.profile, self.reference = client, profile, reference
        self.tolerance, self.decode_tolerance = TOLERANCES[profile], DECODE[profile]
        # An engine that states the exactness it asks of its rows (its facts' exactness.asked, from its
        # configuration) is judged by it where the level promises bits: prompt rows that are row-exact or higher never
        # change with the prompt's length, so prefill against prefill is strict; exact (or declared) prompt rows have
        # the bits of the same token decoded, so decode against prefill is strict too. One that states none is judged
        # by the setting's levels (strict's are both of those), and with no setting by the profile: the drift a path
        # may round by.
        stated = client.facts().get("exactness") or {}
        asked = stated.get("asked") if isinstance(stated.get("asked"), dict) else {}
        if not asked and exactness is not None:
            asked = SETTING_LEVELS[exactness]
        self.asked = {phase: asked.get(phase) for phase in PHASES}
        # The setting the engine keeps: the label its facts state (an ablation's relaxed variant of a strict candidate
        # is judged as relaxed), else the one it is judged in, else its levels'.
        self.setting = stated.get("setting") or exactness or (
            label(self.asked) if all(self.asked.values()) else None)
        self.prompt_tolerance = TOLERANCES["strict"] if self.asked["prompt"] in KEEPS_ROWS else self.tolerance
        if self.asked["prompt"] in KEEPS_DECODE and self.asked["decode"] in KEEPS_ROWS:
            self.decode_tolerance = DECODE["strict"]
        self.capabilities = client.capabilities()
        context = client.context() or long + 64
        self.long = max(256, min(long, context - 64))
        self._cache = {}

    def once(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def prose(self):
        return self.once("prose", lambda: self.client.tokenize(PROSE))

    def prose_rows(self):
        return self.once("prose_rows", lambda: self.client.score(self.prose())[0])

    def recall_ids(self, length):
        """(ids, offset) of `length` tokens: the special tokens, then a random word sequence written twice; offset is
        the row that predicts the second copy's first token."""
        special = self.once("special", lambda: self.client.tokenize("", True))
        half = (length - len(special)) // 2
        words = self.client.tokenize(recall_words(half), False)[:half]
        return special + words + words, len(special) + half - 1

    def long_ids(self):
        """`long` tokens: the prose, then random common words. Unlike recall's text no span repeats, so every row
        is uncertain enough to move when a path computes it wrong (a copied span reads the same on any path)."""
        def make():
            ids = self.prose()
            words = self.client.tokenize(recall_words(self.long, seed=11), False)
            return (ids + words)[:self.long]
        return self.once("long", make)

    def long_rows(self):
        return self.once("long_rows", lambda: self.client.score(self.long_ids())[0])


def check_rows(rows, label):
    """Every row finite and in range, its alternatives distinct and ranked, its token no likelier than its top-1,
    and the alternatives' probabilities summing to at most 1. Returns the first problem, or None."""
    for index, (token, logprob, alternatives) in enumerate(rows):
        values = [logprob] + [p for _, p in alternatives]
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            return f"{label} row {index}: a log-probability that is not a finite number ({values[:3]})"
        if any(v > 1e-4 or v < -9999 for v in values):
            return f"{label} row {index}: a log-probability outside [-9999, 0] ({max(values)})"
        if not alternatives:
            continue
        if any(a[1] < b[1] for a, b in zip(alternatives, alternatives[1:])):
            return f"{label} row {index}: alternatives not ranked"
        if len({t for t, _ in alternatives}) != len(alternatives):
            return f"{label} row {index}: an alternative listed twice"
        if logprob > alternatives[0][1] + 1e-3:
            return f"{label} row {index}: the token ({logprob:.3f}) is likelier than the top-1 ({alternatives[0][1]:.3f})"
        listed = dict(alternatives)
        if token in listed and abs(listed[token] - logprob) > 1e-3:
            return f"{label} row {index}: the token's log-probability differs from its alternative's"
        total = sum(math.exp(p) for p in listed.values())
        if total > 1.001:
            return f"{label} row {index}: the alternatives' probabilities sum to {total:.4f}"
    return None


@test(SCORE, TOKENIZE)
def rows_valid(ctx):
    """Prefill rows are well formed: one per position after the first, finite, ranked, normalised."""
    ids, rows = ctx.prose(), ctx.prose_rows()
    if len(rows) != len(ids) - 1:
        return "failed", f"{len(rows)} rows for a prompt of {len(ids)} tokens, expected {len(ids) - 1}"
    problem = check_rows(rows, "prompt")
    return ("failed", problem) if problem else ("passed", f"{len(rows)} rows finite, ranked and normalised")


@test(SCORE, TOKENIZE)
def fluent(ctx):
    """The engine reads text as its checkpoint does: given the checkpoint's reference (ctx.reference), its scores of
    the reference's texts (one prefill each) against the reference's, by the perplexity ratio and the drift per target
    (median and p90); without one, plain prose at a low perplexity. Broken weights, dequantisation or norms read it
    at hundreds."""
    prose = math.exp(nll(ctx.prose_rows()))
    if ctx.reference is None:
        state = "passed" if prose <= ABSOLUTE_PERPLEXITY else "failed"
        return state, (f"perplexity {prose:.2f} on {len(ctx.prose())} tokens of prose (absolute limit "
                       f"{ABSOLUTE_PERPLEXITY:g}: no reference of the checkpoint; crit run ... recon --data DATA "
                       "records one)")
    validate(ctx.reference)   # a malformed record fails the test, naming what is wrong
    engine, reference, scored = [], [], []
    context = ctx.client.context()
    for text in ctx.reference["texts"]:
        ids, prompt = text["ids"], text["prompt_tokens"]
        if context and len(ids) > context:
            continue
        rows = ctx.client.score(ids)[0]
        if len(rows) != len(ids) - 1:
            return "failed", f"reference text {text['id']}: {len(rows)} rows for a prompt of {len(ids)} tokens"
        engine += [row[1] for row in rows[prompt - 1:]]
        reference += text["target"]
        scored.append(text["id"])
    if not scored:
        return "skipped", "every reference text is longer than the engine's context"
    ok, summary = judge(engine, reference, LIMITS[ctx.profile])
    texts = f"{len(scored)} reference text" + ("s" if len(scored) > 1 else "")
    return ("passed" if ok else "failed"), (f"{len(engine)} answer tokens of {texts}: {summary}; smoke's prose at "
                                            f"perplexity {prose:.2f}")


def row_paths(facts):
    """Why a prompt's rows may change with its length, from the engine's facts: the projections' prompt GEMMs (their
    row_invariance prompt_rows false: the GEMM's algorithm, and so a row's sums, follows the row count) and a
    recurrence's two prompt paths (rows up to scan_rows tokens on its exact scan, longer ones on its chunked kernel).
    A failed causal test names them, so a build fixes the engine's options instead of guessing ("" when neither
    applies)."""
    found = []
    if (facts.get("row_invariance") or {}).get("prompt_rows") is False:
        found.append("the projections' prompt rows follow the row count (row_invariance prompt_rows false; "
                     "quantized-projections prompt_gemm pinned keeps a row's bits at every length)")
    pools = (facts.get("recurrence_prompts") or {}).get("pools") or []
    split = sorted({pool["scan_rows"] for pool in pools if pool.get("chunked") and pool.get("scan_rows")})
    if split:
        found.append(f"the recurrence runs prompts up to {split[-1]} tokens on its exact scan and longer ones on its "
                     "chunked kernel, two summation orders (sequential-recurrence exact_rows 0 puts every prompt row "
                     "on one path)")
    return ("; likely: " + "; ".join(found)) if found else ""


@test(SCORE, TOKENIZE)
def causal(ctx):
    """A prefix's rows equal the whole prompt's first rows: no position sees a later token, and prompt lengths at
    tile and chunk edges compute the same rows."""
    ids, full = ctx.prose(), ctx.prose_rows()
    lengths = [n for n in PREFIXES if n < len(ids)]
    worst, priced = None, []
    for n in lengths:
        rows = ctx.client.score(ids[:n])[0]
        ok, summary = compare(rows, full[:n - 1], ctx.prompt_tolerance)
        if not ok:
            failed = f"prefix of {n} tokens against the whole prompt of {len(ids)}: {summary}"
            rounds, shape = prefix_gap(ctx, ids, full, n, rows)
            if rounds:
                priced.append((n, summary, lean(rows, full[:n - 1])))
                continue
            return "failed", failed + shape + row_paths(ctx.client.facts()) + asked_note(ctx)
        worst = worst or summary
    return "passed", f"{len(lengths)} prefixes ({lengths[0]} to {lengths[-1]} tokens) match the whole prompt" \
                     + priced_note(ctx, priced)


def priced_by_length(ctx):
    """Whether a prefix that rounds apart from the whole prompt may pass, priced by crit Eval's drift budget: in the
    relaxed exactness setting, where the engine's prompt rows may follow the prompt's length (judged by the profile's
    loose limit, not the bits row-exact prompt rows promise)."""
    return ctx.setting == "relaxed" and ctx.prompt_tolerance is TOLERANCES["loose"]


def sees_later(ctx, ids, full, n):
    """Whether a row of the first `n` tokens sees a later token: the prompt `ids` (its rows: `full`) scored again with
    other tokens after them. Both prompts have one length, so both run the same kernels on the same chunks, and
    rounding moves nothing."""
    others = ctx.client.tokenize(recall_words(2 * (len(ids) - n), seed=n), False)[:len(ids) - n]
    again = ctx.client.score(list(ids[:n]) + others)[0]
    return not compare(again[:n - 1], full[:n - 1], TOLERANCES["strict"])[0]


def prefix_gap(ctx, ids, full, n, rows):
    """(rounds, shape) of a prefix of `n` tokens whose last rows (`rows`) part from the whole prompt's (`full`) beyond
    the tolerance: whether it is rounding by the prompt's length, which priced_by_length lets pass, and otherwise the
    fault's shape in words. Rounding keeps the top-1 limit, does not lean (compare.lean: a wrong position or a stale
    cache makes the text's tokens more or less likely on one path), and leaves every row alone when only later tokens
    change (sees_later). Which rows part most does not decide it: a single large delta may fall on the last ones."""
    expected = full[n - 1 - len(rows):n - 1]
    shape = fault_shape(rows, expected, ctx.prompt_tolerance)
    if not priced_by_length(ctx):
        return False, shape
    measured = measure(rows, expected, ctx.prompt_tolerance)
    if "problem" in measured or lean(rows, expected)["leans"]:
        return False, shape
    if not within(measured, ctx.prompt_tolerance, ("disagree",)):
        return False, shape or "; top-1 disagreements beyond the limit"
    if sees_later(ctx, ids, full, n):
        return False, shape + "; its rows change with the tokens after it, at one prompt length: a row sees later tokens"
    return True, ""


def priced_note(ctx, priced):
    """What a passed test says of the prefixes prefix_gap priced ([(tokens, summary, lean)]), "" with none."""
    if not priced:
        return ""
    n, summary, leaning = max(priced, key=lambda found: found[2]["apart"])
    return (f"; {len(priced)} of them over the limit passed as rounding by the prompt's length, priced by crit "
            f"Eval's drift budget in exactness relaxed: the widest, {n} tokens, {summary}, leaves "
            + lean_summary(leaning) + ", without the lean a position or a stale cache gives, and its rows stay the "
            "same when the tokens after it change: no row sees a later token" + row_paths(ctx.client.facts()))


# The levels at which a plugin's prompt row has the bits of the same row decoded (crit_plugins.exactness): a plugin
# whose prompt rows sit below them computes prompt and decode rows in two arithmetics.
DECODE_BITS = ("exact", "declared")


def suspect_plugins(facts):
    """The plugins whose prompt rows run another arithmetic than their decode rows (the engine's facts'
    exactness.plugins, prompt below exact) or state no level for them (exactness.unstated), the only places decode can
    round otherwise than prefill; a plugin that states None computes none of the prompt rows' numbers."""
    stated = facts.get("exactness") or {}
    plugins = stated.get("plugins") or {}
    unstated = stated.get("unstated") or {}
    return sorted({plugin for plugin, levels in plugins.items() if isinstance(levels, dict)
                   and "prompt" in levels and levels["prompt"] is not None and levels["prompt"] not in DECODE_BITS}
                  | {plugin for plugin, phases in unstated.items() if "prompt" in (phases or ())})


def rounding_suspects(facts):
    """For a decode gap that is rounding: the suspect plugins (suspect_plugins), each served in turn with its prompt
    rows on its decode arithmetic, or its decode on its prompt's, to find the one."""
    found = suspect_plugins(facts)
    if not found:
        return "; " + LOCALISER
    return ("; the plugins whose prompt rows run another arithmetic than their decode rows (prompt below exact): "
            + ", ".join(found) + ". Serve each in turn with the options that put its prompt and decode rows on one "
            "arithmetic (crit run ... ablate --smoke-test decode_matches_prefill --set PLUGIN.OPTION=VALUE) to find "
            "the one the gap grows in; " + LOCALISER)


# Where a gap starts in the model, layer by layer against the reference beside the 16-bit baseline (crit diff).
LOCALISER = ("crit diff --package PACKAGE --model MODEL names the first layer whose rows leave the reference beyond "
             "rounding, its blocks and the plugins they call")


# How rounding_or_fault's verdict begins where the rows matched the same tokens prefilled alone.
BY_LENGTH = "; rounding by the prompt's length"
CHUNKED = "prefilled alone in the decode's chunking"   # the same tokens as an engine with prefill_continuation scores them


def rounding_or_fault(ctx, prompt, continuation, expected):
    """Why a decode comparison failed: (verdict, text for its item). On an engine whose facts say decode_via_prompt,
    the same tokens decoded again with the decode rows through the model's prompt arithmetic (each a one-token prompt
    chunk, the same KV and positions). Rows that then match prefill within the drift a prompt's chunking may round by
    say the gap was rounding between the decode and prompt arithmetic (verdict "rounding"); rows that still move say
    a fault the paths share: KV writes or reads, positions, masking ("fault"). In relaxed (priced_by_drift), where
    prompt rows may follow the prompt's length and chunking, rows that move from the long prefill but match the same
    tokens prefilled alone are rounding too (by the prompt's length): prefilled in the decode's own chunking (the
    prompt in its chunks, every continuation token a one-token chunk) on an engine whose facts say
    prefill_continuation, else as one prompt. None: no verdict."""
    if not ctx.client.facts().get("decode_via_prompt"):
        return None, "; the engine offers no decode_via_prompt to tell rounding from a fault"
    try:
        _, rows = ctx.client.score(prompt, continuation, prompt_rows=False, decode_via_prompt=True)
    except Exception as error:  # noqa: BLE001 - the item says why it has no verdict
        return None, f"; decoding through the prompt path failed ({type(error).__name__}: {error})"[:600]
    ok, said = compare(rows, expected, ctx.prompt_tolerance)
    if ok:
        return "rounding", (f"; rounding: decoded through the prompt path the rows match prefill ({said}), so the "
                            "gap is the decode arithmetic's (GEMV against GEMM, another reader), not the KV cache, "
                            "positions or masking" + rounding_suspects(ctx.client.facts()))
    if priced_by_drift(ctx):
        # Repeatable prompt rows follow the prompt's length and chunking (a chunked recurrence past its scan rows, a
        # GEMM picked by row count), so a long prefill may round apart from rows decoded one token at a time
        # however right the KV cache is. The same tokens prefilled as one prompt of the decode's own length tell the
        # two apart: rows decoded through the prompt path that match them leave the long prefill's length as the gap,
        # which causal judges; rows that still move are a fault decode shares with its prompt path. Where the engine
        # can, those tokens are prefilled in the decode's own chunking (prefill_continuation): a chunked kernel whose
        # rows follow their chunk's boundaries (a recurrence's tiles) then rounds alike on both, which one prompt
        # chunked otherwise does not.
        chunked = bool(ctx.client.facts().get("prefill_continuation"))
        how = CHUNKED if chunked else "prefilled alone"
        try:
            if chunked:
                _, alone = ctx.client.score(prompt, continuation, prompt_rows=False, prefill_continuation=True)
            else:
                prompt_rows, _ = ctx.client.score(list(prompt) + list(continuation))
                alone = prompt_rows[len(prompt) - 1:len(prompt) - 1 + len(continuation)]
        except Exception as error:  # noqa: BLE001 - the failed comparison stands as a fault, with why
            return "fault", (f"; fault: decoded through the prompt path the rows still move ({said}), and the same "
                             f"tokens {how} failed ({type(error).__name__}: {error})")[:800]
        same, against = compare(rows, alone, ctx.prompt_tolerance)
        if same:
            return "rounding", (f"{BY_LENGTH}: decoded through the prompt path the rows move "
                                f"from the long prefill ({said}) but match the same {len(prompt) + len(continuation)} "
                                f"tokens {how} ({against}), so the gap is the repeatable prompt rows' "
                                "length and chunking, not the KV cache, positions or masking"
                                + rounding_suspects(ctx.client.facts()))
        said = f"{said}; against the same tokens {how}: {against}"
    return "fault", (f"; fault: decoded through the prompt path the rows still move ({said}): KV cache writes or "
                     "reads, positions or masking, which decode shares with it")


def priced_by_drift(ctx):
    """Whether a decode gap that is rounding passes, priced by crit Eval's drift budget: in the relaxed exactness
    setting, where Eval's drift budget prices the arithmetic's drift on the rows it serves, and only where the
    comparison is judged by the profile's loose limit (an engine that asks bits of its decode rows, or --strict, keeps
    its limit). A strict engine's decode gap fails, whatever its quality mode."""
    return ctx.setting == "relaxed" and ctx.decode_tolerance is DECODE["loose"]


def decoded_against_prefill(ctx, ids, split, steps, expected):
    """One comparison of decode_matches_prefill and decode_long: `steps` tokens decoded after `split` against
    prefill's rows. Returns (failure, None) or (None, what passed). Over the limit, the rounding diagnosis
    (rounding_or_fault) decides: a fault, no verdict, or top-1 disagreements beyond the limit fail in every setting;
    in relaxed (priced_by_drift) a gap that is rounding passes within ROUNDING's looser top-1 limit, the measured gap,
    the limit and the suspect plugins stated."""
    _, rows = ctx.client.score(ids[:split], ids[split:split + steps], prompt_rows=False)
    problem = check_rows(rows, "continuation")
    if problem:
        return f"after {split}: {problem}", None
    limit = ctx.decode_tolerance
    measured = measure(rows, expected, limit)
    if "problem" in measured:
        return f"{steps} tokens decoded after {split}: {measured['problem']}", None
    said = summary(measured)
    if within(measured, limit):
        return None, said
    verdict, why = rounding_or_fault(ctx, ids[:split], ids[split:split + steps], expected)
    if verdict == "rounding" and priced_by_drift(ctx) and within(measured, ROUNDING, ("disagree",)):
        suspects = suspect_plugins(ctx.client.facts())
        matched, gap = "prefill", "the decode arithmetic's"
        if why.startswith(BY_LENGTH):   # the rows matched the same tokens prefilled alone, not the long prefill
            matched = "the same tokens " + (CHUNKED if CHUNKED in why else "prefilled alone")
            gap = "the long prefill's length and chunking"
        return None, (f"{said}, over the decode limit (mean {limit['mean']} nats, {limit['big_share']:.0%} large, "
                      f"{limit['disagree_share']:.0%} top-1 disagreements; rounding's {ROUNDING['disagree_share']:.0%}); "
                      "passed as rounding priced by crit Eval's drift budget in exactness relaxed: decoded through "
                      "the prompt path the rows match " + matched + ", so KV, positions and masking are right and the "
                      "gap is " + gap + "; suspect plugins: " + (", ".join(suspects) or "none the facts name"))
    return f"{steps} tokens decoded after {split}: {said}" + asked_note(ctx, decode=True) + why, None


@test(SCORE, TOKENIZE)
def decode_matches_prefill(ctx):
    """Decoding a text after a prefill scores it as prefilling all of it does: KV cache writes and reads, positions
    and the decode kernels agree with the prefill path (decoded_against_prefill: in exactness relaxed a gap that is
    rounding is priced by Eval's drift budget)."""
    ids, full = ctx.prose(), ctx.prose_rows()
    steps, details = 48, []
    for split in (16, 200):
        if split + steps > len(ids):
            continue
        failed, said = decoded_against_prefill(ctx, ids, split, steps, full[split - 1:split - 1 + steps])
        if failed:
            return "failed", failed
        details.append(f"after {split}: {said}")
    return "passed", "; ".join(details)


@test(SCORE, TOKENIZE)
def causal_long(ctx):
    """causal past 1k tokens, up to `long`: prefixes at power-of-two edges and between them against the whole long
    prompt, each on its last rows. Catches sparse or windowed attention, chunked prefill and buckets that only start
    past a length."""
    ids, full = ctx.long_ids(), ctx.long_rows()
    lengths = [n for n in LONG_PREFIXES if n < len(ids)]
    if not lengths:
        return "skipped", f"the longest prompt is {len(ids)} tokens (--long, the context)"
    priced = []
    for n in lengths:
        rows = ctx.client.score(ids[:n])[0]
        if len(rows) != n - 1:
            return "failed", f"{len(rows)} rows for a prompt of {n} tokens"
        start = max(0, n - 1 - WINDOW)
        ok, summary = compare(rows[start:], full[start:n - 1], ctx.prompt_tolerance)
        if not ok:
            rounds, shape = prefix_gap(ctx, ids, full, n, rows[start:])
            if rounds:
                priced.append((n, summary, lean(rows[start:], full[start:n - 1])))
                continue
            return "failed", f"prefix of {n} tokens against the whole prompt of {len(ids)}, rows {start} to {n - 2}: " \
                             + summary + shape + row_paths(ctx.client.facts()) + asked_note(ctx)
    return "passed", f"{len(lengths)} prefixes ({lengths[0]} to {lengths[-1]} tokens) match the whole prompt of " \
                     f"{len(ids)} on their last {WINDOW} rows" + priced_note(ctx, priced)


@test(SCORE, TOKENIZE)
def decode_long(ctx):
    """decode_matches_prefill after long prompts: 48 tokens decoded after prefills past 1k tokens against
    prefilling the whole long prompt."""
    ids, full = ctx.long_ids(), ctx.long_rows()
    steps = 48
    splits = sorted({n for n in (1100, 2100, len(ids) - steps) if 1024 < n <= len(ids) - steps})
    if not splits:
        return "skipped", f"the longest prompt is {len(ids)} tokens (--long, the context)"
    details = []
    for split in splits:
        failed, said = decoded_against_prefill(ctx, ids, split, steps, full[split - 1:split - 1 + steps])
        if failed:
            return "failed", failed
        details.append(f"after {split}: " + (said if "priced" in said else
                                              "mean delta " + said.split("mean delta ")[1].split(",")[0]))
    return "passed", "; ".join(details)


@test(LOGPROBS, TOKENIZE)
def greedy_is_top(ctx):
    """A greedy reply takes its top-1 token at every step, and scoring the reply as fixed text gives the same
    rows: sampling, draft acceptance and the reply's log-probabilities agree."""
    messages = [{"role": "user", "content": PROMPTS[0]}]
    tokens, rows, _ = ctx.client.chat(messages, 32)
    if not tokens:
        return "failed", "the greedy reply has no tokens"
    problem = check_rows(rows, "reply")
    if problem:
        return "failed", problem
    for index, (token, row) in enumerate(zip(tokens, rows)):
        if not is_choice(row, token, ctx.tolerance["tie"]):
            return "failed", f"token {index} of the reply is not its row's top-1 (it has {row[1]:.3f}, " \
                             f"the top-1 {row[2][0][1]:.3f})"
    if SCORE not in ctx.capabilities:
        return "passed", f"{len(tokens)} tokens, each its row's top-1 (no chat-score-v1 to score the reply)"
    _, scored = ctx.client.score(ctx.client.render(messages), tokens, prompt_rows=False)
    ok, summary = compare(rows, scored, ctx.tolerance)
    return ("passed" if ok else "failed"), f"{len(tokens)} tokens, each its row's top-1; reply against its score: " \
                                           f"{summary}"


def _reply(ctx, prompt, plain=False):
    return ctx.client.chat([{"role": "user", "content": prompt}], 32, plain=plain)


def _tie(ctx):
    """Repeated requests may part only at a near-tie when the engine's arithmetic may depend on what it served
    before (loose); strict asks for equal tokens."""
    return ctx.tolerance["tie"] if ctx.profile == "loose" else 0


@test(LOGPROBS)
def repeatable(ctx):
    """The same request twice gives the same reply."""
    first, rows, _ = _reply(ctx, PROMPTS[1])
    second, _, _ = _reply(ctx, PROMPTS[1])
    ok, summary = same_tokens(first, rows, second, _tie(ctx))
    return ("passed" if ok else "failed"), summary


@test(LOGPROBS)
def isolated(ctx):
    """A request answers the same after a long, different request: no state leaks from one request to the next
    (KV, recurrent state, prompt cache, expert residency)."""
    first, rows, _ = _reply(ctx, PROMPTS[2])
    ctx.client.chat([{"role": "user", "content": PROSE + "\n\nSummarise this text in one sentence."}], 24)
    again, _, _ = _reply(ctx, PROMPTS[2])
    ok, summary = same_tokens(first, rows, again, _tie(ctx))
    return ("passed" if ok else "failed"), "after a long request: " + summary


@test(LOGPROBS, PLAIN)
def plain_equal(ctx):
    """A speculative engine's reply equals its plain decode, one token per target pass."""
    if not ctx.client.facts().get("speculative"):
        return "skipped", "the engine reports no speculative decoding"
    plain, rows, _ = _reply(ctx, PROMPTS[0], plain=True)
    drafted, _, _ = _reply(ctx, PROMPTS[0])
    ok, summary = same_tokens(plain, rows, drafted, ctx.tolerance["tie"])
    return ("passed" if ok else "failed"), "speculative against plain: " + summary


@test(LOGPROBS, CONCURRENT)
def concurrent(ctx):
    """Requests running at the same time answer as each does alone: no request reads another's state."""
    width = min(ctx.client.concurrency(), len(PROMPTS))
    if width < 2:
        return "skipped", "the engine runs one request at a time"
    alone = [_reply(ctx, p) for p in PROMPTS[:width]]
    together, errors = [None] * width, []

    def run(index):
        try:
            together[index] = _reply(ctx, PROMPTS[index])
        except Exception as error:  # noqa: BLE001 - the item fails with the first
            errors.append(error)
    threads = [threading.Thread(target=run, args=(i,)) for i in range(width)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        return "failed", f"a concurrent request failed: {errors[0]}"
    for index, ((tokens, rows, _), (other, _, _)) in enumerate(zip(alone, together)):
        ok, summary = same_tokens(tokens, rows, other, ctx.tolerance["tie"])
        if not ok:
            return "failed", f"request {index} of {width} at once: {summary}"
    return "passed", f"{width} requests at once answered as each alone"


@test(SCORE, TOKENIZE)
def recall(ctx):
    """A random text written twice reads the second time at a very low loss, in prefill and in decode, at a short
    and at a long position: attention, positions and the KV cache work across the whole context."""
    details = []
    for length in sorted({min(1024, ctx.long), ctx.long}):
        ids, offset = ctx.recall_ids(length)
        rows = ctx.client.score(ids)[0]
        special = len(ctx.once("special", lambda: ctx.client.tokenize("", True)))
        first, second = nll(rows[special:offset]), nll(rows[offset + 8:])
        quarter = max(1, (len(rows) - offset - 8) // 4)
        quarters = [nll(rows[offset + 8 + i * quarter:offset + 8 + (i + 1) * quarter]) for i in range(4)]
        if not second <= 1.0 or not second < first / 3:
            return "failed", (f"{len(ids)} tokens: the repeat reads at {second:.3f} nats a token against "
                              f"{first:.3f} the first time; by quarter {', '.join(f'{q:.2f}' for q in quarters)}")
        steps = 32
        split = len(ids) - steps
        _, decoded = ctx.client.score(ids[:split], ids[split:], prompt_rows=False)
        loss = nll(decoded)
        if not loss <= 1.0:
            return "failed", f"{len(ids)} tokens: decoding the repeat's last {steps} tokens reads at {loss:.3f} " \
                             f"nats a token, its prefill at {nll(rows[split - 1:]):.3f}"
        details.append(f"{len(ids)} tokens: repeat {second:.3f} vs first {first:.3f} nats, decode {loss:.3f}")
    return "passed", "; ".join(details)


def run(client, only=None, profile="loose", long=4096, log=print, budget=300, reference=None, exactness=None):
    """Run the smoke tests against `client`'s engine. Returns items {name, state, detail, seconds}, the shape of
    crit run serve --check's report: state passed, failed or skipped. A suite still running after `budget` seconds
    stops with a failed `budget` item: a working engine answers these requests in a minute or two, so one that
    cannot is too slow, or slows down as it serves, and the rest would only hold the machine. `reference`: the
    checkpoint's smoke reference (crit_smoke.reference.load), which fluent is judged against; None judges it by an
    absolute perplexity. exactness: the setting the engine is judged in (strict, relaxed; a run's): an engine that
    states no levels is held to the setting's, and in relaxed a decode gap that is rounding passes, priced by Eval's
    drift budget (priced_by_drift); None judges by the levels the engine states, every decode limit kept unless its
    facts label it relaxed."""
    ctx = Context(client, profile, long, reference, exactness)
    items, begun = [], time.perf_counter()
    for name, needs, function in TESTS:
        if only and name not in only:
            continue
        spent = time.perf_counter() - begun
        if budget is not None and spent > budget:
            left = [n for n, _, _ in TESTS[[t[0] for t in TESTS].index(name):] if not only or n in only]
            item = {"name": "budget", "state": "failed", "seconds": 0.0,
                    "detail": f"the suite passed its budget of {budget:g} s after {spent:.0f} s; not run: "
                              + ", ".join(left)}
            items.append(item)
            log(f"{'failed':>7}  {'budget':<24} {0:6.2f}s  {item['detail']}")
            break
        missing = [n for n in needs if n not in ctx.capabilities]
        started = time.perf_counter()
        if missing:
            state, detail = "skipped", "the engine does not declare " + ", ".join(missing)
        else:
            try:
                state, detail = function(ctx)
            except Unsupported as error:
                state, detail = "skipped", f"not offered: {error}"
            except Exception as error:  # noqa: BLE001 - a check's error is its failed state, with the cause
                state, detail = "failed", f"{type(error).__name__}: {error}"[:2000]
        item = {"name": name, "state": state, "detail": detail, "seconds": round(time.perf_counter() - started, 3)}
        items.append(item)
        log(f"{state:>7}  {name:<24} {item['seconds']:6.2f}s  {detail}")
    return items
