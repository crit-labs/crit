"""crit smoke against a toy engine behind a fake crit serve: a working engine passes every test, and each planted
bug fails the test written for it (offline, CPU)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "smoke"):   # the suite reads Core's exactness levels
    sys.path.insert(0, str(ROOT / _folder))

from crit_smoke import Client, run  # noqa: E402
from crit_smoke.texts import PROMPTS, PROSE, WORDS  # noqa: E402

VOCAB = 600
BOS = 1


class Toy:
    """A word-level model that knows PROSE's word pairs and copies what followed the last three words where they
    appeared earlier in the context.
    `bug` plants one fault: leak (prefill rows see later tokens), offset (decode reads the position before),
    stale (a request's reply depends on the request before), long (positions past 1500 forget the context), spec
    (the default decode takes the second choice every fifth token), flat (logits scaled to near uniform), leak_long
    (prefill rows past position 2000 see later tokens, as a sparse mask past a threshold might).
    Two plant a change of the size a W4A4 engine's rounding leaves, 0.2 to 0.3 nats a row with the same top-1:
    decode_rounding (decode rows against prefill, as GEMV against GEMM) and length_rounding (the rows of prompts
    under 129 tokens, as a GEMM whose kernel cuBLAS picks by row count). decode_drift moves decode rows by more than
    the loose limit allows, the same top-1 (the gap three builds' decode arithmetic left, 0.43 to 0.60 nats);
    decode_flip moves each decode row's top-1 to another token, decode_flips_few every 12th (4 of 48, the near-tied
    rows a right engine's rounding flipped) and decode_flips_many every 4th (12 of 48). chunk_rounding moves the prompt rows of prompts over
    260 tokens as decode_drift moves decode rows (a chunked recurrence past its scan rows: a long prefill rounds apart
    from the same tokens decoded, a prompt of the decode's own length does not). length_noise moves the prompt rows of
    prompts over 260 tokens (past their first 20 rows) by noise that leaves the text's tokens as likely as before on average (a long prefill's other
    sum order, rounding apart from its prefixes without a lean). end_noise moves three prompt rows of prompts over 1,100
    tokens, the last ones of their 1,025-token prefix (rounding that happens to fall where a leaking mask would show). tile_rounding moves every prompt row past the first 20
    that a prompt chunk of more than one token computes, as decode_drift moves decode rows (a chunked recurrence whose
    rows follow their tiles: a long prefill and the same tokens prefilled as one prompt round apart from the tokens
    decoded through the prompt path, the same tokens prefilled in the decode's own chunking do not).
    `known` is how sure the model is of PROSE's word pairs (a low one: a noisy checkpoint, which reads the prose at a
    high perplexity itself), and `jitter` moves every logit by up to that much, as an engine's rounding does.
    A score asking decode_via_prompt decodes with the prompt rows' arithmetic: decode_rounding's change goes, a
    fault (offset, which reads the wrong position) stays. One asking prefill_continuation prefills the text in the
    decode's chunking, each continuation token a one-token chunk: no decode row, so no decode fault either."""

    def __init__(self, bug=None, known=9.0, jitter=0.0):
        self.bug, self.words, self.last = bug, {}, 0
        self.known_boost, self.jitter = known, jitter
        for word in PROSE.split() + WORDS + " ".join(PROMPTS + ("user: assistant:",)).split():
            self.id(word)
        prose = self.encode(PROSE)
        self.known = {(a, b): c for a, b, c in zip(prose, prose[1:], prose[2:])}
        reply = self.id("assistant:")
        for prompt in PROMPTS:   # replies recite the prose, so their choices are clear
            self.known[(self.id(prompt.split()[-1]), reply)] = prose[0]
        self.known[(reply, prose[0])] = prose[1]

    def id(self, word):
        if word not in self.words:
            self.words[word] = 2 + len(self.words) if len(self.words) < VOCAB - 2 else 2 + hash(word) % (VOCAB - 2)
        return self.words[word]

    def encode(self, text, special=False):
        return ([BOS] if special else []) + [self.id(w) for w in text.split()]

    def logits(self, ids, p, seen, decode, extra=None, via_prompt=False, one_token=False):
        last = ids[p]
        values = [((t * 2654435761 + last * 97) % 1000) / 2000 for t in range(VOCAB)]
        q = p - 1 if decode and self.bug == "offset" and p >= 3 else p
        key = tuple(ids[max(0, q - 2):q + 1])
        if not (self.bug == "long" and p > 1500):
            if key[-2:] in self.known:
                values[self.known[key[-2:]]] += self.known_boost
            if key in seen:
                values[seen[key]] += 9
        if extra:
            values[extra % VOCAB] += 12
        if self.jitter:
            values = [v + self.jitter * (((t * 7919 + p * 104729) % 1000) / 500 - 1) for t, v in enumerate(values)]
        if self.bug == "flat":
            values = [v * 0.05 for v in values]
        if (self.bug == "decode_rounding" and decode and not via_prompt
                or self.bug == "length_rounding" and len(ids) < 129):
            values = [v * (0.9 if decode else 0.8) for v in values]
        if self.bug == "decode_drift" and decode and not via_prompt:
            values = [v * 0.55 for v in values]
        if self.bug == "tile_rounding" and not decode and not one_token and p >= 20:
            values = [v * 0.55 for v in values]
        if self.bug == "chunk_rounding" and not decode and len(ids) > 260:
            values = [v * 0.55 for v in values]
        if self.bug == "length_noise" and not decode and len(ids) > 260 and p >= 20:
            values = [v + 1.2 * (((t * 7919 + p * 15485863) % 1000) / 500 - 1) for t, v in enumerate(values)]
        if self.bug == "end_noise" and not decode and len(ids) > 1100 and 1021 <= p <= 1023:
            values[p * 37 % VOCAB] += 12
        every = {"decode_flip": 1, "decode_flips_few": 12, "decode_flips_many": 4}.get(self.bug)
        if every and decode and not via_prompt and p % every == 0:
            values[(max(range(VOCAB), key=values.__getitem__) + 1) % VOCAB] += 12
        return values

    def row(self, values, token, top):
        peak = max(values)
        total = peak + math.log(sum(math.exp(v - peak) for v in values))
        ranked = sorted(range(VOCAB), key=lambda t: -values[t])[:top]
        return [token, values[token] - total, [[t, values[t] - total] for t in ranked]]

    def walk(self, ids, top, decode_from, start=0, extra=None, via_prompt=False, one_token_from=None):
        """Rows for positions start..len(ids)-2 (row p scores ids[p+1]); positions from decode_from decode (with the
        prompt rows' arithmetic where via_prompt), and prompt positions from one_token_from are one-token chunks."""
        seen, rows = {}, []
        for p in range(len(ids) - 1):
            if p >= start:
                values = self.logits(ids, p, seen, p >= decode_from, extra, via_prompt,
                                     one_token_from is not None and p >= one_token_from)
                if (self.bug == "leak" or self.bug == "leak_long" and p > 2000) and p < decode_from:
                    for later in ids[p + 2:p + 6]:
                        values[later] += 4
                rows.append(self.row(values, ids[p + 1], top))
            if p >= 2:
                seen[tuple(ids[p - 2:p + 1])] = ids[p + 1]
        return rows

    def score(self, prompt, continuation, top, prompt_rows, via_prompt=False, prefilled=False):
        ids = prompt + continuation
        if prefilled:   # the continuation's rows from one prefill in the decode's chunking
            rows = self.walk(ids, top, len(ids), len(prompt) - 1, one_token_from=len(prompt))
            return [] if not prompt_rows else self.walk(ids, top, len(ids))[:len(prompt) - 1], rows
        rows = self.walk(ids, top, len(prompt), 0 if prompt_rows else len(prompt) - 1, via_prompt=via_prompt)
        if not prompt_rows:
            return [], rows
        return rows[:len(prompt) - 1], rows[len(prompt) - 1:]

    def generate(self, prompt, count, top, plain):
        extra = self.last if self.bug == "stale" else None
        self.last = len(prompt) + 7
        ids, rows = list(prompt), []
        for step in range(count):
            values = self.walk(ids + [0], top, len(prompt), len(ids) - 1, extra)[0][2]
            token = values[0][0]
            if self.bug == "spec" and not plain and step % 5 == 4:
                token = values[1][0]
            rows.append([token, dict((t, p) for t, p in values)[token], values])
            ids.append(token)
        return rows


def toy_reference(toy, words=120):
    """A smoke reference (crit_smoke.reference) as recon records it from crit Eval's: one conversation, a prompt
    and PROSE's first words as its written answer, with the checkpoint `toy`'s log-probability of each answer token."""
    prompt = toy.encode("user: " + PROMPTS[0] + " assistant:", True)
    ids = prompt + toy.encode(" ".join(PROSE.split()[:words]))
    rows, _ = toy.score(ids, [], 5, True)
    target = [row[1] for row in rows[len(prompt) - 1:]]
    return {"source": {"data": "fixture"}, "perplexity": math.exp(-sum(target) / len(target)), "tokens": len(target),
            "texts": [{"id": "toy-conversation", "set": "conversations", "prompt_tokens": len(prompt), "ids": ids,
                       "target": target}]}


def serve(toy, capabilities, facts=None, concurrency=1):
    names = {v: k for k, v in toy.words.items()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def answer(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.answer({"data": [{"id": "toy", "default": True, "loaded": True, "context_length": 8192,
                                   "capabilities": capabilities, "engine_facts": facts or {},
                                   "max_concurrent_requests": concurrency}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                if "messages" in body:
                    tokens = toy.encode("user: " + body["messages"][-1]["content"] + " assistant:", True)
                else:
                    tokens = toy.encode(body["prompt"], body.get("add_special_tokens", True))
                return self.answer({"tokens": tokens, "count": len(tokens)})
            if self.path == "/v1/crit/score":
                for option in ("decode_via_prompt", "prefill_continuation"):
                    if body.get(option) and not (facts or {}).get(option):
                        return self.send_error(400)
                prompt, continuation = toy.score(body["prompt_ids"], body["continuation_ids"], body["top_logprobs"],
                                                 body.get("prompt_rows", True), body.get("decode_via_prompt", False),
                                                 body.get("prefill_continuation", False))
                return self.answer({"prompt": prompt, "continuation": continuation})
            if self.path == "/v1/chat/completions":
                prompt = toy.encode("user: " + body["messages"][-1]["content"] + " assistant:", True)
                rows = toy.generate(prompt, body["max_tokens"], body["top_logprobs"],
                                    (body.get("crit") or {}).get("decode") == "plain")
                content = [{"crit_token_id": t, "logprob": p,
                            "top_logprobs": [{"crit_token_id": a, "logprob": q} for a, q in alts]}
                           for t, p, alts in rows]
                text = " ".join(names.get(t, "?") for t, _, _ in rows)
                return self.answer({"choices": [{"message": {"content": text}, "logprobs": {"content": content}}]})
            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


ALL = ["chat-score-v1", "chat-logprobs-v1", "chat-tokenize-v1", "chat-plain-v1"]


class SmokeTests(unittest.TestCase):
    def results(self, bug=None, facts=None, capabilities=ALL, only=None, budget=300, profile="loose", toy=None,
                reference=None, exactness=None):
        server = serve(toy or Toy(bug), capabilities, facts)
        try:
            # 2600 tokens reach past the toy's thresholds while keeping its pure-Python passes short.
            items = run(Client(f"http://127.0.0.1:{server.server_port}/v1"), only, profile=profile, long=2600,
                        log=lambda line: None, budget=budget, reference=reference, exactness=exactness)
        finally:
            server.shutdown()
            server.server_close()
        return {i["name"]: i for i in items}

    def test_a_working_engine_passes(self):
        results = self.results(facts={"speculative": True})
        for name, item in results.items():
            if name == "concurrent":
                self.assertEqual(item["state"], "skipped", item)
            else:
                self.assertEqual(item["state"], "passed", item)

    def test_each_planted_bug_fails_its_test(self):
        for bug, test in (("leak", "causal"), ("leak", "decode_matches_prefill"), ("offset", "decode_matches_prefill"),
                          ("offset", "recall"), ("stale", "isolated"), ("long", "recall"), ("spec", "plain_equal"),
                          ("spec", "greedy_is_top"), ("flat", "fluent"), ("leak_long", "causal_long"),
                          ("leak_long", "decode_long")):
            with self.subTest(bug=bug, test=test):
                item = self.results(bug, facts={"speculative": True}, only={test})[test]
                self.assertEqual(item["state"], "failed", item)

    def test_a_fault_past_a_threshold_passes_the_short_tests(self):
        results = self.results("leak_long", only={"causal", "decode_matches_prefill"})
        self.assertEqual({i["state"] for i in results.values()}, {"passed"}, results)

    def test_decode_rounding_passes_loose_and_prompt_rows_that_move_with_length_fail(self):
        decode = {"decode_matches_prefill", "decode_long"}
        rounded = self.results("decode_rounding", only=decode | {"causal", "causal_long"})
        self.assertEqual({i["state"] for i in rounded.values()}, {"passed"}, rounded)
        self.assertIn("after 16: 48 rows, mean delta 0.16", rounded["decode_matches_prefill"]["detail"])
        strict = self.results("decode_rounding", only={"decode_matches_prefill"}, profile="strict")
        self.assertEqual(strict["decode_matches_prefill"]["state"], "failed", strict)
        # Rounding of the same size in prefill fails causal, since there it depends on the prompt's length.
        moved = self.results("length_rounding", only={"causal"})["causal"]
        self.assertEqual(moved["state"], "failed", moved)
        self.assertIn("prefix of 17 tokens", moved["detail"])

    def test_a_failed_decode_test_tells_rounding_from_a_fault_through_the_prompt_path(self):
        """An engine whose facts say decode_via_prompt decodes a failed comparison's tokens again through its prompt
        arithmetic: a planted rounding difference (decode rows rounded otherwise, strict) vanishes there, a planted
        fault (decode reading the position before) stays."""
        hook = {"decode_via_prompt": True}
        decode = {"decode_matches_prefill", "decode_long"}
        # (The toy's long rows are confident enough that its rounding passes decode_long even strictly.)
        rounded = self.results("decode_rounding", facts=hook, only={"decode_matches_prefill"},
                               profile="strict")["decode_matches_prefill"]
        self.assertEqual(rounded["state"], "failed", rounded)
        self.assertIn("; rounding: decoded through the prompt path the rows match prefill", rounded["detail"])
        self.assertNotIn("the plugins whose prompt rows", rounded["detail"])
        # With the plugins' levels in its facts, the item names those whose prompt rows are not their decode bits.
        levels = {"exactness": {"plugins": {"projections-x": {"decode": "row-exact", "prompt": "row-exact"},
                                            "norms-y": {"decode": "row-exact", "prompt": "exact"},
                                            "experts-z": {"decode": "row-exact", "prompt": "repeatable"}}}}
        named = self.results("decode_rounding", facts={**hook, **levels}, only={"decode_matches_prefill"},
                             profile="strict")["decode_matches_prefill"]
        self.assertIn("(prompt below exact): experts-z, projections-x.", named["detail"])
        # Both point at the layer localiser, which names the layer the gap starts in (crit diff)
        for found in (rounded, named):
            self.assertIn("crit diff --package PACKAGE --model MODEL names the first layer", found["detail"])
        fault = self.results("offset", facts=hook, only=decode)
        for name in decode:
            with self.subTest(test=name):
                self.assertEqual(fault[name]["state"], "failed", fault)
                self.assertIn("; fault: decoded through the prompt path the rows still move", fault[name]["detail"])
        # Without the hook the item says so, and a working engine with it passes without asking.
        unknown = self.results("offset", only={"decode_matches_prefill"})["decode_matches_prefill"]
        self.assertIn("offers no decode_via_prompt", unknown["detail"])
        working = self.results(facts=hook, only=decode)
        self.assertEqual({i["state"] for i in working.values()}, {"passed"}, working)

    def test_a_decode_gap_that_is_rounding_is_priced_by_the_drift_budget_in_exactness_relaxed_alone(self):
        """Over the decode limit, with the prompt path reproducing prefill (KV, positions and masking proven), the
        relaxed exactness setting passes the gap and states it with the suspect plugins: Eval's drift budget prices
        that arithmetic on the rows it serves. strict keeps the limit, whatever the quality mode, and a real bug fails
        in every setting."""
        hook = {"decode_via_prompt": True,
                "exactness": {"plugins": {"projections-x": {"decode": "row-exact", "prompt": "repeatable"}}}}
        decode = {"decode_matches_prefill", "decode_long"}
        unpriced = self.results("decode_drift", facts=hook, only={"decode_matches_prefill"})["decode_matches_prefill"]
        self.assertEqual(unpriced["state"], "failed", unpriced)   # the gap is over the loose limit
        self.assertIn("; rounding: decoded through the prompt path", unpriced["detail"])
        # (The toy's long rows are confident enough that decode_long passes within the limit; both share the rule.)
        priced = self.results("decode_drift", facts=hook, only=decode, exactness="relaxed")
        self.assertEqual({i["state"] for i in priced.values()}, {"passed"}, priced)
        detail = priced["decode_matches_prefill"]["detail"]
        self.assertIn("passed as rounding priced by crit Eval's drift budget in exactness relaxed", detail)
        self.assertIn("over the decode limit (mean 0.5 nats, 6% large, 6% top-1 disagreements; rounding's 10%)",
                      detail)
        self.assertIn("suspect plugins: projections-x", detail)
        # A plugin that states no level for its prompt rows is a suspect too; one that states None computes none of them
        from crit_smoke.suite import suspect_plugins
        self.assertEqual(suspect_plugins({"exactness": {**hook["exactness"], "unstated": {"norms-y": ["prompt"]},
                                                        "plugins": {**hook["exactness"]["plugins"],
                                                                    "kv-z": {"decode": None, "prompt": None}}}}),
                         ["norms-y", "projections-x"])
        # An engine whose facts label it relaxed is priced so with no setting given
        labelled = self.results("decode_drift", facts={**hook, "exactness": {**hook["exactness"], "setting": "relaxed"}},
                                only={"decode_matches_prefill"})
        self.assertEqual(labelled["decode_matches_prefill"]["state"], "passed", labelled)
        # strict, and no setting, keep the limit
        for setting in ("strict", None):
            with self.subTest(setting=setting):
                kept = self.results("decode_drift", facts=hook, only={"decode_matches_prefill"}, exactness=setting)
                self.assertEqual(kept["decode_matches_prefill"]["state"], "failed", kept)
        # So do an engine that asks bits of its decode rows, and --strict
        exact = {**hook, "exactness": {**hook["exactness"], "asked": {"decode": "row-exact", "prompt": "exact"}}}
        for facts, profile in ((exact, "loose"), (hook, "strict")):
            with self.subTest(facts=facts, profile=profile):
                kept = self.results("decode_drift", facts=facts, only={"decode_matches_prefill"}, profile=profile,
                                    exactness="relaxed")["decode_matches_prefill"]
                self.assertEqual(kept["state"], "failed", kept)
        # A real bug fails in relaxed too: the prompt path that does not reproduce prefill (a fault), a gap with no
        # verdict (no hook), and top-1 disagreements beyond the limit although the prompt path reproduces prefill
        for bug, facts, said in (("offset", hook, "; fault: decoded through the prompt path"),
                                 ("decode_drift", {}, "offers no decode_via_prompt"),
                                 ("decode_flip", hook, "; rounding: decoded through the prompt path")):
            with self.subTest(bug=bug, facts=facts):
                failed = self.results(bug, facts=facts, only={"decode_matches_prefill"},
                                      exactness="relaxed")["decode_matches_prefill"]
                self.assertEqual(failed["state"], "failed", failed)
                self.assertIn(said, failed["detail"])

    def test_rounding_in_exactness_relaxed_keeps_a_looser_top_1_limit_that_a_broken_decode_kernel_still_fails(self):
        """A decode gap that is rounding flips near-tied rows past decode's top-1 limit (4 of 48): relaxed passes it
        within rounding's 10%, strict keeps decode's limit; 12 of 48 flipped rows fail in every setting."""
        hook = {"decode_via_prompt": True}
        few = self.results("decode_flips_few", facts=hook, only={"decode_matches_prefill"},
                           exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(few["state"], "passed", few)
        self.assertIn("4 top-1 disagreements", few["detail"])
        self.assertIn("passed as rounding priced by crit Eval's drift budget in exactness relaxed", few["detail"])
        for bug, setting in (("decode_flips_few", "strict"), ("decode_flips_few", None),
                             ("decode_flips_many", "relaxed"), ("decode_flips_many", "strict")):
            with self.subTest(bug=bug, setting=setting):
                kept = self.results(bug, facts=hook, only={"decode_matches_prefill"},
                                    exactness=setting)["decode_matches_prefill"]
                self.assertEqual(kept["state"], "failed", kept)
                self.assertIn("; rounding: decoded through the prompt path", kept["detail"])

    def test_a_long_prefill_that_rounds_by_its_length_is_rounding_in_exactness_relaxed(self):
        """Repeatable prompt rows may follow the prompt's length (a chunked recurrence past its scan rows): decoding
        through the prompt path then moves from the long prefill as a fault would. In relaxed the same tokens
        prefilled alone tell the two apart: the gap passes as rounding by the prompt's length, priced by the drift
        budget; strict keeps it a fault, and a real fault (decode reading the position before) fails in relaxed too."""
        hook = {"decode_via_prompt": True,
                "exactness": {"plugins": {"recurrence-x": {"decode": "row-exact", "prompt": "repeatable"}}}}
        priced = self.results("chunk_rounding", facts=hook, only={"decode_matches_prefill"},
                              exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(priced["state"], "passed", priced)
        self.assertIn("passed as rounding priced by crit Eval's drift budget in exactness relaxed", priced["detail"])
        self.assertIn("suspect plugins: recurrence-x", priced["detail"])
        for setting in ("strict", None):
            with self.subTest(setting=setting):
                kept = self.results("chunk_rounding", facts=hook, only={"decode_matches_prefill"},
                                    exactness=setting)["decode_matches_prefill"]
                self.assertEqual(kept["state"], "failed", kept)
                self.assertIn("; fault: decoded through the prompt path the rows still move", kept["detail"])
        fault = self.results("offset", facts=hook, only={"decode_matches_prefill"},
                             exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(fault["state"], "failed", fault)
        self.assertIn("; fault: decoded through the prompt path the rows still move", fault["detail"])
        self.assertIn("against the same tokens prefilled alone", fault["detail"])

    def test_a_long_prefill_that_rounds_by_its_chunking_is_compared_in_the_decodes_own_chunking(self):
        """A chunked kernel whose rows follow their chunk's tiles rounds a long prefill, and the same tokens prefilled
        as one prompt, apart from the tokens decoded through the prompt path (one-token chunks). An engine whose facts
        say prefill_continuation prefills those tokens in the decode's own chunking: the gap then passes as rounding
        in relaxed, which one prompt chunked otherwise called a fault; a real fault (decode reading the position
        before) still fails."""
        exact = {"plugins": {"recurrence-x": {"decode": "row-exact", "prompt": "repeatable"}}}
        chunked = {"decode_via_prompt": True, "prefill_continuation": True, "exactness": exact}
        priced = self.results("tile_rounding", facts=chunked, only={"decode_matches_prefill"},
                              exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(priced["state"], "passed", priced)
        self.assertIn("prefilled alone in the decode's chunking", priced["detail"])
        self.assertIn("passed as rounding priced by crit Eval's drift budget in exactness relaxed", priced["detail"])
        one = self.results("tile_rounding", facts={"decode_via_prompt": True, "exactness": exact},
                           only={"decode_matches_prefill"}, exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(one["state"], "failed", one)
        self.assertIn("against the same tokens prefilled alone:", one["detail"])
        fault = self.results("offset", facts=chunked, only={"decode_matches_prefill"},
                             exactness="relaxed")["decode_matches_prefill"]
        self.assertEqual(fault["state"], "failed", fault)
        self.assertIn("; fault: decoded through the prompt path the rows still move", fault["detail"])
        self.assertIn("against the same tokens prefilled alone in the decode's chunking", fault["detail"])

    def test_a_prefix_that_rounds_by_the_prompts_length_without_a_lean_is_priced_in_exactness_relaxed(self):
        """Repeatable prompt rows may round a long prompt apart from its prefixes (a chunked recurrence past its scan
        rows, a GEMM picked by row count). In relaxed such a gap passes causal, priced by the drift budget, while it
        keeps the top-1 limit, does not lean and no row changes with the tokens after it; a mask that sees later tokens
        fails in every setting."""
        priced = self.results("length_noise", only={"causal"}, exactness="relaxed")["causal"]
        self.assertEqual(priced["state"], "passed", priced)
        self.assertIn("passed as rounding by the prompt's length, priced by crit Eval's drift budget in exactness "
                      "relaxed", priced["detail"])
        self.assertIn("without the lean a position or a stale cache gives, and its rows stay the same when the tokens "
                      "after it change", priced["detail"])
        for setting in ("strict", None):
            with self.subTest(setting=setting):
                kept = self.results("length_noise", only={"causal"}, exactness=setting)["causal"]
                self.assertEqual(kept["state"], "failed", kept)
        leak = self.results("leak", only={"causal"}, exactness="relaxed")["causal"]
        self.assertEqual(leak["state"], "failed", leak)
        self.assertIn("the prefix's last rows part most", leak["detail"])
        self.assertIn("a row sees later tokens", leak["detail"])
        # An engine that asks row-exact prompt rows keeps causal's bits in relaxed too
        asked = {"exactness": {"asked": {"decode": "row-exact", "prompt": "row-exact"}}}
        kept = self.results("length_noise", facts=asked, only={"causal"}, exactness="relaxed")["causal"]
        self.assertEqual(kept["state"], "failed", kept)

    def test_rounding_on_a_long_prefixs_last_rows_is_told_from_a_mask_that_shows_later_tokens(self):
        """Past 1k tokens the same rule holds: large deltas on a prefix's last rows alone look like a leaking mask, and
        the whole prompt with other tokens after the prefix decides, for its rows move only where one sees them."""
        rounded = self.results("end_noise", only={"causal_long"}, exactness="relaxed")["causal_long"]
        self.assertEqual(rounded["state"], "passed", rounded)
        self.assertIn("1 of them over the limit passed as rounding by the prompt's length", rounded["detail"])
        for setting in ("strict", None):
            with self.subTest(setting=setting):
                kept = self.results("end_noise", only={"causal_long"}, exactness=setting)["causal_long"]
                self.assertEqual(kept["state"], "failed", kept)
        leak = self.results("leak_long", only={"causal_long"}, exactness="relaxed")["causal_long"]
        self.assertEqual(leak["state"], "failed", leak)
        self.assertIn("a row sees later tokens", leak["detail"])

    def test_an_engine_that_asks_exact_rows_is_judged_by_them(self):
        """The level an engine asks of its rows (its facts' exactness.asked) decides where smoke is strict: decode
        against prefill for exact prompt rows, prefill against prefill from row-exact up; lower levels by the profile."""
        def asked(decode, prompt):
            return {"exactness": {"asked": {"decode": decode, "prompt": prompt}}}
        tests = {"causal", "decode_matches_prefill"}
        # Decode rounding of a W4A4 engine's size: the drift a lower level allows, not the bits exact prompt rows have.
        for levels, state in ((asked("repeatable", "repeatable"), "passed"), (asked("row-exact", "row-exact"), "passed"),
                              (asked("row-exact", "exact"), "failed"), (asked("declared", "declared"), "failed"),
                              (asked("repeatable", "exact"), "passed")):   # decode rows that follow the row count
            with self.subTest(levels=levels):
                found = self.results("decode_rounding", facts=levels, only=tests)
                self.assertEqual((found["causal"]["state"], found["decode_matches_prefill"]["state"]),
                                 ("passed", state), found)
        failed = self.results("decode_rounding", facts=asked("row-exact", "exact"), only=tests)["decode_matches_prefill"]
        self.assertIn("judged strictly: the engine asks exact prompt rows", failed["detail"])
        # A working engine passes at every level, and rows that move with the prompt's length fail from row-exact up
        # with the level named.
        for levels in (asked("row-exact", "exact"), asked("row-exact", "row-exact"), asked("repeatable", "repeatable")):
            found = self.results(facts=levels, only=tests)
            self.assertEqual({i["state"] for i in found.values()}, {"passed"}, found)
        moved = self.results("length_rounding", facts=asked("row-exact", "row-exact"), only={"causal"})["causal"]
        self.assertEqual(moved["state"], "failed", moved)
        self.assertIn("judged strictly: the engine asks row-exact prompt rows", moved["detail"])

    def test_an_engine_that_states_no_levels_is_held_to_the_setting_s(self):
        """An engine whose facts state no levels (one built outside Core) is judged by the setting it is judged in:
        strict's levels promise decode the bits of prefill, so decode rounding fails; relaxed's promise none."""
        tests = {"causal", "decode_matches_prefill"}
        strict = self.results("decode_rounding", only=tests, exactness="strict")
        self.assertEqual((strict["causal"]["state"], strict["decode_matches_prefill"]["state"]), ("passed", "failed"))
        self.assertIn("judged strictly: the engine asks exact prompt rows", strict["decode_matches_prefill"]["detail"])
        relaxed = self.results("decode_rounding", only=tests, exactness="relaxed")
        self.assertEqual({i["state"] for i in relaxed.values()}, {"passed"}, relaxed)

    def test_a_failed_causal_test_names_the_prompt_paths_the_engine_reports(self):
        from crit_smoke.suite import row_paths
        facts = {"row_invariance": {"rows": 16, "prompt_rows": False},
                 "recurrence_prompts": {"pools": [{"chunked": "fla", "scan_rows": 512}, {"chunked": None}]}}
        hint = row_paths(facts)
        self.assertIn("prompt_gemm pinned", hint)
        self.assertIn("up to 512 tokens on its exact scan", hint)
        self.assertEqual(row_paths({"row_invariance": {"prompt_rows": True},
                                    "recurrence_prompts": {"pools": [{"chunked": "fla", "scan_rows": 0}]}}), "")

    def test_fluent_is_judged_against_the_checkpoints_own_reference(self):
        """A noisy checkpoint (its own reference reads the prose at a perplexity far above smoke's absolute limit)
        fails every engine without a reference; against it, an engine that rounds as engines do passes, and one that
        regressed still fails."""
        from crit_smoke.reference import ABSOLUTE_PERPLEXITY, quantile, validate
        noisy = 2.3
        reference = validate(toy_reference(Toy(known=noisy)))
        self.assertGreater(reference["perplexity"], 60)
        engine = Toy(known=noisy, jitter=0.05)   # the checkpoint's engine, with rounding
        alone = self.results(toy=engine, only={"fluent"})["fluent"]
        self.assertEqual(alone["state"], "failed", alone)
        self.assertIn(f"absolute limit {ABSOLUTE_PERPLEXITY:g}: no reference", alone["detail"])
        judged = self.results(toy=engine, only={"fluent"}, reference=reference)["fluent"]
        self.assertEqual(judged["state"], "passed", judged)
        for words in ("against the reference's", "drift per target median", "p90", "max"):
            self.assertIn(words, judged["detail"])
        for regressed in (Toy("flat", known=noisy), Toy(known=noisy / 3), Toy(known=noisy, jitter=1.5)):
            with self.subTest(bug=regressed.bug, known=regressed.known_boost, jitter=regressed.jitter):
                found = self.results(toy=regressed, only={"fluent"}, reference=reference)["fluent"]
                self.assertEqual(found["state"], "failed", found)
        # strict judges rounding that loose passes.
        rounded = Toy(known=noisy, jitter=0.4)
        self.assertEqual(self.results(toy=rounded, only={"fluent"}, reference=reference)["fluent"]["state"], "passed")
        self.assertEqual(self.results(toy=rounded, only={"fluent"}, reference=reference,
                                      profile="strict")["fluent"]["state"], "failed")
        # A working checkpoint's reference passes its own engine; the nearest-rank quantiles are what is reported.
        working = self.results(only={"fluent"}, reference=toy_reference(Toy()))["fluent"]
        self.assertEqual(working["state"], "passed", working)
        self.assertEqual((quantile([3, 1, 2, 4], 0.5), quantile(range(10), 0.9)), (2, 8))
        with self.assertRaisesRegex(ValueError, "target must hold"):
            validate({"texts": [dict(reference["texts"][0], target=[0.0])]})

    def test_a_suite_past_its_budget_stops_as_failed(self):
        results = self.results(only={"rows_valid", "fluent"}, budget=0)
        self.assertEqual(list(results), ["budget"])
        self.assertEqual(results["budget"]["state"], "failed")
        self.assertIn("rows_valid, fluent", results["budget"]["detail"])

    def test_missing_capabilities_skip(self):
        results = self.results(capabilities=["chat-logprobs-v1"])
        self.assertEqual(results["causal"]["state"], "skipped")
        self.assertIn("chat-score-v1", results["causal"]["detail"])
        self.assertEqual(results["repeatable"]["state"], "passed")


if __name__ == "__main__":
    unittest.main()
