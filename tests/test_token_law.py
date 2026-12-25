"""Host fixtures for the device sampling law's Python mirror: Core's processing order, the full
vocabulary without a candidate cap, min_p, and speculative verification that keeps the target law."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "inference" / "core" / "python"))


def load():
    name = "crit_test_token_law_sampling"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "inference" / "techniques" / "sampling" / "token-sampling" / "code" / "sampling.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TokenLawTests(unittest.TestCase):
    def test_processing_follows_cores_order(self):
        m = load()
        row = [2.0, -1.0, 0.5, 3.0, -math.inf]
        # bias first, then repetition (divides positive, multiplies negative), then frequency and presence
        v = m.process(row, bias={0: 1.0, 3: -math.inf}, repetition=2.0, frequency=0.5, presence=0.25,
                      counts={0: 1}, prompt=(1,), staged=(0, 2))
        self.assertEqual(v[0], 3.0 / 2.0 - (0.5 * 2 + 0.25))
        self.assertEqual(v[1], -1.0 * 2.0)                 # prompt token: repetition only
        self.assertEqual(v[2], 0.5 / 2.0 - (0.5 + 0.25))   # staged once
        self.assertEqual(v[3], -math.inf)                  # banned by bias
        self.assertEqual(v[4], -math.inf)                  # masked stays masked
        suppressed = m.process(row, min_tokens=3, suppress=(3, 99), outputs=2)
        self.assertEqual(suppressed[3], -math.inf)
        self.assertEqual(m.process(row, min_tokens=3, suppress=(3,), outputs=3)[3], 3.0)
        # Core's rule: a constraint allowing only suppressed tokens keeps them selectable
        self.assertEqual(m.process(row, min_tokens=3, suppress=(3,), outputs=2, yields=True)[3], 3.0)

    def test_dry_follows_cores_rule(self):
        m = load()
        sequence = [1, 2, 3, 4, 9, 1, 2, 3, 4, 8, 1, 2, 3]
        rules = {"multiplier": 1.0, "base": 1.5, "allowed_length": 2, "last_n": -1, "breakers": (9,)}
        # The end "1 2 3" repeats twice before, each time followed by 4: a match of 3, one past the allowed 2.
        self.assertEqual(m.dry_lengths(sequence, 2, -1, (9,)), {4: 3})
        row = [0.0] * 12
        v = m.process(row, dry=rules, sequence=sequence)
        self.assertEqual(v[4], -1.5)
        self.assertEqual([x for t, x in enumerate(v) if t != 4], [0.0] * 11)
        # A verify column's history ends with the drafts before it: staged 4 makes "1 2 3 4" repeat, followed by 8
        # (a match of 4: 1.5 squared) and by the breaker 9, never penalized.
        self.assertEqual(m.dry_lengths(sequence + [4], 2, -1, (9,)), {8: 4})
        staged = m.process(row, dry=rules, sequence=sequence, staged=(4,))
        self.assertEqual(staged, m.process(row, dry=rules, sequence=sequence + [4]))
        self.assertEqual(staged[8], -(1.5 * 1.5))
        # The window bounds the history; a breaker at the end leaves nothing to repeat; base 1 keeps the multiplier.
        self.assertEqual(m.dry_lengths(sequence + [4], 2, 5, (9,)), {})
        self.assertEqual(m.dry_lengths(sequence + [9], 2, -1, (9,)), {})
        self.assertEqual(m.process(row, dry=dict(rules, base=1.0), sequence=sequence + [4])[8], -1.0)
        # Without breakers the match runs through 9 and 8 alike; allowed 4 leaves a match of 3 free.
        self.assertEqual(m.dry_lengths(sequence, 4, -1, ()), {})
        self.assertEqual(m.dry_lengths(sequence, 1, -1, ()), {4: 3})
        # The penalty multiplies left to right and saturates at +inf, which the clamp keeps selectable.
        self.assertEqual(m.dry_penalty(0.8, 1.75, 3), 0.8 * 1.75 * 1.75 * 1.75)
        self.assertEqual(m.dry_penalty(1.0, 1e300, 2), math.inf)
        huge = m.process(row, dry=dict(rules, base=1e300), sequence=sequence + [4])
        self.assertEqual(huge[8], -1.7976931348623157e308)
        self.assertEqual(m.process([-math.inf] * 12, dry=rules, sequence=sequence)[4], -math.inf)
        # Off: multiplier 0 or last_n 0.
        self.assertEqual(m.process(row, dry=dict(rules, multiplier=0.0), sequence=sequence), row)
        self.assertEqual(m.process(row, dry=dict(rules, last_n=0), sequence=sequence), row)

    def test_dry_keeps_verification_exact(self):
        """Under DRY each verify column's law stages the drafts before it, so greedy drafts verify to the draws plain
        sampling makes one token at a time with the same seed."""
        m = load()
        sequence = [5, 6, 7, 1, 5, 6, 7, 2, 5, 6]
        rules = {"multiplier": 2.0, "base": 1.75, "allowed_length": 1, "last_n": -1, "breakers": ()}
        target = [0.1, 0.4, 0.3, 0.2, 0.0, -0.2, 0.1, 2.0, -1.0, 0.5]
        for seed in range(1, 200):
            drafts = [7, 1]
            rows = [m.process(target, dry=rules, sequence=sequence, staged=drafts[:c]) for c in range(3)]
            predictions = m.verify(rows, drafts, 1.0, seed=seed, position=len(sequence))
            plain, history = [], list(sequence)
            for c in range(3):
                values = m.process(target, dry=rules, sequence=history)
                plain.append(m.select(values, 1.0, seed=seed, position=len(sequence) + c))
                if c < 2 and plain[-1] != drafts[c]:
                    break
                history.append(drafts[c] if c < 2 else plain[-1])
            emitted = []
            for c, token in enumerate(predictions):
                emitted.append(token)
                if c == len(drafts) or token != drafts[c]:
                    break
            self.assertEqual(emitted, plain)

    def test_full_vocabulary_and_min_p(self):
        m = load()
        row = [0.0] * 200
        self.assertEqual(len(m.nucleus(row, 1.0)), 200)    # no 64-candidate cap
        self.assertEqual(len(m.nucleus(row, 1.0, top_k=64)), 64)
        draws = {m.select(row, 1.0, seed=3, position=c) for c in range(400)}
        self.assertTrue(any(t >= 64 for t in draws))
        peaked = [5.0, 4.0, 0.0, -1.0]
        kept = m.nucleus(peaked, 1.0, min_p=0.1)
        self.assertEqual([t for t, _ in kept], [0, 1])     # exp(-1) >= 0.1 > exp(-5)
        self.assertAlmostEqual(math.fsum(p for _, p in kept), 1.0)

    def test_verification_keeps_the_target_law(self):
        m = load()
        target = [1.2, 0.8, 0.5, 0.1, -0.5, -2.0]
        drafter = [-1.0, 1.5, 0.2, 0.9, 0.0, -0.4]
        p = dict(m.nucleus(target, 1.0))
        q = dict(m.nucleus(drafter, 1.0))
        n = 6000
        for sampled in (False, True):
            hist = [0] * len(target)
            for seed in range(1, n + 1):
                if sampled:
                    d = m.walk(sorted(q.items(), key=lambda e: (-drafter[e[0]], e[0])), m.uniform(seed, 0, 0, m.DRAFT))
                    out = m.verify([target, target], [d], 1.0, seed=seed, draft_laws=[q])
                else:
                    out = m.verify([target, target], [1], 1.0, seed=seed)
                hist[out[0]] += 1
            for t, pr in p.items():
                self.assertLess(abs(hist[t] / n - pr), 4.5 * math.sqrt(pr * (1 - pr) / n) + 1e-3)
        # greedy targets reduce to argmax predictions
        self.assertEqual(m.verify([target, target, target], [0, 3], 0.0), [0, 0, 0])
        # greedy drafts: every column is the target's own draw, so the round emits what plain sampling would
        out = m.verify([target, target], [0], 1.0, seed=11)
        self.assertEqual(out, [m.select(target, 1.0, seed=11, position=0), m.select(target, 1.0, seed=11, position=1)])
        # sampled drafts: a draft the rejection test accepts is written as itself; a rejected one never is
        d = 1
        out = m.verify([target, target], [d], 1.0, seed=12, draft_laws=[q])
        self.assertEqual(out[0] == d, m.uniform(12, 0, 0, m.ACCEPT) * q[d] < p[d])
        # a cut column (draft -1: the drafter stopped) is the target's own draw whatever q holds, like the bonus
        out = m.verify([target, target], [-1], 1.0, seed=13, draft_laws=[q])
        self.assertEqual(out, [m.select(target, 1.0, seed=13, position=0), m.select(target, 1.0, seed=13, position=1)])


if __name__ == "__main__":
    unittest.main()
