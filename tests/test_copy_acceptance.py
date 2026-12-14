"""recon --copy-acceptance (crit.run.copy_acceptance): mtp-decode's copy drafts replayed on recorded replies, on the
CPU, and the cost model's speed estimate."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for _folder in ("inference/core/python", "api", "cli"): sys.path.insert(0, str(ROOT / _folder))
from crit.run import copy_acceptance as ca  # noqa: E402


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.index = ca._prompt_copy().PromptCopyIndex

    def test_a_reply_that_repeats_its_prompt_is_drafted_and_accepted(self):
        prompt = list(range(10, 40))
        output = [10] + list(range(11, 40))   # the prompt again: every copy is right
        found = ca.replay(prompt, output, 3, 6, 4, self.index)
        self.assertEqual(found["tokens"], 29)
        self.assertEqual(found["accepted"], found["drafted"])
        # rounds of 4 drafts and a bonus once the window matches, a lone token where nothing matched yet
        self.assertLess(found["rounds"], 10)
        self.assertEqual(found["tokens"], found["rounds"] + found["accepted"])

    def test_a_reply_unlike_its_prompt_is_plain_decoding(self):
        found = ca.replay([1, 2, 3, 4, 5], [100, 101, 102, 103, 104, 105], 3, 6, 4, self.index)
        self.assertEqual(found, {"rounds": 5, "tokens": 5, "drafted": 0, "accepted": 0})

    def test_a_wrong_copy_costs_a_round_and_keeps_the_reply(self):
        prompt = [5, 6, 7, 8, 9, 50]
        output = [5, 6, 7, 8, 9, 51, 60, 61]  # the copy proposes 50 where the reply has 51
        found = ca.replay(prompt, output, 3, 6, 4, self.index)
        self.assertEqual(found["tokens"], 7)
        self.assertEqual(found["tokens"], found["rounds"] + found["accepted"])
        self.assertLess(found["accepted"], found["drafted"])

    def test_the_cost_model_and_the_best_setting(self):
        cases = [(list(range(10, 40)), [10] + list(range(11, 40))), ([1, 2, 3], [200, 201, 202, 203])]
        settings = ca.simulate(cases, windows=((3, 6),), widths=(2, 8), column_cost=0.0)
        self.assertEqual([s["width"] for s in settings], [8, 2])          # free columns: the widest wins here
        best = settings[0]
        self.assertEqual(best["estimated_speedup"], round(best["tokens"] / best["rounds"], 4))
        costly = ca.simulate(cases, windows=((3, 6),), widths=(8,), column_cost=1.0)[0]
        self.assertEqual(costly["estimated_speedup"],
                         round(costly["tokens"] / (costly["rounds"] + costly["drafted"]), 4))
        with self.assertRaises(ValueError):
            ca.simulate(cases, column_cost=-1)


class RecordsTests(unittest.TestCase):
    def write(self, rows):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        path = folder / "records.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows) + "\n", encoding="utf-8")
        return path

    def test_token_records_need_no_tokenizer(self):
        path = self.write([{"prompt_ids": [1, 2, 3], "output_ids": [4, 5]}])
        self.assertEqual(ca.read_records(path), [([1, 2, 3], [4, 5])])
        for bad in ([{"prompt_ids": [1, -2], "output_ids": [3]}], [{"output": "x"}], [[1, 2]], []):
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                ca.read_records(self.write(bad))

    def test_text_records_are_encoded_with_the_model_text(self):
        from core_text_fixtures import llama_files, write_files
        from crit_core.text import load_model_text
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        write_files(folder, llama_files())
        text = load_model_text(folder, clock=None)
        loads = []
        path = self.write([{"prompt": "hello world", "output": "hello world"},
                           {"messages": [{"role": "user", "content": "hello"}], "output": "world"}])
        cases = ca.read_records(path, lambda: loads.append(1) or text)
        self.assertEqual(len(loads), 1)                       # the tokenizer loads once
        self.assertEqual(cases[0][0], text.tokenizer.encode("hello world", add_special_tokens=False))
        self.assertEqual(cases[0][1], cases[0][0])
        self.assertEqual(cases[1][0], text.encode_chat([{"role": "user", "content": "hello"}], add_generation_prompt=True))


if __name__ == "__main__":
    unittest.main()
