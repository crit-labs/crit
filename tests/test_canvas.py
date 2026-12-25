"""crit_core.canvas: the canvases a fixed text is scored in, the same for an engine and the reference it is compared
with."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_core.canvas import SHARE, canvases, noised, schedule, temperature  # noqa: E402


class CanvasTests(unittest.TestCase):
    def test_canvases_cover_every_target_once(self):
        self.assertEqual(canvases(1, 10, 4), [(1, 4), (5, 4), (9, 1)])
        self.assertEqual(canvases(6, 6, 4), [])

    def test_a_share_of_the_text_is_noise_and_a_position_is_drawn_alone(self):
        ids = [70000 + i for i in range(4000)]   # outside the vocabulary noise is drawn from
        shown = noised(ids, 0, 4000, 1000)
        replaced = [i for i, (a, b) in enumerate(zip(ids, shown)) if a != b]
        self.assertAlmostEqual(len(replaced) / 4000, SHARE, delta=0.03)
        self.assertTrue(all(0 <= shown[i] < 1000 for i in replaced))
        self.assertEqual(noised(ids, 500, 64, 1000), shown[500:564])
        self.assertEqual(noised(ids, 0, 8, 1000, share=0), ids[:8])

    def test_positions_past_the_text_are_noise(self):
        shown = noised([5000] * 10, 6, 8, 1000)
        self.assertEqual(len(shown), 8)
        self.assertTrue(all(token < 1000 for token in shown[4:]))

    def test_a_generation_config_states_what_it_changes_of_the_schedule(self):
        rule = schedule({"max_denoising_steps": 4, "t_min": None, "t_max": 1, "temperature": 0.7})
        self.assertEqual(rule, {"max_denoising_steps": 4, "t_min": 0.4, "t_max": 1.0, "stability_threshold": 1,
                                "confidence_threshold": 0.005})
        for index, heat in ((1, 1.0), (3, 0.7), (4, 0.55)):   # from t_max to a step above t_min
            self.assertAlmostEqual(temperature(rule, index), heat)


if __name__ == "__main__":
    unittest.main()
