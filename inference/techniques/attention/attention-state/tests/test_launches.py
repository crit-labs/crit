"""The split-KV reader's launches: rows share a launch while their partials fit the workspace, and a row whose
partials alone exceed it (a verify window at a long context) is a launch of its own rather than a refused load."""
import sys

from crit_plugins.testing import PluginTestCase


class LaunchTests(PluginTestCase):
    def module(self):
        kv = self.assemble()["kv_cache"]
        return sys.modules[type(kv).__module__].device_attention

    def windows(self, count, columns, bounds=None):
        import torch
        module = self.module()
        starts = torch.zeros(count, dtype=torch.int64)
        if bounds is None:
            return module.Windows(None, None, starts, None, None, columns)
        return module.Windows(None, None, starts, None, None, columns, offsets=starts, bounds=bounds,
                              total=sum(bounds))

    def test_rows_share_launches_within_the_capacity(self):
        self.assertEqual(self.windows(5, 2).launches(4), [(slice(0, 2), None), (slice(2, 4), None),
                                                          (slice(4, 5), None)])
        self.assertEqual(self.windows(3, 1, [2, 2, 2]).launches(4), [(slice(0, 2), 4), (slice(2, 3), 2)])

    def test_a_row_wider_than_the_capacity_launches_alone(self):
        self.assertEqual(self.windows(2, 8).launches(4), [(slice(0, 1), None), (slice(1, 2), None)])
        self.assertEqual(self.windows(3, 1, [1, 9, 1]).launches(4),
                         [(slice(0, 1), 1), (slice(1, 2), 9), (slice(2, 3), 1)])
