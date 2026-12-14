"""crit_kernels.build: processes and threads that ask for one build at once compile it once."""
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from crit_kernels import build  # noqa: E402

KERNEL = "row-ops"   # a Triton kernel: staged, not compiled


@unittest.skipIf(sys.platform == "win32", "no build lock on Windows")
class BuildLockTests(unittest.TestCase):
    def test_one_build_asked_for_at_once_is_made_once(self):
        made = []
        real = build._build_package

        def slow(*args, **kwargs):
            made.append(threading.get_ident())
            time.sleep(0.5)
            return real(*args, **kwargs)
        results, failures = [], []

        def ask():
            try:
                results.append(build.build(KERNEL))
            except BaseException as failure:  # noqa: BLE001 - reported below
                failures.append(failure)
        with tempfile.TemporaryDirectory() as cache, mock.patch.dict(os.environ, {"CRIT_KERNEL_CACHE": cache}), \
                mock.patch.object(build, "_build_package", slow):
            threads = [threading.Thread(target=ask) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(failures, [])
            self.assertEqual(len(made), 1, "the others waited for it and found it made")
            self.assertEqual(len({str(out) for out, _, _ in results}), 1)
            self.assertTrue((results[0][0] / "complete").is_file())
            self.assertEqual(sorted(p.name for p in Path(cache).iterdir() if not p.name.startswith(".")),
                             [results[0][0].name], "no scratch folder left")


if __name__ == "__main__":
    unittest.main()
