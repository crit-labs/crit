"""Fail fast (docs/CONTRIBUTION_CRITERIA.md#fail-fast): a broad catch that stays says why in its line.

ruff's BLE001 (blind except), S110 (try-except-pass) and S112 (try-except-continue) run over crit's Python
(pyproject.toml's [tool.ruff.lint]), kernels/ included. A site they flag that stays carries `# noqa: CODE - REASON`;
ruff accepts a bare `# noqa: BLE001`, so this guard holds the reason: every such waiver in a tracked or new Python
file names one after its codes. Read from the source tree, nothing imported: `python tests/test_fail_fast.py`."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
RULES = ("BLE001", "S110", "S112")
WAIVER = re.compile(r"#\s*noqa:\s*(?P<codes>[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)(?P<rest>.*)$")
REASON = re.compile(r"\s+-\s+\S")   # " - why"


def python_files():
    """The repository's Python files, tracked and new, as ruff reads them (ignored ones left out)."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", "*.py"],
                            cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    this = Path(__file__).resolve()   # its own examples are strings, not waivers
    return [ROOT / name for name in listed if (ROOT / name).is_file() and (ROOT / name).resolve() != this]


def unexplained(text):
    """The lines (number, text) of `text` that waive a fail-fast rule without a reason."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        match = WAIVER.search(line)
        if match is None:
            continue
        codes = {code.strip() for code in match["codes"].split(",")}
        if codes & set(RULES) and not REASON.match(match["rest"]):
            found.append((number, line.strip()))
    return found


class FailFastTests(unittest.TestCase):
    def test_every_waived_broad_catch_says_why(self):
        missing = [f"{path.relative_to(ROOT).as_posix()}:{number}: {line}" for path in python_files()
                   for number, line in unexplained(path.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(missing, [], "a broad catch that stays says why: `# noqa: BLE001 - REASON`")

    def test_the_guard_reads_a_waiver_and_its_reason(self):
        self.assertEqual(unexplained("except Exception:  # noqa: BLE001 - interpreter teardown"), [])
        self.assertEqual(unexplained("except Exception:  # noqa: BLE001, S110 - a telemetry reading"), [])
        self.assertEqual(unexplained("import torch  # noqa: F401"), [])
        self.assertEqual(len(unexplained("except Exception:  # noqa: BLE001")), 1)
        self.assertEqual(len(unexplained("except Exception:  # noqa: BLE001, S110")), 1)
        self.assertEqual(len(unexplained("except Exception:  # noqa: S112 -")), 1)


if __name__ == "__main__":
    unittest.main()
