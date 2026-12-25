"""The engine fingerprint (crit_plugins.fingerprint): one digest over the weights' identity (tests/
test_checkpoint_layouts.py), the configuration and the kernel choices, which changes with any of them and with nothing
else."""
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins.fingerprint import engine_fingerprint  # noqa: E402


def write_checkpoint(folder, shape=(2, 2)):
    header = json.dumps({"w": {"dtype": "F32", "shape": list(shape), "data_offsets": [0, 4 * shape[0] * shape[1]]}})
    body = header.encode()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(body)) + body + bytes(4 * shape[0] * shape[1]))
    (folder / "config.json").write_text(json.dumps({"hidden_size": shape[0]}))


class FingerprintTests(unittest.TestCase):
    def test_the_fingerprint_follows_the_weights_and_the_configuration_only(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root, "a"), Path(root, "b")
            a.mkdir()
            write_checkpoint(a)
            shutil.copytree(a, b)
            config = {"plugins": {"use": {"model": "m"}, "options": {"kv": {"dtype": "bf16"}}}}
            self.assertEqual(engine_fingerprint(a, config), engine_fingerprint(b, config), "the same files")
            other = {"plugins": {"use": {"model": "m"}, "options": {"kv": {"dtype": "int8"}}}}
            self.assertNotEqual(engine_fingerprint(a, config), engine_fingerprint(a, other), "another state format")
            write_checkpoint(b, shape=(2, 3))
            self.assertNotEqual(engine_fingerprint(a, config), engine_fingerprint(b, config), "other weights")


if __name__ == "__main__":
    unittest.main()
