"""crit_plugins.files: positioned reads and writes, through os.pread / os.pwrite and through the seek-under-a-lock path
Windows takes (forced here on any platform)."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "core" / "python"))
from crit_plugins import files  # noqa: E402

BINARY = getattr(os, "O_BINARY", 0)


class PositionedFileTests(unittest.TestCase):
    def roundtrip(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "rows.bin"
            fd = os.open(path, os.O_RDWR | os.O_CREAT | BINARY, 0o644)
            try:
                rows = [bytes([i]) * 7 + b"\r\n\x1a" for i in range(64)]   # bytes text mode would change
                for i in reversed(range(64)):
                    self.assertEqual(files.pwrite(fd, rows[i], i * 10), 10)
                with ThreadPoolExecutor(8) as pool:
                    got = list(pool.map(lambda i: files.pread(fd, 10, i * 10), range(64)))
                self.assertEqual(got, rows)
                self.assertEqual(files.pread(fd, 10, 635), rows[63][5:])   # short at the end of the file
                self.assertEqual(files.pread(fd, 10, 640), b"")
            finally:
                os.close(fd)

    def test_spans_are_read_into_a_buffer_in_pieces_at_once(self):
        with tempfile.TemporaryDirectory() as root:
            first, second = Path(root) / "a.bin", Path(root) / "b.bin"
            first.write_bytes(bytes(range(256)) * 40)
            second.write_bytes(bytes(reversed(range(256))) * 40)
            out = bytearray(5000 + 3000)
            with patch.object(files, "PIECE", 700):
                files.read_into([(str(first), 100, 5000), (str(second), 7, 3000)], out)
            self.assertEqual(bytes(out), first.read_bytes()[100:5100] + second.read_bytes()[7:3007])
            with self.assertRaisesRegex(ValueError, "ends at"):
                files.read_into([(str(second), 10000, 300)], bytearray(300))
            with self.assertRaisesRegex(ValueError, "does not fit"):
                files.read_into([(str(second), 0, 300)], bytearray(299))
            placed = bytearray(20)
            files.read_into([(str(first), 3, 4, 10), (str(second), 0, 2), (str(first), 0, 2, 1)], placed)
            self.assertEqual(bytes(placed), b"\0" + first.read_bytes()[:2] + b"\0" * 7 + first.read_bytes()[3:7]
                             + second.read_bytes()[:2] + b"\0" * 4)

    def test_spans_read_uncached_drop_each_piece_from_the_page_cache_once_read(self):
        # cached False: bytes on their way to the device; each piece's range is given up once read, and only then.
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "a.bin"
            path.write_bytes(bytes(range(256)) * 40)
            out, dropped = bytearray(5000), []
            real = files.uncache

            def uncache(fd, offset=0, size=0):
                dropped.append((offset, size, bytes(out) != bytes(5000)))
                real(fd, offset, size)
            with patch.object(files, "PIECE", 2048), patch.object(files, "uncache", uncache):
                files.read_into([(str(path), 100, 5000)], out)
                self.assertEqual(dropped, [])
                files.read_into([(str(path), 100, 5000)], out, cached=False)
            self.assertEqual(bytes(out), path.read_bytes()[100:5100])
            self.assertEqual(sorted(d[:2] for d in dropped), [(100, 2048), (2148, 2048), (4196, 904)])

    def test_reads_and_writes_land_at_their_offsets(self):
        self.roundtrip()

    def test_without_positioned_calls_threads_seek_and_read_in_turn(self):
        # Windows has no os.pread or os.pwrite: the helper seeks under the descriptor's lock instead.
        windows_os = SimpleNamespace(lseek=os.lseek, read=os.read, write=os.write, SEEK_SET=os.SEEK_SET)
        with patch.object(files, "os", windows_os):
            self.assertFalse(hasattr(files.os, "pread") or hasattr(files.os, "pwrite"))
            self.roundtrip()


if __name__ == "__main__":
    unittest.main()
