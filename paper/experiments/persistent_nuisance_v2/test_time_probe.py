"""Timing-probe checkpoint cache isolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from time_probe import checkpoint_cache_path


class TimingCacheTests(unittest.TestCase):
    def test_cache_is_namespaced_by_run(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory)
            relative = "checkpoints/step_2012217344.npz"
            first = checkpoint_cache_path(cache, "first-run", relative)
            second = checkpoint_cache_path(cache, "second-run", relative)
            self.assertNotEqual(first, second)
            self.assertFalse(first.exists())
            first.parent.mkdir()
            first.write_bytes(b"first checkpoint")
            self.assertEqual(checkpoint_cache_path(cache, "first-run", relative).read_bytes(),
                             b"first checkpoint")
            self.assertFalse(second.exists())
            (cache / Path(relative).name).write_bytes(b"legacy checkpoint")
            self.assertFalse(second.exists())
            second.parent.mkdir()
            second.write_bytes(b"second checkpoint")
            self.assertEqual(first.read_bytes(), b"first checkpoint")
            self.assertEqual(second.read_bytes(), b"second checkpoint")


if __name__ == "__main__":
    unittest.main()
