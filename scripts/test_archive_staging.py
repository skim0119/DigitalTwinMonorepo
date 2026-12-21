import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import archive_staging as staging


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        paths = patch.multiple(staging, ROOT=self.root, STAGING=self.root / "data/staging")
        paths.start()
        self.addCleanup(paths.stop)
        self.file = staging.STAGING / "run/nested/log"
        self.file.parent.mkdir(parents=True)
        self.file.write_text("partial")

    def test_changed(self):
        before = staging.snapshot("run")
        self.file.write_text("finished")
        with self.assertRaises(RuntimeError):
            staging.cleanup("run", before)
        self.assertTrue(self.file.exists())

    @patch("archive_staging.subprocess.run")
    def test_open_then_closed(self, run):
        before = staging.snapshot("run")
        run.return_value.stderr = b""
        run.return_value.returncode = 0
        with self.assertRaises(RuntimeError):
            staging.cleanup("run", before)
        self.assertTrue(self.file.exists())
        run.return_value.returncode = 1
        staging.cleanup("run", before)
        self.assertEqual(list(staging.STAGING.iterdir()), [])

    def test_invalid(self):
        (self.file.parent / "link").symlink_to(self.file)
        for name in ["run", "../other", "/absolute", "."]:
            with self.assertRaises(ValueError):
                staging.snapshot(name)
