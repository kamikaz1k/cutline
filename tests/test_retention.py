import json
import os
import tempfile
import unittest
from pathlib import Path

from censor_poc.retention import cleanup_sessions, pin_session


class RetentionTests(unittest.TestCase):
    def _bundle(self, root: Path, session: str, mtime: float, *, pinned: bool = False) -> None:
        for suffix in ("raw.wav", "censored.wav"):
            path = root / f"live-{session}-{suffix}"
            path.write_bytes(b"audio")
            os.utime(path, (mtime, mtime))
        report = root / f"live-{session}-report.json"
        report.write_text(json.dumps({"keep_for_eval": pinned}))
        os.utime(report, (mtime, mtime))

    def test_deletes_only_old_or_excess_unpinned_bundles(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = 1_800_000_000.0
            self._bundle(root, "20270101-000003-000", now - 100)
            self._bundle(root, "20270101-000002-000", now - 200)
            self._bundle(root, "20270101-000001-000", now - 300)
            result = cleanup_sessions(root, retention_days=7, keep_recent=2, apply=True, now=now)
            self.assertEqual(result.deleted_sessions, ("20270101-000001-000",))
            self.assertEqual(len(list(root.glob("live-20270101-000001-000-*"))), 0)

    def test_pinned_bundle_is_never_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = 1_800_000_000.0
            self._bundle(root, "20260101-000000-000", now - 900_000, pinned=True)
            result = cleanup_sessions(root, retention_days=1, keep_recent=0, apply=True, now=now)
            self.assertEqual(result.deleted_sessions, ())

    def test_dry_run_does_not_delete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            now = 1_800_000_000.0
            self._bundle(root, "20260101-000000-000", now - 900_000)
            result = cleanup_sessions(root, retention_days=1, keep_recent=0, apply=False, now=now)
            self.assertEqual(result.deleted_files, 3)
            self.assertEqual(len(list(root.iterdir())), 3)

    def test_pin_updates_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._bundle(root, "20270101-010203-004", 1_800_000_000.0)
            report = pin_session(root, "20270101-010203-004")
            self.assertTrue(json.loads(report.read_text())["keep_for_eval"])


if __name__ == "__main__":
    unittest.main()

