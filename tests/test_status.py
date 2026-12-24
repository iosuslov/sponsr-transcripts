"""Regression tests for Windows locking files while the catalog refreshes."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from sponsr_transcripts import queue as q


class Status(unittest.TestCase):
    def test_temporary_lock(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(q.time, "sleep"):
            path = Path(folder) / "status.js"
            replace = Path.replace
            calls = []

            def locked_once(tmp, target):
                calls.append(target)
                if len(calls) == 1:
                    raise PermissionError(5, "locked")
                return replace(tmp, target)

            with patch.object(Path, "replace", locked_once):
                self.assertTrue(q.publish_status(path, "next"))
            self.assertEqual(path.read_text(), "next")
            self.assertEqual(len(calls), 2)

    def test_locked_dashboard_does_not_abort_queue(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(q.time, "sleep"):
            root = Path(folder)
            js = root / "status.js"
            js.write_text("old")
            replace = Path.replace

            def locked(tmp, target):
                if target == js:
                    raise PermissionError(5, "locked")
                return replace(tmp, target)

            with patch.multiple(
                q,
                OUT=root,
                STATE=root / "progress.json",
                queue=[],
                active={},
                previous={},
                errors={},
                done={},
                create=True,
            ):
                with patch.object(Path, "replace", locked), redirect_stderr(io.StringIO()) as log:
                    q.report("transcribing")
                self.assertIn("STATUS DEFERRED", log.getvalue())
                self.assertEqual(js.read_text(), "old")
                self.assertEqual(json.loads(q.STATE.read_text())["state"], "transcribing")
                q.report("saved")
                self.assertEqual(js.read_text(), "window.state=" + q.STATE.read_text() + ";")
