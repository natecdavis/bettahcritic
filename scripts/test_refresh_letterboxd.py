"""Offline checks for private Letterboxd snapshot refreshes."""

import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase, main
from unittest.mock import patch

import refresh_letterboxd as job


class RefreshTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cached = self.root / "films.parquet"
        self.cached.write_bytes(b"old")
        self.meta = {
            "sha": "a" * 40,
            "lastModified": "2099-01-01T00:00:00Z",
            "siblings": [
                {
                    "rfilename": job.TABLE,
                    "size": 3,
                    "lfs": {"sha256": hashlib.sha256(b"new").hexdigest()},
                }
            ],
        }

    def test_unchanged(self):
        self.cached.write_bytes(b"new")
        with patch.object(
            job.subprocess, "check_output", return_value=json.dumps(self.meta)
        ), patch.object(job.subprocess, "run") as download:
            self.assertIsNone(job.fetch_candidate(self.root, self.cached))
            download.assert_not_called()

    def test_checksum_rejected(self):
        def download(cmd, check):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"bad")

        with tempfile.TemporaryDirectory(dir=self.root) as tmp, patch.object(
            job.subprocess, "check_output", return_value=json.dumps(self.meta)
        ), patch.object(job.subprocess, "run", side_effect=download):
            with self.assertRaisesRegex(ValueError, "checksum"):
                job.fetch_candidate(Path(tmp), self.cached)
        self.assertEqual(self.cached.read_bytes(), b"old")

    def test_outage_and_invalid_table_use_cached_ratings(self):
        for result in [OSError("offline"), (self.root / "invalid", None)]:
            with patch.object(job.movies, "LB_LIVE", str(self.cached)), patch.object(
                job, "fetch_candidate", side_effect=[result]
            ), patch.object(
                job.movies, "validate_letterboxd", side_effect=ValueError("lost IDs")
            ), patch.object(
                job.movies, "fetch_files"
            ), patch.object(
                job.movies, "build_movies"
            ) as build:
                self.assertEqual(job.refresh(), 1)
                build.assert_called_once()
                self.assertEqual(self.cached.read_bytes(), b"old")


if __name__ == "__main__":
    main()
