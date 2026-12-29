"""Offline checks for the shared IMDb refresh."""

from datetime import date, datetime, timedelta
import gzip
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call

import blend_imdb
import refresh_imdb as job


class RefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.today = date(2026, 12, 28)
        for mod, name in [(job, "CACHE"), (blend_imdb, "IMDB")]:
            p = patch.object(mod, name, self.root)
            p.start()
            self.addCleanup(p.stop)
        for name in job.TV_FILES:
            self.seed(name, 3)

    def seed(self, name, age):
        path = self.root / f"{name}.tsv.gz"
        path.write_bytes(b"old")
        timestamp = (
            datetime.combine(self.today, datetime.min.time()) - timedelta(days=age)
        ).timestamp()
        os.utime(path, (timestamp, timestamp))
        return path

    def test_calendar_and_shared_download(self):
        with patch.object(job, "download") as get, patch.object(
            job.subprocess, "run"
        ) as run:
            run.return_value.returncode = 0
            self.assertEqual(job.refresh(self.today), 0)
            get.assert_called_once_with("title.ratings")
            self.assertEqual(
                [Path(c.args[0][-1]).name for c in run.call_args_list],
                ["refresh_letterboxd.py", "blend_tv.py"],
            )
            get.reset_mock()
            self.seed("title.ratings", 0)
            job.refresh(self.today)
            get.assert_not_called()
            job.refresh(self.today + timedelta(days=4))
            self.assertEqual(get.call_args_list, [call(n) for n in job.TV_FILES])

    def test_outage_and_movie_failure_do_not_block_tv(self):
        with patch.object(
            job, "download", side_effect=OSError("offline")
        ), patch.object(job.subprocess, "run") as run:
            run.return_value.returncode = 1
            self.assertEqual(job.refresh(self.today), 1)
            self.assertEqual(run.call_count, 2)

    def test_missing_episode_only_skips_tv(self):
        self.seed("title.episode", 0).unlink()
        with patch.object(
            job, "download", side_effect=OSError("offline")
        ), patch.object(job.subprocess, "run") as run:
            run.return_value.returncode = 0
            self.assertEqual(job.refresh(self.today), 1)
            run.assert_called_once()
            self.assertTrue(run.call_args.args[0][-1].endswith("refresh_letterboxd.py"))

    def test_invalid_ratings_preserve_cache(self):
        path = self.seed("title.ratings", 1)

        def invalid(cmd, check):
            with gzip.open(cmd[cmd.index("-o") + 1], "wt") as f:
                f.write("tconst\taverageRating\tnumVotes\ntt123\t99\t123\n")

        with patch.object(
            blend_imdb.subprocess, "run", side_effect=invalid
        ), self.assertRaises(ValueError):
            blend_imdb.download("title.ratings")
        self.assertEqual(path.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
