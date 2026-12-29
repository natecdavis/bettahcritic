"""Offline checks for daily private refreshes. Run with python scripts/test_refresh_music.py."""

import hashlib
import io
import json
import tarfile
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import refresh_music as job


class RefreshTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for obj, field in [(job, "LIVE"), (job.audit, "OUT")]:
            mock = patch.object(obj, field, self.root)
            mock.start()
            self.addCleanup(mock.stop)
        self.cat = pd.DataFrame([dict(slug="x", year=2026, k="album", a="artist")])
        self.row = dict(
            id="1", title="Album", artist="Artist", year=2026, score=75, votes=23
        )
        for name in ["mb", "bea"]:
            (self.root / f"{name}_matches.csv").write_text(
                "slug,id,score,votes\nx,1,4,23\n"
            )

    def test_new_dump_then_cached_and_bad_checksum(self):
        data = json.dumps(
            {
                "first-release-date": "2026",
                "primary-type": "Album",
                "title": "Album",
                "artist-credit": [{"name": "Artist", "joinphrase": ""}],
                "id": "1",
                "rating": {"value": 4.2, "votes-count": 8},
            }
        ).encode()
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:xz") as tar:
            entry = tarfile.TarInfo("mbdump/release-group")
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
        raw = archive.getvalue()
        checksum = hashlib.sha256(raw).hexdigest()
        version = "20270102-123456"

        def download(cmd, check):
            Path(cmd[cmd.index("-o") + 1]).write_bytes(raw)

        with patch.object(
            job,
            "fetch",
            side_effect=[
                version,
                checksum + " *release-group.tar.xz",
                version,
                "20270109-123456",
                "0" * 64 + " *release-group.tar.xz",
            ],
        ), patch.object(job.subprocess, "run", side_effect=download) as curl:
            job.refresh_mb(self.cat)
            job.refresh_mb(self.cat)
            self.assertEqual(curl.call_count, 1)
            with self.assertRaisesRegex(ValueError, "checksum"):
                job.refresh_mb(self.cat)
        self.assertEqual((self.root / "mb_version").read_text(), version)
        self.assertEqual(pd.read_csv(self.root / "mb_matches.csv").score.iloc[0], 4.2)

    def test_chart_failure_preserves_year_and_retries(self):
        today = date(2026, 12, 28)
        path = self.root / "bea.json"
        path.write_text(json.dumps({"years": {"2026": [self.row]}, "updated": {}}))
        with patch.object(
            job, "chart", side_effect=[ValueError("partial"), [], [self.row]]
        ) as chart:
            with self.assertRaises(RuntimeError):
                job.refresh_bea(self.cat, today)
            self.assertEqual(json.loads(path.read_text())["years"]["2026"], [self.row])
            job.refresh_bea(self.cat, today)
            job.refresh_bea(self.cat, today)
            self.assertEqual(chart.call_count, 3)

    def test_stop_below_floor_and_reject_duplicate_pages(self):
        page = [dict(self.row, id=str(i), votes=20) for i in range(10)]
        with patch.object(job.time, "sleep"), patch.object(
            job,
            "read_page",
            side_effect=[
                page,
                [dict(self.row, id="11", votes=19)],
                page,
                page,
                [dict(self.row, votes=19)],
            ],
        ):
            self.assertEqual(len(job.chart(2026)), 11)
            with self.assertRaises(ValueError):
                job.chart(2026)

    def test_missing_source_does_not_prevent_rebuild(self):
        with patch.object(
            job, "refresh_mb", autospec=True, side_effect=OSError("offline")
        ), patch.object(job, "refresh_bea") as bea, patch.object(
            job.blend, "main"
        ) as rebuild:
            self.assertEqual(job.main(), 1)
            bea.assert_called_once()
            rebuild.assert_called_once()


if __name__ == "__main__":
    unittest.main()
