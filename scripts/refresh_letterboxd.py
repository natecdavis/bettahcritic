"""Check the upstream film aggregates and rebuild the private movie ranking.

Only the film metadata table is needed. A new release may add titles without
updating older ratings. The file timestamp records publication, not vote dates.
"""

from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import blend_imdb as movies

REPO = "titouann/letterboxd-140M-movies-ratings-2026"
TABLE = "data/films.parquet"


def fetch_candidate(folder, cached):
    metadata = json.loads(
        subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "30",
                f"https://huggingface.co/api/datasets/{REPO}?blobs=true",
            ]
        )
    )
    revision = metadata["sha"]
    (entry,) = [r for r in metadata["siblings"] if r["rfilename"] == TABLE]
    digest = entry["lfs"]["sha256"]
    if not re.fullmatch("[0-9a-f]{40}", revision) or not re.fullmatch(
        "[0-9a-f]{64}", digest
    ):
        raise ValueError("Invalid Letterboxd dataset metadata")
    with cached.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() == digest:
            print("Letterboxd film table unchanged")
            return None
    published = datetime.fromisoformat(metadata["lastModified"].replace("Z", "+00:00"))
    if published.timestamp() < cached.stat().st_mtime:
        raise ValueError("Upstream release predates local snapshot")
    candidate = folder / "films.parquet"
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--max-time",
            "300",
            "--max-filesize",
            str(entry["size"]),
            "-o",
            str(candidate),
            f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{TABLE}",
        ],
        check=True,
    )
    with candidate.open("rb") as f:
        if (
            candidate.stat().st_size != entry["size"]
            or hashlib.file_digest(f, "sha256").hexdigest() != digest
        ):
            raise ValueError("Letterboxd checksum or size mismatch")
    return candidate, published


def refresh():
    live = Path(movies.LB_LIVE)
    live.parent.mkdir(parents=True, exist_ok=True)
    with (live.parent / "refresh.lock").open("a") as lock, tempfile.TemporaryDirectory(
        dir=live.parent
    ) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cached = movies.letterboxd_file()
        failed = False
        try:
            result = fetch_candidate(Path(tmp), cached)
            if result:
                candidate, published = result
                movies.validate_letterboxd(candidate, cached)
                os.utime(candidate, (published.timestamp(), published.timestamp()))
                candidate.replace(live)
                print(f"Installed Letterboxd dataset release {published.date()}")
        except Exception as exc:
            print(f"WARNING: Letterboxd refresh failed ({exc}). Using cached ratings.")
            failed = True
        # Recalculate even with unchanged ratings because the critic catalog changes.
        movies.fetch_files(movies.FILES, False)
        movies.build_movies()
        return int(failed)


if __name__ == "__main__":
    raise SystemExit(refresh())
