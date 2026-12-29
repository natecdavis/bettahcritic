"""Monthly Hardcover download and daily book blend. Amazon is a fixed snapshot."""

import argparse
from datetime import date
import fcntl
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/blended"


def run(script):
    return subprocess.run(
        [sys.executable, "-u", str(ROOT / "scripts" / script)]
    ).returncode


def refresh(today, force=False):
    ratings = OUT / "hardcover/ratings.csv"
    ranking = OUT / "books_blended.json"
    sources = [
        ratings,
        OUT / "amazon/listings.csv",
        ROOT / "public/data/books_all.json",
    ]
    failed = False
    if (
        force
        or not ratings.exists()
        or (today - date.fromtimestamp(ratings.stat().st_mtime)).days >= 30
    ):
        if run("fetch_hardcover_ratings.py"):
            print(
                "WARNING: Hardcover failed. Rebuilding with saved ratings if available."
            )
            failed = True
    # The existing 8 AM cron is a fallback if the 7 AM update was missed.
    if (
        force
        or not ranking.exists()
        or date.fromtimestamp(ranking.stat().st_mtime) < today
        or any(p.stat().st_mtime_ns > ranking.stat().st_mtime_ns for p in sources)
    ):
        if run("blend_books.py"):
            failed = True
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--now", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "books_refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raise SystemExit(refresh(date.today(), args.now))
