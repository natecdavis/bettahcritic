"""One private daily IMDb refresh, shared by the movie and TV ranking jobs."""

from datetime import date
import fcntl
from pathlib import Path
import subprocess
import sys

from blend_imdb import FILES, IMDB, download

CACHE = Path(IMDB)
SCRIPTS = Path(__file__).resolve().parent
TV_FILES = (*FILES, "title.episode")


def refresh(today):
    failed = False
    for name in TV_FILES:
        path = CACHE / f"{name}.tsv.gz"
        days = 1 if name == "title.ratings" else 7
        if (
            path.exists()
            and (today - date.fromtimestamp(path.stat().st_mtime)).days < days
        ):
            print(f"Using cached {name}")
            continue
        try:
            print(f"Updating {name}")
            download(name)
        except (OSError, ValueError, subprocess.CalledProcessError, EOFError) as exc:
            print(
                f"WARNING: {name} failed ({exc}). Keeping previous file if available."
            )
            failed = True

    # The Letterboxd job also rebuilds movies. Both jobs reuse the same files.
    for script, required in [
        ("refresh_letterboxd.py", FILES),
        ("blend_tv.py", TV_FILES),
    ]:
        missing = [n for n in required if not (CACHE / f"{n}.tsv.gz").is_file()]
        if missing:
            print(f"WARNING: skipping {script}, no cached copy of {missing}")
            failed = True
            continue
        if subprocess.run([sys.executable, "-u", str(SCRIPTS / script)]).returncode:
            print(f"WARNING: {script} returned an error")
            failed = True
    return int(failed)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with (CACHE / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(refresh(date.today()))
