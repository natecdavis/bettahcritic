"""Refresh private music sources after publication. Reuse the audit as a cold start."""

from datetime import date
import fcntl
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

import pandas as pd

import audit_music as audit
from audit_music_bea import read_page
import blend_music as blend

LIVE = Path(blend.LIVE)
BASE = "https://data.metabrainz.org/pub/musicbrainz/data/json-dumps"
INITIAL = "20261226-001001"


def fetch(url):
    return subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "30", url], text=True
    ).strip()


def checked_matches(cat, rows, name, minimum, maximum):
    matched = audit.match(cat, rows)
    eligible = matched[matched.votes >= minimum]
    previous = LIVE / f"{name}_matches.csv"
    if not previous.exists():
        previous = audit.OUT / previous.name
    old = pd.read_csv(previous, usecols=["votes"])
    if (
        len(eligible) < 0.9 * (old.votes >= minimum).sum()
        or not eligible.score.between(0, maximum).all()
    ):
        raise ValueError(
            f"Suspicious {name} coverage or scores, keeping previous matches"
        )
    print(f"{name}: {len(eligible)} eligible matches")
    return matched[["slug", "id", "score", "votes"]]


def refresh_mb(cat):
    version = fetch(f"{BASE}/LATEST")
    if not re.fullmatch(r"\d{8}-\d{6}", version):
        raise ValueError("Invalid MusicBrainz version")
    marker = LIVE / "mb_version"
    current = marker.read_text().strip() if marker.exists() else INITIAL
    if version < current:
        raise ValueError("MusicBrainz version went backwards")
    with tempfile.TemporaryDirectory(dir=LIVE) as tmp:
        folder = Path(tmp)
        cache = LIVE / "mb_candidates.csv"
        source = (
            cache if cache.exists() or current != INITIAL else audit.OUT / cache.name
        )
        download = version != current or not source.exists()
        if not download:
            rows = pd.read_csv(source, keep_default_na=False, na_values={"score": [""]})
            print(f"MusicBrainz {version} already cached")
        else:
            sums = fetch(f"{BASE}/{version}/SHA256SUMS")
            checksum = re.search(
                r"^([a-f0-9]{64})\s+\*?release-group\.tar\.xz$", sums, re.M
            )
            if not checksum:
                raise ValueError("No release-group checksum")
            archive = folder / "release-group.tar.xz"
            print(f"Downloading MusicBrainz {version}", flush=True)
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "3600",
                    "-o",
                    str(archive),
                    f"{BASE}/{version}/{archive.name}",
                ],
                check=True,
            )
            rows = audit.musicbrainz(cat, archive, checksum[1])
            rows.to_csv(folder / cache.name, index=False)
        matches = checked_matches(cat, rows, "mb", blend.MB_MIN, 5)
        matches.to_csv(folder / "mb_matches.csv", index=False)
        if download:
            (folder / cache.name).replace(cache)
        (folder / "mb_matches.csv").replace(LIVE / "mb_matches.csv")
        (folder / marker.name).write_text(version)
        (folder / marker.name).replace(marker)


def chart(year):
    rows = []
    for page in range(1, 101):
        try:
            batch = read_page(year, page)
        finally:
            time.sleep(5.1)  # Best Ever Albums crawl delay, including between years
        rows.extend(batch)
        if batch[-1]["votes"] < blend.BEA_MIN:
            break
        if len(batch) != 10:
            raise ValueError(f"Incomplete chart page {year}/{page}")
    if len({r["id"] for r in rows}) != len(rows) or any(
        x["votes"] < y["votes"] for x, y in zip(rows, rows[1:])
    ):
        raise ValueError(f"Unstable chart pagination for {year}")
    return rows


def refresh_bea(cat, today):
    cache = LIVE / "bea.json"
    if cache.exists():
        state = json.loads(cache.read_text())
    else:
        state = {"years": {}, "updated": {}}
        for file in sorted((audit.OUT / "bea").glob("*.json")):
            state["years"].setdefault(file.stem.split("-")[0], []).extend(
                json.loads(file.read_text())
            )
    updated = state["updated"]
    recent = [today.year, today.year - 1]
    older = sorted({int(y) for y in cat.year if y < today.year - 1}, reverse=True)
    # Rotate even if a particular archive year repeatedly fails.
    attempted = state.setdefault("attempted", dict(updated))
    if older and not any(updated.get(str(y)) == today.isoformat() for y in older):
        recent.append(min(older, key=lambda y: attempted.get(str(y), "")))
    failed = []
    for year in recent:
        key = str(year)
        if updated.get(key) == today.isoformat():
            continue
        attempted[key] = today.isoformat()
        try:
            rows = chart(year)
            old = state["years"].get(key, [])
            if sum(r["votes"] >= blend.BEA_MIN for r in rows) < 0.9 * sum(
                r["votes"] >= blend.BEA_MIN for r in old
            ):
                raise ValueError("Incomplete year")
            state["years"][key] = rows
            updated[key] = today.isoformat()
            print(f"BEA {year}: {len(rows)} ratings", flush=True)
        except (ValueError, subprocess.CalledProcessError) as exc:
            failed.append(year)
            print(f"WARNING: BEA {year}: {exc}")
            if isinstance(exc, subprocess.CalledProcessError):
                break
    rows = pd.DataFrame([r for group in state["years"].values() for r in group])
    matches = checked_matches(cat, rows, "bea", blend.BEA_MIN, 100)
    with tempfile.TemporaryDirectory(dir=LIVE) as tmp:
        folder = Path(tmp)
        (folder / cache.name).write_text(json.dumps(state))
        matches.to_csv(folder / "bea_matches.csv", index=False)
        (folder / "bea_matches.csv").replace(LIVE / "bea_matches.csv")
        (folder / cache.name).replace(cache)
    if failed:
        raise RuntimeError(f"Using cached charts for {failed}")


def main():
    LIVE.mkdir(parents=True, exist_ok=True)
    with (LIVE / "refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cat = pd.DataFrame(
            json.loads((audit.ROOT / "public/data/music_all.json").read_text())["items"]
        )
        cat["k"], cat["a"] = cat.title.map(audit.key), cat.subtitle.fillna("").map(
            audit.key
        )
        failed = False
        for refresh, args in [(refresh_mb, (cat,)), (refresh_bea, (cat, date.today()))]:
            try:
                refresh(*args)
            except Exception as exc:
                print(
                    f"WARNING: {refresh.__name__}: {exc}. Using saved ratings.",
                    flush=True,
                )
                failed = True
        blend.main()
        return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
