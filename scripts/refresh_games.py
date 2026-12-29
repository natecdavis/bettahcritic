"""Private games update. Refresh players independently, then rebuild from usable caches."""

from datetime import date, timedelta
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd

import blend_games as games
import fetch_steam_reviews as steam

OUT = Path(games.OUT)
SCRIPTS = Path(__file__).parent
RECENT_DAYS = 90


def due(path, today, days):
    return (
        not path.exists()
        or (today - date.fromtimestamp(path.stat().st_mtime)).days >= days
    )


def steam_due(links, reviews, catalog, today):
    cutoff = (today - timedelta(days=RECENT_DAYS)).isoformat()
    recent = set(catalog.loc[catalog.release_date.fillna("") >= cutoff, "item_slug"])
    daily = set(links.loc[links.slug.isin(recent), "appid"])
    last = reviews.drop_duplicates("appid", keep="last").set_index("appid").fetched_at
    return [
        app
        for app in links.appid.unique()
        if str(last.get(app, ""))[:10]
        <= (today - timedelta(days=1 if app in daily else 30)).isoformat()
    ]


def refresh_steam(today):
    Path(steam.OUT).mkdir(parents=True, exist_ok=True)
    links_path = Path(steam.LINKS)
    ok = True
    if due(links_path, today, 1):
        try:
            steam.build_links()
        except Exception as exc:
            print(f"WARNING: Steam link lookup failed ({exc}), using cached links")
            ok = False
    links = pd.read_csv(links_path, dtype=str)
    catalog = pd.read_csv(
        Path(games.ROOT) / "data/games/metacritic_data/items.csv",
        usecols=["item_slug", "release_date"],
    )
    path = Path(steam.REVIEWS)
    old = (
        pd.read_csv(path, dtype={"appid": str})
        if path.exists()
        else pd.DataFrame(columns=steam.COLUMNS)
    )
    todo = steam_due(links, old, catalog, today)
    print(f"Steam: {len(todo)} games due")
    if not todo:
        return ok
    with tempfile.TemporaryDirectory(dir=steam.OUT) as folder:
        batch = Path(folder) / "reviews.csv"
        complete = steam.fetch(todo, batch)
        new = pd.read_csv(batch, dtype={"appid": str})
        if new.empty:
            return False
        if (
            not new.appid.isin(todo).all()
            or not (new[["positive", "negative"]] >= 0).all().all()
        ):
            raise ValueError("Invalid Steam totals")
        combined = pd.concat([old, new]).drop_duplicates("appid", keep="last")
        combined.to_csv(batch, index=False)
        os.replace(batch, path)
    return complete and ok


def run(script):
    subprocess.run([sys.executable, "-u", str(SCRIPTS / script)], check=True)


def refresh(today):
    failed = False
    jobs = []
    if due(Path(games.USERS), today, 1):
        jobs.append(("Metacritic", games.refresh_users))
    jobs.append(("Steam", lambda: refresh_steam(today)))
    if due(OUT / "rawg/ratings.csv", today, 7):
        jobs.append(("RAWG", lambda: run("fetch_rawg_ratings.py")))
    jobs.append(("game ranking", lambda: run("blend_games.py")))
    for name, job in jobs:
        try:
            if job() is False:
                raise RuntimeError("partial refresh")
        except Exception as exc:
            print(
                f"WARNING: {name} failed ({exc}). Previous data retained where available."
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "games_refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(refresh(date.today()))
