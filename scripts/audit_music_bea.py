"""Sample Best Ever Albums year charts for a private coverage audit."""

import html
import json
from pathlib import Path
import re
import subprocess
import time

OUT = Path(__file__).resolve().parents[1] / "data/blended/music_audit/bea"


def read_page(year, page):
    url = (
        f"https://www.besteveralbums.com/yearstats.php?y={year}"
        f"&orderby=InfoNumRatings&sortdir=DESC&page={page}"
    )
    raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", url]).decode()
    if f"Page {page} of " not in raw:
        raise ValueError("Unexpected pagination")
    rows = []
    for block in raw.split("<!-- Start of rank container -->")[1:]:
        names = re.findall('class="nav2emph bigger"[^>]*>([^<]*)', block)
        stats = re.search(r'a=(\d+)#ratings"[^>]*>(\d+) \(([\d,]+) vote', block)
        if len(names) < 2 or not stats:
            continue
        key, score, count = stats.groups()
        rows.append(
            dict(
                year=year,
                page=page,
                id=key,
                title=html.unescape(names[0]),
                artist=html.unescape(names[1]),
                score=int(score),
                votes=int(count.replace(",", "")),
            )
        )
    if not rows:
        raise ValueError("No ratings parsed")
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    years = [2026, 2025, 2024, 2019, 2014, 2009, 2004]
    sample = [1, 40, 15, 75, 5, 25, 55, 95, 10, 30]
    plan = [(y, p) for p in sample for y in years]
    plan += [
        (y, p)
        for p in range(2, 21)
        for y in (2026, 2025)
        if p not in sample and (y == 2025 or p < 15)
    ]
    for year, page in plan:
        dest = OUT / f"{year}-{page}.json"
        if dest.exists():
            continue
        try:
            rows = read_page(year, page)
            dest.write_text(json.dumps(rows))
            print(year, page, len(rows), rows[-1]["votes"], flush=True)
        except (ValueError, subprocess.CalledProcessError) as error:
            print(year, page, error, flush=True)
            if "status 22" in str(error):
                raise
        time.sleep(5.1)
