"""
RAWG user ratings for the blended games ranking (all platforms, with counts).

    python scripts/fetch_rawg_ratings.py

Needs RAWG_API_KEY in .env (free key from https://rawg.io/apidocs). RAWG allows
personal use with a link back and no redistribution, so the output stays in
data/blended/rawg/ (gitignored). Walks each release period from the most-added
game down until ratings run out: a full run is several hundred of the 20,000
requests a month the free plan allows. Data courtesy of https://rawg.io.
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended', 'rawg')
PAGE = 40
MIN_RATINGS = 5       # stop a period once a whole page is below this
MAX_REQUESTS = 3000   # safety stop, far below the monthly allowance
WORKERS = 4


def api_key():
    with open(os.path.join(ROOT, '.env')) as f:
        for line in f:
            if line.startswith('RAWG_API_KEY='):
                return line.split('=', 1)[1].strip().strip('"\'')
    raise SystemExit('RAWG_API_KEY is missing from .env')


def periods():
    out = [('1970-01-01', '1994-12-31')]
    for y in range(1995, date.today().year + 1):
        out += [(f'{y}-01-01', f'{y}-06-30'), (f'{y}-07-01', f'{y}-12-31')]
    return out


def main():
    key, lock, used = api_key(), threading.Lock(), [0]
    os.makedirs(OUT, exist_ok=True)

    stop = threading.Event()

    def get(params):
        # Errors are reported without the URL, which contains the key
        for attempt in range(5):
            with lock:
                if stop.is_set():
                    raise SystemExit("RAWG stopped after refusal or rate limit")
                used[0] += 1
                if used[0] > MAX_REQUESTS:
                    raise SystemExit('Request limit for one run reached')
            try:
                r = requests.get('https://api.rawg.io/api/games', params={'key': key, **params}, timeout=40)
            except requests.RequestException:
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 404:   # past the last page
                return {'results': []}
            if r.status_code in (401, 403, 429):
                stop.set()
                raise SystemExit(f'RAWG refused the request ({r.status_code})')
            if r.status_code == 200:
                time.sleep(0.2)
                return r.json()
            time.sleep(5 * (attempt + 1))
        raise RuntimeError(f'RAWG kept failing for {params}')

    def walk(period):
        rows, page = [], 1
        while True:
            got = get({'dates': ','.join(period), 'ordering': '-added', 'page_size': PAGE, 'page': page})['results']
            rows += [{
                'rawg_slug': g['slug'], 'name': g['name'], 'released': g['released'],
                'rating': g['rating'], 'ratings_count': g['ratings_count'], 'metacritic': g['metacritic'],
                **{f"n{r['id']}": r['count'] for r in g.get('ratings') or []},
                'platforms': '|'.join(p['platform']['name'] for p in g.get('platforms') or []),
            } for g in got]
            if len(got) < PAGE or max(g['ratings_count'] for g in got) < MIN_RATINGS:
                return rows
            page += 1

    with ThreadPoolExecutor(WORKERS) as ex:
        rows = [r for chunk in ex.map(walk, periods()) for r in chunk]
    df = pd.DataFrame(rows).drop_duplicates('rawg_slug')
    df = df[df.ratings_count > 0]
    path = os.path.join(OUT, 'ratings.csv')
    if df.empty or not df.rating.between(0, 5).all():
        raise ValueError('Invalid RAWG ratings')
    if os.path.exists(path):
        old = pd.read_csv(path, usecols=['ratings_count'])
        if (df.ratings_count >= MIN_RATINGS).sum() < .9 * (old.ratings_count >= MIN_RATINGS).sum():
            raise ValueError('RAWG coverage dropped more than 10%, keeping saved ratings')
    df.to_csv(path + '.part', index=False)
    os.replace(path + '.part', path)
    print(f'{len(df):,} rated games ({(df.ratings_count >= 20).sum():,} with 20+), {used[0]:,} requests')


if __name__ == '__main__':
    main()
