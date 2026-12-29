"""
Steam review totals for the games in the Games section, for the blended ranking.

    python scripts/fetch_steam_reviews.py               # fetch games not fetched yet
    python scripts/fetch_steam_reviews.py --max-age 30  # also refetch totals older than 30 days

Games are matched to Steam through Wikidata, which records both sites' ids,
then by exact title and year for games without a Metacritic id there. Totals
come from Steam's public review endpoint (no key): all languages, all owners,
with the review bombs Steam has flagged left out, as on the store page.

Writes data/blended/steam/ (gitignored): links.csv and reviews.csv. Resumable.
"""

import argparse
import csv
import io
import os
import re
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended', 'steam')
LINKS = os.path.join(OUT, 'links.csv')
REVIEWS = os.path.join(OUT, 'reviews.csv')
API = 'https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/'
WIKIDATA = 'https://query.wikidata.org/sparql'
COLUMNS = ['appid', 'positive', 'negative', 'fetched_at']
WORKERS = 6
DELAY = 0.6   # per worker, between requests


def norm(title):
    t = unicodedata.normalize('NFKD', str(title))
    t = ''.join(c for c in t if not unicodedata.combining(c)).lower().replace('&', ' and ')
    t = re.sub(r"['’.™®]", '', t)
    return ' '.join(re.sub(r'[\W_]+', ' ', t).split())


def wikidata(query):
    r = requests.get(WIKIDATA, params={'query': query}, timeout=120,
                     headers={'Accept': 'text/csv', 'User-Agent': 'game-id-lookup/1.0'})
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text), dtype=str)


def build_links():
    games = pd.read_csv(os.path.join(ROOT, 'data/games/metacritic_data/items.csv'), low_memory=False)
    ids = wikidata('SELECT ?slug ?appid WHERE { ?i wdt:P12054 ?slug; wdt:P1733 ?appid }')
    ids['slug'] = ids.slug.str.split('/').str[-1]
    by_id = ids[ids.slug.isin(games.item_slug)].drop_duplicates()

    named = wikidata('''SELECT ?appid ?name (MIN(YEAR(?d)) AS ?year) WHERE {
        ?i wdt:P1733 ?appid; rdfs:label ?name; wdt:P577 ?d. FILTER(LANG(?name) = "en")
    } GROUP BY ?appid ?name''')
    named['k'] = named.name.map(norm)
    named['year'] = pd.to_numeric(named.year, errors='coerce')
    rest = games[~games.item_slug.isin(by_id.slug)].copy()
    rest['k'] = rest.title.str.replace(r'\s*\((?:19|20)\d\d\)$', '', regex=True).map(norm)
    # Same title within a year, and only one such game on each side
    j = rest.merge(named[['appid', 'k', 'year']], on='k', suffixes=('', '_wd'))
    j = j[(j.year - j.year_wd).abs() <= 1]
    j = j[~j.item_slug.duplicated(keep=False) & ~j.appid.duplicated(keep=False)
          & ~j.appid.isin(by_id.appid)]
    links = pd.concat([by_id.assign(how='id'),
                       j[['item_slug', 'appid']].rename(columns={'item_slug': 'slug'}).assign(how='title')])
    if links.empty or (os.path.exists(LINKS) and len(links) < .9 * len(pd.read_csv(LINKS))):
        raise ValueError('Steam link coverage dropped, retaining previous matches')
    links.to_csv(LINKS + '.part', index=False)
    os.replace(LINKS + '.part', LINKS)
    print(f'{links.slug.nunique():,} of {len(games):,} games linked to Steam '
          f'({by_id.slug.nunique():,} by id, {len(j):,} by title)', flush=True)
    return links


def fetch(appids, output=REVIEWS):
    lock, stop = threading.Lock(), threading.Event()
    new = not os.path.exists(output)
    done = 0
    failures = 0
    with open(output, 'a', newline='') as f, ThreadPoolExecutor(WORKERS) as ex:
        out = csv.writer(f)
        if new:
            out.writerow(COLUMNS)
        local = threading.local()

        def one(appid):
            nonlocal done, failures
            if not hasattr(local, 's'):
                local.s = requests.Session()
            for attempt in range(6):
                if stop.is_set():
                    return
                time.sleep(DELAY)
                try:
                    r = local.s.get(API, timeout=30, params={
                        'appid': appid, 'num_per_page': 1, 'purchase_type': 'all', 'languages[0]': 'all'})
                    if r.status_code in (403, 429):
                        print(f'Steam refused the request ({r.status_code}); stopping', flush=True)
                        stop.set()
                        return
                    if r.status_code >= 500:
                        time.sleep(30 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    q = (r.json().get('response') or r.json()).get('query_summary') or {}
                    if 'total_positive' not in q or 'total_negative' not in q:
                        if q.get('total_reviews') != 0:
                            print(f'No valid Steam totals for {appid}', flush=True)
                            return
                    break
                except (requests.RequestException, ValueError):
                    time.sleep(5 * (attempt + 1))
            else:
                with lock:
                    failures += 1
                    if failures >= WORKERS:
                        stop.set()
                print(f'gave up on app {appid}', flush=True)
                return
            with lock:
                out.writerow([appid, q.get('total_positive', 0), q.get('total_negative', 0),
                              datetime.now().isoformat(timespec='seconds')])
                done += 1
                if done % 100 == 0:
                    f.flush()
                    print(f'{done:,}/{len(appids):,}', flush=True)

        list(ex.map(one, appids))
    print(f'Fetched {done:,} of {len(appids):,}')
    return done == len(appids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--max-age', type=float, help='refetch totals older than this many days')
    ap.add_argument('--limit', type=int)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    links = build_links()
    have = set()
    if os.path.exists(REVIEWS):
        old = pd.read_csv(REVIEWS, dtype={'appid': str}).drop_duplicates('appid', keep='last')
        if args.max_age is not None:
            old = old[pd.to_datetime(old.fetched_at) > datetime.now() - timedelta(days=args.max_age)]
        have = set(old.appid)
    todo = pd.Series([a for a in links.appid.unique() if a not in have], dtype=str)
    todo = todo.sample(frac=1, random_state=1).tolist()[:args.limit]
    sys.exit(0 if fetch(todo) else 1)


if __name__ == '__main__':
    main()
