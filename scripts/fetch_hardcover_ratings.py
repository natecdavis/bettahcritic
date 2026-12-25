"""
Hardcover reader ratings for the blended books ranking.

    python scripts/fetch_hardcover_ratings.py

Needs HARDCOVER_API_KEY in .env (free: hardcover.app account settings > Hardcover
API; read access to book data is enough). Looks books up by ISBN, then by exact
title and author, in about 200 of the 5,000 requests a day the free plan allows.
Hardcover allows using its average ratings with credit to Hardcover.
Writes data/blended/hardcover/ratings.csv (gitignored), unless far fewer books
come back than last time. scripts/refresh_hardcover.sh runs this monthly.
"""

import os
import time

import pandas as pd
import requests

from blend_imdb import norm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended', 'hardcover')
URL = 'https://api.hardcover.app/v1/graphql'
BATCH = 100
PAUSE = 1.1  # the plan allows 60 requests a minute
KEEP_SHARE = 0.9  # a bigger drop in well-rated books than this means a bad download
BOOK = 'id slug title release_year rating ratings_count users_count ratings_distribution'
BY_ISBN = 'query($v:[String!]){editions(where:{isbn_13:{_in:$v}},limit:1000){isbn_13 book{%s}}}' % BOOK
BY_TITLE = ('query($v:[String!]){books(where:{title:{_in:$v},ratings_count:{_gt:0}},order_by:{ratings_count:desc},limit:1000)'
            '{%s contributions{author{name}}}}' % BOOK)


def api_key():
    with open(os.path.join(ROOT, '.env')) as f:
        for line in f:
            if line.startswith('HARDCOVER_API_KEY='):
                key = line.split('=', 1)[1].strip().strip('"\'')
                return key[7:] if key.lower().startswith('bearer ') else key
    raise SystemExit('HARDCOVER_API_KEY is missing from .env')


def main():
    key = api_key()
    os.makedirs(OUT, exist_ok=True)

    def get(query, values, field):
        rows = []
        for i in range(0, len(values), BATCH):
            for attempt in range(5):
                time.sleep(PAUSE + 5 * attempt)
                try:
                    r = requests.post(URL, json={'query': query, 'variables': {'v': values[i:i + BATCH]}}, timeout=45,
                                      headers={'Authorization': f'Bearer {key}', 'User-Agent': 'personal book ratings script'})
                except requests.RequestException:
                    continue
                if r.status_code in (401, 403):
                    raise SystemExit(f'Hardcover refused the key or query ({r.status_code})')
                if r.status_code == 200 and r.json().get('data'):
                    rows += r.json()['data'][field]
                    break
            else:
                raise RuntimeError('Hardcover kept failing; nothing saved')
        return rows

    items = pd.read_csv(os.path.join(ROOT, 'data/books/metacritic_data/items.csv'), dtype={'isbn': str})
    items = items.drop_duplicates('item_slug')
    by_isbn = {e['isbn_13']: e['book'] for e in get(BY_ISBN, items.isbn.dropna().unique().tolist(), 'editions') if e['book']}
    found = {slug: (by_isbn[isbn], 'isbn') for slug, isbn in zip(items.item_slug, items.isbn) if isbn in by_isbn}

    # The rest by exact title (with and without the subtitle), checked against the author's last name
    rest = items[~items.item_slug.isin(found) & items.author.notna()]
    names = {r.item_slug: list(dict.fromkeys([r.title, r.title.split(':')[0].strip()])) for r in rest.itertuples()}
    books = {}
    for b in get(BY_TITLE, sorted({t for ts in names.values() for t in ts}), 'books'):
        books.setdefault(b['title'], []).append(b)
    for r in rest.itertuples():
        last = norm(str(r.author).split(',')[0]).split()[-1:]
        for title in names[r.item_slug]:
            match = [b for b in books.get(title, []) if last and any(
                c['author'] and last[0] in norm(c['author']['name']).split() for c in b['contributions'])]
            if match:
                found[r.item_slug] = (match[0], 'title')
                break

    rows = [{'item_slug': slug, 'how': how, 'hc_id': b['id'], 'hc_slug': b['slug'], 'hc_title': b['title'],
             'hc_year': b['release_year'], 'rating': b['rating'], 'ratings_count': b['ratings_count'] or 0,
             'users_count': b['users_count'], 'distribution': b['ratings_distribution']} for slug, (b, how) in found.items()]
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, 'ratings.csv')
    if os.path.exists(path):
        before, now = ((x.ratings_count >= 10).sum() for x in (pd.read_csv(path), df))
        if now < KEEP_SHARE * before:
            raise SystemExit(f'Only {now:,} books with 10+ ratings, down from {before:,}; kept the previous file')
    df.to_csv(path + '.part', index=False)
    os.replace(path + '.part', path)
    print(f'{len(df):,} of {len(items):,} books found ({(df.how == "title").sum():,} by title); '
          + ', '.join(f'{(df.ratings_count >= n).sum():,} with {n}+ ratings' for n in (1, 5, 10, 20, 50)))


if __name__ == '__main__':
    main()
