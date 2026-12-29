"""
Blended book ranking: adjusted critic score + reader ratings, 50/50.

    python scripts/fetch_hardcover_ratings.py   # Hardcover ratings, first time or to update
    python scripts/fetch_amazon_books.py        # Amazon ratings, once (fixed snapshot, streams 4.9 GB)
    python scripts/blend_books.py

PERSONAL USE ONLY: output goes to data/blended/ (gitignored) and only the local
dev server shows it. Hardcover allows public use of its average ratings with
credit, but the Amazon dataset states no license. The adjusted critic scores
are read, never changed.

Choices (checks run 2026-12-25):
- Hardcover and Amazon readers agree with each other (r = 0.74 on 3,370 books)
  far more than either does with critics (0.25 and 0.08), so the gap between
  readers and critics is taste, not noise. The two count equally.
- A book needs HARDCOVER_MIN or AMAZON_MIN ratings. Scores with few ratings count
  for less; that part, or a missing source, is filled with a best guess from the
  critic score and the other source.
- Readers rate nonfiction about 0.3 stars higher while critics don't, so each
  is compared with its own kind. Otherwise nonfiction would fill the top.
- No popularity adjustment: popular books rate a little higher, for untested
  reasons. Later books in a series probably rate too high, since readers who
  disliked the earlier ones stopped; nothing here corrects for that.
- Amazon data ends in September 2023, so newer books rely on Hardcover.
"""

import json
from pathlib import Path
import tempfile
import os
from datetime import datetime

import numpy as np
import pandas as pd

from blend_games import CRITIC_WEIGHT, OUT, ROOT, fill, zscore

HARDCOVER = os.path.join(OUT, 'hardcover', 'ratings.csv')
AMAZON = os.path.join(OUT, 'amazon', 'listings.csv')
HARDCOVER_MIN, AMAZON_MIN = 10, 50
# Ratings at which each source counts for half its share, from how much
# individual ratings vary (about 0.9 and 1.1 stars) compared with books (0.3)
HARDCOVER_HALF, AMAZON_HALF = 8, 13
# Books with this many ratings set the average and spread for their kind
HARDCOVER_SOLID, AMAZON_SOLID = 20, 100
NOT_THE_BOOK = (r'\b(?:summary|study guide|analysis|workbook|sparknotes|supersummary|companion to|conversation starters|'
                r'box(?:ed)? set|collection set|\d+ books?|trivia|instaread|review of|key takeaways)\b')


def load_amazon():
    """Most-rated Amazon listing per book, preferring one matched by ISBN."""
    a = pd.read_csv(AMAZON, dtype={'asin': str, 'isbn13': str})
    junk = a.title.fillna('').str.contains(NOT_THE_BOOK, case=False)
    a = a[a.how.eq('isbn') | ~junk]
    a = a.assign(slug=a.slugs.str.split('|')).explode('slug')
    a = a.sort_values(['how', 'rating_number', 'asin'], ascending=[True, False, True]).drop_duplicates('slug')
    a = a[a.rating_number >= AMAZON_MIN]
    return a[['slug', 'asin', 'rating', 'rating_number']].rename(columns={'rating': 'amazon', 'rating_number': 'amazon_n'})


def main():
    with open(os.path.join(ROOT, 'public/data/books_all.json')) as f:
        d = pd.DataFrame(json.load(f)['items'])
    h = pd.read_csv(HARDCOVER).rename(columns={'item_slug': 'slug', 'rating': 'hardcover', 'ratings_count': 'hardcover_n'})
    h = h[(h.hardcover_n >= HARDCOVER_MIN) & h.hardcover.notna()]
    d = d.merge(h[['slug', 'hc_slug', 'hardcover', 'hardcover_n']], on='slug', how='left').merge(load_amazon(), on='slug', how='left')
    d = d[d.hardcover.notna() | d.amazon.notna()].reset_index(drop=True)

    critic = zscore(d.adjusted_score)
    nonfiction = d.form.fillna('').str.startswith('Nonfiction')

    def within_kind(rating, solid):
        g = rating[solid].groupby(nonfiction[solid])
        return (rating - nonfiction.map(g.mean())) / nonfiction.map(g.std())

    hc_solid, am_solid = d.hardcover_n >= HARDCOVER_SOLID, d.amazon_n >= AMAZON_SOLID
    hc, am = within_kind(d.hardcover, hc_solid), within_kind(d.amazon, am_solid)
    combined = (fill(hc, [critic, am], (d.hardcover_n / (d.hardcover_n + HARDCOVER_HALF)).fillna(0))
                + fill(am, [critic, hc.where(hc_solid)], (d.amazon_n / (d.amazon_n + AMAZON_HALF)).fillna(0))) / 2
    readers = d.adjusted_score.mean() + zscore(combined) * d.adjusted_score.std()
    d['blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * readers
    d['gap'] = (readers.round(6).rank(pct=True) - d.adjusted_score.rank(pct=True)) * 100
    d['critic_rank'] = d.adjusted_score.rank(ascending=False, method='min').astype(int)
    d = d.sort_values(['blended', 'adjusted_score'], ascending=False).reset_index(drop=True)
    d['blended_rank'] = d.index + 1
    both = d[(d.hardcover_n >= HARDCOVER_SOLID) & (d.amazon_n >= AMAZON_SOLID)]
    r = np.corrcoef(both[['adjusted_score', 'hardcover', 'amazon']].T)
    print(f'Ranked {len(d):,} books: {(d.hardcover.notna() & d.amazon.notna()).sum():,} with both sources, '
          f'{d.hardcover.isna().sum():,} Amazon only, {d.amazon.isna().sum():,} Hardcover only')
    print(f'r on {len(both):,} well-rated books: critics/Hardcover {r[0, 1]:.2f}, critics/Amazon {r[0, 2]:.2f}, '
          f'Hardcover/Amazon {r[1, 2]:.2f}')

    def val(x, f=str):
        return None if pd.isna(x) else f(x)

    items = [{
        'slug': b.slug, 'title': b.title, 'subtitle': val(b.subtitle), 'url': b.url, 'form': val(b.form),
        'year': val(b.year, int), 'genre': val(b.genre) or 'Unknown', 'n_reviews': int(b.n_reviews),
        'blended_score': round(b.blended, 1), 'adjusted_score': b.adjusted_score,
        'hardcover_rating': val(b.hardcover, lambda v: round(v, 2)), 'hardcover_ratings': val(b.hardcover_n, int),
        'hc_slug': val(b.hc_slug),
        'amazon_rating': val(b.amazon, float), 'amazon_ratings': val(b.amazon_n, int), 'asin': val(b.asin),
        'gap': round(b.gap), 'blended_rank': b.blended_rank, 'critic_rank': b.critic_rank,
    } for b in d.itertuples()]
    fetched = datetime.fromtimestamp(os.path.getmtime(HARDCOVER))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        csv_file = Path(tmp) / 'books_blended.csv'
        json_file = Path(tmp) / 'books_blended.json'
        d.to_csv(csv_file, index=False)
        with json_file.open('w') as f:
            json.dump({'updated': datetime.now().isoformat(), 'hardcover_downloaded': fetched.isoformat(),
                       'hardcover_min': HARDCOVER_MIN, 'amazon_min': AMAZON_MIN, 'items': items}, f, separators=(',', ':'), allow_nan=False)
        csv_file.replace(Path(OUT) / csv_file.name)
        json_file.replace(Path(OUT) / json_file.name)


if __name__ == '__main__':
    main()
