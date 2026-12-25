"""
Blended book ranking: adjusted critic score + Hardcover reader rating, 50/50.

    python scripts/fetch_hardcover_ratings.py   # reader ratings, first time or to update
    python scripts/blend_books.py

Kept local like the other blends: output goes to data/blended/ (gitignored) and
only the local dev server shows it. Hardcover does allow public use of its
average ratings with credit. The adjusted critic scores are read, never changed.

Choices (checks run 2026-12-25 on 16,510 matched books):
- Readers and critics agree much less than in other categories (r = 0.25), even
  with hundreds of ratings, so that is mostly taste, not noise.
- Books need MIN_RATINGS ratings. Averages are pulled toward the mean as if every
  book had PRIOR_RATINGS more average ratings, from the spread of individual
  ratings (0.88 stars) and of books (0.30).
- Readers rate nonfiction about 0.3 stars higher while critics don't, so each
  is compared with its own kind. Otherwise nonfiction (31% of books) would take
  83 of the top 100 places.
- No popularity adjustment: popular books rate a little higher, for untested
  reasons. Later books in a series probably rate too high, since readers who
  disliked the earlier ones stopped; nothing here corrects for that.
"""

import json
import os
from datetime import datetime

import pandas as pd

from blend_games import CRITIC_WEIGHT, OUT, ROOT, zscore

RATINGS = os.path.join(OUT, 'hardcover', 'ratings.csv')
MIN_RATINGS = 10
PRIOR_RATINGS = 8
SOLID = 20  # books with this many ratings set the average and spread for their kind


def main():
    with open(os.path.join(ROOT, 'public/data/books_all.json')) as f:
        d = pd.DataFrame(json.load(f)['items'])
    d = d.merge(pd.read_csv(RATINGS), left_on='slug', right_on='item_slug')
    d = d[(d.ratings_count >= MIN_RATINGS) & d.rating.notna()].reset_index(drop=True)

    nonfiction = d.form.fillna('').str.startswith('Nonfiction')
    solid = d[d.ratings_count >= SOLID].groupby(nonfiction).rating
    mean, spread = nonfiction.map(solid.mean()), nonfiction.map(solid.std())
    shrunk = (d.rating * d.ratings_count + mean * PRIOR_RATINGS) / (d.ratings_count + PRIOR_RATINGS)
    readers = d.adjusted_score.mean() + zscore((shrunk - mean) / spread) * d.adjusted_score.std()
    d['blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * readers
    d['gap'] = (readers.round(6).rank(pct=True) - d.adjusted_score.rank(pct=True)) * 100
    d['critic_rank'] = d.adjusted_score.rank(ascending=False, method='min').astype(int)
    d = d.sort_values(['blended', 'adjusted_score'], ascending=False).reset_index(drop=True)
    d['blended_rank'] = d.index + 1
    r = d.adjusted_score.corr(d.rating)
    print(f'Ranked {len(d):,} books with {MIN_RATINGS}+ ratings; critic/reader r = {r:.2f}')
    d.drop(columns='distribution').to_csv(os.path.join(OUT, 'books_blended.csv'), index=False)

    def val(x, f=str):
        return None if pd.isna(x) else f(x)

    items = [{
        'slug': b.slug, 'title': b.title, 'subtitle': val(b.subtitle), 'url': b.url, 'form': val(b.form),
        'year': val(b.year, int), 'genre': val(b.genre) or 'Unknown', 'n_reviews': int(b.n_reviews),
        'blended_score': round(b.blended, 1), 'adjusted_score': b.adjusted_score,
        'reader_rating': round(b.rating, 2), 'reader_ratings': int(b.ratings_count), 'hc_slug': b.hc_slug,
        'gap': round(b.gap), 'blended_rank': b.blended_rank, 'critic_rank': b.critic_rank,
    } for b in d.itertuples()]
    fetched = datetime.fromtimestamp(os.path.getmtime(RATINGS))
    with open(os.path.join(OUT, 'books_blended.json'), 'w') as f:
        json.dump({'updated': datetime.now().isoformat(), 'hardcover_downloaded': fetched.isoformat(),
                   'min_ratings': MIN_RATINGS, 'items': items}, f, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main()
