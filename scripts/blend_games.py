"""
Blended games ranking: adjusted critic score + players, 50/50.

Players are the average of Metacritic's user score, Steam's share of positive
reviews (scripts/fetch_steam_reviews.py) and RAWG's user rating
(scripts/fetch_rawg_ratings.py). The adjusted critic scores are read, never
changed. Writes data/blended/ (gitignored), which only the local dev server
shows; RAWG's terms don't allow redistributing its data.

    python scripts/fetch_steam_reviews.py        # Steam totals, first time or --max-age 30
    python scripts/fetch_rawg_ratings.py         # RAWG ratings, first time or to update
    python scripts/blend_games.py --refresh      # current Metacritic user scores, then rank
    python scripts/blend_games.py                # rank with the saved ones

How the player half is made (checks run 2026-12-25):
- The sources agree with critics and each other to similar degrees (0.52-0.65
  on ~3,150 games with all of them), so the three player sources count equally.
- User scores get review-bombed and come without counts. One may not stray more
  than USER_LIMIT typical deviations from what the critic score predicts.
- Steam is ignored for console games before STEAM_CONSOLE_FROM: its page is
  usually a later port, and it hardly agrees with critics (r 0.12-0.37).
- RAWG covers every platform and gives counts. Games with few RAWG ratings
  agree less with everything else, so those count for less.
- A missing source, or the discounted part of a thin RAWG rating, is filled with
  its best guess from the critic score and the other sources, so games off Steam
  aren't favored or punished for having fewer.
- No popularity adjustment: much-rated games do a little better on Steam and RAWG, but
  nothing here shows whether that is bias.
"""

import argparse
import json
from pathlib import Path
import tempfile
import os
from datetime import datetime

import numpy as np
import pandas as pd

from fetch_steam_reviews import norm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended')
USERS = os.path.join(OUT, 'games_user_scores.csv')
CRITIC_WEIGHT = 0.5
USER_LIMIT = 2
STEAM_MIN_REVIEWS = 50
STEAM_CONSOLE_FROM = 2008
RAWG_MIN_RATINGS = 5
RAWG_SOLID = 20            # enough ratings to help predict the other sources
RAWG_HALF_WEIGHT = 8       # with this many ratings, RAWG counts for half its share
RAWG_OVERRIDES = os.path.join(ROOT, 'config', 'rawg_overrides.csv')
STEAM_PRIOR_REVIEWS = 20   # reviews at the average rating added to each game


def refresh_users():
    from scrape_category import walk_listing_full
    rows = [(e['slug'], e['user_score']) for e in walk_listing_full('games', 0.3)]
    df = pd.DataFrame(rows, columns=['slug', 'user_score']).drop_duplicates('slug')
    if len(df) < 10000:
        raise RuntimeError(f'Listing looks incomplete ({len(df)} games); keeping the saved user scores')
    if os.path.exists(USERS):
        old = pd.read_csv(USERS)
        if len(df) < len(old) * .9 or df.user_score.count() < old.user_score.count() * .9:
            raise RuntimeError('Metacritic coverage dropped more than 10%, keeping saved scores')
    df.to_csv(USERS + '.part', index=False)
    os.replace(USERS + '.part', USERS)
    print(f'Refreshed user scores for {len(df):,} games')


NUMERALS = {'ii': '2', 'iii': '3', 'iv': '4', 'v': '5', 'vi': '6', 'vii': '7', 'viii': '8', 'ix': '9', 'x': '10'}


def title_key(titles):
    words = titles.str.replace(r'\s*\((?:19|20)\d\d\)$', '', regex=True).map(norm).str.split()
    return words.map(lambda ws: ' '.join(NUMERALS.get(w, w) if i else w for i, w in enumerate(ws)))


def add_rawg(d):
    r = pd.read_csv(os.path.join(OUT, 'rawg', 'ratings.csv'))
    r = r[r.ratings_count >= RAWG_MIN_RATINGS].copy()
    r['k'], r['rawg_year'] = title_key(r['name']), pd.to_datetime(r.released, errors='coerce').dt.year
    counts = r[['n1', 'n3', 'n4', 'n5']].fillna(0)
    r['rawg_n'] = counts.sum(axis=1)
    r['rawg'] = (counts * [1, 3, 4, 5]).sum(axis=1) / r.rawg_n
    r = r[r.rawg_n >= RAWG_MIN_RATINGS]

    j = d[['slug', 'year', 'raw_score']].assign(k=title_key(d.title)).merge(r, on='k')
    j['off'] = (j.year - j.rawg_year).abs()
    near = j[j.off <= 1].sort_values('rawg_n', ascending=False).drop_duplicates('slug')
    # RAWG sometimes has a port's date. Accept another year only when the title
    # is unique on both sides and either the metascores agree or, with no
    # metascore to compare, the dates aren't far apart.
    far = j[~j.slug.isin(near.slug) & ~j.rawg_slug.isin(near.rawg_slug)]
    far = far[~far.slug.duplicated(keep=False) & ~far.rawg_slug.duplicated(keep=False)]
    same_score = (far.metacritic - far.raw_score).abs() <= 5
    far = far[same_score | (far.metacritic.isna() & (far.off <= 6))]
    links = pd.concat([near, far])[['slug', 'rawg_slug']]
    fixed = pd.read_csv(RAWG_OVERRIDES, comment='#')
    links = pd.concat([links[~links.slug.isin(fixed.slug)], fixed])
    print(f'RAWG matches: {len(near):,} by title and year, {len(far):,} by unique title, {len(fixed)} by hand')
    return d.merge(links.merge(r[['rawg_slug', 'rawg', 'rawg_n']], on='rawg_slug'), on='slug', how='left')


def fill(y, others, weight):
    """weight * y + (1 - weight) * the best guess of y from whichever others a game has."""
    X = pd.concat(others, axis=1, keys=range(len(others)))
    solid = y.where(weight >= 0.7)
    guess = pd.Series(np.nan, index=y.index)
    for has, rows in X.groupby([X[c].notna() for c in X]).groups.items():
        guess[rows] = predict(solid, *[X[c] for c, h in zip(X, has) if h])[rows]
    return y.fillna(0) * weight + guess * (1 - weight)


def zscore(s):
    return (s - s.mean()) / s.std()


def predict(y, *xs):
    """Least-squares prediction of y for every row, fitted where y is known."""
    X = np.column_stack([np.ones(len(y)), *xs])
    ok = y.notna().values & np.isfinite(X).all(axis=1)
    coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    return pd.Series(X @ coef, index=y.index)


def load():
    d = pd.read_csv(os.path.join(ROOT, 'data/games/adjusted_scores/adjusted_scores.csv')).rename(
        columns={'movie_slug': 'slug'})
    d = d.dropna(subset=['adjusted_score', 'raw_score', 'title']).drop_duplicates('slug')
    d['year'] = pd.to_datetime(d.release_date, errors='coerce').dt.year
    saved = pd.read_csv(os.path.join(ROOT, 'data/games/metacritic_data/items.csv'), low_memory=False)
    d['user_score'] = d.slug.map(saved.drop_duplicates('item_slug').set_index('item_slug').user_score)
    if os.path.exists(USERS):
        fresh = pd.read_csv(USERS).set_index('slug').user_score
        d['user_score'] = d.slug.map(fresh).fillna(d.user_score)
    d['user_score'] = pd.to_numeric(d.user_score, errors='coerce').where(lambda s: s > 0)

    links = pd.read_csv(os.path.join(OUT, 'steam', 'links.csv'), dtype=str)
    reviews = pd.read_csv(os.path.join(OUT, 'steam', 'reviews.csv'), dtype={'appid': str})
    s = links.merge(reviews.drop_duplicates('appid', keep='last'), on='appid')
    s['steam_reviews'] = s.positive + s.negative
    # A game with several Steam pages: use the most reviewed
    s = s.sort_values('steam_reviews', ascending=False).drop_duplicates('slug')
    d = d.merge(s[['slug', 'appid', 'positive', 'steam_reviews']], on='slug', how='left')
    use = (d.steam_reviews >= STEAM_MIN_REVIEWS) & (d.subtitle.eq('PC') | (d.year >= STEAM_CONSOLE_FROM))
    d.loc[~use, ['appid', 'positive', 'steam_reviews']] = np.nan
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--refresh', action='store_true', help='fetch current Metacritic user scores first')
    if ap.parse_args().refresh:
        refresh_users()
    d = add_rawg(load())
    d = d[d.user_score.notna() | d.steam_reviews.notna() | d.rawg.notna()].reset_index(drop=True)
    critic = zscore(d.adjusted_score)

    user = zscore(d.user_score)
    expected = predict(user, critic)
    limit = USER_LIMIT * (user - expected).std()
    limited = user.clip(expected - limit, expected + limit)
    d['user_limited'] = np.sign(limited - user).fillna(0).astype(int)
    user = limited

    # Log-odds, so 98% vs 95% positive counts for more than 53% vs 50%
    share = d.positive / d.steam_reviews
    typical = share.mean()
    pos = d.positive + STEAM_PRIOR_REVIEWS * typical
    odds = np.log(pos / (d.steam_reviews + STEAM_PRIOR_REVIEWS - pos))

    def on_critic_scale(x, ref):
        """Same average and spread as critics give the games this source covers."""
        return (x - x[ref].mean()) / x[ref].std() * critic[ref].std() + critic[ref].mean()

    solid = d.rawg_n >= RAWG_SOLID
    user = on_critic_scale(user, user.notna())
    steam = on_critic_scale(odds, odds.notna())
    rawg = on_critic_scale(d.rawg, solid)
    rawg_solid = rawg.where(solid)

    n = pd.concat([user, steam, rawg], axis=1).notna().sum(axis=1)
    print(f'{len(d):,} games: {(n == 3).sum():,} with three player sources, {(n == 2).sum():,} with two, '
          f'{(n == 1).sum():,} with one; {(d.user_limited != 0).sum():,} user scores limited')
    print(f'r with critics: users {critic.corr(user):.3f}, Steam {critic.corr(steam):.3f}, RAWG {critic.corr(rawg_solid):.3f}')
    players = (fill(user, [critic, steam, rawg_solid], user.notna().astype(float))
               + fill(steam, [critic, user, rawg_solid], steam.notna().astype(float))
               + fill(rawg, [critic, user, steam], (d.rawg_n / (d.rawg_n + RAWG_HALF_WEIGHT)).fillna(0))) / 3

    d['players'] = d.adjusted_score.mean() + zscore(players) * d.adjusted_score.std()
    d['blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * d.players
    d['gap'] = (d.players.rank(pct=True) - d.adjusted_score.rank(pct=True)) * 100
    d['critic_rank'] = d.adjusted_score.rank(ascending=False, method='min').astype(int)
    d = d.sort_values(['blended', 'adjusted_score'], ascending=False)
    d['blended_rank'] = range(1, len(d) + 1)

    def val(x, f=lambda v: v):
        return None if pd.isna(x) else f(x)

    items = [{
        'slug': r.slug, 'title': r.title, 'subtitle': val(r.subtitle), 'url': r.url, 'year': val(r.year, int),
        'genre': str(r.genre).split(',')[0].strip() if pd.notna(r.genre) else 'Unknown',
        'blended_score': round(r.blended, 1), 'adjusted_score': round(r.adjusted_score, 1),
        'players_score': round(r.players, 1), 'n_reviews': int(r.n_reviews),
        'user_score': val(r.user_score), 'user_limited': r.user_limited,
        'steam_id': val(r.appid), 'steam_pct': val(r.positive / r.steam_reviews * 100, round),
        'steam_reviews': val(r.steam_reviews, int),
        'rawg_rating': val(r.rawg, lambda v: round(v, 2)), 'rawg_ratings': val(r.rawg_n, int), 'rawg_slug': val(r.rawg_slug),
        'gap': round(r.gap), 'blended_rank': r.blended_rank, 'critic_rank': r.critic_rank,
    } for r in d.itertuples()]
    steam_date = datetime.fromtimestamp(os.path.getmtime(os.path.join(OUT, 'steam', 'reviews.csv')))
    rawg_date = datetime.fromtimestamp(os.path.getmtime(os.path.join(OUT, 'rawg', 'ratings.csv')))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        csv_file = Path(tmp) / 'games_blended.csv'
        json_file = Path(tmp) / 'games_blended.json'
        d.to_csv(csv_file, index=False)
        with json_file.open('w') as f:
            json.dump({'updated': datetime.now().isoformat(), 'steam_downloaded': steam_date.isoformat(),
                       'rawg_downloaded': rawg_date.isoformat(),
                       'items': items}, f, separators=(',', ':'), allow_nan=False)
        csv_file.replace(Path(OUT) / csv_file.name)
        json_file.replace(Path(OUT) / json_file.name)


if __name__ == '__main__':
    main()
