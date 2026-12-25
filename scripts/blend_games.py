"""
Blended games ranking: adjusted critic score + players, 50/50.

Players are the average of Metacritic's user score and Steam's share of
positive reviews (scripts/fetch_steam_reviews.py). The adjusted critic scores
are read, never changed. Writes data/blended/ (gitignored), which only the
local dev server shows.

    python scripts/fetch_steam_reviews.py        # Steam totals, first time or --max-age 30
    python scripts/blend_games.py --refresh      # current Metacritic user scores, then rank
    python scripts/blend_games.py                # rank with the saved ones

How the player half is made (checks run 2026-12-25 on ~6,150 games with both):
- Critics, Metacritic users and Steam correlate about equally with each other
  (0.53-0.57), so the two player sources count equally.
- User scores get review-bombed and come without counts. One may not stray more
  than USER_LIMIT typical deviations from what the critic score predicts.
- Steam is ignored for console games before STEAM_CONSOLE_FROM: its page is
  usually a later port, and it hardly agrees with critics (r 0.12-0.37).
- A missing source is filled with its best guess from the critic score and the
  other source, so games off Steam aren't favored or punished for having one.
- No popularity adjustment: much-reviewed games do a little better on Steam, but
  nothing here shows whether that is bias.
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended')
USERS = os.path.join(OUT, 'games_user_scores.csv')
CRITIC_WEIGHT = 0.5
USER_LIMIT = 2
STEAM_MIN_REVIEWS = 50
STEAM_CONSOLE_FROM = 2008
STEAM_PRIOR_REVIEWS = 20   # reviews at the average rating added to each game


def refresh_users():
    from scrape_category import walk_listing_full
    rows = [(e['slug'], e['user_score']) for e in walk_listing_full('games', 0.3)]
    df = pd.DataFrame(rows, columns=['slug', 'user_score']).drop_duplicates('slug')
    if len(df) < 10000:
        raise RuntimeError(f'Listing looks incomplete ({len(df)} games); keeping the saved user scores')
    df.to_csv(USERS, index=False)
    print(f'Refreshed user scores for {len(df):,} games')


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
    d = load()
    d = d[d.user_score.notna() | d.steam_reviews.notna()].reset_index(drop=True)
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
    # Same average and spread as critics give the games that are on Steam
    on_steam = critic[odds.notna()]
    steam = (odds - odds.mean()) / odds.std() * on_steam.std() + on_steam.mean()

    both = user.notna() & steam.notna()
    print(f'{len(d):,} games: {both.sum():,} with both player sources, '
          f'{(steam.isna()).sum():,} users only, {user.isna().sum():,} Steam only')
    print(f'r critic/user {critic.corr(user):.3f}, critic/Steam {critic.corr(steam):.3f}, '
          f'user/Steam {user.corr(steam):.3f}; {(d.user_limited != 0).sum():,} user scores limited')
    guess_steam = predict(steam, critic, user)
    guess_user = predict(user, critic, steam)
    players = (user.fillna(guess_user) + steam.fillna(guess_steam)) / 2

    d['players'] = d.adjusted_score.mean() + zscore(players) * d.adjusted_score.std()
    d['blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * d.players
    d['gap'] = (d.players.rank(pct=True) - d.adjusted_score.rank(pct=True)) * 100
    d['critic_rank'] = d.adjusted_score.rank(ascending=False, method='min').astype(int)
    d = d.sort_values(['blended', 'adjusted_score'], ascending=False)
    d['blended_rank'] = range(1, len(d) + 1)
    d.to_csv(os.path.join(OUT, 'games_blended.csv'), index=False)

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
        'gap': round(r.gap), 'blended_rank': r.blended_rank, 'critic_rank': r.critic_rank,
    } for r in d.itertuples()]
    steam_date = datetime.fromtimestamp(os.path.getmtime(os.path.join(OUT, 'steam', 'reviews.csv')))
    with open(os.path.join(OUT, 'games_blended.json'), 'w') as f:
        json.dump({'updated': datetime.now().isoformat(), 'steam_downloaded': steam_date.isoformat(),
                   'items': items}, f, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main()
