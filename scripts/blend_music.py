"""
Blended album ranking: adjusted critic score + listener scores, 50/50.

    python scripts/blend_music.py

PERSONAL USE ONLY: everything stays in data/blended/ (gitignored) and only the
local dev server shows it. The adjusted critic scores are read, never changed.

The original listeners come from two Kaggle snapshots, saved in data/blended/music_sources/:
- aoty_2025/aoty_merged.csv: Album of the Year user scores to 13 April 2025, only
  for albums with roughly 50-150+ ratings (about half of ours since late 2020).
  https://www.kaggle.com/datasets/matteodelseppia/album-of-the-year-best-albums-1965-2025
- aoty_mc_2020/album_ratings.csv: Album of the Year and Metacritic user scores to
  October 2020. Its AOTY score is used where the newer file lacks the album.
  https://www.kaggle.com/datasets/kauvinlucas/30000-albums-aggregated-review-ratings
The two agree on AOTY scores (r = 0.96 at 20+ ratings).
Best Ever Albums and MusicBrainz come from the daily private refresh, falling back to the
original audit matches. Run refresh_music.py to update both sources and rebuild.
Use only unique, qualifying matches. The December 2026 audit found residual
agreement with AOTY of 0.59 for BEA and 0.39 for MusicBrainz. BEA already
includes ten prior votes. MusicBrainz is calibrated separately at 5-9 and 10+.

How the listener half is made (checks run 2026-12-25):
- With plenty of ratings, both audiences track critics (r = 0.72 AOTY, 0.52
  Metacritic) and agree with each other where they differ from critics (0.63),
  so they count equally.
- Agreement drops with few ratings, faster for Metacritic users, so thin scores
  count for less. The discounted or missing part is filled with a best guess
  from the critic score and the other audience.
- Metacritic user scores far from what critics predict (fan or protest
  campaigns) are limited, as for games.
- No popularity adjustment: AOTY shows no such effect, Metacritic users a small one.
"""

import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

from blend_games import CRITIC_WEIGHT, OUT, ROOT, USER_LIMIT, fill, predict, zscore
from blend_imdb import norm

SOURCE = os.path.join(OUT, 'music_sources', 'aoty_mc_2020', 'album_ratings.csv')
NEWER = os.path.join(OUT, 'music_sources', 'aoty_2025', 'aoty_merged.csv')
NEWER_DATE = '2025-04-13'
BEA_MIN, MB_MIN = 20, 5
AUDIT = os.path.join(OUT, 'music_audit')
LIVE = os.path.join(OUT, 'music_live')
# Ratings at which each audience counts for half its share
AOTY_HALF, USER_HALF = 6, 20
# An album needs one of these
AOTY_MIN, USER_MIN = 5, 15
SOLID = 20  # enough ratings to set the scale and help predict the other audience


def title_key(title):
    t = re.sub(r'\s*[\[(](?:EP|LP|Reissue|Deluxe.*?|.*?Edition|OST|Soundtrack|Remaster.*?)[\])]', '', str(title), flags=re.I)
    return re.sub(r' (ep|lp|deluxe edition|reissue|remastered|soundtrack|original soundtrack|ost)$', '', norm(t))


def artist_words(artist):
    a = re.sub(r'\s*\[.*?\]', '', str(artist)).replace('!!!', 'chkchkchk')
    return frozenset(norm(a).split()) - {'the', 'and', 'feat', 'with', 'featuring'}


def load_newer(d):
    """AOTY user score and rating count from the 2025 snapshot, indexed by slug."""
    s = pd.read_csv(NEWER)
    s = s[s.rating_type == 'Users'].rename(columns={'rating': 'aoty', 'num_ratings': 'aoty_n', 'year': 'source_year'})
    s = s.drop_duplicates('link').reset_index(drop=True)
    s['row'], s['k'], s['who_s'] = s.index, s.title.map(title_key), s.artist.map(artist_words)
    j = d.loc[d.release_date <= NEWER_DATE, ['slug', 'year']].assign(
        k=d.title.map(title_key), who=d.subtitle.map(artist_words))
    j = j[j.k != ''].merge(s[['row', 'k', 'who_s', 'source_year', 'aoty', 'aoty_n']], on='k')
    j['same'] = j.who == j.who_s
    subset = pd.Series([bool(a and b) and (a <= b or b <= a) for a, b in zip(j.who, j.who_s)], index=j.index)
    j['off'] = (j.year - j.source_year).abs()
    j = j[(j.same & (j.off <= 2)) | (subset & (j.off <= 1))]
    j = j.sort_values(['same', 'off', 'aoty_n', 'slug'], ascending=[False, True, False, True], kind='stable')
    return j.drop_duplicates('slug').drop_duplicates('row').set_index('slug')[['aoty', 'aoty_n']]


def load_legacy():
    with open(os.path.join(ROOT, 'public/data/music_all.json')) as f:
        d = pd.DataFrame(json.load(f)['items'])
    s = pd.read_csv(SOURCE).rename(columns={
        'Artist': 'artist', 'Title': 'source_title', 'Release Year': 'source_year', 'Metacritic Critic Score': 'metascore',
        'Metacritic User Score': 'user_score', 'Metacritic User Reviews': 'user_n',
        'AOTY User Score': 'aoty', 'AOTY User Reviews': 'aoty_n'})
    numbers = ['source_year', 'metascore', 'user_score', 'user_n', 'aoty', 'aoty_n']
    s[numbers] = s[numbers].apply(pd.to_numeric, errors='coerce')
    s['row'] = range(len(s))
    s['k'], s['who_s'] = s.source_title.map(title_key), s.artist.map(artist_words)

    j = d[['slug', 'year', 'raw_score']].assign(k=d.title.map(title_key), who=d.subtitle.map(artist_words))
    j = j[j.k != ''].merge(s[['row', 'k', 'who_s', *numbers]], on='k')
    j['same'] = j.who == j.who_s
    subset = pd.Series([bool(a and b) and (a <= b or b <= a) for a, b in zip(j.who, j.who_s)], index=j.index)
    off = (j.year - j.source_year).abs()
    j = j[(j.same & (off <= 2)) | (subset & (off <= 1))]
    j['score_off'] = (j.metascore - j.raw_score).abs()
    j = j[~(j.score_off > 8)]  # a different edition
    j = j.sort_values(['same', 'score_off', 'slug'], ascending=[False, True, True], kind='stable')
    j = j.drop_duplicates('slug').drop_duplicates('row')
    print(f'Matched {len(j):,} of {len(d):,} albums ({(d.year <= 2020).sum():,} of them from 2020 or earlier)')
    d = d.merge(j[['slug', 'user_score', 'user_n', 'aoty', 'aoty_n']], on='slug', how='left')
    new = load_newer(d)
    print(f'Newer AOTY scores for {len(new):,} albums, {(~new.index.isin(d.slug[d.aoty.notna()])).sum():,} of them without an older one')
    for c in ('aoty', 'aoty_n'):
        d[c] = d.slug.map(new[c]).fillna(d[c])
    d.loc[d.user_score.isna(), 'user_n'] = np.nan
    return d


def legacy_eligible(d):
    return (d.aoty_n >= AOTY_MIN) | (d.user_n >= USER_MIN)


def add_audience(d, name, minimum, maximum):
    path = os.path.join(LIVE, f'{name}_matches.csv')
    source = pd.read_csv(path if os.path.exists(path) else os.path.join(AUDIT, f'{name}_matches.csv'),
                         usecols=['slug', 'score', 'votes', 'id'], dtype={'id': str})
    source = source[source.votes >= minimum].set_index('slug')
    if (source.empty or not source.index.is_unique or not source.id.is_unique or source.id.isna().any()
            or not source.score.between(0, maximum).all()):
        raise ValueError(f'Invalid {name} matches')
    for suffix, field in [('', 'score'), ('_n', 'votes'), ('_id', 'id')]:
        d[name + suffix] = d.slug.map(source[field])


def calibrated_listener(score, critic, legacy, reference):
    """Estimate the established listener scale, conditional on the critic score.

    Fit on albums with strong existing evidence. The slope limits the influence
    of weak sources even when they are the only audience available.
    """
    overlap = reference & score.notna()
    if overlap.sum() < 30 or score[overlap].std() == 0:
        raise ValueError('Too few distinct ratings to calibrate listener scores')
    estimate = predict(legacy.where(overlap), critic, score)
    if not np.isfinite(estimate[score.notna()]).all():
        raise ValueError('Invalid listener calibration')
    return estimate


def main():
    d = load_legacy()
    catalog_size = len(d)
    add_audience(d, 'bea', BEA_MIN, 100)
    add_audience(d, 'mb', MB_MIN, 5)
    d = d[legacy_eligible(d) | d.bea.notna() | d.mb.notna()].reset_index(drop=True)
    original = legacy_eligible(d)
    critic = zscore(d.adjusted_score)
    aoty_ok, user_ok = d.aoty_n >= SOLID, d.user_n >= SOLID

    def on_critic_scale(x, ref):
        """Same average and spread as critics give the albums this audience covers."""
        return (x - x[ref].mean()) / x[ref].std() * critic[ref].std() + critic[ref].mean()

    aoty = on_critic_scale(d.aoty, aoty_ok)
    user = on_critic_scale(d.user_score, user_ok)
    expected = predict(user.where(user_ok), critic)
    limit = USER_LIMIT * (user - expected)[user_ok].std()
    clipped = user.clip(expected - limit, expected + limit)
    d['user_limited'] = np.sign(clipped - user).fillna(0).astype(int)
    user = clipped

    print(f'{len(d):,} albums ranked: {(d.aoty.notna() & d.user_score.notna()).sum():,} with both original audiences; '
          f'{(d.user_limited != 0).sum():,} user scores limited')
    print(f'r with critics ({SOLID}+ ratings): AOTY {critic[aoty_ok].corr(aoty[aoty_ok]):.3f}, '
          f'Metacritic users {critic[user_ok].corr(user[user_ok]):.3f}')

    legacy = (fill(aoty, [critic, user.where(user_ok)], (d.aoty_n / (d.aoty_n + AOTY_HALF)).fillna(0))
                      + fill(user, [critic, aoty.where(aoty_ok)], (d.user_n / (d.user_n + USER_HALF)).fillna(0))) / 2
    # Each strong legacy audience has one unit of weight. Their original
    # imputation handles thin evidence. Do not count imputed sources as votes.
    reference = aoty_ok | user_ok
    legacy_weight = (d.aoty_n.fillna(0).div(SOLID).clip(upper=1)
                     + d.user_n.fillna(0).div(SOLID).clip(upper=1)).where(original, 0)
    total = legacy * legacy_weight
    weight = legacy_weight.copy()
    for score, strength in [(d.bea, 1.0), (d.mb.where(d.mb_n < 10), 0.38 / 0.59),
                            (d.mb.where(d.mb_n >= 10), 0.43 / 0.59)]:
        estimate = calibrated_listener(score, critic, legacy, reference)
        total += estimate.fillna(0) * strength
        weight += score.notna() * strength
    d['listeners'] = total / weight
    if not np.isfinite(d.listeners).all():
        raise ValueError('Missing listener estimates')
    print(f'{d.bea.count()} BEA, {d.mb.count()} MusicBrainz, {(~original).sum()} newly eligible')
    listeners = d.adjusted_score.mean() + zscore(d.listeners) * d.adjusted_score.std()
    d['blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * listeners
    d['gap'] = (listeners.round(6).rank(pct=True) - d.adjusted_score.rank(pct=True)) * 100
    d['critic_rank'] = d.adjusted_score.rank(ascending=False, method='min').astype(int)
    d = d.sort_values(['blended', 'adjusted_score'], ascending=False).reset_index(drop=True)
    d['blended_rank'] = d.index + 1
    csv_path = os.path.join(OUT, 'music_blended.csv')
    json_path = os.path.join(OUT, 'music_blended.json')
    d.to_csv(csv_path + '.tmp', index=False)

    def val(x, f):
        return None if pd.isna(x) else f(x)

    items = [{
        'slug': r.slug, 'title': r.title, 'subtitle': r.subtitle, 'url': r.url, 'year': int(r.year),
        'genre': r.genre or 'Unknown', 'n_reviews': int(r.n_reviews),
        'blended_score': round(r.blended, 1), 'adjusted_score': r.adjusted_score,
        'aoty_score': val(r.aoty, int), 'aoty_ratings': val(r.aoty_n, int),
        'user_score': val(r.user_score, float), 'user_ratings': val(r.user_n, int), 'user_limited': r.user_limited,
        'bea_score': val(r.bea, int), 'bea_ratings': val(r.bea_n, int), 'bea_id': val(r.bea_id, str),
        'mb_score': val(r.mb, float), 'mb_ratings': val(r.mb_n, int), 'mb_id': val(r.mb_id, str),
        'gap': round(r.gap), 'blended_rank': r.blended_rank, 'critic_rank': r.critic_rank,
    } for r in d.itertuples()]
    with open(json_path + '.tmp', 'w') as f:
        json.dump({'updated': datetime.now().isoformat(), 'catalog_size': catalog_size,
                   'covers_through': pd.Timestamp(d.release_date.max()).strftime('%B %Y'), 'items': items},
                  f, separators=(',', ':'), allow_nan=False)
    os.replace(csv_path + '.tmp', csv_path)
    os.replace(json_path + '.tmp', json_path)


if __name__ == '__main__':
    main()
