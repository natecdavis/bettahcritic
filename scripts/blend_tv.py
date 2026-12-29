"""
Blended TV show ranking: adjusted critic score + IMDb audience score, 50/50.

PERSONAL USE ONLY, like blend_imdb.py: everything stays in data/blended/
(gitignored) and only the local dev server shows it.

    python scripts/blend_tv.py             # reuse downloaded IMDb files
    python scripts/blend_tv.py --refresh   # download current ones first

Same method as movies. Ranks whole shows, not seasons (checked 2026-12-25):
critics agree with IMDb's rating of the show (r = 0.59) more than with a
season's average episode rating (0.44), because mostly fans rate episodes.
Metacritic's TV user score isn't used: it has no vote counts, and given the
IMDb rating it says nothing further about what critics thought.
"""

import argparse
import tempfile
from pathlib import Path
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from blend_imdb import FILES, IMDB, MIN_LEAD, MIN_VOTES, OUT, ROOT, awk_filter, blend, fetch_files, norm

# IMDb points per tenfold votes removed for popularity. TV's own effect is
# larger (0.48), but it hasn't been tested, and part of it may be good shows
# gaining viewers as they run, so use the amount tested on movies.
POPULARITY_POINTS = 0.21
OVERRIDES = os.path.join(ROOT, 'config', 'imdb_tv_overrides.csv')


def load_imdb():
    ratings = pd.read_csv(os.path.join(IMDB, 'title.ratings.tsv.gz'), sep='\t')
    rows = awk_filter('title.basics', '$2=="tvSeries"||$2=="tvMiniSeries"||$2=="tvEpisode"',
                      (1, 2, 3, 4, 6), ['tconst', 'type', 'primary', 'original', 'imdb_year'], tag='.tv', ids=ratings.tconst)
    rows['imdb_year'] = pd.to_numeric(rows.imdb_year)
    episode = rows.type.eq('tvEpisode')
    titles = rows[~episode].merge(ratings, on='tconst')

    # Years each season ran, from its episodes
    links = pd.read_csv(os.path.join(IMDB, 'title.episode.tsv.gz'), sep='\t', na_values='\\N',
                        usecols=['tconst', 'parentTconst', 'seasonNumber'])
    seasons = rows.loc[episode, ['tconst', 'imdb_year']].merge(links, on='tconst').dropna()
    seasons = seasons.groupby(['parentTconst', 'seasonNumber']).imdb_year.agg(['min', 'max']).reset_index()

    akas = awk_filter('title.akas', '$4=="US"||$4=="GB"||$4=="CA"||$4=="AU"||$4=="XWW"', (1, 3), ['tconst', 'aka'])
    akas = akas[akas.tconst.isin(set(titles.tconst))]
    names = pd.concat([
        pd.DataFrame({'tconst': titles.tconst, 'k': titles.primary.map(norm), 'via': 1.0}),
        pd.DataFrame({'tconst': titles.tconst, 'k': titles.original.map(norm), 'via': 0.8}),
        pd.DataFrame({'tconst': akas.tconst, 'k': akas.aka.map(norm), 'via': 0.3}),
    ]).sort_values('via', ascending=False).drop_duplicates(['tconst', 'k'])
    return titles, names, seasons


def match(shows, show_seasons, titles, names, seasons):
    """Best IMDb title per show, judged by name, start year and when its seasons ran."""
    title = shows.title.str.replace(r'\s*\((?:UK|US|AU)\)', '', regex=True)
    full = shows.assign(k=title.map(norm), short=0)
    # "Marvel's Jessica Jones" is "Jessica Jones" on IMDb
    short = shows.assign(k=title.str.replace(r"^(?:\S+ ){0,2}?\S+['\u2019]s ", '', regex=True).map(norm), short=1)
    keys = pd.concat([full, short[short.k != full.k]])
    j = keys.merge(names, on='k').merge(titles, on='tconst')
    j = j[(j.short == 0) | (j.via >= 0.8)]

    ran = show_seasons.merge(j[['slug', 'tconst']].drop_duplicates(), on='slug').merge(
        seasons, left_on=['tconst', 'season'], right_on=['parentTconst', 'seasonNumber'], how='left')
    ran['hit'] = (ran.year >= ran['min'] - 1) & (ran.year <= ran['max'] + 1)
    j = j.merge(ran.groupby(['slug', 'tconst']).hit.mean().reset_index(), on=['slug', 'tconst'], how='left')
    j['hit'] = j.hit.fillna(0).astype(float)
    same_start = (j.first_year - j.imdb_year).abs() <= 1
    j = j[((j.hit > 0) | same_start) & ((j.short == 0) | ((j.hit >= 0.5) & same_start))]
    j['fit'] = 4 * j.hit + 1.5 * same_start[j.index] + j.via - j.short + 0.8 * np.log10(j.numVotes)
    j = j.sort_values(['fit', 'tconst'], ascending=[False, True]).drop_duplicates(['slug', 'tconst'])
    j['lead'] = (j.fit - j.groupby('slug').fit.shift(-1)).fillna(np.inf)
    best = j.drop_duplicates('slug')
    ok = best[(best.lead >= MIN_LEAD) & ((best.hit >= 0.5) | ((best.first_year - best.imdb_year).abs() <= 1))]
    fixed = pd.read_csv(OVERRIDES, comment='#')
    ok = ok[~ok.slug.isin(fixed.slug) & ~ok.tconst.isin(fixed.tconst)]
    ok = ok.sort_values(['n_reviews', 'slug'], ascending=[False, True]).drop_duplicates('tconst')
    print(f'IMDb matches: {len(ok):,} of {len(shows):,} shows by rule, {fixed.tconst.notna().sum()} by hand')
    return pd.concat([ok[['slug', 'tconst']], fixed.dropna()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--refresh', action='store_true', help='download current IMDb files first')
    args = ap.parse_args()
    fetch_files((*FILES, 'title.episode'), args.refresh)

    with open(os.path.join(ROOT, 'public/data/tv_shows_all.json')) as f:
        shows = pd.DataFrame(json.load(f)['items'])
    s = pd.read_csv(os.path.join(ROOT, 'data/tv/adjusted_scores/adjusted_scores.csv'), usecols=['movie_slug', 'release_date'])
    parts = s.movie_slug.str.extract(r'^([^/]+)/season-(\d+)$')
    show_seasons = pd.DataFrame({'slug': parts[0], 'season': pd.to_numeric(parts[1]),
                                 'year': pd.to_datetime(s.release_date, errors='coerce').dt.year}).dropna()

    titles, names, seasons = load_imdb()
    links = match(shows, show_seasons, titles, names, seasons)
    d = shows.merge(links, on='slug').merge(titles[['tconst', 'primary', 'imdb_year', 'averageRating', 'numVotes']], on='tconst')
    d, corr = blend(d[d.numVotes >= MIN_VOTES].copy(), 'shows', removed=POPULARITY_POINTS)


    items = [{
        'slug': r.slug, 'title': r.title, 'year': int(r.first_year), 'genre': r.genre or 'Unknown',
        'subtitle': f"{r.n_seasons} season{'s' if r.n_seasons > 1 else ''}", 'url': r.url,
        'blended_score': round(r.blended, 1), 'adjusted_score': r.adjusted_score, 'n_reviews': int(r.n_reviews),
        'imdb_id': r.tconst, 'imdb_rating': r.averageRating, 'imdb_votes': int(r.numVotes),
        'imdb_adjusted': round(r.imdb_adjusted, 1),
        'gap': round(r.gap), 'blended_rank': r.blended_rank,
        'plain_score': round(r.plain_blended, 1), 'plain_gap': round(r.plain_gap), 'plain_rank': r.plain_blended_rank,
        'critic_rank': r.critic_rank,
    } for r in d.itertuples()]
    imdb_date = datetime.fromtimestamp(os.path.getmtime(os.path.join(IMDB, 'title.ratings.tsv.gz')))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        csv_file = Path(tmp) / 'tv_blended.csv'
        json_file = Path(tmp) / 'tv_blended.json'
        d.to_csv(csv_file, index=False)
        with json_file.open('w') as f:
            json.dump({'updated': datetime.now().isoformat(), 'imdb_downloaded': imdb_date.isoformat(),
                       'min_votes': MIN_VOTES, 'correlation': round(corr, 2), 'items': items},
                      f, separators=(',', ':'), allow_nan=False)
        csv_file.replace(Path(OUT) / csv_file.name)
        json_file.replace(Path(OUT) / json_file.name)


if __name__ == '__main__':
    main()
