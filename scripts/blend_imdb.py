"""
Blended movie ranking: adjusted critic score + IMDb audience score, 50/50.

PERSONAL USE ONLY. IMDb's free datasets may not be republished as an online
movie database, so everything this writes stays in data/blended/ (gitignored)
and only the local dev server shows it. Do not write to public/data/.

    python scripts/blend_imdb.py             # reuse downloaded IMDb files
    python scripts/blend_imdb.py --refresh   # download current ones first

The adjusted critic scores are read, never changed. IMDb averages are put on
the critic scale (same mean and spread across movies with CORE_VOTES+ votes),
then the two are averaged. Movies need an unambiguous IMDb match and MIN_VOTES
votes; ratings are shrunk toward the mean according to their vote count, and
most of the lift that popular movies get from who rates them is removed.
"""

import argparse
import json
import os
import re
import subprocess
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended')
IMDB = os.path.join(OUT, 'imdb')
FILES = ('title.ratings', 'title.basics', 'title.akas')
MIN_VOTES = 100
# The app's default view. These movies also set the scale, percentiles and
# critic ranks, so adding thinly rated movies doesn't move them.
CORE_VOTES = 1000
# Assumed spread of individual IMDb votes (IMDb publishes only averages); sets
# how many votes the average rating counts for when shrinking (about 7)
VOTE_SD = 2.5
# Share of the popularity effect removed. In MovieLens 32M (2026-12-25, ~7,500
# films), correcting for who rated each film removed roughly 75-90% of it; this
# is the cautious end, since IMDb voters may differ. 0 turns it off.
POPULARITY_REMOVED = 0.75
CRITIC_WEIGHT = 0.5
# Lead (in match-score units) the best IMDb candidate needs over the runner-up
MIN_LEAD = 1.0
# Metacritic slug -> IMDb id, for matches the rules get wrong or can't decide
OVERRIDES = os.path.join(ROOT, 'config', 'imdb_overrides.csv')

NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    'zero one two three four five six seven eight nine ten eleven twelve'.split())}
ROMAN = {'ii': '2', 'iii': '3', 'iv': '4', 'vi': '6', 'vii': '7', 'viii': '8', 'ix': '9'}


def norm(title):
    t = unicodedata.normalize('NFKD', str(title))
    t = ''.join(c for c in t if not unicodedata.combining(c)).lower().replace('&', ' and ')
    t = re.sub(r"\((?:re-?release|re-?issue|\d{4})\)", ' ', t)
    t = re.sub(r"['’‘.]", '', t)
    words = re.sub(r'[\W_]+', ' ', t).split()
    words = [NUMBER_WORDS.get(w, ROMAN.get(w, w)) for w in words]
    words = ['1' if w == 'i' and i and words[i - 1] in ('part', 'volume', 'vol', 'chapter') else w
             for i, w in enumerate(words)]
    if len(words) > 1 and words[0] in ('the', 'a', 'an'):
        words = words[1:]
    return ' '.join(words)


def download(name):
    path = os.path.join(IMDB, f'{name}.tsv.gz')
    subprocess.run(['curl', '-fsS', '-o', path + '.part', f'https://datasets.imdbws.com/{name}.tsv.gz'], check=True)
    subprocess.run(['gzip', '-t', path + '.part'], check=True)
    os.replace(path + '.part', path)


def fetch_files(names, refresh):
    os.makedirs(IMDB, exist_ok=True)
    todo = [f for f in names if refresh or not os.path.exists(os.path.join(IMDB, f'{f}.tsv.gz'))]
    with ThreadPoolExecutor() as ex:
        list(ex.map(download, todo))


def awk_filter(name, condition, columns, names, tag='', ids=None):
    """Stream one IMDb file through awk so only the needed rows reach pandas.

    `tag` names a separate cache for a second set of rows from the same file;
    `ids` keeps only rows whose first column is in it.
    """
    path = os.path.join(IMDB, f'{name}.tsv.gz')
    # Reading the full files takes minutes, so keep the filtered rows
    cache = os.path.join(IMDB, f'{name}{tag}.filtered.pkl')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        return pd.read_pickle(cache)
    gz = subprocess.Popen(['gzip', '-dc', path], stdout=subprocess.PIPE)
    cols = ','.join(f'${c}' for c in columns)
    if ids is None:
        args = ['BEGIN{FS=OFS="\\t"} NR>1 && (%s) {print %s}' % (condition, cols)]
    else:
        id_file = os.path.join(IMDB, f'{name}{tag}.ids')
        with open(id_file, 'w') as f:
            f.write('\n'.join(ids) + '\n')
        args = ['BEGIN{FS=OFS="\\t"} NR==FNR{ids[$1]; next} ($1 in ids) && (%s) {print %s}' % (condition, cols), id_file, '-']
    awk = subprocess.Popen(['awk', *args], stdin=gz.stdout, stdout=subprocess.PIPE)
    gz.stdout.close()
    df = pd.read_csv(awk.stdout, sep='\t', names=names, quoting=3, dtype=str,
                     na_values='\\N', keep_default_na=False)
    if awk.wait() or gz.wait():
        raise RuntimeError(f'Failed reading {path}')
    if ids is not None:
        os.remove(id_file)
    df.to_pickle(cache)
    return df


def load_imdb(keys):
    with ThreadPoolExecutor() as ex:
        basics = ex.submit(awk_filter, 'title.basics',
                           '$2=="movie"||$2=="tvMovie"||$2=="video"||$2=="tvSpecial"||$2=="short"||$2=="tvShort"',
                           (1, 2, 3, 4, 6, 9), ['tconst', 'type', 'primary', 'original', 'imdb_year', 'genres'])
        akas = ex.submit(awk_filter, 'title.akas',
                         '$4=="US"||$4=="GB"||$4=="CA"||$4=="AU"||$4=="XWW"', (1, 3), ['tconst', 'aka'])
        ratings = pd.read_csv(os.path.join(IMDB, 'title.ratings.tsv.gz'), sep='\t')
        basics, akas = basics.result(), akas.result()
    titles = basics.merge(ratings, on='tconst')
    titles['imdb_year'] = pd.to_numeric(titles.imdb_year)
    akas = akas[akas.tconst.isin(set(titles.tconst))]
    # `via` orders how much a name match is worth: own title over alternate title
    names = pd.concat([
        pd.DataFrame({'tconst': titles.tconst, 'k': titles.primary.map(norm), 'via': 1.0}),
        pd.DataFrame({'tconst': titles.tconst, 'k': titles.original.map(norm), 'via': 0.8}),
        pd.DataFrame({'tconst': akas.tconst, 'k': akas.aka.map(norm), 'via': 0.3}),
    ])
    names = names[names.k.isin(keys)].sort_values('via', ascending=False).drop_duplicates(['tconst', 'k'])
    return titles, names


def genre_set(s):
    return set(re.findall(r'[a-z]+', str(s).lower())) - {'fi'}


def match(movies, titles, names):
    """Best IMDb title per movie; ambiguous or implausible ones are left out."""
    j = movies.merge(names, on='k').merge(titles, on='tconst')
    j['dy'] = j.year - j.imdb_year  # Metacritic dates the US release, often later
    j['same_genre'] = [bool(genre_set(a) & genre_set(b)) for a, b in zip(j.genre, j.genres)]
    # A year in the title or slug ("Late Spring (1949)") is the original release
    stated = pd.to_numeric(j.title.str.extract(r'\((\d{4})\)')[0].fillna(
        j.movie_slug.str.extract(r'-((?:19|20)\d\d)(?:-re-release)?$')[0]))
    j['fit'] = (2 * j.type.eq('movie') + 2 * j.same_genre + 1.5 * j.dy.isin([0, 1]) + 0.5 * j.dy.eq(-1)
                + j.via + 0.8 * np.log10(j.numVotes))

    def best_of(c):
        c = c.sort_values(['fit', 'tconst'], ascending=[False, True])
        c = c.assign(lead=c.fit - c.groupby('movie_slug').fit.shift(-1)).drop_duplicates('movie_slug')
        return c.assign(lead=c.lead.fillna(np.inf))

    # Re-release entries carry either the original or the re-release date, so
    # the date can't pick between films of the same name; popularity has to
    rerelease = j.title.str.contains(r're-?release', case=False) | j.movie_slug.str.contains('re-release')
    near = best_of(j[j.dy.between(-1, 3) & ~rerelease])
    # Metacritic often gives one genre and IMDb at most three, so a well-known
    # film with the exact title and year counts even when none overlap
    well_known = (near.type.eq('movie') & near.dy.isin([0, 1]) & (near.via >= 0.8) & (near.numVotes >= 5000))
    near_ok = near[(near.same_genre | well_known) & (near.lead >= MIN_LEAD)
                   & (near.dy.between(-1, 1) | np.isinf(near.lead))]

    # Older films dated by a later US release or re-release: only when the year
    # is stated, or nothing released around the Metacritic date has the title
    def older(min_votes, skip):
        c = j[~rerelease & ~j.movie_slug.isin(skip) & (j.dy > 3) & j.type.eq('movie') & (j.via >= 0.3)
              & j.same_genre & (j.numVotes >= min_votes)]
        year = stated[c.index]
        c = best_of(c[(year - c.imdb_year).abs().le(1) | (year.isna() & ~c.movie_slug.isin(near.movie_slug))])
        return c[c.lead >= MIN_LEAD]

    rr = j[rerelease & (j.dy >= -1) & j.type.eq('movie') & j.same_genre & (j.numVotes >= MIN_VOTES)]
    rr = best_of(rr.assign(fit=rr.via + 0.8 * np.log10(rr.numVotes)))
    near_ok = pd.concat([near_ok, rr[rr.lead >= MIN_LEAD]])

    # Better-known films first, so an obscure namesake doesn't make them ambiguous
    old_ok = older(CORE_VOTES, near_ok.movie_slug)
    old_ok = pd.concat([old_ok, older(MIN_VOTES, pd.concat([near_ok.movie_slug, old_ok.movie_slug]))])

    n_any = j.movie_slug.nunique()
    ok = pd.concat([near_ok.assign(how='near'), old_ok.assign(how='old')])
    # Two entries for one film: keep the one with more critic reviews
    ok = ok.sort_values(['n_reviews', 'movie_slug'], ascending=[False, True]).drop_duplicates('tconst')
    print(f'IMDb matches: {n_any:,} of {len(movies):,} scored movies share a title; {len(ok):,} accepted')
    return ok[['movie_slug', 'tconst', 'how']]


def blend(d, noun, removed=None):
    """Rank titles by critics and IMDb, 50/50. Returns them with the critic/IMDb correlation.

    Needs adjusted_score, averageRating and numVotes. `removed` is how many IMDb
    points per tenfold votes to take off for popularity; by default,
    POPULARITY_REMOVED of the effect measured in `d`.
    """
    core = d[d.numVotes >= CORE_VOTES]
    critic, imdb = core.adjusted_score, core.averageRating
    prior_votes = VOTE_SD ** 2 / imdb.var()
    d['imdb_shrunk'] = ((d.averageRating * d.numVotes + imdb.mean() * prior_votes)
                        / (d.numVotes + prior_votes))

    # Popularity: how much higher IMDb rates a film per tenfold votes when
    # critics rate it the same. Not applied below CORE_VOTES, where it wasn't
    # tested: those films would otherwise all get the largest boost.
    log_votes = np.log10(d.numVotes)
    core_log = log_votes[core.index]
    X = np.column_stack([np.ones(len(core)), critic, core_log])
    slope = np.linalg.lstsq(X, imdb, rcond=None)[0][2]
    if removed is None:
        removed = POPULARITY_REMOVED * slope
    lift = (removed * (log_votes - core_log.mean())).where(d.numVotes >= CORE_VOTES, 0)
    d['imdb_adjusted'] = d.imdb_shrunk - lift
    print(f'Boost at {CORE_VOTES:,} votes: {-lift.min():+.2f} IMDb points')

    def percentile(values, reference):
        ref = np.sort(reference)
        pct = (np.searchsorted(ref, values, 'left') + np.searchsorted(ref, values, 'right')) / 2 / len(ref) * 100
        return pd.Series(pct, index=values.index)  # stays matched to its film when d is re-sorted

    # Percentiles and ranks among core movies: positive gap = audiences rank it higher
    critic_pct = percentile(d.adjusted_score, critic)
    d['critic_rank'] = 1 + len(core) - np.searchsorted(np.sort(critic), d.adjusted_score, 'right')
    # The default blend, and the `plain` one without the popularity adjustment
    for prefix, rating in (('', d.imdb_adjusted), ('plain_', d.imdb_shrunk)):
        ref = rating[core.index]
        audience = critic.mean() + (rating - ref.mean()) / ref.std() * critic.std()
        d[f'{prefix}blended'] = CRITIC_WEIGHT * d.adjusted_score + (1 - CRITIC_WEIGHT) * audience
        # Rounded so float noise can't split films with the same rating
        d[f'{prefix}gap'] = percentile(rating.round(6), ref.round(6)) - critic_pct
        d = d.sort_values([f'{prefix}blended', 'adjusted_score'], ascending=False)
        d[f'{prefix}blended_rank'] = range(1, len(d) + 1)
    d = d.sort_values('blended_rank')
    print(f'Popularity effect {slope:.3f} IMDb points per tenfold votes; removed {removed:.3f}')
    print(f'Ranked {len(d):,} {noun} with {MIN_VOTES:,}+ votes, {len(core):,} with {CORE_VOTES:,}+; '
          f'critic/IMDb r = {critic.corr(imdb):.3f} among the latter')
    return d, critic.corr(imdb)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--refresh', action='store_true', help='download current IMDb files first')
    args = ap.parse_args()
    fetch_files(FILES, args.refresh)

    movies = pd.read_csv(os.path.join(ROOT, 'data/adjusted_scores/adjusted_scores.csv'))
    movies = movies.dropna(subset=['adjusted_score', 'raw_score', 'title']).drop_duplicates('movie_slug')
    movies['year'] = pd.to_datetime(movies.release_date, errors='coerce').dt.year
    movies['k'] = movies.title.map(norm)
    movies = movies[movies.k != '']

    titles, names = load_imdb(set(movies.k))
    links = match(movies, titles, names)
    if os.path.exists(OVERRIDES):
        fixed = pd.read_csv(OVERRIDES, comment='#')
        links = links[~links.movie_slug.isin(fixed.movie_slug) & ~links.tconst.isin(fixed.tconst)]
        links = pd.concat([links, fixed[['movie_slug', 'tconst']].dropna()])

    d = movies.merge(links, on='movie_slug').merge(
        titles[['tconst', 'primary', 'imdb_year', 'averageRating', 'numVotes']], on='tconst')
    d = d[d.numVotes >= MIN_VOTES].copy()

    d, corr = blend(d, 'movies')
    d.to_csv(os.path.join(OUT, 'movies_blended.csv'), index=False)

    items = [{
        'slug': r.movie_slug, 'title': r.title, 'year': int(r.year),
        'genre': str(r.genre).split(',')[0].strip() if pd.notna(r.genre) else 'Unknown',
        'blended_score': round(r.blended, 1), 'adjusted_score': round(r.adjusted_score, 1),
        'n_reviews': int(r.n_reviews), 'imdb_id': r.tconst, 'imdb_rating': r.averageRating,
        'imdb_votes': int(r.numVotes), 'imdb_adjusted': round(r.imdb_adjusted, 1),
        'gap': round(r.gap), 'blended_rank': r.blended_rank,
        'plain_score': round(r.plain_blended, 1), 'plain_gap': round(r.plain_gap), 'plain_rank': r.plain_blended_rank,
        'critic_rank': r.critic_rank,
    } for r in d.itertuples()]
    imdb_date = datetime.fromtimestamp(os.path.getmtime(os.path.join(IMDB, 'title.ratings.tsv.gz')))
    with open(os.path.join(OUT, 'movies_blended.json'), 'w') as f:
        json.dump({'updated': datetime.now().isoformat(), 'imdb_downloaded': imdb_date.isoformat(),
                   'min_votes': MIN_VOTES, 'popularity_removed': POPULARITY_REMOVED, 'correlation': round(corr, 2), 'items': items},
                  f, separators=(',', ':'), allow_nan=False)


if __name__ == '__main__':
    main()
