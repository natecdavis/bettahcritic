"""
Calibrate Book Marks' review grades (Rave / Positive / Mixed / Pan) against
numeric grades.

Book Marks publishes no numeric meaning for its four grades. Some of the
outlets it logs do give their own reviews a number: star ratings (The
Telegraph, Evening Standard, The Independent, i, The Arts Desk, ...) or letter
grades (Entertainment Weekly, The A.V. Club, The Complete
Review), or a score out of 10 (PopMatters). For those reviews we fetch the
original article, read the outlet's rating, convert it to Metacritic's 0-100
scale the way Metacritic does (x of 5 stars -> 20x; letter grades on
Metacritic's table; x of 10 -> 10x), and average by Book Marks grade. E[score | grade] is the
score each grade should map to: it is the best 0-100 prediction of what the
critic would have scored the book.

Fetched ratings are cached in data/books/grade_calibration/ratings.csv, so
rerunning only fetches reviews not seen before.

Usage:
    python book_grade_calibration.py              # fetch new, print report
    python book_grade_calibration.py --no-fetch   # report from cache only
    python book_grade_calibration.py --write-config   # also store the mapping (outlet-balanced means)
"""

import argparse
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
REVIEWS = os.path.join(ROOT, 'data/books/metacritic_data/reviews.csv')
CACHE = os.path.join(ROOT, 'data/books/grade_calibration/ratings.csv')
CONFIG = os.path.join(ROOT, 'config/categories.json')
GRADE_ORDER = ['Rave', 'Positive', 'Mixed', 'Pan']
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'en-GB,en;q=0.9',
}

# Metacritic's letter-grade conversion
LETTER = {'A+': 100, 'A': 100, 'A-': 91, 'B+': 83, 'B': 75, 'B-': 67, 'C+': 58, 'C': 50,
          'C-': 42, 'D+': 33, 'D': 25, 'D-': 16, 'F+': 8, 'F': 0, 'F-': 0}

STAR_RUN = re.compile(r'([★☆]{5})')
LD_RATING = re.compile(r'"reviewRating"\s*:\s*\{[^}]*?"ratingValue"\s*:\s*"?([\d.]+)"?[^}]*?'
                       r'(?:"bestRating"\s*:\s*"?([\d.]+)"?)?', re.S)
# EW: the grade closes the review's last paragraph, "... in any form. <strong>A-</strong></p>"
EW_GRADE = re.compile(r'<strong>\s*(?:Grade:\s*)?([A-F][+\-–−]?)\s*</strong>\s*</p>')
# A.V. Club (Kinja era): the grade sits in a span right after the headline
AVCLUB_GRADE = re.compile(r'</h1>\s*<div[^>]*>\s*<span>([A-F][+\-–−]?)</span>')
COMPLETE_REVIEW_GRADE = re.compile(r'Our Assessment:\s*(?:</?[^>]+>\s*)*([A-F][+\-–−]?)(?![A-Za-z])')
POPMATTERS_RATING = re.compile(r'class="rating-value">\s*([\d.]+)\s*</span>\s*'
                               r'<span class="rating-separator">/</span>\s*<span class="rating-max">\s*(\d+)')
ARTSDESK_BLOCK = re.compile(r'class="editorRating">(.*?)</div>\s*</div>\s*</div>', re.S)

# Domains whose book reviews carry a rating we can read, and whether to fetch
# them from the Internet Archive (EW blocks direct fetches; A.V. Club's old
# aux.avclub.com review pages no longer resolve). Checked 2026-11-28: i,
# Evening Standard, The Herald and The Scotsman pages show no readable rating
# (or block fetches), and The Times (UK) blocks fetches. Checked 2026-11-29:
# USA Today returns 402 and Newsday's review pages are gone; PopMatters shows
# a score out of 10 on many book reviews.
DOMAINS = {
    'telegraph.co.uk': {'kind': 'stars', 'archive': False},
    'independent.co.uk': {'kind': 'ld_json', 'archive': False},
    'theartsdesk.com': {'kind': 'artsdesk', 'archive': False},
    'complete-review.com': {'kind': 'complete_review', 'archive': False},
    'popmatters.com': {'kind': 'popmatters', 'archive': False},
}
# Readable only through Internet Archive copies: EW returns 402 to direct
# requests, and A.V. Club's old aux.avclub.com review pages are gone. The user
# approved using archive copies for these two (2026-11-29).
DOMAINS.update({
    'ew.com': {'kind': 'ew', 'archive': True},
    'avclub.com': {'kind': 'avclub', 'archive': True},
})
ARCHIVE = "https://web.archive.org/web/2021id_/{url}"


def domain(url):
    host = urlparse(url).netloc.lower()
    for d in DOMAINS:
        if host == d or host.endswith('.' + d):
            return d
    return None


def _letter(m):
    if not m:
        return None, None
    g = m.group(1).replace('–', '-').replace('−', '-')
    return g, LETTER.get(g)


def extract(html, kind):
    """(raw rating text, 0-100 score) or (None, None)."""
    if kind == 'ew':
        return _letter(EW_GRADE.search(html))
    if kind == 'avclub':
        return _letter(AVCLUB_GRADE.search(html))
    if kind == 'complete_review':
        return _letter(COMPLETE_REVIEW_GRADE.search(html))
    if kind == 'popmatters':
        m = POPMATTERS_RATING.search(html)
        if m:
            value, best = float(m.group(1)), float(m.group(2))
            if best == 10 and 0 <= value <= 10:
                return f"{value:g}/10", round(10 * value)
        return None, None
    if kind == 'artsdesk':
        m = ARTSDESK_BLOCK.search(html)
        if m:
            n = len(re.findall(r'<span class="on">', m.group(1)))
            if 1 <= n <= 5:
                return f"{n}/5", 20 * n
        return None, None
    if kind == 'ld_json':
        m = LD_RATING.search(html)
        if m:
            value, best = float(m.group(1)), float(m.group(2) or 5)
            if 0 < best <= 10 and 0 < value <= best:
                return f"{value:g}/{best:g}", round(100 * value / best)
        return None, None
    if kind == 'stars':
        # Ignore scripts and stylesheets: some sites draw ★★★★★ in CSS
        body = re.sub(r'<(script|style)\b.*?</\1>', '', html, flags=re.S | re.I)
        m = STAR_RUN.search(body)
        if m:
            return m.group(1), 20 * m.group(1).count('★')
    return None, None


def fetch_new(reviews, cache, delay):
    todo = reviews[reviews['review_url'].notna()].copy()
    todo['domain'] = todo['review_url'].map(domain)
    todo = todo[todo['domain'].notna() & ~todo['review_url'].isin(set(cache['review_url']))]
    todo = todo.drop_duplicates('review_url')
    print(f"Fetching {len(todo):,} new rated-outlet reviews "
          f"({todo['domain'].value_counts().to_dict()})", flush=True)
    session = requests.Session()
    session.headers.update(HEADERS)
    last = defaultdict(float)
    rows = []
    for i, (_, r) in enumerate(todo.iterrows(), 1):
        spec = DOMAINS[r['domain']]
        host = 'web.archive.org' if spec['archive'] else r['domain']
        wait = last[host] + delay - time.time()
        if wait > 0:
            time.sleep(wait)
        last[host] = time.time()
        raw, score, status = None, None, None
        url = ARCHIVE.format(url=r['review_url']) if spec['archive'] else r['review_url']
        try:
            resp = session.get(url, timeout=60)
            status = resp.status_code
            if resp.ok:
                resp.encoding = resp.encoding or resp.apparent_encoding
                raw, score = extract(resp.text, spec['kind'])
        except requests.RequestException as e:
            status = f"error: {type(e).__name__}"
        rows.append({'review_url': r['review_url'], 'domain': r['domain'], 'http_status': status,
                     'fetched_url': url,
                     'rating_raw': raw, 'score': score,
                     'fetched_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')})
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
            cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
            cache.to_csv(CACHE, index=False)
            rows = []
    cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
    cache.to_csv(CACHE, index=False)
    return cache


def bootstrap_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(n_boot, len(v))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def report(reviews, cache):
    rated = cache.dropna(subset=['score']).merge(
        reviews[['review_url', 'grade', 'outlet', 'item_slug']].drop_duplicates('review_url'),
        on='review_url')
    fetched = cache.groupby('domain').agg(fetched=('review_url', 'size'),
                                          rated=('score', lambda s: s.notna().sum()))
    print("\nFetched / rating found, by domain:\n" + fetched.to_string())
    if rated.empty:
        print("No rated reviews yet.")
        return None

    print("\nOutlet rating (0-100) by Book Marks grade, per domain (mean, n):")
    tab = rated.pivot_table(index='domain', columns='grade', values='score',
                            aggfunc=['mean', 'size']).round(1)
    print(tab.reindex(columns=GRADE_ORDER, level=1).to_string())

    print("\nRating distribution within each grade (counts):")
    print(pd.crosstab(rated['grade'], rated['score']).reindex(GRADE_ORDER).fillna(0).astype(int).to_string())

    # Pooled mean, giving each domain equal weight within a grade so one
    # prolific outlet's habits don't set the scale alone.
    out = {}
    print("\nE[score | grade]:")
    for g in GRADE_ORDER:
        sub = rated[rated['grade'] == g]
        if sub.empty:
            continue
        per_domain = sub.groupby('domain')['score'].mean()
        lo, hi = bootstrap_ci(sub['score'])
        out[g] = {'pooled': round(sub['score'].mean(), 1), 'domain_balanced': round(per_domain.mean(), 1),
                  'n': int(len(sub)), 'ci95': [round(lo, 1), round(hi, 1)]}
        print(f"  {g:9s} pooled {out[g]['pooled']:5.1f} (95% CI {lo:.1f}-{hi:.1f}), "
              f"domain-balanced {out[g]['domain_balanced']:5.1f}, n={len(sub)}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--no-fetch', action='store_true')
    p.add_argument('--retry-failed', action='store_true',
                   help="refetch reviews whose earlier fetch hit a server error, 403, 429 or network error")
    p.add_argument('--delay', type=float, default=3.0, help="seconds between requests to one domain")
    p.add_argument('--write-config', action='store_true',
                   help="store the outlet-balanced E[score|grade] as books.grade_scores")
    args = p.parse_args()

    reviews = pd.read_csv(REVIEWS)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    cache = (pd.read_csv(CACHE) if os.path.exists(CACHE)
             else pd.DataFrame(columns=['review_url', 'domain', 'http_status', 'fetched_url', 'rating_raw', 'score', 'fetched_at']))
    if args.retry_failed:
        st = cache['http_status'].astype(str)
        failed = st.str.match(r'^(5\d\d|403|429)(\.0)?$') | st.str.startswith('error')
        print(f"Retrying {failed.sum()} earlier failures")
        cache = cache[~failed]
    if not args.no_fetch:
        cache = fetch_new(reviews, cache, args.delay)
    out = report(reviews, cache)

    if args.write_config and out:
        # Equal weight per outlet: The Complete Review (one critic with a
        # compressed scale) supplies most Mixed and Pan examples, and pooling
        # lets it set those grades alone.
        scores = [out[g]['domain_balanced'] for g in GRADE_ORDER if g in out]
        if len(scores) < 4 or any(a <= b for a, b in zip(scores, scores[1:])):
            raise SystemExit("Not writing config: need all four grades, strictly decreasing.")
        with open(CONFIG) as f:
            cfg = json.load(f)
        # Round half up (Python's round() sends 42.5 to 42)
        cfg['books']['grade_scores'] = {g: int(np.floor(out[g]['domain_balanced'] + 0.5)) for g in GRADE_ORDER}
        cfg['books']['grade_scores_note'] = (
            f"the average 0-100 rating that outlets with their own star or letter grades gave "
            f"reviews Book Marks graded that way, {sum(o['n'] for o in out.values()):,} reviews")
        cfg['books'].pop('grade_scores_source', None)
        with open(CONFIG, 'w') as f:
            json.dump(cfg, f, indent=2)
            f.write('\n')
        print(f"\nWrote books.grade_scores = {cfg['books']['grade_scores']}")


if __name__ == '__main__':
    main()
