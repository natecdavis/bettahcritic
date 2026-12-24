"""
Pre-registered test: do noise-based outlet weights beat equal weights?

The plan, gate and rules are in docs/sweeps/outlet_noise_weighting_prereg.md.
Not used in scoring. The plan forbids computing this method's error on real
data before RUN_DATE, so main() refuses to load any until then, on purpose
without an override. Code checks use made-up scores only:
scripts/check_outlet_noise_weighting.py.

Usage (once, on or after 2029-01-31):
    python scripts/outlet_noise_weighting.py --out docs/sweeps/outlet_noise_weighting_result.json
"""

import argparse
import datetime
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from compute_hierarchical_effects import compute_critic_effects_hierarchical, compute_outlet_effects
from validate_settings import (CONFIG_PATH, asof_lookup, load, quiet, review_effects,
                               review_level_replicates)

RUN_DATE = datetime.date(2029, 1, 31)
HOLDOUT = (pd.Timestamp('2026-12-24'), pd.Timestamp('2028-12-23'))
CATEGORIES = ('movies', 'tv', 'games', 'music', 'books')
HALFLIFE_DAYS = 500
CRITIC_SHRINKAGE = 20
NOISE_SHRINKAGE = 20
NOISE_RANGE = (0.25, 4.0)      # limits on v_o, as multiples of s2
MIN_REVIEWS = 5
MIN_ITEMS, MIN_CATEGORIES = 300, 4
N_BOOT, SEED = 1000, 1
T_MAX, WORST_D, MOVE_CAP, N_COMPARISONS = -2.84, 0.2, 1.0, 11
# Data settings when the plan was written; a change needs a dated amendment
FROZEN = {'grade_scores': {'Rave': 90, 'Positive': 80, 'Mixed': 68, 'Pan': 43},
          'exclude_release_types': ['reissue', 'compilation', 'archival']}


def prepare(items, reviews):
    """Reviews of items with >= MIN_REVIEWS, with release date `_d`, current
    effect `eff` as of release, and bias-corrected score `a`."""
    rel = items.set_index('movie_slug')['release']
    oe = quiet(compute_outlet_effects, reviews, items, HALFLIFE_DAYS)
    ce = quiet(compute_critic_effects_hierarchical, reviews, items, oe, HALFLIFE_DAYS, CRITIC_SHRINKAGE)
    size = reviews.groupby('movie_slug')['score'].transform('size')
    rv = reviews.loc[size >= MIN_REVIEWS, ['movie_slug', 'score', 'outlet', 'critic_slug']].copy()
    rv['_d'] = rv['movie_slug'].map(rel)
    rv['eff'] = review_effects(asof_lookup(rv, ce, oe), CRITIC_SHRINKAGE)
    rv['a'] = rv['score'].astype(float) - rv['eff']
    return rv.reset_index(drop=True)


def others_mean(item, a, w):
    """Weighted mean of the item's other reviews, for each review."""
    return (np.bincount(item, w * a)[item] - w * a) / (np.bincount(item, w)[item] - w)


def noise_by_quarter(rv):
    """Steps 1-4 of the plan. Returns quarter-ends, s2 (one per quarter) and
    v (quarter x outlet code); outlets with no history sit at s2."""
    item, _ = pd.factorize(rv['movie_slug'])
    outlet, names = pd.factorize(rv['outlet'])          # -1 = no outlet
    a = rv['a'].to_numpy(float)
    n = np.bincount(item)[item]
    r2 = (a - others_mean(item, a, np.ones(len(a)))) ** 2
    has = outlet >= 0
    quarters = pd.date_range(rv['_d'].min(), rv['_d'].max(), freq='Q')
    s2, v = np.full(len(quarters), np.nan), np.full((len(quarters), len(names)), np.nan)
    for k, T in enumerate(quarters):
        age = (T - rv['_d']).dt.days.to_numpy()
        w = np.where(age > 0, np.exp(-np.log(2) * age / HALFLIFE_DAYS), 0.0)
        if w.sum() == 0:
            continue
        s2[k] = np.sum(w * r2 * (n - 1) / n) / w.sum()
        num = np.bincount(outlet[has], (w * (r2 - s2[k] / (n - 1)))[has], len(names))
        W = np.bincount(outlet[has], w[has], len(names))
        v[k] = np.clip((num + NOISE_SHRINKAGE * s2[k]) / (W + NOISE_SHRINKAGE),
                       NOISE_RANGE[0] * s2[k], NOISE_RANGE[1] * s2[k])
    return quarters, s2, v, outlet


def review_noise(rv):
    """Step 5: each review's v_o from the last quarter-end at or before its
    item's release (NaN before the first), s2 where the outlet is unnamed."""
    quarters, s2, v, outlet = noise_by_quarter(rv)
    k = np.searchsorted(quarters.to_numpy(), rv['_d'].to_numpy(), side='right') - 1
    out = np.where(outlet >= 0, v[k, outlet], s2[k])
    return np.where(k >= 0, out, np.nan), np.where(k >= 0, s2[k], np.nan)


def evaluate(items, reviews, n_boot=N_BOOT):
    """One category: % change in held-out error on the holdout, its bootstrap
    se, and how far the bias-corrected means move."""
    rv = prepare(items, reviews)
    noise, s2 = review_noise(rv)
    keep = rv['_d'].between(*HOLDOUT).to_numpy()
    h, noise, s2 = rv[keep].reset_index(drop=True), noise[keep], s2[keep]
    if h.empty:
        return {'n_items': 0}
    item, slugs = pd.factorize(h['movie_slug'])
    a, y, eff = (h[c].to_numpy(float) for c in ('a', 'score', 'eff'))
    w = 1 / noise
    if not np.isfinite(w).all():
        raise ValueError('holdout review without a noise estimate')
    err = np.column_stack([(y - others_mean(item, a, u) - eff) ** 2 for u in (np.ones(len(a)), w)])
    n = np.bincount(item)
    item_err = np.column_stack([np.bincount(item, e) / n for e in err.T])
    base, new = item_err.mean(axis=0)
    first = h.drop_duplicates('movie_slug')['_d']
    quarter = first.dt.year.to_numpy() * 4 + first.dt.quarter.to_numpy()
    outlet_code = pd.factorize(h['outlet'].fillna(''))[0]
    boot = []
    for E, wi in review_level_replicates(err, item, outlet_code, quarter, n_boot, np.random.default_rng(SEED)):
        if wi.sum() > 0:
            boot.append(wi @ (E[:, 1] - E[:, 0]) / wi.sum())
    D, se = 100 * (new / base - 1), 100 * np.std(boot) / base
    move = np.abs(np.bincount(item, w * a) / np.bincount(item, w) - np.bincount(item, a) / n)
    rel_w = s2 / noise
    return {'n_items': len(slugs), 'n_reviews': len(h), 'error_current': base, 'error_new': new,
            'D_pct': D, 'se_pct': se, 't': D / se if se > 0 else 0.0,
            'move_mean': move.mean(), 'move_p95': np.quantile(move, .95), 'move_max': move.max(),
            'weight_min': rel_w.min(), 'weight_p10': np.quantile(rel_w, .1),
            'weight_p90': np.quantile(rel_w, .9), 'weight_max': rel_w.max()}


def gate(results):
    used = {c: r for c, r in results.items() if r['n_items'] >= MIN_ITEMS}
    out = {'categories_used': list(used), 'dropped': [c for c in results if c not in used]}
    if len(used) < MIN_CATEGORIES or 'movies' not in used:
        return {**out, 'verdict': 'INCONCLUSIVE'}     # movies is needed for criterion 4
    D = np.array([r['D_pct'] for r in used.values()])
    se = np.sqrt(sum(r['se_pct'] ** 2 for r in used.values())) / len(used)
    t = D.mean() / se if se > 0 else 0.0
    crit = {'1_pooled_t': t <= T_MAX, '2_at_most_one_not_improved': (D >= 0).sum() <= 1,
            '3_none_much_worse': (D <= WORST_D).all(),
            '4_movie_scores_move_little': used['movies']['move_mean'] <= MOVE_CAP}
    return {**out, 'pooled_D_pct': D.mean(), 'pooled_se_pct': se, 'pooled_t': t,
            'p_bonferroni': min(1.0, 2 * norm.sf(abs(t)) * N_COMPARISONS),
            'criteria': {k: bool(x) for k, x in crit.items()},
            'verdict': 'PASS' if all(crit.values()) else 'FAIL'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if datetime.date.today() < RUN_DATE:
        sys.exit(f'Refusing to run: this test is pre-registered to run once, on or after {RUN_DATE} '
                 '(docs/sweeps/outlet_noise_weighting_prereg.md).')
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    if (config['books'].get('grade_scores') != FROZEN['grade_scores']
            or config['music'].get('exclude_release_types') != FROZEN['exclude_release_types']):
        sys.exit('Book grade scores or music exclusions changed since the plan was written: '
                 'add a dated amendment first.')
    results = {}
    for cat in CATEGORIES:
        results[cat] = evaluate(*load(config[cat]))
        print(cat, results[cat], flush=True)
    out = {'run_date': str(datetime.date.today()), 'categories': results, 'gate': gate(results)}
    print(json.dumps(out['gate'], indent=1, default=float))
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=1, default=float)


if __name__ == '__main__':
    main()
