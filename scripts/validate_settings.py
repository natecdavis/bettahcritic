"""
Walk-forward validation of the model's inherited settings: the effect
half-life (--halflife, 500 days), the critic shrinkage (--shrinkage-n, 20)
and the prior half-life (--halflife-shrinkage, 500 days; 2000 before 2026-11-30).

Everything an item is scored with is looked up as of its release date, so it
comes only from items released earlier (effects and priors are estimated from
reviews dated strictly before each quarter-end, and reviews are dated by
release). Targets are raw review scores, which no setting can change.

  Effects test. For each item with >= MIN_REVIEWS reviews, predict each review
    from the item's other reviews: mean of their bias-corrected scores, plus
    this review's own critic/outlet effect. Squared error against the raw
    score, over a grid of half-life x shrinkage_n.

  Prior test. With effects at their defaults, estimate each item with >= 8
    reviews from 3 random reviews, shrunk toward the walk-forward prior, and
    score against the bias-corrected mean of its other reviews; over a grid of
    prior half-lives. Same random draws for every setting.

Choosing the grid point with the lowest error over all years would be the
in-sample selection the validation is meant to avoid. So each test also runs
a walk-forward *selection*: in each release year, use whichever setting had
the lowest error on items released in earlier years, and compare its error in
that year with the current default's. The hindsight-best setting is reported
only for reference.

Usage:
    python scripts/validate_settings.py                    # all categories
    python scripts/validate_settings.py --categories games movies
"""

import argparse
import contextlib
import io
import json
import os

import numpy as np
import pandas as pd

from compute_hierarchical_effects import compute_critic_effects_hierarchical, compute_outlet_effects
from metacritic_adjusted_scores_v2 import compute_shrinkage_params_ewa
from pipeline_io import load_items_and_reviews

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'categories.json')

EFFECT_HALFLIVES = [125, 250, 500, 1000, 2000, 1_000_000]   # 1e6 days ~ no decay
SHRINKAGE_NS = [2.5, 5, 10, 20, 40, 80, float('inf')]          # inf = outlet effect only
PRIOR_HALFLIVES = [250, 500, 1000, 2000, 4000, 1_000_000]
DEFAULT_EFFECTS = (500, 20)
DEFAULT_PRIOR = 500

MIN_REVIEWS = 5          # effects test: items with at least this many reviews
SUBSAMPLE_K = 3          # prior test, as in analyze_categories.py test C
SUBSAMPLE_MIN_N = 8
SUBSAMPLE_DRAWS = 5
MIN_SELECTION_ITEMS = 300   # walk-forward selection starts once this many earlier items exist


def quiet(fn, *a, **kw):
    """Run a pipeline function without its progress output."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*a, **kw)


def load(cfg):
    items, reviews = load_items_and_reviews(os.path.join(cfg['data_root'], 'metacritic_data'),
                                            cfg['items_file'], cfg.get('exclude_release_types'))
    items = items.copy()
    items['release'] = pd.to_datetime(items['release_date'], errors='coerce')
    items = items.dropna(subset=['metascore', 'release'])
    reviews = reviews[reviews['movie_slug'].isin(set(items['movie_slug']))].dropna(subset=['score'])
    return items, reviews


def asof_lookup(rv, critic_eff, outlet_eff):
    """Per review (in rv's order): the critic's raw effect, outlet effect and
    effective n, and the outlet's effect, as of the item's release."""
    df = rv[['_d', 'critic_slug', 'outlet']].copy()
    df['_row'] = np.arange(len(df))
    df['_ck'] = df['critic_slug'].fillna('')
    df['_ok'] = df['outlet'].fillna('')
    df = df.sort_values('_d', kind='stable')
    if len(critic_eff):
        ce = critic_eff[['critic', 'date', 'raw_effect', 'outlet_effect', 'effective_n']].rename(
            columns={'critic': '_ck', 'date': '_d'}).sort_values('_d', kind='stable')
        df = pd.merge_asof(df, ce, on='_d', by='_ck', direction='backward')
    else:
        df[['raw_effect', 'outlet_effect', 'effective_n']] = np.nan
    oe = outlet_eff[['outlet', 'date', 'effect']].rename(
        columns={'outlet': '_ok', 'date': '_d', 'effect': '_oe'}).sort_values('_d', kind='stable')
    df = pd.merge_asof(df, oe, on='_d', by='_ok', direction='backward')
    return df.sort_values('_row')[['raw_effect', 'outlet_effect', 'effective_n', '_oe']].to_numpy(dtype=float)


def review_effects(look, shrinkage_n):
    """Pipeline rule: critic effect (outlet effect + shrunk deviation) when the
    critic has one, else the outlet's effect, else 0."""
    raw, c_oe, w, oe = look.T
    if np.isinf(shrinkage_n):
        crit = np.full(len(raw), np.nan)
    else:
        crit = c_oe + w / (w + shrinkage_n) * (raw - c_oe)
    return np.where(~np.isnan(crit), crit, np.where(~np.isnan(oe), oe, 0.0))


def loo_errors(rv, eff):
    """Squared error predicting each review from the item's other reviews."""
    adj = rv['score'].to_numpy(dtype=float) - eff
    g = rv['movie_slug'].to_numpy()
    s = pd.Series(adj).groupby(g).transform('sum').to_numpy()
    n = rv.groupby('movie_slug')['score'].transform('size').to_numpy()
    pred = (s - adj) / (n - 1) + eff
    return (rv['score'].to_numpy(dtype=float) - pred) ** 2


def walk_forward_selection(err: pd.DataFrame, years: pd.Series, default) -> dict:
    """err: one row per evaluation unit, one column per setting. Each year uses
    the setting with the lowest mean error over all earlier years."""
    df = err.copy()
    df['_year'] = years.to_numpy()
    by_year_sum = df.groupby('_year').sum()
    by_year_n = df.groupby('_year').size()
    cum_sum = by_year_sum.cumsum().shift(1)
    cum_n = by_year_n.cumsum().shift(1)
    chosen, sel_sum, def_sum, n_used = {}, 0.0, 0.0, 0
    for y in by_year_sum.index:
        if pd.isna(cum_n.loc[y]) or cum_n.loc[y] < MIN_SELECTION_ITEMS:
            continue
        pick = (cum_sum.loc[y] / cum_n.loc[y]).idxmin()
        chosen[int(y)] = pick
        sel_sum += by_year_sum.loc[y, pick]
        def_sum += by_year_sum.loc[y, default]
        n_used += by_year_n.loc[y]
    picks = pd.Series(list(chosen.values()))
    return {
        'years_evaluated': len(chosen),
        'n_units': int(n_used),
        'mse_default': def_sum / n_used if n_used else None,
        'mse_walk_forward_selected': sel_sum / n_used if n_used else None,
        'improvement_pct': 100 * (1 - sel_sum / def_sum) if def_sum else None,
        'most_chosen': picks.value_counts().head(3).to_dict() if len(picks) else {},
        'chosen_last_5_years': dict(list(chosen.items())[-5:]),
    }


def era_table(err: pd.DataFrame, years: pd.Series) -> dict:
    """Mean error per setting within each third of the items (by release)."""
    cut = pd.qcut(years.rank(method='first'), 3, labels=['early', 'middle', 'late'])
    eras = {}
    for era, g in err.groupby(cut.to_numpy(), observed=True):
        y = years[cut == era]
        eras[f'{era} ({int(y.min())}-{int(y.max())})'] = g.mean().to_dict()
    return eras


def effects_test(items, reviews):
    rel = items.set_index('movie_slug')['release']
    n = reviews.groupby('movie_slug').size()
    rv = reviews[reviews['movie_slug'].isin(n[n >= MIN_REVIEWS].index)].copy()
    rv['_d'] = rv['movie_slug'].map(rel)
    has_critics = rv['critic_slug'].notna().any()
    shrinks = SHRINKAGE_NS if has_critics else [float('inf')]

    cols = {'no correction': loo_errors(rv, np.zeros(len(rv)))}
    for h in EFFECT_HALFLIVES:
        oe = quiet(compute_outlet_effects, reviews, items, h)
        ce = quiet(compute_critic_effects_hierarchical, reviews, items, oe, h, DEFAULT_EFFECTS[1])
        look = asof_lookup(rv, ce, oe)
        for s in shrinks:
            cols[(h, s)] = loo_errors(rv, review_effects(look, s))
        print(f"    effect half-life {h}: done")
    err = pd.DataFrame(cols)
    err.columns = [c if isinstance(c, str) else f'hl={c[0]:g} n={c[1]:g}' for c in err.columns]
    # One unit per item (mean over its reviews), so heavily reviewed items don't dominate
    item_err = err.groupby(rv['movie_slug'].to_numpy()).mean()
    years = item_err.index.map(rel).year.to_series(index=item_err.index)
    default = f'hl={DEFAULT_EFFECTS[0]:g} n={DEFAULT_EFFECTS[1] if has_critics else float("inf"):g}'
    return summarize(item_err, years, default)


def prior_test(items, reviews, cfg):
    rel = items.set_index('movie_slug')['release']
    oe = quiet(compute_outlet_effects, reviews, items, DEFAULT_EFFECTS[0])
    ce = quiet(compute_critic_effects_hierarchical, reviews, items, oe, *DEFAULT_EFFECTS)
    rv = reviews[['movie_slug', 'score', 'critic_slug', 'outlet']].copy()
    rv['_d'] = rv['movie_slug'].map(rel)
    rv['adj'] = rv['score'].to_numpy(dtype=float) - review_effects(asof_lookup(rv, ce, oe), DEFAULT_EFFECTS[1])
    n = rv.groupby('movie_slug').size()

    priors = {}
    for h in PRIOR_HALFLIVES:
        sp = quiet(compute_shrinkage_params_ewa, reviews, items, halflife_days=h,
                   coverage_prior=bool(cfg.get('coverage_prior')))
        sp = sp.sort_values('date').rename(columns={'date': 'release'})
        it = items[['movie_slug', 'release']].sort_values('release', kind='stable')
        priors[h] = pd.merge_asof(it, sp, on='release', direction='backward').set_index('movie_slug')
    ok = pd.concat([p[['grand_mean', 'tau_sq', 'sigma_sq']].notna().all(axis=1) for p in priors.values()],
                   axis=1).all(axis=1)
    eligible = n[(n >= SUBSAMPLE_MIN_N) & n.index.isin(ok[ok].index)].index
    rv_e = rv[rv['movie_slug'].isin(eligible)]

    rng = np.random.default_rng(0)
    k = SUBSAMPLE_K
    draws = []
    for _ in range(SUBSAMPLE_DRAWS):
        r = rv_e.assign(_u=rng.random(len(rv_e))).sort_values(['movie_slug', '_u'])
        r['_rank'] = r.groupby('movie_slug').cumcount()
        obs = r[r['_rank'] < k].groupby('movie_slug')['adj'].mean()
        held = r[r['_rank'] >= k].groupby('movie_slug')['adj'].mean()
        row = {'no shrinkage': (obs - held) ** 2}
        for h, p in priors.items():
            p = p.loc[obs.index]
            B = (p['sigma_sq'] / k) / (p['sigma_sq'] / k + p['tau_sq'])
            gm = p['grand_mean']
            if cfg.get('coverage_prior'):
                gm = gm + p['coverage_slope'].fillna(0) * (np.log(n.loc[obs.index]) - p['mean_log_n']).fillna(0)
            row[f'hl={h:g}'] = (B * gm + (1 - B) * obs - held) ** 2
        draws.append(pd.DataFrame(row))
    err = pd.concat(draws).groupby(level=0).mean()     # one unit per item, averaged over draws
    years = err.index.map(rel).year.to_series(index=err.index)
    return summarize(err, years, f'hl={DEFAULT_PRIOR:g}')


def summarize(err, years, default):
    mse = err.mean()
    best = mse.idxmin()
    d = err.sub(err[default], axis=0)
    se = d.std() / np.sqrt(len(d))
    return {
        'n_items': int(len(err)),
        'default': default,
        'mse': mse.round(3).to_dict(),
        'vs_default_pct': (100 * (mse / mse[default] - 1)).round(2).to_dict(),
        'vs_default_t': (d.mean() / se.replace(0, np.nan)).round(1).to_dict(),
        'hindsight_best': best,
        'hindsight_best_vs_default_pct': round(float(100 * (mse[best] / mse[default] - 1)), 2),
        'by_era_mse': {k: {c: round(v, 3) for c, v in row.items()} for k, row in era_table(err, years).items()},
        'walk_forward_selection': walk_forward_selection(err.drop(columns=[c for c in err.columns
                                                                            if not c.startswith('hl=')]),
                                                         years, default),
    }


def main():
    p = argparse.ArgumentParser(description='Walk-forward validation of half-lives and critic shrinkage')
    p.add_argument('--categories', nargs='*', default=None)
    p.add_argument('--out', default=None, help='JSON output path (default: print only)')
    args = p.parse_args()
    with open(CONFIG_PATH) as f:
        config = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    out = {}
    for cat in args.categories or list(config):
        cfg = config[cat]
        print(f"\n=== {cat}")
        items, reviews = load(cfg)
        res = {'effects': effects_test(items, reviews), 'prior': prior_test(items, reviews, cfg)}
        for name, r in res.items():
            w = r['walk_forward_selection']
            print(f"  {name}: default {r['default']}; hindsight best {r['hindsight_best']} "
                  f"({r['hindsight_best_vs_default_pct']:+.2f}% MSE); walk-forward selection "
                  f"{-w['improvement_pct']:+.2f}% vs default over {w['years_evaluated']} years, "
                  f"most chosen {w['most_chosen']}")
        out[cat] = res
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == '__main__':
    main()
