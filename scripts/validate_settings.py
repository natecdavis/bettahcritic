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

Uncertainty. Errors are correlated: every review by one outlet shares that
outlet's fitted effect, and every item released in the same period shares the
same prior. So standard errors come from a pigeonhole (product-weight)
bootstrap (Owen 2007, Ann. Appl. Stat. 1:386): each replicate gives every item,
every outlet and every release year an independent Poisson(1) weight, and a
review counts with the product of its weights. This is conservative (it
slightly overstates variance) but respects the crossed clustering. The effects
test uses item x outlet x year; the prior test, whose units are items, uses
item x year. On top of the bootstrap:
  - t-stats and Holm-adjusted p-values for every grid setting against the
    default (within each test, and across every test and category at the end;
    the no-correction / no-shrinkage baselines are references, left out);
  - a model confidence set (Hansen, Lunde & Nason 2011, Econometrica 79:453),
    range statistic T_R at 10%: the settings that cannot be told apart from
    the best;
  - the minimum detectable effect (2.8 standard errors, i.e. 80% power at a
    two-sided 5% test) in % of the default's error;
  - standard errors for the walk-forward selection gain and the era table.

Calibration (prior test only). Squared error scores only the point estimate,
so it cannot tell whether tau^2 and sigma^2 give uncertainty of the right size.
The normal-normal model also predicts a distribution for the held-out mean:
N(B*m0 + (1-B)*obs, (1-B)*sigma^2/k + sigma^2/m), m = number of held-out
reviews. It is scored with CRPS and log score (proper scoring rules; Gneiting &
Raftery 2007, JASA 102:359), the mean squared z-score (1 if calibrated), the
coverage of central 50/80/90% intervals and a 10-bin PIT histogram (flat if
calibrated).

Choosing the grid point with the lowest error over all years would be the
in-sample selection the validation is meant to avoid. So each test also runs
a walk-forward *selection*: in each release year, use whichever setting had
the lowest error on items released in earlier years, and compare its error in
that year with the current default's. The hindsight-best setting is reported
only for reference.

Usage:
    python scripts/validate_settings.py                    # all categories
    python scripts/validate_settings.py --categories games movies
    python scripts/validate_settings.py --boot 500 --out /tmp/validate.json
"""

import argparse
import contextlib
import io
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import norm

from compute_hierarchical_effects import compute_critic_effects_hierarchical, compute_outlet_effects
from metacritic_adjusted_scores_v2 import compute_shrinkage_params_ewa
from pipeline_io import load_items_and_reviews
from joint_effects import fit_joint_effects, joint_review_effects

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
N_BOOT = 200             # pigeonhole bootstrap replicates (--boot)
MCS_ALPHA = 0.10         # model confidence set level
MDE_Z = 2.8              # 1.96 + 0.84: 80% power at a two-sided 5% test
DENOISED = f'denoised hl={DEFAULT_PRIOR:g}'   # --denoised-tau variant (method sweep #1)
GATE_FROM_YEAR = 2025    # pre-registered gate: items released 2025-2026 only
PLANNED_COMPARISONS = 10  # method sweep budget: 2 tests x 5 categories (Bonferroni)
JOINT = 'joint ridge'    # --joint-ridge variant (method sweep #2)
JOINT_T_MAX = -3.0       # pre-registered: clustered t below -3 on the full period
MOVEMENT_CAP = 1.0       # pre-registered (owner): mean |change| of movie scores, points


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


def selection_core(year_sum: np.ndarray, year_n: np.ndarray, default_idx: int):
    """year_sum: (n_years, n_settings) error sums by release year (sorted);
    year_n: (n_years,) unit counts (or bootstrap weights). Each year uses the
    setting with the lowest mean error over all earlier years. Returns the
    picks (index per year, -1 = not evaluated) and the selected / default
    error sums and the units used."""
    cum_sum = np.cumsum(year_sum, axis=0) - year_sum
    cum_n = np.cumsum(year_n) - year_n
    picks = np.full(len(year_n), -1)
    ok = cum_n >= MIN_SELECTION_ITEMS
    picks[ok] = np.argmin(cum_sum[ok] / cum_n[ok, None], axis=1)
    rows = np.flatnonzero(ok)
    sel_sum = year_sum[rows, picks[rows]].sum()
    def_sum = year_sum[rows, default_idx].sum()
    return picks, sel_sum, def_sum, year_n[rows].sum()


def walk_forward_selection(err: pd.DataFrame, years: pd.Series, default) -> dict:
    """err: one row per evaluation unit, one column per setting. Each year uses
    the setting with the lowest mean error over all earlier years."""
    df = err.copy()
    df['_year'] = years.to_numpy()
    by_year_sum = df.groupby('_year').sum()
    by_year_n = df.groupby('_year').size()
    picks_idx, sel_sum, def_sum, n_used = selection_core(
        by_year_sum.to_numpy(dtype=float), by_year_n.to_numpy(dtype=float),
        list(err.columns).index(default))
    chosen = {int(y): err.columns[i] for y, i in zip(by_year_sum.index, picks_idx) if i >= 0}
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


def effects_test(items, reviews, n_boot, rng, joint_ridge=False):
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
        if h == DEFAULT_EFFECTS[0]:
            default_oe, default_ce = oe, ce
        look = asof_lookup(rv, ce, oe)
        for s in shrinks:
            cols[(h, s)] = loo_errors(rv, review_effects(look, s))
        print(f"    effect half-life {h}: done")
    if joint_ridge:
        joint_oe, joint_ce, joint_info = fit_joint_effects(reviews, rel)
        cols[JOINT] = loo_errors(rv, joint_review_effects(rv, joint_oe, joint_ce))
        print(f"    joint ridge: done {joint_info}")
    err = pd.DataFrame(cols)
    err.columns = [c if isinstance(c, str) else f'hl={c[0]:g} n={c[1]:g}' for c in err.columns]
    # One unit per item (mean over its reviews), so heavily reviewed items don't dominate
    item_err = err.groupby(rv['movie_slug'].to_numpy()).mean()
    years = item_err.index.map(rel).year.to_series(index=item_err.index)
    default = f'hl={DEFAULT_EFFECTS[0]:g} n={DEFAULT_EFFECTS[1] if has_critics else float("inf"):g}'
    # Bootstrap structure: review -> item row, review -> outlet code
    item_code = pd.Index(item_err.index).get_indexer(rv['movie_slug'])
    outlet_code = pd.factorize(rv['outlet'].fillna(''))[0]
    replicates = review_level_replicates(err.to_numpy(dtype=float), item_code, outlet_code,
                                         years.to_numpy(), n_boot, rng)
    result = summarize(item_err, years, default, replicates)
    if joint_ridge:
        # Score movement over every item with reviews: adjusted mean = mean(score - effect),
        # so the change is the item's mean of (current effect - joint effect)
        allrv = reviews[['movie_slug', 'critic_slug', 'outlet']].copy()
        allrv['_d'] = allrv['movie_slug'].map(rel)
        allrv = allrv.dropna(subset=['_d'])
        cur = review_effects(asof_lookup(allrv, default_ce, default_oe),
                             DEFAULT_EFFECTS[1] if has_critics else float('inf'))
        new = joint_review_effects(allrv, joint_oe, joint_ce)
        move = pd.Series(cur - new).groupby(allrv['movie_slug'].to_numpy()).mean()
        late = years.to_numpy() >= GATE_FROM_YEAR
        mse_late = item_err.loc[late, [JOINT, default]].mean()
        t = result['vs_default_t'][JOINT]
        crit = {'full_period_t_below_-3': bool(t < JOINT_T_MAX),
                f'not_worse_{GATE_FROM_YEAR}+': bool(mse_late[JOINT] <= mse_late[default])}
        result['joint_ridge_test'] = {
            'fit': joint_info,
            'full_vs_current_pct': result['vs_default_pct'][JOINT],
            'full_vs_current_pct_se': result['vs_default_pct_se'][JOINT],
            'full_t': t,
            'p_bonferroni': round(min(1.0, result['vs_default_p'][JOINT] * PLANNED_COMPARISONS), 4),
            f'{GATE_FROM_YEAR}+_n_items': int(late.sum()),
            f'{GATE_FROM_YEAR}+_vs_current_pct': round(float(100 * (mse_late[JOINT] / mse_late[default] - 1)), 3),
            'score_change_mean_abs': round(float(move.abs().mean()), 3),
            'score_change_mean_signed': round(float(move.mean()), 3),
            'score_change_max_abs': round(float(move.abs().max()), 2),
            'score_change_p95_abs': round(float(move.abs().quantile(0.95)), 2),
            'criteria': crit,
            'passes': all(crit.values()),
        }
    return result


def prior_test(items, reviews, cfg, n_boot, rng, denoised_tau=False):
    rel = items.set_index('movie_slug')['release']
    oe = quiet(compute_outlet_effects, reviews, items, DEFAULT_EFFECTS[0])
    ce = quiet(compute_critic_effects_hierarchical, reviews, items, oe, *DEFAULT_EFFECTS)
    rv = reviews[['movie_slug', 'score', 'critic_slug', 'outlet']].copy()
    rv['_d'] = rv['movie_slug'].map(rel)
    rv['adj'] = rv['score'].to_numpy(dtype=float) - review_effects(asof_lookup(rv, ce, oe), DEFAULT_EFFECTS[1])
    n = rv.groupby('movie_slug').size()

    specs = {f'hl={h:g}': dict(halflife_days=h) for h in PRIOR_HALFLIVES}
    if denoised_tau:
        # Prior from the bias-corrected scores themselves, tau² de-noised
        specs[DENOISED] = dict(halflife_days=DEFAULT_PRIOR, adjusted_reviews=rv[['movie_slug', 'adj']])
    priors = {}
    it = items[['movie_slug', 'release']].sort_values('release', kind='stable')
    for name, kw in specs.items():
        sp = quiet(compute_shrinkage_params_ewa, reviews, items,
                   coverage_prior=bool(cfg.get('coverage_prior')), **kw)
        sp = sp.sort_values('date').rename(columns={'date': 'release'})
        priors[name] = pd.merge_asof(it, sp, on='release', direction='backward').set_index('movie_slug')
    ok = pd.concat([p[['grand_mean', 'tau_sq', 'sigma_sq']].notna().all(axis=1) for p in priors.values()],
                   axis=1).all(axis=1)
    eligible = n[(n >= SUBSAMPLE_MIN_N) & n.index.isin(ok[ok].index)].index
    rv_e = rv[rv['movie_slug'].isin(eligible)]

    draw_rng = np.random.default_rng(0)
    k = SUBSAMPLE_K
    draws, cal_draws = [], []
    for _ in range(SUBSAMPLE_DRAWS):
        r = rv_e.assign(_u=draw_rng.random(len(rv_e))).sort_values(['movie_slug', '_u'])
        r['_rank'] = r.groupby('movie_slug').cumcount()
        obs = r[r['_rank'] < k].groupby('movie_slug')['adj'].mean()
        held = r[r['_rank'] >= k].groupby('movie_slug')['adj'].mean()
        m_held = (n.loc[obs.index] - k).to_numpy(dtype=float)
        row = {'no shrinkage': (obs - held) ** 2}
        cal = {}
        for name, p in priors.items():
            p = p.loc[obs.index]
            B = (p['sigma_sq'] / k) / (p['sigma_sq'] / k + p['tau_sq'])
            gm = p['grand_mean']
            if cfg.get('coverage_prior'):
                gm = gm + p['coverage_slope'].fillna(0) * (np.log(n.loc[obs.index]) - p['mean_log_n']).fillna(0)
            mu = B * gm + (1 - B) * obs
            row[name] = (mu - held) ** 2
            sd = np.sqrt((1 - B) * p['sigma_sq'] / k + p['sigma_sq'] / m_held)
            cal[name] = gaussian_scores(held.to_numpy(), mu.to_numpy(), sd.to_numpy())
        p = priors[f'hl={DEFAULT_PRIOR:g}'].loc[obs.index]
        sd0 = np.sqrt(p['sigma_sq'] / k + p['sigma_sq'] / m_held)
        cal['no shrinkage'] = gaussian_scores(held.to_numpy(), obs.to_numpy(), sd0.to_numpy())
        draws.append(pd.DataFrame(row))
        cal_draws.append((obs.index, cal))
    err = pd.concat(draws).groupby(level=0).mean()     # one unit per item, averaged over draws
    years = err.index.map(rel).year.to_series(index=err.index)
    item_code = pd.Index(err.index).get_indexer
    weights = list(item_level_replicates(len(err), years.to_numpy(), n_boot, rng))
    E = err.to_numpy(dtype=float)
    result = summarize(err, years, f'hl={DEFAULT_PRIOR:g}', ((E, w) for w in weights))
    result['calibration'] = calibration_summary(cal_draws, err.index, item_code,
                                                f'hl={DEFAULT_PRIOR:g}', weights)
    if denoised_tau:
        result['denoised_tau_test'] = denoised_gate(err, years, cal_draws, item_code, weights)
    return result


def denoised_gate(err, years, cal_draws, item_code, weights):
    """Pre-registered comparison (docs/sweeps/method_sweep_2026-12-15.md):
    de-noised prior vs current, both at the default half-life. Gate period =
    items released GATE_FROM_YEAR or later; the full period is secondary."""
    base, var = f'hl={DEFAULT_PRIOR:g}', DENOISED
    n_units = len(err)
    crps = {s: np.zeros(n_units) for s in (base, var)}
    cnt = np.zeros(n_units)
    pit_units, pits = [], {s: [] for s in (base, var)}
    for idx, cal in cal_draws:
        code = item_code(idx)
        np.add.at(cnt, code, 1)
        pit_units.append(code)
        for s in (base, var):
            np.add.at(crps[s], code, np.asarray(cal[s]['crps'], dtype=float))
            pits[s].append(np.asarray(cal[s]['pit']))
    crps = {s: v / cnt for s, v in crps.items()}
    pit_units = np.concatenate(pit_units)
    pits = {s: np.concatenate(v) for s, v in pits.items()}
    yr = years.to_numpy()
    out = {}
    for period, mask in [(f'gate ({GATE_FROM_YEAR}+)', yr >= GATE_FROM_YEAR), ('full (secondary)', np.ones(n_units, bool))]:
        res = {'n_items': int(mask.sum())}
        if mask.sum() == 0:
            out[period] = res
            continue
        pm = mask[pit_units]
        for s in (base, var):
            h = np.histogram(pits[s][pm], bins=10, range=(0, 1))[0]
            res[s] = {'mse': round(float(err.loc[mask, s].mean()), 4),
                      'crps': round(float(crps[s][mask].mean()), 4),
                      'pit_l1': round(float(np.abs(h / h.sum() - 0.1).sum()), 4),
                      'pit_hist': [round(float(x), 3) for x in h / h.sum()]}
        d = crps[var][mask] - crps[base][mask]
        boot = np.array([(w[mask] @ d) / w[mask].sum() for w in weights if w[mask].sum() > 0])
        se = boot.std()
        t = float(d.mean() / se) if se > 0 else np.nan
        p = float(2 * norm.sf(abs(t)))
        mse_pct = 100 * (res[var]['mse'] / res[base]['mse'] - 1)
        res.update({
            'crps_vs_current_pct': round(float(100 * (res[var]['crps'] / res[base]['crps'] - 1)), 3),
            'crps_t': round(t, 2),
            'crps_p_bonferroni': round(min(1.0, p * PLANNED_COMPARISONS), 4),
            'mse_vs_current_pct': round(float(mse_pct), 3),
            'criteria': {'crps_lower': res[var]['crps'] < res[base]['crps'],
                         'pit_flatter': res[var]['pit_l1'] < res[base]['pit_l1'],
                         'mse_not_worse_0.1pct': mse_pct <= 0.1},
        })
        res['passes'] = all(res['criteria'].values())
        out[period] = res
    return out


def poisson_weights(n_levels, n_boot, rng):
    return rng.poisson(1.0, size=(n_boot, n_levels)).astype(float)


def item_level_replicates(n_items, years, n_boot, rng):
    """Yield one weight vector per replicate: item weight x release-year weight."""
    year_code = pd.factorize(years)[0]
    wi = poisson_weights(n_items, n_boot, rng)
    wy = poisson_weights(year_code.max() + 1, n_boot, rng)
    for b in range(n_boot):
        yield wi[b] * wy[b, year_code]


def review_level_replicates(rev_err, item_code, outlet_code, item_years, n_boot, rng):
    """Yield (item_err, item_weight) per replicate. Within an item, reviews are
    weighted by their outlet's bootstrap weight; the item itself gets item x
    release-year weight. Items whose reviews all got outlet weight 0 drop out."""
    n_items = len(item_years)
    year_code = pd.factorize(item_years)[0]
    wi = poisson_weights(n_items, n_boot, rng)
    wy = poisson_weights(year_code.max() + 1, n_boot, rng)
    wo = poisson_weights(outlet_code.max() + 1, n_boot, rng)
    cols = np.arange(len(item_code))
    for b in range(n_boot):
        w_rev = wo[b, outlet_code]
        M = sparse.csr_matrix((w_rev, (item_code, cols)), shape=(n_items, len(item_code)))
        tot = np.asarray(M.sum(axis=1)).ravel()
        with np.errstate(invalid='ignore', divide='ignore'):
            ie = (M @ rev_err) / tot[:, None]
        w_item = np.where(tot > 0, wi[b] * wy[b, year_code], 0.0)
        yield np.nan_to_num(ie), w_item


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values."""
    keys = [k for k, v in pvals.items() if v is not None and not np.isnan(v)]
    order = sorted(keys, key=lambda k: pvals[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def model_confidence_set(point: np.ndarray, boot: np.ndarray, names, alpha=MCS_ALPHA) -> dict:
    """Hansen-Lunde-Nason MCS with the range statistic T_R = max |d_ij|/se_ij
    over pairs. point: (S,) mean losses; boot: (B, S) bootstrap mean losses.
    While the hypothesis "all surviving settings are equally good" is
    rejected, drop the setting with the largest max_j t_ij. Returns the
    surviving set and each setting's MCS p-value."""
    d = point[:, None] - point[None, :]
    db = boot[:, :, None] - boot[:, None, :]
    se = db.std(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        t = np.where(se > 0, d / se, 0.0)
        t_star = np.where(se > 0, (db - d) / se, 0.0)
    alive = list(range(len(names)))
    pvals, p_run = {}, 0.0
    while len(alive) > 1:
        sub = np.ix_(alive, alive)
        T = np.abs(t[sub]).max()
        Tb = np.abs(t_star[(slice(None),) + sub]).reshape(len(boot), -1).max(axis=1)
        p_run = max(p_run, float(np.mean(Tb >= T)))
        if p_run >= alpha:
            break
        worst = alive[int(np.argmax(t[sub].max(axis=1)))]
        pvals[names[worst]] = round(p_run, 3)
        alive.remove(worst)
    for i in alive:
        pvals[names[i]] = 1.0 if len(alive) == 1 else round(p_run, 3)
    return {'alpha': alpha, 'statistic': 'T_R', 'set': [names[i] for i in alive], 'p_values': pvals}


def summarize(err, years, default, replicates):
    """replicates: iterable of (unit_err array aligned with err, unit weights)."""
    mse = err.mean()
    best = mse.idxmin()
    d = err.sub(err[default], axis=0)
    se_naive = d.std() / np.sqrt(len(d))
    names = list(err.columns)
    di = names.index(default)
    grid = [i for i, c in enumerate(names) if c.startswith('hl=')]
    grid_names = [names[i] for i in grid]
    gdi = grid.index(di)

    yr = years.to_numpy()
    year_vals, year_code = np.unique(yr, return_inverse=True)
    cut = pd.qcut(years.rank(method='first'), 3, labels=['early', 'middle', 'late']).to_numpy()
    era_labels = {era: f'{era} ({int(yr[cut == era].min())}-{int(yr[cut == era].max())})'
                  for era in ['early', 'middle', 'late']}

    boot_mean, boot_sel, boot_era = [], [], {e: [] for e in era_labels}
    for E, w in replicates:
        W = w.sum()
        boot_mean.append(w @ E / W)
        ys = np.zeros((len(year_vals), E.shape[1]))
        np.add.at(ys, year_code, w[:, None] * E)
        yn = np.bincount(year_code, weights=w, minlength=len(year_vals))
        _, sel, dsum, _ = selection_core(ys[:, grid], yn, gdi)
        boot_sel.append(100 * (1 - sel / dsum) if dsum else np.nan)
        for e in era_labels:
            m = cut == e
            we = w[m]
            boot_era[e].append(we @ E[m] / we.sum() if we.sum() > 0 else np.full(E.shape[1], np.nan))
    boot_mean = np.array(boot_mean)
    boot_d = boot_mean - boot_mean[:, [di]]
    se = pd.Series(boot_d.std(axis=0), index=names)
    t = d.mean() / se.replace(0, np.nan)
    p = pd.Series(2 * norm.sf(np.abs(t.to_numpy())), index=names)
    p_dict = {k: float(v) for k, v in p.items() if k != default and not np.isnan(v)}
    p_holm = holm({k: v for k, v in p_dict.items() if k.startswith('hl=')})  # baselines are references
    pct_se = 100 * se / mse[default]

    era_out = {}
    for e, lab in era_labels.items():
        be = np.array(boot_era[e])
        m = cut == e
        em = err[m].mean()
        era_out[lab] = {
            c: {'mse': round(float(em[c]), 3),
                'vs_default_pct': round(float(100 * (em[c] / em[default] - 1)), 2),
                'vs_default_pct_se': round(float(100 * np.nanstd(be[:, i] - be[:, di]) / em[default]), 2)}
            for i, c in enumerate(names)}

    wf = walk_forward_selection(err[grid_names], years, default)
    boot_sel = np.array(boot_sel)
    wf['improvement_pct_se'] = round(float(np.nanstd(boot_sel)), 3)
    wf['improvement_pct_ci90'] = [round(float(x), 3) for x in np.nanpercentile(boot_sel, [5, 95])]

    return {
        'n_items': int(len(err)),
        'default': default,
        'n_boot': int(len(boot_mean)),
        'mse': mse.round(3).to_dict(),
        'vs_default_pct': (100 * (mse / mse[default] - 1)).round(2).to_dict(),
        'vs_default_pct_se': pct_se.round(3).to_dict(),
        'vs_default_t': t.round(1).to_dict(),
        'vs_default_t_naive': (d.mean() / se_naive.replace(0, np.nan)).round(1).to_dict(),
        'vs_default_p': {k: float(f'{v:.3g}') for k, v in p_dict.items()},
        'vs_default_p_holm': {k: float(f'{v:.3g}') for k, v in p_holm.items()},   # grid settings only
        'mde_pct': round(float(MDE_Z * np.nanmedian(pct_se.drop(default).to_numpy())), 3),
        'hindsight_best': best,
        'hindsight_best_vs_default_pct': round(float(100 * (mse[best] / mse[default] - 1)), 2),
        'model_confidence_set': model_confidence_set(mse[grid_names].to_numpy(),
                                                     boot_mean[:, grid], grid_names),
        'by_era': era_out,
        'walk_forward_selection': wf,
    }


def gaussian_scores(y, mu, sd):
    """Per-unit Gaussian predictive scores: CRPS, log score (negative log
    density, lower is better), z^2, PIT and central-interval hits."""
    z = (y - mu) / sd
    crps = sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    pit = norm.cdf(z)
    return {'crps': crps, 'log_score': -norm.logpdf(y, mu, sd), 'z2': z ** 2, 'pit': pit,
            'cover50': np.abs(z) <= norm.ppf(0.75), 'cover80': np.abs(z) <= norm.ppf(0.90),
            'cover90': np.abs(z) <= norm.ppf(0.95)}


def calibration_summary(cal_draws, units, item_code, default, weights):
    """Average each score over draws per item, then over items; bootstrap SE
    of the CRPS difference from the default; PIT histogram over all draws."""
    settings = list(cal_draws[0][1])
    n_units = len(units)
    per_item = {s: {} for s in settings}
    pits = {s: [] for s in settings}
    for idx, cal in cal_draws:
        code = item_code(idx)
        for s in settings:
            for metric, v in cal[s].items():
                if metric == 'pit':
                    pits[s].append(np.asarray(v))
                    continue
                acc = per_item[s].setdefault(metric, [np.zeros(n_units), np.zeros(n_units)])
                np.add.at(acc[0], code, np.asarray(v, dtype=float))
                np.add.at(acc[1], code, 1)
    means = {s: {m: a[0] / a[1] for m, a in per_item[s].items()} for s in settings}
    crps = np.column_stack([means[s]['crps'] for s in settings])
    point = crps.mean(axis=0)
    di = settings.index(default)
    boot = np.array([w @ crps / w.sum() for w in weights])
    se = (boot - boot[:, [di]]).std(axis=0)
    out = {}
    for i, s in enumerate(settings):
        hist = np.histogram(np.concatenate(pits[s]), bins=10, range=(0, 1))[0]
        out[s] = {
            'crps': round(float(point[i]), 4),
            'crps_vs_default_pct': round(float(100 * (point[i] / point[di] - 1)), 2),
            'crps_vs_default_t': (round(float((point[i] - point[di]) / se[i]), 1) if se[i] > 0 else None),
            'log_score': round(float(means[s]['log_score'].mean()), 4),
            'mean_z2': round(float(means[s]['z2'].mean()), 3),
            'coverage_50': round(float(means[s]['cover50'].mean()), 3),
            'coverage_80': round(float(means[s]['cover80'].mean()), 3),
            'coverage_90': round(float(means[s]['cover90'].mean()), 3),
            'pit_hist': [round(float(x), 3) for x in hist / hist.sum()],
        }
    return out


def main():
    p = argparse.ArgumentParser(description='Walk-forward validation of half-lives and critic shrinkage')
    p.add_argument('--categories', nargs='*', default=None)
    p.add_argument('--out', default=None, help='JSON output path (default: print only)')
    p.add_argument('--boot', type=int, default=N_BOOT, help='bootstrap replicates (default %(default)s)')
    p.add_argument('--seed', type=int, default=1, help='bootstrap seed')
    p.add_argument('--joint-ridge', action='store_true',
                   help='also run the pre-registered joint crossed-effects ridge test (method sweep #2)')
    p.add_argument('--denoised-tau', action='store_true',
                   help='also run the pre-registered de-noised tau^2 test (method sweep #1)')
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    with open(CONFIG_PATH) as f:
        config = {k: v for k, v in json.load(f).items() if not k.startswith('_')}
    out = {}
    for cat in args.categories or list(config):
        cfg = config[cat]
        print(f"\n=== {cat}")
        items, reviews = load(cfg)
        res = {'effects': effects_test(items, reviews, args.boot, rng, args.joint_ridge),
               'prior': prior_test(items, reviews, cfg, args.boot, rng, args.denoised_tau)}
        for name, r in res.items():
            w = r['walk_forward_selection']
            b = r['hindsight_best']
            print(f"  {name}: default {r['default']}; hindsight best {b} "
                  f"({r['hindsight_best_vs_default_pct']:+.2f}% MSE, se {r['vs_default_pct_se'][b]:.2f}, "
                  f"Holm p {r['vs_default_p_holm'].get(b, float('nan')):.3g}); walk-forward selection "
                  f"{-w['improvement_pct']:+.2f}% (se {w['improvement_pct_se']:.2f}) vs default over "
                  f"{w['years_evaluated']} years, most chosen {w['most_chosen']}")
            print(f"    MDE {r['mde_pct']:.2f}%; model confidence set ({len(r['model_confidence_set']['set'])}"
                  f" of {len(r['model_confidence_set']['p_values'])}): {r['model_confidence_set']['set']}")
            if 'calibration' in r:
                c = r['calibration'][r['default']]
                print(f"    calibration of default: mean z^2 {c['mean_z2']:.2f} (1 = calibrated), "
                      f"coverage 50/80/90% = {c['coverage_50']:.2f}/{c['coverage_80']:.2f}/{c['coverage_90']:.2f}, "
                      f"PIT {c['pit_hist']}")
        if 'joint_ridge_test' in res['effects']:
            g = res['effects']['joint_ridge_test']
            print(f"    joint ridge: full {g['full_vs_current_pct']:+.3f}% (se {g['full_vs_current_pct_se']:.3f}, "
                  f"t {g['full_t']}), {GATE_FROM_YEAR}+ {g[f'{GATE_FROM_YEAR}+_vs_current_pct']:+.3f}% "
                  f"({g[f'{GATE_FROM_YEAR}+_n_items']} items); score change mean |{g['score_change_mean_abs']}| "
                  f"(signed {g['score_change_mean_signed']}, p95 {g['score_change_p95_abs']}, max {g['score_change_max_abs']}): "
                  f"{'PASS' if g['passes'] else 'fail'} {g['criteria']}")
        if 'denoised_tau_test' in res['prior']:
            for period, g in res['prior']['denoised_tau_test'].items():
                if 'passes' not in g:
                    continue
                print(f"    de-noised tau^2, {period}, {g['n_items']} items: CRPS {g['crps_vs_current_pct']:+.3f}% "
                      f"(t {g['crps_t']}), PIT L1 {g[f'hl={DEFAULT_PRIOR:g}']['pit_l1']:.3f} -> "
                      f"{g[DENOISED]['pit_l1']:.3f}, MSE {g['mse_vs_current_pct']:+.3f}%: "
                      f"{'PASS' if g['passes'] else 'fail'} {g['criteria']}")
        out[cat] = res
    if args.joint_ridge:
        gates = {c: r['effects']['joint_ridge_test'] for c, r in out.items()}
        n_pass = sum(g['passes'] for g in gates.values())
        mv = gates['movies']['score_change_mean_abs'] if 'movies' in gates else None
        ok = n_pass >= 3 and mv is not None and mv <= MOVEMENT_CAP
        out['_joint_ridge_verdict'] = {'categories_passing': n_pass, 'of': len(gates), 'needed': 3,
                                       'movies_score_change_mean_abs': mv, 'cap': MOVEMENT_CAP, 'passes': ok}
        print(f"\nJoint ridge gate: {n_pass} of {len(gates)} categories pass (needed 3); movies mean "
              f"|score change| {mv} (cap {MOVEMENT_CAP}): {'PASS' if ok else 'FAIL'}")
    if args.denoised_tau:
        gates = {c: r['prior']['denoised_tau_test'] for c, r in out.items()}
        key = f'gate ({GATE_FROM_YEAR}+)'
        n_pass = sum(bool(g[key].get('passes')) for g in gates.values())
        out['_denoised_tau_verdict'] = {'categories_passing': n_pass, 'of': len(gates),
                                        'needed': 4, 'passes': n_pass >= 4}
        print(f"\nDe-noised tau^2 gate: {n_pass} of {len(gates)} categories pass (needed 4): "
              f"{'PASS' if n_pass >= 4 else 'FAIL'}")
    # Holm across every test, category and setting compared with its default
    # (grid settings only; the no-correction / no-shrinkage baselines are references)
    family, sign = {}, {}
    for cat, res in out.items():
        if cat.startswith('_'):
            continue
        for name, r in res.items():
            for s, p in r['vs_default_p'].items():
                if s.startswith('hl='):
                    family[f'{cat}/{name}/{s}'] = p
                    sign[f'{cat}/{name}/{s}'] = r['vs_default_pct'][s]
    adj = holm(family)
    better = {k: round(v, 4) for k, v in adj.items() if v < 0.05 and sign[k] < 0}
    worse = {k: round(v, 4) for k, v in adj.items() if v < 0.05 and sign[k] > 0}
    out['_multiplicity'] = {'family_size': len(family), 'holm_better_than_default_at_5pct': better,
                            'holm_worse_than_default_at_5pct': worse}
    print(f"\nHolm across all {len(family)} grid comparisons with the default: "
          f"{len(better)} significantly better" + (f" {sorted(better)}" if better else '') +
          f", {len(worse)} significantly worse")
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == '__main__':
    main()
