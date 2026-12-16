"""
Joint crossed-effects ridge for outlet and critic effects (method sweep test
#2; pre-registered in docs/sweeps/method_sweep_2026-12-15.md). Experimental:
used only by `validate_settings.py --joint-ridge`, not by the pipeline.

The current estimator measures each review against its item's metascore,
which already contains that review, uses Metacritic's own outlet weights and
is revised as late reviews arrive. Here item quality is fitted jointly:

    score = mu + q_item + b_outlet + d_critic + noise

At each quarter-end T, on reviews of items released strictly before T, each
weighted w = exp(-ln2 * age / halflife) with age = T - release, minimise

    sum w (score - mu - q - b - d)^2
      + lam_q * sum_i w_i q_i^2 + lam_o * sum_o b_o^2 + lam_c * sum_c d_c^2

- mu: unpenalised intercept.
- b: the outlet on that review (not the critic's whole-career outlet).
- d: the critic's deviation, for reviews that name a critic.
- lam_c = 20 reproduces today's n/(n+20) critic shrinkage in weighted-count
  units; lam_o = 10 is today's minimum outlet weight.
- lam_q = 0 by default (item fixed effects), per the 2026-12-15 amendment:
  a positive item penalty (the pre-registered sigma^2/tau^2) pulls item
  quality toward the mean, so outlets that review only good items absorb the
  shortfall and look generous (+0.9 points in a synthetic check). With
  lam_q > 0 the item penalty is scaled by the item's own time weight w_i.

Solved by backfitting (block coordinate descent: each block's update is
exact given the others), warm-started from the previous quarter.
"""

import numpy as np
import pandas as pd

LAMBDA_CRITIC = 20.0
LAMBDA_OUTLET = 10.0
LAMBDA_ITEM = 0.0        # amended 2026-12-15 (was sigma^2/tau^2 of the prior)
HALFLIFE_DAYS = 500
TOL = 1e-4
MAX_SWEEPS = 300


def fit_joint_effects(reviews: pd.DataFrame, release: pd.Series, prior: pd.DataFrame | None = None,
                      halflife_days: float = HALFLIFE_DAYS, lam_o: float = LAMBDA_OUTLET,
                      lam_c: float = LAMBDA_CRITIC, lam_q: float | None = LAMBDA_ITEM):
    """reviews: movie_slug, score, outlet, critic_slug. release: item release
    date by movie_slug. prior: walk-forward shrinkage params (date, tau_sq,
    sigma_sq), as from compute_shrinkage_params_ewa; used only when lam_q is
    None, which takes lam_q = sigma^2/tau^2 as of each quarter.

    Returns (outlet_eff, critic_eff, info): long tables (outlet|critic, date,
    effect) holding each entity's effect at every quarter-end where it has
    weight, and a dict of convergence diagnostics."""
    rv = reviews[['movie_slug', 'score', 'outlet', 'critic_slug']].copy()
    rv['_d'] = rv['movie_slug'].map(release)
    rv = rv.dropna(subset=['_d', 'score'])
    y = rv['score'].to_numpy(dtype=float)
    item, _ = pd.factorize(rv['movie_slug'])
    outlet, outlet_index = pd.factorize(rv['outlet'].fillna(''))
    critic, critic_index = pd.factorize(rv['critic_slug'])      # -1 = no critic
    has_c = critic >= 0
    n_i, n_o, n_c = item.max() + 1, len(outlet_index), len(critic_index)
    rel = rv['_d'].to_numpy(dtype='datetime64[ns]')

    if lam_q is None:
        pr = prior.sort_values('date')[['date', 'tau_sq', 'sigma_sq']].dropna()
        pr_dates = pr['date'].to_numpy(dtype='datetime64[ns]')
        pr_ratio = (pr['sigma_sq'] / pr['tau_sq']).to_numpy(dtype=float)

    quarters = pd.date_range(rv['_d'].min(), rv['_d'].max(), freq='Q')
    decay = np.log(2) / halflife_days
    q = np.zeros(n_i)
    b = np.zeros(n_o)
    d = np.zeros(n_c)
    mu = 0.0
    out_o, out_c, sweeps_used, unconverged = [], [], [], 0

    for T in quarters:
        days = (np.datetime64(T, 'ns') - rel) / np.timedelta64(1, 'D')
        act = days >= 1          # release at least a day before T, as get_weights
        if not act.any():
            continue
        w = np.where(act, np.exp(-decay * np.floor(days)), 0.0)
        if lam_q is None:   # prior-based item penalty as of T (earliest before it starts)
            k = np.searchsorted(pr_dates, np.datetime64(T, 'ns'), side='right') - 1
            lq = pr_ratio[max(k, 0)] if len(pr_ratio) else 1.0
        else:
            lq = lam_q
        W_i = np.bincount(item, weights=w, minlength=n_i)
        cnt_i = np.bincount(item, weights=act.astype(float), minlength=n_i)
        w_item = np.divide(W_i, cnt_i, out=np.zeros(n_i), where=cnt_i > 0)   # item's own weight
        W_o = np.bincount(outlet, weights=w, minlength=n_o)
        W_c = np.bincount(critic[has_c], weights=w[has_c], minlength=n_c)
        wsum = w.sum()
        dc = np.zeros(len(y))
        for s in range(MAX_SWEEPS):
            old = (mu, q.copy(), b.copy(), d.copy())
            dc[has_c] = d[critic[has_c]]
            mu = float(w @ (y - q[item] - b[outlet] - dc) / wsum)
            r = y - mu - b[outlet] - dc
            q = np.bincount(item, weights=w * r, minlength=n_i) / (W_i + lq * w_item + 1e-300)
            q[W_i == 0] = 0.0
            r = y - mu - q[item] - dc
            b = np.bincount(outlet, weights=w * r, minlength=n_o) / (W_o + lam_o)
            if has_c.any():
                r = (y - mu - q[item] - b[outlet])[has_c]
                d = np.bincount(critic[has_c], weights=w[has_c] * r, minlength=n_c) / (W_c + lam_c)
            delta = max(abs(mu - old[0]), np.abs(q - old[1]).max(),
                        np.abs(b - old[2]).max(), np.abs(d - old[3]).max() if n_c else 0.0)
            if delta < TOL:
                break
        else:
            unconverged += 1
        sweeps_used.append(s + 1)
        for j in np.flatnonzero(W_o > 0):
            out_o.append((outlet_index[j], T, b[j]))
        for j in np.flatnonzero(W_c > 0):
            out_c.append((critic_index[j], T, d[j]))

    outlet_eff = pd.DataFrame(out_o, columns=['outlet', 'date', 'effect'])
    critic_eff = pd.DataFrame(out_c, columns=['critic', 'date', 'effect'])
    info = {'quarters': len(sweeps_used), 'unconverged_quarters': unconverged,
            'median_sweeps': float(np.median(sweeps_used)) if sweeps_used else 0,
            'max_sweeps': int(max(sweeps_used)) if sweeps_used else 0}
    return outlet_eff, critic_eff, info


def joint_review_effects(rv: pd.DataFrame, outlet_eff: pd.DataFrame, critic_eff: pd.DataFrame) -> np.ndarray:
    """Per review (rv's order; rv has _d = item release, outlet, critic_slug):
    b_outlet + d_critic as of release; an entity not yet seen contributes 0."""
    df = rv[['_d', 'outlet', 'critic_slug']].copy()
    df['_row'] = np.arange(len(df))
    df['_ok'] = df['outlet'].fillna('')
    df['_ck'] = df['critic_slug'].fillna('')
    df = df.sort_values('_d', kind='stable')
    oe = outlet_eff.rename(columns={'outlet': '_ok', 'date': '_d', 'effect': '_b'}).sort_values('_d', kind='stable')
    df = pd.merge_asof(df, oe, on='_d', by='_ok', direction='backward')
    if len(critic_eff):
        ce = critic_eff.rename(columns={'critic': '_ck', 'date': '_d', 'effect': '_dc'}).sort_values('_d', kind='stable')
        df = pd.merge_asof(df, ce, on='_d', by='_ck', direction='backward')
    else:
        df['_dc'] = np.nan
    df = df.sort_values('_row')
    return (df['_b'].fillna(0.0) + df['_dc'].fillna(0.0)).to_numpy(dtype=float)
