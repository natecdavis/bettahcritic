"""
Do some outlets / critics score alike beyond agreeing on quality? If so, two
of them tell us less about an item than two unrelated reviewers would.

Descriptive only: nothing here is used in scoring, and no held-out error is
computed (see the test budget in docs/sweeps/method_sweep_2026-12-15.md).

Residual = score - item effect - reviewer-by-year effect, optionally also minus
a per-reviewer slope on the item effect (reviewers with compressed or stretched
scales would otherwise look alike). Pair correlation = correlation of two
reviewers' residuals over the items both reviewed.

Residuals sum to ~0 within an item, so pair correlations average slightly
below 0 by construction: the mean says nothing about redundancy, and a
correlation shared by ALL reviewers cannot be told apart from item quality.
What is identifiable is how much pairs DIFFER. The null keeps each residual's
size, flips its sign at random (independent reviewers), and repeats the whole
fit, so it carries the same built-in bias and sampling noise.

Reported: excess correlation (observed - null mean), its real spread
(noise-weighted, null variance removed), pairs passing 5% FDR, split-half
replication over random halves of items, and what the shrunken correlations
imply for the error of an item's mean and for correlation-aware weights.
"""

import argparse
import contextlib
import io
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from pipeline_io import load_items_and_reviews

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'categories.json')
MIN_ITEM_REVIEWERS = 5
MIN_REVIEWS = 50
MIN_OVERLAP = 30


def load(cfg, unit):
    with contextlib.redirect_stdout(io.StringIO()):
        items, rv = load_items_and_reviews(os.path.join(cfg['data_root'], 'metacritic_data'),
                                           cfg['items_file'], cfg.get('exclude_release_types'))
    rel = pd.to_datetime(items.drop_duplicates('movie_slug').set_index('movie_slug')['release_date'],
                         errors='coerce')
    rv = rv.assign(year=rv['movie_slug'].map(rel).dt.year).dropna(subset=['score', 'year', unit])
    # one row per item x reviewer
    d = rv.groupby(['movie_slug', unit], as_index=False).agg(score=('score', 'mean'), year=('year', 'first'))
    d = d[d.groupby('movie_slug')['score'].transform('size') >= MIN_ITEM_REVIEWERS]
    return d.reset_index(drop=True), rv


class Panel:
    def __init__(self, d, unit):
        self.y = d['score'].to_numpy(float)
        self.i, _ = pd.factorize(d['movie_slug'])
        self.j, self.names = pd.factorize(d[unit])
        self.t, _ = pd.factorize(d[unit].astype(str) + '|' + d['year'].astype(int).astype(str))
        self.ni = np.bincount(self.i)
        self.nt = np.bincount(self.t)
        self.nj = np.bincount(self.j)
        self.keep = np.flatnonzero(self.nj >= MIN_REVIEWS)
        self.pos = np.full(len(self.nj), -1)
        self.pos[self.keep] = np.arange(len(self.keep))
        self.sel = self.pos[self.j] >= 0
        self.fit_resid = None

    def _demean(self, r, iters=12):
        q = np.zeros(len(self.ni))
        for _ in range(iters):
            r = r - (np.bincount(self.t, r) / self.nt)[self.t]
            m = np.bincount(self.i, r) / self.ni
            q += m
            r = r - m[self.i]
        return r, q

    def residuals(self, y, slope):
        r, q = self._demean(y - y.mean())
        if slope:
            x = q[self.i]
            x = x - (np.bincount(self.j, x) / self.nj)[self.j]
            b = np.bincount(self.j, r * x) / np.maximum(np.bincount(self.j, x * x), 1e-9)
            r, _ = self._demean(r - b[self.j] * x, 6)
        return r, q

    def corr(self, r, item_mask=None):
        s = self.sel if item_mask is None else self.sel & item_mask[self.i]
        R = np.zeros((len(self.ni), len(self.keep)), np.float32)
        M = np.zeros_like(R)
        R[self.i[s], self.pos[self.j[s]]] = r[s]
        M[self.i[s], self.pos[self.j[s]]] = 1
        V = (R * R).T @ M
        n = M.T @ M
        with np.errstate(divide='ignore', invalid='ignore'):
            c = (R.T @ R) / np.sqrt(V * V.T)
        return c.astype(float), n


def bh(p, q=0.05):
    o = np.sort(p)
    ok = np.flatnonzero(o <= q * np.arange(1, len(p) + 1) / len(p))
    return p <= (o[ok[-1]] if len(ok) else -1)


def analyse(P, slope, B, rng):
    r, q = P.residuals(P.y, slope)
    C, N = P.corr(r)
    iu = np.triu_indices(len(P.keep), 1)
    ok = N[iu] >= MIN_OVERLAP
    a, b = iu[0][ok], iu[1][ok]
    obs, n = C[a, b], N[a, b]
    half = rng.random(len(P.ni)) < 0.5
    h = [P.corr(r, m)[0][a, b] for m in (half, ~half)]

    rs = r * np.sqrt(P.ni / (P.ni - 1))[P.i]
    base = P.y - r
    sims, hs = [], [[], []]
    for _ in range(B):
        rr, _ = P.residuals(base + rs * rng.choice([-1.0, 1.0], len(rs)), slope)
        sims.append(P.corr(rr)[0][a, b])
        for k, m in enumerate((half, ~half)):
            hs[k].append(P.corr(rr, m)[0][a, b])
    sims = np.array(sims)
    mu, sd = np.nanmean(sims, 0), np.nanstd(sims, 0, ddof=1)
    ex = obs - mu
    w = 1 / sd ** 2
    # DerSimonian-Laird between-pair variance of the true excess correlation
    m = np.average(ex, weights=w)
    tau2 = max(0, (np.sum(w * (ex - m) ** 2) - (len(ex) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    p = 2 * norm.sf(np.abs(ex / sd))
    sig = bh(p)
    h = [h[k] - np.nanmean(hs[k], 0) for k in (0, 1)]
    big = (n >= 100) & np.isfinite(h[0]) & np.isfinite(h[1])
    rep = np.corrcoef(h[0][big], h[1][big])[0, 1] if big.sum() > 20 else np.nan
    shr = ex * tau2 / (tau2 + sd ** 2)
    null_sig = np.mean([(np.abs((s - mu) / sd) > 1.96).mean() for s in sims])
    pairs = pd.DataFrame({'a': P.names[P.keep[a]], 'b': P.names[P.keep[b]], 'n': n.astype(int), 'r': obs,
                          'null_mean': mu, 'excess': ex, 'shrunk': shr, 'z': ex / sd, 'fdr': sig})
    out = {'entities': len(P.keep), 'pairs': len(ex), 'mean_r': obs.mean(), 'null_mean_r': mu.mean(),
           'pct_p05': 100 * (p < .05).mean(), 'null_pct_p05': 100 * null_sig,
           'pct_fdr_pos': 100 * (sig & (ex > 0)).mean(), 'pct_fdr_neg': 100 * (sig & (ex < 0)).mean(),
           'true_sd': tau2 ** .5, 'n_shrunk_gt_.2': int((shr > .2).sum()), 'n_shrunk_gt_.3': int((shr > .3).sum()),
           'split_half_r': rep}
    out.update(implications(P, rs, a, b, shr, rng))
    return out, pairs


def implications(P, rs, a, b, shr, rng, max_items=4000):
    """Error variance of an item's mean if the shrunken correlations are true:
    vs assuming independence, and how much weighting could recover. Unknown
    pairs get 0. In-sample and model-implied, so gains are optimistic."""
    k = len(P.keep)
    Rho = np.eye(k)
    Rho[a, b] = Rho[b, a] = shr
    pooled = np.mean(rs ** 2)
    ss = np.bincount(P.j, rs ** 2)
    s = np.sqrt((ss + 20 * pooled) / (P.nj + 20))
    order = np.argsort(P.i, kind='stable')
    groups = np.split(P.j[order], np.cumsum(P.ni)[:-1])
    pick = rng.choice(len(groups), min(max_items, len(groups)), replace=False)
    rows = []
    for g in pick:
        js = groups[g]
        pos, n = P.pos[js], len(js)
        R = np.eye(n)
        kn = np.flatnonzero(pos >= 0)
        R[np.ix_(kn, kn)] = Rho[np.ix_(pos[kn], pos[kn])]
        ev, U = np.linalg.eigh(R)
        if ev[0] < .05:
            R = (U * np.maximum(ev, .05)) @ U.T
            dd = np.sqrt(np.diag(R))
            R = R / np.outer(dd, dd)
        S = R * np.outer(s[js], s[js])
        eq = S.sum() / n ** 2
        ind = (s[js] ** 2).sum() / n ** 2
        wv = 1 / s[js] ** 2
        wv /= wv.sum()
        g1 = np.linalg.solve(S, np.ones(n))
        rows.append((n, eq, ind, wv @ S @ wv, 1 / g1.sum()))
    n, eq, ind, var_w, gls = np.array(rows).T
    return {'eff_n_ratio_median': np.median(ind / eq), 'eff_n_ratio_p5': np.quantile(ind / eq, .05),
            'eff_n_ratio_p95': np.quantile(ind / eq, .95),
            'se_equal': np.sqrt(eq).mean(), 'se_precision_wts': np.sqrt(var_w).mean(),
            'se_corr_wts': np.sqrt(gls).mean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--categories', nargs='*')
    ap.add_argument('--reps', type=int, default=60)
    ap.add_argument('--out', required=True, help='directory for summary.csv and the pair tables')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = {k: v for k, v in json.load(open(CONFIG)).items() if not k.startswith('_')}
    summary = []
    for cat in args.categories or cfgs:
        for unit in ('outlet', 'critic_slug'):
            d, rv = load(cfgs[cat], unit)
            if d.empty or d[unit].nunique() < 20:
                continue
            P = Panel(d, unit)
            for slope in (False, True):
                out, pairs = analyse(P, slope, args.reps, np.random.default_rng(0))
                name = {'category': cat, 'unit': unit.split('_')[0], 'scale_removed': slope}
                summary.append({**name, 'items': len(P.ni), 'reviews': len(P.y), **out})
                pairs.sort_values('shrunk', ascending=False).to_csv(
                    os.path.join(args.out, f"{cat}_{name['unit']}{'_scale' if slope else ''}.csv"), index=False)
                print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                       for k, v in summary[-1].items()}, flush=True)
    pd.DataFrame(summary).to_csv(os.path.join(args.out, 'summary.csv'), index=False)


if __name__ == '__main__':
    main()
