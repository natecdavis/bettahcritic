"""
Checks scripts/outlet_noise_weighting.py on made-up scores with known noise
levels (its plan allows no real data before the run date). Reads no files.

    python scripts/check_outlet_noise_weighting.py            # ~1 minute
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import outlet_noise_weighting as onw


def synthetic(seed, spread, n_items=1500, n_outlets=60, end='2028-12-23'):
    """Items released 2024-2028, about 45% in the holdout. Outlet noise sd =
    10 x exp(N(0, spread)); outlets also have an average bias, and outlets 0-4
    name critics with biases of their own."""
    rng = np.random.default_rng(seed)
    days = (pd.Timestamp(end) - pd.Timestamp('2024-01-01')).days
    rel = pd.Timestamp('2024-01-01') + pd.to_timedelta(np.sort(rng.integers(0, days + 1, n_items)), unit='D')
    sd = 10 * np.exp(rng.normal(0, spread, n_outlets))
    bias, cbias = rng.normal(0, 4, n_outlets), rng.normal(0, 3, (n_outlets, 3))
    pop = rng.dirichlet(np.full(n_outlets, 1.0))
    q = rng.normal(70, 9, n_items)
    n = np.minimum(3 + rng.geometric(1 / 9, n_items), 40)
    i = np.repeat(np.arange(n_items), n)
    o = np.concatenate([rng.choice(n_outlets, k, replace=False, p=(pop + 1e-3) / (pop + 1e-3).sum()) for k in n])
    c = rng.integers(0, 3, len(i))
    named = o < 5
    y = q[i] + bias[o] + np.where(named, cbias[o, c], 0) + rng.normal(size=len(i)) * sd[o]
    rv = pd.DataFrame({'movie_slug': [f'i{k}' for k in i], 'score': y, 'outlet': [f'o{k}' for k in o],
                       'critic_slug': np.where(named, [f'c{a}-{b}' for a, b in zip(o, c)], None)})
    rv.loc[rng.random(len(rv)) < .01, 'outlet'] = np.nan
    items = pd.DataFrame({'movie_slug': [f'i{k}' for k in range(n_items)], 'release_date': rel.astype(str),
                          'release': rel})
    items['metascore'] = items['movie_slug'].map(rv.groupby('movie_slug')['score'].mean())
    return items, rv, sd


def slow_reference(rv):
    """The plan's steps 2-5, written out review by review."""
    groups = {s: g['a'].to_numpy() for s, g in rv.groupby('movie_slug')}
    pos = rv.groupby('movie_slug').cumcount().to_numpy()
    rows = [(d, o, (a - np.delete(groups[s], p).mean()) ** 2, len(groups[s]))
            for d, o, a, s, p in zip(rv['_d'], rv['outlet'], rv['a'], rv['movie_slug'], pos)]
    quarters = list(pd.date_range(rv['_d'].min(), rv['_d'].max(), freq='Q'))
    table = {}
    for T in quarters:
        past = [(2 ** (-(T - d).days / 500), o, r2, n) for d, o, r2, n in rows if d < T]
        s2 = sum(w * r2 * (n - 1) / n for w, _, r2, n in past) / sum(w for w, *_ in past)
        acc = {}
        for w, o, r2, n in past:
            x = acc.setdefault(o, [0, 0])
            x[0] += w * (r2 - s2 / (n - 1))
            x[1] += w
        table[T] = s2, {o: min(max((x + 20 * s2) / (W + 20), s2 / 4), 4 * s2)
                        for o, (x, W) in acc.items() if isinstance(o, str)}
    out = []
    for d, o, *_ in rows:
        T = [t for t in quarters if t <= d]
        out.append(table[T[-1]][1].get(o, table[T[-1]][0]) if T else np.nan)
    return np.array(out)


def check(name, ok, detail=''):
    print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    return bool(ok)


def one_run(job):
    seed, spread = job
    items, rv, _ = synthetic(seed, spread)
    r = onw.evaluate(items, rv, n_boot=200)
    return spread, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', type=int, default=40, help='simulated five-category tests per scenario')
    ap.add_argument('--workers', type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    args = ap.parse_args()
    ok = []

    items, rv, sd = synthetic(0, .3, n_items=250)
    p = onw.prepare(items, rv)
    fast, slow = onw.review_noise(p)[0], slow_reference(p)
    ok.append(check('noise matches a review-by-review version of the plan',
                    np.allclose(fast, slow, equal_nan=True, rtol=1e-9), f'{len(p)} reviews'))
    item = pd.factorize(p['movie_slug'])[0]
    a, w = p['a'].to_numpy(), np.random.default_rng(0).uniform(.5, 2, len(p))
    ref = [np.average(a[m], weights=w[m]) for j in range(len(a)) for m in [(item == item[j]) & (np.arange(len(a)) != j)]]
    ok.append(check('leave-one-out weighted means match direct averages', np.allclose(onw.others_mean(item, a, w), ref)))

    items, rv, sd = synthetic(1, .3, n_items=8000)
    p = onw.prepare(items, rv)
    _, s2, v, _ = onw.noise_by_quarter(p)
    names = pd.factorize(p['outlet'])[1]
    true, est = sd[[int(o[1:]) for o in names]] ** 2, v[-1]
    counts = p['outlet'].value_counts().reindex(names).to_numpy()
    big = counts >= 1000
    slope = np.polyfit(np.log(true[big]), np.log(est[big]), 1)[0]
    ratio = np.median(est[big] / true[big])
    ok.append(check('recovers known outlet noise', np.corrcoef(np.log(true[big]), np.log(est[big]))[0, 1] > .95
                    and .8 < slope < 1.1 and .9 < ratio < 1.1,
                    f'{big.sum()} outlets, corr {np.corrcoef(np.log(true[big]), np.log(est[big]))[0, 1]:.3f}, '
                    f'log slope {slope:.2f}, median estimate/true {ratio:.2f}'))

    items, rv, _ = synthetic(2, .3)
    cut = pd.Timestamp('2027-06-30')
    late = rv['movie_slug'].map(items.set_index('movie_slug')['release']) >= cut
    rv2 = rv.copy()
    rv2.loc[late, 'score'] = np.random.default_rng(3).uniform(0, 100, late.sum())
    items2 = items.copy()
    items2['metascore'] = items2['movie_slug'].map(rv2.groupby('movie_slug')['score'].mean())
    A, B = onw.prepare(items, rv), onw.prepare(items2, rv2)
    early = (A['_d'] < cut).to_numpy()
    na, nb = onw.review_noise(A)[0], onw.review_noise(B)[0]
    ok.append(check('no look-ahead: rewriting later scores leaves earlier effects and weights unchanged',
                    np.allclose(na[early], nb[early], equal_nan=True) and np.allclose(A['eff'][early], B['eff'][early])
                    and not np.allclose(na[~early], nb[~early])))

    r = subprocess.run([sys.executable, onw.__file__, '--out', os.devnull], capture_output=True, text=True)
    if onw.datetime.date.today() < onw.RUN_DATE:
        ok.append(check('refuses to run on real data before the run date',
                        r.returncode != 0 and 'Refusing' in r.stderr and not r.stdout))

    good = dict(n_items=500, D_pct=-1.0, se_pct=.5, move_mean=.5)
    five = lambda **kw: {c: {**good, **kw.get(c, {})} for c in onw.CATEGORIES}
    cases = [('all good', five(), 'PASS'), ('weak t', five(**{c: {'se_pct': 1.0} for c in onw.CATEGORIES}), 'FAIL'),
             ('one slightly worse', five(tv={'D_pct': .1}), 'PASS'),
             ('two slightly worse', five(tv={'D_pct': .1}, games={'D_pct': .1, 'se_pct': .1},
                                         books={'D_pct': -3}), 'FAIL'),
             ('one much worse', five(tv={'D_pct': .3}, books={'D_pct': -3}), 'FAIL'),
             ('movies move too far', five(movies={'move_mean': 1.1}), 'FAIL'),
             ('one small category', five(tv={'n_items': 299}), 'PASS'),
             ('two small categories', five(tv={'n_items': 299}, books={'n_items': 0}), 'INCONCLUSIVE')]
    bad = [n for n, x, want in cases if onw.gate(x)['verdict'] != want]
    ok.append(check('gate logic on 8 hand-made cases', not bad, ', '.join(bad)))

    # 0.2 is about the spread of outlet noise in books, the widest real section.
    # (At 0.3 the statistic is stronger, but scores move 1.1 points and the
    # 1.0-point movie cap fails the test, as the plan intends.)
    spreads = {'equal noise': 0.0, 'unequal noise': .2}
    jobs = [(1000 + k, s) for s in spreads.values() for k in range(5 * args.groups)]
    with ProcessPoolExecutor(args.workers) as ex:
        runs = list(ex.map(one_run, jobs, chunksize=4))
    for label, s in spreads.items():
        rs = [r for sp, r in runs if sp == s]
        D = np.array([r['D_pct'] for r in rs])
        se = np.mean([r['se_pct'] for r in rs])
        gates = [onw.gate(dict(zip(onw.CATEGORIES, rs[k:k + 5]))) for k in range(0, len(rs), 5)]
        passed = np.mean([g['verdict'] == 'PASS' for g in gates])
        good_ = passed <= .05 and D.mean() > -.05 if s == 0 else D.mean() < -.5 and passed > .5
        ok.append(check(f'full test, {label}', good_,
                        f"{len(gates)} simulated tests, mean D {D.mean():+.2f}%, sd of D {D.std():.2f}, bootstrap se "
                        f"{se:.2f}, mean pooled t {np.mean([g['pooled_t'] for g in gates]):.1f}, movies move "
                        f"{np.mean([r['move_mean'] for r in rs[::5]]):.2f}, passed {passed:.0%}"))
    print(f'\n{sum(ok)} of {len(ok)} checks passed')
    sys.exit(0 if all(ok) else 1)


if __name__ == '__main__':
    main()
