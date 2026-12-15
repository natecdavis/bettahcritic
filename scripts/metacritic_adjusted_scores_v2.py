"""
Metacritic Adjusted Scores Calculator (v2)

Applies:
1. Hierarchical critic/outlet adjustment (critic effect with shrinkage to outlet)
2. Bayesian shrinkage toward grand mean

Does NOT apply:
- Genre adjustment (removed by request)

Usage:
    python metacritic_adjusted_scores_v2.py --input-dir ./metacritic_data \
        --effects-dir ./hierarchical_effects
"""

import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
import argparse
from tqdm import tqdm

from pipeline_io import load_items_and_reviews, parse_type_list

# Prior strength (pseudo-degrees-of-freedom) for shrinking each movie's
# adjusted-review variance toward the time-varying prior. Larger values pull
# low-review-count movies harder toward "typical disagreement".
POLARIZATION_PRIOR_STRENGTH = 10.0

# Half-life (days) of the walk-forward shrinkage and polarization priors.
# Was 2000 until 2026-11-30, when scripts/validate_settings.py found shorter
# half-lives predicted held-out reviews better in every category.
PRIOR_HALFLIFE_DAYS = 500

# Floor on the de-noised tau² (experimental adjusted_reviews option of
# compute_shrinkage_params_ewa), as MIN_TAU_B_SQ in tv_show_scores.py.
DENOISED_TAU_SQ_FLOOR = 1.0


def shrinkage_cache_path(output_dir: str, halflife_days: float = PRIOR_HALFLIFE_DAYS,
                         coverage_prior: bool = False) -> str:
    """Where the walk-forward shrinkage params are cached; also read by
    tv_show_scores.py and analyze_categories.py."""
    cov_tag = '_cov' if coverage_prior else ''
    return os.path.join(output_dir, f'shrinkage_params_hl{int(halflife_days)}{cov_tag}.csv')


def merge_asof_with_backfill(left: pd.DataFrame, right: pd.DataFrame, on: str) -> pd.DataFrame:
    """As-of merge (latest right row at or before each left date). Rows dated
    before the first right row take the earliest one instead of nothing: the
    walk-forward priors only start once enough history exists, and leaving
    early items without a prior silently skipped their shrinkage."""
    merged = pd.merge_asof(left, right, on=on, direction='backward')
    cols = [c for c in right.columns if c != on]
    missing = merged[cols].isna().all(axis=1)
    if missing.any() and len(right):
        first = right.sort_values(on, kind='stable').iloc[0]
        for c in cols:
            merged.loc[missing, c] = first[c]
    return merged


class ExponentialWeightedStats:
    """Compute exponentially weighted statistics with backward-looking only."""
    
    def __init__(self, halflife_days: float = 730):
        self.halflife = halflife_days
        self.decay = np.log(2) / halflife_days
    
    def get_weights(self, dates: pd.Series, as_of_date: pd.Timestamp) -> np.ndarray:
        days_ago = (as_of_date - dates).dt.days
        weights = np.where(days_ago > 0, np.exp(-self.decay * days_ago), 0)
        return weights
    
    def weighted_mean(self, values: np.ndarray, weights: np.ndarray) -> float:
        valid = ~np.isnan(values) & (weights > 0)
        if valid.sum() == 0:
            return np.nan
        return np.average(values[valid], weights=weights[valid])
    
    def weighted_var(self, values: np.ndarray, weights: np.ndarray) -> float:
        valid = ~np.isnan(values) & (weights > 0)
        if valid.sum() < 2:
            return np.nan
        mean = self.weighted_mean(values, weights)
        return np.average((values[valid] - mean) ** 2, weights=weights[valid])


def load_hierarchical_effects(effects_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load precomputed hierarchical critic and outlet effects."""
    
    critic_path = os.path.join(effects_dir, 'critic_effects_hierarchical.csv')
    outlet_path = os.path.join(effects_dir, 'outlet_effects_hierarchical.csv')
    
    print(f"Loading effects from {effects_dir}...")
    
    critic_effects = pd.read_csv(critic_path)
    critic_effects['date'] = pd.to_datetime(critic_effects['date'])
    # Outlet-only categories write a header-only file, which loads as object
    # columns; keep the effect numeric so adjusted scores stay float
    critic_effects['final_effect'] = pd.to_numeric(critic_effects['final_effect'])
    print(f"  Loaded {len(critic_effects):,} critic effect observations")
    
    outlet_effects = pd.read_csv(outlet_path)
    outlet_effects['date'] = pd.to_datetime(outlet_effects['date'])
    print(f"  Loaded {len(outlet_effects):,} outlet effect observations")
    
    return critic_effects, outlet_effects


def compute_shrinkage_params_ewa(
    reviews_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    halflife_days: float = PRIOR_HALFLIFE_DAYS,
    coverage_prior: bool = False,
    adjusted_reviews: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Compute time-varying shrinkage parameters (sigma², tau², grand_mean).

    With coverage_prior, the prior mean also depends on how many reviews an
    item received: an EWA-weighted regression of metascore on log(n_reviews)
    gives grand_mean (the prior at the weighted-mean log n) plus
    coverage_slope, and tau² becomes the residual variance around that line.
    This is the correction for a file-drawer effect, where sparsely reviewed
    items are worse than their few published reviews suggest. Without it the
    slope is 0 and the parameters are exactly the unconditional ones.

    adjusted_reviews (experimental, method sweep #1; columns movie_slug, adj):
    compute the prior from the bias-corrected scores that actually get shrunk,
    and de-noise tau². grand_mean and sigma² come from item means and
    within-item variances of adjusted reviews, and tau² = weighted variance
    of the item means − sigma² × weighted mean of 1/n (method of moments /
    Bühlmann–Straub), floored at DENOISED_TAU_SQ_FLOOR. Without it, the
    original raw-metascore parameters are returned unchanged.
    """
    ewa = ExponentialWeightedStats(halflife_days)
    
    movies = movies_df.copy()
    movies['date'] = pd.to_datetime(movies['release_date'], errors='coerce')
    movies = movies.dropna(subset=['date', 'metascore'])
    
    denoise = adjusted_reviews is not None
    if denoise:
        g = adjusted_reviews.dropna(subset=['adj']).groupby('movie_slug')['adj']
        stats = pd.DataFrame({'_y': g.mean(), 'within_var': g.var(), '_n_adj': g.size()})
        movies = movies.merge(stats, left_on='movie_slug', right_index=True, how='left')
        movies = movies.dropna(subset=['_y']).reset_index(drop=True)
        movies['_inv_n'] = 1.0 / movies['_n_adj']
    else:
        # Compute within-movie variance for each movie
        movie_vars = reviews_df.groupby('movie_slug')['score'].var().dropna()
        movies = movies.merge(
            movie_vars.reset_index().rename(columns={'score': 'within_var'}),
            on='movie_slug',
            how='left'
        )
        movies['_y'] = movies['metascore']
    if coverage_prior:
        n_reviews = reviews_df.groupby('movie_slug').size()
        movies['log_n'] = np.log(movies['movie_slug'].map(n_reviews))
        movies = movies[movies['log_n'].notna()].reset_index(drop=True)
    
    # Quarterly time points
    date_range = pd.date_range(
        start=movies['date'].min(),
        end=movies['date'].max(),
        freq='Q'
    )
    
    results = []
    
    print(f"Computing shrinkage params at {len(date_range)} time points...")
    
    for as_of_date in tqdm(date_range, desc="Shrinkage params"):
        weights = ewa.get_weights(movies['date'], as_of_date)
        
        if weights.sum() < 50:
            continue
        
        # Grand mean
        grand_mean = ewa.weighted_mean(movies['_y'].values, weights)
        
        # Tau² (between-movie variance)
        tau_sq = ewa.weighted_var(movies['_y'].values, weights)
        
        # Sigma² (within-movie variance, averaged)
        valid_var = movies['within_var'].notna()
        sigma_sq = ewa.weighted_mean(
            movies.loc[valid_var, 'within_var'].values,
            weights[valid_var]
        )
        noise = sigma_sq * ewa.weighted_mean(movies['_inv_n'].values, weights) if denoise else 0.0
        if denoise:
            tau_sq = max(tau_sq - noise, DENOISED_TAU_SQ_FLOOR)
        
        row = {
            'date': as_of_date,
            'grand_mean': grand_mean,
            'tau_sq': tau_sq,
            'sigma_sq': sigma_sq,
            'coverage_slope': 0.0,
            'mean_log_n': np.nan,
        }

        if coverage_prior:
            # Weighted least squares of metascore on log n
            w = weights
            x = movies['log_n'].to_numpy()
            y = movies['_y'].to_numpy(dtype=float)
            x_bar = np.average(x, weights=w)
            sxx = np.sum(w * (x - x_bar) ** 2)
            slope = np.sum(w * (x - x_bar) * (y - grand_mean)) / sxx if sxx > 0 else 0.0
            resid = y - grand_mean - slope * (x - x_bar)
            row.update({
                'coverage_slope': slope,
                'mean_log_n': x_bar,
                'tau_sq': (max(np.average(resid ** 2, weights=w) - noise, DENOISED_TAU_SQ_FLOOR)
                           if denoise else np.average(resid ** 2, weights=w)),
            })

        results.append(row)

    return pd.DataFrame(results)


def process_all_movies(
    movies_df: pd.DataFrame,
    reviews_df: pd.DataFrame,
    critic_effects: pd.DataFrame,
    outlet_effects: pd.DataFrame,
    shrinkage_params: pd.DataFrame,
    output_path: str,
    halflife_days: float = PRIOR_HALFLIFE_DAYS,
    max_review_lag_days: float | None = None,
    include_unscored: bool = False,
) -> pd.DataFrame:
    """
    Compute adjusted scores for all movies (vectorized).

    Pipeline per movie:
    1. Start with raw metascore
    2. Adjust each review for critic/outlet effect (as of the review date,
       critic effect preferred, outlet as fallback), then re-average
    3. Apply Bayesian shrinkage toward the time-varying grand mean
    4. Polarization: std of the adjusted review scores, with the variance
       shrunk toward a walk-forward EWA prior of within-movie adjusted variance

    Movies with no parseable release date keep their raw score.
    """
    # Filter to movies with metascores
    if include_unscored:
        # Items Metacritic hasn't scored (too few reviews) but that have
        # reviews: adjusted and shrunk like the rest, with raw_score NaN.
        # Used for TV show aggregates; csv_to_json leaves them out of lists.
        reviewed = set(reviews_df['movie_slug'])
        movies = movies_df[movies_df['metascore'].notna()
                           | movies_df['movie_slug'].isin(reviewed)].copy()
    else:
        movies = movies_df.dropna(subset=['metascore']).copy()
    movies['_movie_date'] = pd.to_datetime(movies['release_date'], errors='coerce')

    print(f"\nProcessing {len(movies):,} movies with metascores...")

    # --- Step 1: per-review effects, looked up as-of the review date ---
    reviews = reviews_df.loc[
        reviews_df['movie_slug'].isin(set(movies['movie_slug'])),
        ['movie_slug', 'score', 'outlet', 'critic_slug', 'date']
    ].copy()
    reviews['_review_date'] = pd.to_datetime(reviews['date'], errors='coerce')
    release_map = movies.set_index('movie_slug')['_movie_date']
    item_release = reviews['movie_slug'].map(release_map)
    reviews['_review_date'] = reviews['_review_date'].fillna(item_release)
    if max_review_lag_days is not None:
        # Reviews imported from Metacritic's old site carry the import date
        # (e.g. 2016 for a 1998 game) rather than when they were written. A
        # review dated long after release is looked up as of release instead.
        late = reviews['_review_date'] > item_release + pd.Timedelta(days=max_review_lag_days)
        reviews.loc[late, '_review_date'] = item_release[late]

    n_reviews_map = reviews.groupby('movie_slug').size()

    # Movies without a parseable release date are not adjusted (raw score kept),
    # so their reviews are skipped
    valid_slugs = set(movies.loc[movies['_movie_date'].notna(), 'movie_slug'])
    reviews = reviews[reviews['movie_slug'].isin(valid_slugs)]
    reviews = reviews.dropna(subset=['_review_date'])

    # As-of lookups (last effect with date <= review date) via merge_asof.
    # Missing by-keys are normalized to '' which matches no effect row.
    reviews = reviews.sort_values('_review_date', kind='stable')
    reviews['_critic_key'] = reviews['critic_slug'].fillna('')
    reviews['_outlet_key'] = reviews['outlet'].fillna('')

    ce = critic_effects.sort_values('date', kind='stable')[['critic', 'date', 'final_effect']]
    ce = ce.rename(columns={'critic': '_critic_key', 'date': '_review_date',
                            'final_effect': '_critic_eff'})
    reviews = pd.merge_asof(reviews, ce, on='_review_date', by='_critic_key',
                            direction='backward')

    oe = outlet_effects.sort_values('date', kind='stable')[['outlet', 'date', 'effect']]
    oe = oe.rename(columns={'outlet': '_outlet_key', 'date': '_review_date',
                            'effect': '_outlet_eff'})
    reviews = pd.merge_asof(reviews, oe, on='_review_date', by='_outlet_key',
                            direction='backward')

    # Critic effect preferred, outlet as fallback, else unadjusted
    has_critic = reviews['_critic_eff'].notna()
    has_outlet = reviews['_outlet_eff'].notna()
    effect = np.where(has_critic, reviews['_critic_eff'],
                      np.where(has_outlet, reviews['_outlet_eff'], 0.0))
    reviews['_adj_score'] = reviews['score'] - effect
    reviews['_src_critic'] = has_critic
    reviews['_src_outlet'] = ~has_critic & has_outlet

    grp = reviews.groupby('movie_slug')
    per_movie = pd.DataFrame({
        '_adj_sum': grp['_adj_score'].sum(),
        '_adj_count': grp['_adj_score'].count(),
        '_n_rows': grp.size(),
        '_n_critic': grp['_src_critic'].sum(),
        '_n_outlet': grp['_src_outlet'].sum(),
        # Sample variance over the non-NaN adjusted scores (NaN when fewer
        # than 2 scored reviews); unlike the mean, not nulled by NaN reviews
        '_adj_var': grp['_adj_score'].var(),
    })
    # np.mean semantics: any NaN review score makes the movie's mean NaN
    with np.errstate(invalid='ignore', divide='ignore'):
        per_movie['_adj_mean'] = np.where(
            per_movie['_adj_count'] == per_movie['_n_rows'],
            per_movie['_adj_sum'] / per_movie['_adj_count'],
            np.nan,
        )

    results = movies.merge(per_movie, left_on='movie_slug', right_index=True, how='left')
    results = results.reset_index(drop=True)
    results['n_reviews'] = results['movie_slug'].map(n_reviews_map).fillna(0).astype(int)

    # Plain arrays: later merges reset the index, so labeled alignment would break
    valid = results['_movie_date'].notna().to_numpy()
    has_reviews = (results['n_reviews'] > 0).to_numpy()
    raw = results['metascore']

    critic_adj = np.where(valid & has_reviews, results['_adj_mean'], raw)
    results['critic_outlet_adjusted_score'] = np.where(valid, critic_adj, np.nan)
    results['critic_outlet_adjustment'] = np.where(valid, critic_adj - raw, np.nan)
    with np.errstate(invalid='ignore', divide='ignore'):
        pct_c = np.where(has_reviews, results['_n_critic'] / results['n_reviews'], 0.0)
        pct_o = np.where(has_reviews, results['_n_outlet'] / results['n_reviews'], 0.0)
    results['pct_critic_adjusted'] = np.where(valid, pct_c, np.nan)
    results['pct_outlet_adjusted'] = np.where(valid, pct_o, np.nan)

    # --- Step 2: Bayesian shrinkage toward the grand mean as of release ---
    sp = shrinkage_params.copy()
    if 'coverage_slope' not in sp.columns:   # caches written before the coverage prior
        sp['coverage_slope'], sp['mean_log_n'] = 0.0, np.nan
    sp = sp.sort_values('date', kind='stable')[
        ['date', 'grand_mean', 'tau_sq', 'sigma_sq', 'coverage_slope', 'mean_log_n']
    ].rename(columns={'date': '_movie_date'})
    sp['_params_found'] = True
    dated = results.loc[valid, ['movie_slug', '_movie_date']].sort_values('_movie_date', kind='stable')
    dated = merge_asof_with_backfill(dated, sp, on='_movie_date')
    results = results.merge(dated.drop(columns=['_movie_date']), on='movie_slug', how='left')

    n = results['n_reviews']
    sigma_sq, tau_sq, gm = results['sigma_sq'], results['tau_sq'], results['grand_mean']
    # Coverage-conditional prior mean (slope is 0 unless --coverage-prior)
    slope = results['coverage_slope'].fillna(0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        coverage_shift = np.where(slope != 0, slope * (np.log(n) - results['mean_log_n']), 0.0)
    gm = gm + np.nan_to_num(coverage_shift)
    with np.errstate(invalid='ignore', divide='ignore'):
        B = (sigma_sq / n) / (sigma_sq / n + tau_sq)
        shrunk = B * gm + (1 - B) * critic_adj
    do_shrink = (
        results['_params_found'].fillna(False).astype(bool).to_numpy()
        & has_reviews & sigma_sq.notna().to_numpy() & tau_sq.notna().to_numpy()
        & (tau_sq > 0).to_numpy()
    )
    results['shrinkage_factor'] = np.where(valid, np.where(do_shrink, B, 0.0), np.nan)
    results['shrunk_score'] = np.where(valid, np.where(do_shrink, shrunk, critic_adj), np.nan)
    results['shrinkage_adjustment'] = np.where(valid, np.where(do_shrink, shrunk - critic_adj, 0.0), np.nan)
    results['grand_mean_at_time'] = np.where(valid & do_shrink, gm, np.nan)

    # No reviews means nothing to adjust or shrink: passing the raw metascore
    # through would rank it unshrunk above every reviewed film. Leave it
    # unscored (csv_to_json drops these) until its reviews are scraped.
    results['adjusted_score'] = np.where(
        has_reviews, np.where(valid, results['shrunk_score'], raw), np.nan)
    results['total_adjustment'] = np.where(valid, results['adjusted_score'] - raw, np.nan)

    # --- Step 3: polarization (dispersion of adjusted review scores) ---
    # Prior: walk-forward EWA of within-movie adjusted variance, evaluated
    # quarterly (same construction as compute_shrinkage_params_ewa, but on
    # adjusted rather than raw scores; backward-looking weights only).
    ewa = ExponentialWeightedStats(halflife_days)
    var_movies = results.loc[
        valid & results['_adj_var'].notna(), ['_movie_date', '_adj_var']
    ]
    prior_rows = []
    for as_of_date in pd.date_range(var_movies['_movie_date'].min(),
                                    var_movies['_movie_date'].max(), freq='Q'):
        weights = ewa.get_weights(var_movies['_movie_date'], as_of_date)
        if weights.sum() < 50:
            continue
        prior_rows.append({
            '_movie_date': as_of_date,
            '_sigma0_sq': ewa.weighted_mean(var_movies['_adj_var'].values, weights),
        })
    prior = pd.DataFrame(prior_rows, columns=['_movie_date', '_sigma0_sq'])

    dated = results.loc[valid, ['movie_slug', '_movie_date']].sort_values('_movie_date', kind='stable')
    dated = merge_asof_with_backfill(dated, prior, on='_movie_date')
    results = results.merge(dated.drop(columns=['_movie_date']), on='movie_slug', how='left')

    # Empirical-Bayes shrinkage of the variance (pseudo-df posterior mean):
    # (n-1)*s² + nu0*sigma0² over (n-1) + nu0. Items predating the prior
    # series use its earliest value (merge_asof_with_backfill).
    nu0 = POLARIZATION_PRIOR_STRENGTH
    adj_n = results['_adj_count'].fillna(0)
    dfree = (adj_n - 1).clip(lower=0)
    sigma0_sq = results['_sigma0_sq']
    with np.errstate(invalid='ignore', divide='ignore'):
        sum_sq = np.where(dfree > 0, dfree * results['_adj_var'], 0.0)
        var_shrunk = np.where(sigma0_sq.notna(),
                              (sum_sq + nu0 * sigma0_sq) / (dfree + nu0),
                              results['_adj_var'])
        results['polarization_std_raw'] = np.where(valid, np.sqrt(results['_adj_var']), np.nan)
        results['polarization_std'] = np.where(valid & (adj_n > 0), np.sqrt(var_shrunk), np.nan)

    results_df = pd.DataFrame({
        'movie_slug': results['movie_slug'],
        'title': results['title'],
        **{c: results[c] for c in ('subtitle', 'url', 'form') if c in results.columns},
        'release_date': results['release_date'],
        'genre': results['genre'].apply(lambda g: str(g).split(',')[0].strip()),
        'raw_score': raw,
        'n_reviews': results['n_reviews'],
        'critic_outlet_adjusted_score': results['critic_outlet_adjusted_score'],
        'critic_outlet_adjustment': results['critic_outlet_adjustment'],
        'pct_critic_adjusted': results['pct_critic_adjusted'],
        'pct_outlet_adjusted': results['pct_outlet_adjusted'],
        'shrinkage_factor': results['shrinkage_factor'],
        'shrunk_score': results['shrunk_score'],
        'shrinkage_adjustment': results['shrinkage_adjustment'],
        'grand_mean_at_time': results['grand_mean_at_time'],
        'adjusted_score': results['adjusted_score'],
        'total_adjustment': results['total_adjustment'],
        'polarization_std': results['polarization_std'],
        'polarization_std_raw': results['polarization_std_raw'],
    })

    # Sort by adjusted score descending
    results_df = results_df.sort_values('adjusted_score', ascending=False)

    # Save
    results_df.to_csv(output_path, index=False)
    print(f"\nSaved adjusted scores to: {output_path}")

    return results_df


def summarize_adjustments(df: pd.DataFrame):
    """Print summary statistics of adjustments."""
    
    print("\n" + "="*70)
    print("ADJUSTMENT SUMMARY")
    print("="*70)
    
    print(f"\nMovies processed: {len(df):,}")
    
    # Critic/outlet adjustment stats
    print(f"\nCritic/Outlet Adjustment:")
    print(f"  Mean:   {df['critic_outlet_adjustment'].mean():+.2f}")
    print(f"  Std:    {df['critic_outlet_adjustment'].std():.2f}")
    print(f"  Min:    {df['critic_outlet_adjustment'].min():+.2f}")
    print(f"  Max:    {df['critic_outlet_adjustment'].max():+.2f}")
    
    print(f"\nAdjustment source breakdown:")
    print(f"  Mean % from critic effect: {df['pct_critic_adjusted'].mean()*100:.1f}%")
    print(f"  Mean % from outlet effect: {df['pct_outlet_adjusted'].mean()*100:.1f}%")
    print(f"  Mean % unadjusted:         {(1 - df['pct_critic_adjusted'] - df['pct_outlet_adjusted']).mean()*100:.1f}%")
    
    # Shrinkage stats
    print(f"\nShrinkage:")
    print(f"  Mean shrinkage factor: {df['shrinkage_factor'].mean():.3f}")
    print(f"  Mean shrinkage adjustment: {df['shrinkage_adjustment'].mean():+.2f}")
    
    # Total adjustment
    print(f"\nTotal Adjustment (critic/outlet + shrinkage):")
    print(f"  Mean:   {df['total_adjustment'].mean():+.2f}")
    print(f"  Std:    {df['total_adjustment'].std():.2f}")
    print(f"  Min:    {df['total_adjustment'].min():+.2f}")
    print(f"  Max:    {df['total_adjustment'].max():+.2f}")
    
    # Score comparison
    print(f"\nScore Statistics:")
    print(f"  Raw scores:      mean={df['raw_score'].mean():.1f}, std={df['raw_score'].std():.1f}")
    print(f"  Adjusted scores: mean={df['adjusted_score'].mean():.1f}, std={df['adjusted_score'].std():.1f}")
    
    # Correlation
    corr = df['raw_score'].corr(df['adjusted_score'])
    print(f"  Correlation (raw vs adjusted): {corr:.3f}")
    
    # Polarization
    if 'polarization_std' in df.columns:
        print(f"\nPolarization (shrunk std of adjusted review scores):")
        print(f"  Mean:   {df['polarization_std'].mean():.2f}")
        print(f"  Median: {df['polarization_std'].median():.2f}")
        print(f"\nMost polarizing (n_reviews >= 20):")
        top_pol = df[df['n_reviews'] >= 20].nlargest(5, 'polarization_std')
        for _, row in top_pol.iterrows():
            print(f"  {row['title'][:45]:45s} std={row['polarization_std']:.1f} (score {row['adjusted_score']:.0f}, n={row['n_reviews']})")

    # Biggest movers
    print(f"\nBiggest positive adjustments (underrated by raw score):")
    top_up = df.nlargest(10, 'total_adjustment')
    for _, row in top_up.iterrows():
        print(f"  {row['title'][:45]:45s} {row['raw_score']:.0f} → {row['adjusted_score']:.1f} ({row['total_adjustment']:+.1f})")
    
    print(f"\nBiggest negative adjustments (overrated by raw score):")
    top_down = df.nsmallest(10, 'total_adjustment')
    for _, row in top_down.iterrows():
        print(f"  {row['title'][:45]:45s} {row['raw_score']:.0f} → {row['adjusted_score']:.1f} ({row['total_adjustment']:+.1f})")


def main():
    parser = argparse.ArgumentParser(
        description='Compute adjusted Metacritic scores with hierarchical critic effects'
    )
    
    parser.add_argument('--input-dir', type=str, default='./metacritic_data',
                        help='Directory with movies.csv (or items.csv) and reviews.csv')
    parser.add_argument('--items-file', type=str, default=None,
                        help='Items CSV name in --input-dir (default: movies.csv, else items.csv)')
    parser.add_argument('--exclude-release-types', type=str, default=None,
                        help='Comma-separated release types to drop (music: reissue,compilation,archival)')
    parser.add_argument('--coverage-prior', action='store_true',
                        help='Make the shrinkage prior mean depend on log(n_reviews) '
                             '(file-drawer correction; see analyze_categories.py)')
    parser.add_argument('--include-unscored', action='store_true',
                        help='Also score reviewed items without a metascore (raw_score NaN)')
    parser.add_argument('--max-review-lag-days', type=float, default=None,
                        help='Look up effects as of release for reviews dated more than '
                             'this many days after it (fixes bulk-import review dates)')
    parser.add_argument('--effects-dir', type=str, default='./hierarchical_effects',
                        help='Directory with precomputed hierarchical effects')
    parser.add_argument('--output-dir', type=str, default='./adjusted_scores_v2',
                        help='Directory for output files')
    parser.add_argument('--halflife-shrinkage', type=float, default=PRIOR_HALFLIFE_DAYS,
                        help=f'Halflife for shrinkage params (default: {PRIOR_HALFLIFE_DAYS} days)')
    parser.add_argument('--recompute-shrinkage', action='store_true',
                        help='Recompute shrinkage params even if cached')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    print("Loading data...")
    movies_df, reviews_df = load_items_and_reviews(
        args.input_dir, args.items_file, parse_type_list(args.exclude_release_types))
    print(f"Loaded {len(movies_df):,} movies and {len(reviews_df):,} reviews")
    
    # Load hierarchical effects
    critic_effects, outlet_effects = load_hierarchical_effects(args.effects_dir)
    
    # Compute or load shrinkage params
    shrinkage_cache = shrinkage_cache_path(args.output_dir, args.halflife_shrinkage, args.coverage_prior)
    
    if args.recompute_shrinkage or not os.path.exists(shrinkage_cache):
        print(f"\nComputing shrinkage params (halflife={args.halflife_shrinkage} days)...")
        shrinkage_params = compute_shrinkage_params_ewa(
            reviews_df, movies_df, halflife_days=args.halflife_shrinkage,
            coverage_prior=args.coverage_prior,
        )
        shrinkage_params.to_csv(shrinkage_cache, index=False)
    else:
        print(f"\nLoading cached shrinkage params...")
        shrinkage_params = pd.read_csv(shrinkage_cache)
        shrinkage_params['date'] = pd.to_datetime(shrinkage_params['date'])
    
    # Process all movies
    adjusted_df = process_all_movies(
        movies_df,
        reviews_df,
        critic_effects,
        outlet_effects,
        shrinkage_params,
        output_path=os.path.join(args.output_dir, 'adjusted_scores.csv'),
        halflife_days=args.halflife_shrinkage,
        max_review_lag_days=args.max_review_lag_days,
        include_unscored=args.include_unscored,
    )
    
    # Summary
    summarize_adjustments(adjusted_df)
    
    # Save metadata
    metadata = {
        'adjustments_applied': ['hierarchical_critic_outlet', 'bayesian_shrinkage']
                               + (['coverage_prior'] if args.coverage_prior else []),
        'coverage_prior': bool(args.coverage_prior),
        'max_review_lag_days': args.max_review_lag_days,
        'adjustments_not_applied': ['genre'],
        'halflife_shrinkage_days': args.halflife_shrinkage,
        'polarization_prior_strength': POLARIZATION_PRIOR_STRENGTH,
        'n_movies': len(movies_df),
        'n_movies_with_scores': len(adjusted_df),
        'n_reviews': len(reviews_df),
        'n_critics': int(critic_effects['critic'].nunique()),
        'n_outlets': len(outlet_effects['outlet'].unique()),
        'mean_raw_score': adjusted_df['raw_score'].mean(),
        'mean_adjusted_score': adjusted_df['adjusted_score'].mean(),
        'correlation_raw_adjusted': adjusted_df['raw_score'].corr(adjusted_df['adjusted_score']),
        'timestamp': datetime.now().isoformat(),
    }
    
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nDone! Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
