# Pre-registration: outlet noise weighting

Written 2026-12-23, before any code for the test and before the method was
compared with the current one on real scores. **Status: waiting for data. Run
once, on or after 2029-01-31.**

## Question

Today every review counts equally in an item's bias-corrected mean. Some
outlets sit further from the consensus than others even after their average
bias is removed. Does giving noisier outlets less weight predict held-out
reviews better?

## Where the idea came from

`scripts/reviewer_correlation.py` (10546a1), run on all data through 2026-12-23.
Its model-implied standard error of an item's mean fell 2-4% with noise-based
outlet weights. That is in-sample and optimistic, and it is the reason for this
test, not evidence for it. Weighting by *correlation* between outlets added
little (0.1-0.4%; games 1.8%) and is not part of this test.

Both tests in the method sweep's budget failed (`method_sweep_2026-12-15.md`).
This is a third test, so it counts those failures and uses only new data.

## Method (one specification)

Everything is walk-forward: at each quarter-end T, use only reviews of items
released strictly before T that have at least 5 reviews, weighted
w = exp(-ln2 * age / 500 days), age = T - release.

1. a_ij = score - current effect (500-day half-life, critic shrinkage 20,
   looked up as of release, as in `validate_settings.py`).
2. r_ij = a_ij - mean of the item's other a's. n = the item's review count.
3. Pooled noise: s2 = sum w r^2 (n-1)/n / sum w.
4. Outlet noise, corrected for noise in the item's other reviews and shrunk
   toward the pooled value with strength 20:
   v_o = (sum_o w (r^2 - s2/(n-1)) + 20 s2) / (sum_o w + 20),
   limited to the range s2/4 to 4 s2.
5. A review's weight is 1/v_o, from the last T at or before its item's
   release. An outlet with no history, or a review with no outlet, uses s2.

Weights are by outlet only, not by critic, in every category. Effects are
unchanged. The current method is the same calculation with equal weights.

## Data

- Holdout: items released 2026-12-24 through 2028-12-23, loaded as in
  `validate_settings.py` (same exclusions and book grade scores), with at least
  5 reviews on the run date.
- Older items are used only to estimate effects and noise.
- A category with fewer than 300 holdout items is dropped. At least 4
  categories are needed, otherwise the test is inconclusive.
- "Current method" means the settings above, even if production changes first.

## Measure

Predict each holdout review from its item's other reviews: weighted mean of
their a's, plus the review's own current effect. Squared error against the raw
score, averaged within item, then over items. Held-out reviews count equally,
so the method is not rewarded for ignoring noisy outlets in the target.

For each category, D = % change in error, new vs current (negative is better).
The primary statistic is the plain average of D across categories.

Standard errors: pigeonhole bootstrap, item x outlet x release quarter, 1,000
replicates, seed 1. (Quarter replaces year because the holdout has only two
years.) Categories are treated as independent, so the pooled standard error is
sqrt(sum se^2) / number of categories.

## Gate: all four must hold

1. Pooled t is -2.84 or lower. That is two-sided p < 0.05 after Bonferroni
   over 11 comparisons: the 10 already spent on the two failed tests, plus this.
2. D is below 0 in all categories but at most one.
3. No category has D above +0.2%.
4. The mean absolute change in movies' bias-corrected scores, over holdout
   movies, is at most 1.0 point (the owner's cap from test #2, carried over).

The decision covers all categories together. A pass in some categories does not
justify switching those alone. A pass leads to owner approval, not an automatic
change: production would also need the shrinkage step to use 1/sum(1/v_o) in
place of s2/n, which this test does not evaluate.

## Why two years

Power was simulated with made-up scores, using the outlet noise levels
estimated through 2026-12-15 and last year's mix of items and outlets. No real
prediction error of the new method was computed.

| Holdout | Expected pooled D | Bootstrap se | Expected t |
|---|---|---|---|
| 1 year | -0.92% | 0.37 | -2.5 |
| **2 years** | **-0.91%** | **0.27** | **-3.4** |
| 3 years | -0.92% | 0.22 | -4.2 |

Expected D by category at 2 years: movies -0.43%, TV -0.41%, games -0.92%,
music -1.37%, books -1.43%. One year would probably miss the gate even if the
method works. The simulation assumes the estimated noise levels are right and
stay stable, so it is optimistic: if the true gain is under about 0.75%, the
test will probably fail.

## Rules

- No interim looks: do not compute the new method's error on real data,
  holdout or historical, before the run date.
- Check code on synthetic data with known noise levels only.
- Run once. If the gate fails, record it as failed; do not adjust and rerun.
- Any change to this plan must be a dated amendment, made before the run.
- Also report, outside the gate: D, se and t per category, score movement per
  category (mean, p95, max), and the range of outlet weights.

## Known limits

Noise here means distance from other reviewers. An outlet can be distinctive
and right, and this method would still give it less weight. A pass would show
better prediction of what other reviewers say, not better taste.

## Amendment 1 (2026-12-23, before any real-data run)

The test code now exists: `scripts/outlet_noise_weighting.py`, checked on
made-up scores by `scripts/check_outlet_noise_weighting.py` (8 of 8 checks
pass). Writing it raised two details the plan left open. Both are settled here
without any real-data result; the method and the gate thresholds are unchanged.

1. If movies has fewer than 300 holdout items, the test is inconclusive, even
   with four other categories, because criterion 4 cannot be checked.
2. The bootstrap restarts from seed 1 in each category, so a category's
   standard error does not depend on the order categories are run in.

The code refuses to run before 2029-01-31, and stops if the book grade scores
or music release exclusions differ from those in use on 2026-12-23. It reuses
functions from `validate_settings.py` and `compute_hierarchical_effects.py`:
rerun the checks before the real run, and after any change to those files.

Expected movie score movement, simulated with made-up scores and real outlet
noise levels, is about 0.67 points, against the 1.0 cap in criterion 4.
