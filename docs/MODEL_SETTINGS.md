# Model settings and where they came from

Every hard-coded number that changes a score, and how it was chosen. Sources are
the git history, commit messages and the notes kept while building each part.
"Not recorded" means the value has no written rationale anywhere in the
repository's history; it is not a claim that it was chosen badly.

How each value was chosen:

- **Inherited**: in the initial commit (2025-12-26), with no recorded rationale
  and never tuned since. Picked with movies in mind, then applied unchanged to
  TV, games, music and books.
- **Judgment**: picked by reasoning about the data or the problem, not by
  measuring performance.
- **Fitted**: estimated from data by a script that can be re-run.
- **External**: taken from a published source.
- **User choice**: decided by the owner after seeing results.

The last of these is the kind of decision that can overfit: choosing among
alternatives after seeing how each one scores.

## Critic and outlet effects (`scripts/compute_hierarchical_effects.py`)

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| Effect half-life (`--halflife`) | 500 days | Inherited, validated | Exponential weighting of past reviews for both outlet and critic effects. Within 0.3% of the best value in the walk-forward test for every category except books (see below). |
| Critic shrinkage (`--shrinkage-n`) | 20 | Inherited, validated | A critic with 20 effective reviews gets 50% weight on their own deviation from their outlet. 10 is ~0.15% better for movies and TV; kept. |
| Minimum outlet weight | effective n ≥ 10 | Inherited | Below this, an outlet has no effect for that quarter and its reviews go uncorrected. |
| Minimum critic weight | effective n ≥ 1 | Inherited | Sparse critics are kept, but heavily shrunk toward the outlet. |
| Time grid | quarterly | Inherited | Effects are re-estimated at each quarter-end. |
| Critic's outlet | most common outlet over the critic's whole career | Inherited | Uses the full history, so it isn't walk-forward; a minor look-ahead. |
| Effect target | review score − item's metascore | Inherited | Measured against the current metascore, which is revised as late reviews arrive. |

## Shrinkage and divisiveness (`scripts/metacritic_adjusted_scores_v2.py`)

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| Prior half-life (`PRIOR_HALFLIFE_DAYS`) | 500 days | Validated, then user choice | Exponential weighting for the grand mean, τ² and σ², and for the polarization prior. Was 2000 (inherited) until 2026-11-30; see below. |
| Minimum prior weight | effective n ≥ 50 earlier items | Inherited | The rolling priors start once this much history exists. Earlier items use the first prior (commit `7e8ab9e`), which is fitted on later data. |
| `POLARIZATION_PRIOR_STRENGTH` | 10 | Judgment | Added in `353da4a` (2026-08-18). Pseudo-degrees of freedom for shrinking each item's review variance; no tuning recorded. |
| `ExponentialWeightedStats` default | 730 days | Unused | Every caller passes the half-life explicitly. |

## Per-category settings (`config/categories.json`)

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| `coverage_prior` (movies, TV, music, books) | off | Fitted + rule | `scripts/analyze_categories.py` found no file-drawer effect (see the thresholds below). |
| `coverage_prior` (games) | **on** | User choice | Turned on 2026-11-30 against the script's recommendation: the walk-forward held-out test (C) cuts error 2.8%, but test B finds no sign that outlets skip games they dislike. |
| `max_review_lag_days` | 365 (TV, games, music); off (movies, books) | Judgment | Added in `0b9118a`. Reviews bulk-imported from Metacritic's old site carry the import date, so a review dated over a year after release is looked up as of release. Not tuned. Off for movies so movie scores didn't change; books have no review dates. |
| `exclude_release_types` (music) | reissue, compilation, archival | Judgment | Added in `8815301`. Classified by `scripts/release_types.py`, with manual fixes in `config/music_release_overrides.csv`. |
| `YEARS_OLD_FOR_ARCHIVAL` (`release_types.py`) | 10 years | Judgment | A recording described as made 10+ years before release counts as archival. |
| `grade_scores` (books) | Rave 90 / Positive 80 / Mixed 68 / Pan 43 | Fitted, then user choice | From `scripts/book_grade_calibration.py`: the average of outlets' own ratings for each Book Marks grade, weighting each outlet equally (743 reviews from 6 outlets, only 18 Pans). Replaced an earlier 88/80/67/49 fit on 3 outlets (`e3c264c`); the owner approved the result. One mapping applies to every year. |
| Letter-grade conversion (`book_grade_calibration.py`) | A = 100, B = 75, C = 50, … | External | Metacritic's published letter-grade conversion table. Stars out of 5 are ×20 and scores out of 10 are ×10, also as Metacritic does. |

## TV show scores (`scripts/tv_show_scores.py`)

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| τ_w² (season-to-season variance within a show) | ≈ 27 | Fitted | Re-estimated every run from Metacritic-scored seasons only; including 1–3-review seasons made it unstable. |
| `MIN_TAU_B_SQ` | 1.0 | Judgment | Floor on between-show variance, for when the prior's τ² minus τ_w² is near zero or negative. |
| Unscored seasons | counted in show scores, not in effects | External + judgment | Metacritic only scores seasons with 4+ reviews (`b83a560`). |

## Display (`src/App.jsx`, `SCORE_BANDS`)

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| Movies, TV, music bands | green 61+ / yellow 40–60 / red 0–39 | External | Metacritic's bands. Thresholds sit at .5 so fractional scores color like their rounded value (`5128c12`). |
| Games bands | 75+ / 50–74 / 0–49 | External | Metacritic's game bands (`cd57220`). |
| Books bands | 75+ / 58–74 / 0–57 | User choice | Book Marks has no bands; about 91% of books are still green. |

## Diagnostics (`scripts/analyze_categories.py`)

These don't change scores directly. They decide what the script recommends for
`coverage_prior`. All of them were written with the tests in `0b9118a`
(2026-11-17); the history doesn't show whether they were fixed before or after
the first results were seen.

| Setting | Value | How chosen | Notes |
|---|---|---|---|
| File-drawer rule (test B) | pooled odds ratio ≥ 1.10 per +10 points, and the share of outlets significantly positive exceeds the share significantly negative by ≥ 25 points | Judgment | |
| Per-outlet significance | \|z\| > 2.58 | Convention | Two-sided 1% level. |
| Coverage-gradient rule (test A) | t > 4 and p10→p90 gap ≥ 2 points | Judgment | |
| Held-out rule (test C) | error cut ≥ 1% | Judgment | Walk-forward since `9f6890d`. |
| Test B sample | outlets with ≥ 200 reviews, top 80 | Judgment | |
| Test C design | 3 observed reviews, items with ≥ 8 reviews, 5 random draws | Judgment | |

## Walk-forward validation (2026-11-30)

`scripts/validate_settings.py` tests the half-lives and critic shrinkage. Every
item is scored only with effects and priors built from earlier items, and
errors are measured against raw review scores, which no setting can change.
Besides reporting the best value in hindsight, it simulates choosing the
setting walk-forward: each year uses whichever value did best on earlier years.

- **Effects (500 days, shrinkage 20):** correcting for critics cuts error
  4–13%, but no grid value (125 days to no decay, shrinkage 2.5 to outlet-only)
  beats the defaults by more than 0.33%, except books (~0.8% with a
  2000-day half-life and shrinkage 5). Books have no review dates and data only
  from 2012, so they were left alone.
- **Prior half-life:** error rose with half-life in every category. Against
  2000 days, 250 days cut error 0.27% (movies) to 1.63% (games), and choosing
  walk-forward got nearly all of that (music −1.55%, games −1.48%). The gain was
  largest in recent years (music 2015–2026: −5.6%). 500 was picked rather than
  250 because 250 was the edge of the grid; shorter values were not tried after
  seeing the results, to avoid choosing in-sample. The switch moved scores by
  0.1–0.2 points on average (max 3.1, books).

### Uncertainty and calibration (added 2026-12-15)

The figures above came without valid error bars: the standard errors treated
items as independent, though every review by one outlet shares that outlet's
fitted effect, and about 43 settings were compared per category with no
correction. Since 2026-12-15 the script also reports, for each test:

- standard errors from a pigeonhole bootstrap (`--boot`, default 200), which
  resamples items, outlets and release years independently (item × year for
  the prior test). It is conservative;
- Holm-adjusted p-values against the default, within each test and across all
  categories and tests (grid settings only);
- a model confidence set (10%, range statistic): the settings that cannot be
  told apart from the best;
- the minimum detectable effect (2.8 standard errors) in % of the default's
  error, and standard errors for the walk-forward selection gain and the
  era table;
- calibration of the prior test's predictive distribution for the held-out
  mean: CRPS, log score, mean squared z (1 if calibrated), coverage of
  50/80/90% intervals and a PIT histogram. Squared error alone cannot tell
  whether τ² and σ² give uncertainty of the right size.

First run (2026-12-15, 200 replicates, data through 2026-12-15):

- Clustered t-stats are about a third of the old independent-items ones
  (e.g. movies effects best: −3.3 vs −9.5). Across all 158 grid comparisons,
  Holm finds only two settings better than the default (books effects,
  shrinkage 10 at half-life 500 and 1000) and 47 worse.
- Minimum detectable effect is 0.4–1.3% of error, so the earlier 0.1–0.3%
  differences are mostly below what the data can resolve.
- Games and music are the exception: the default (500 days) is outside the
  confidence set for both the effect half-life and the prior half-life, where
  only 125–250 days remain. Walk-forward selection gains for games and music
  effects have 90% intervals above zero, but they are small (≈0.3%).
- Calibration: in every category the default prior's predictive intervals are
  too wide (mean z² 0.83–0.92, 90% intervals cover 91–93%, hump-shaped PIT).
  This fits the τ² overstatement in the known gaps, and σ² is taken from raw
  rather than bias-corrected scores, which also inflates it. Shorter prior
  half-lives are better calibrated, and CRPS prefers 250 days in all five
  categories (−0.07% to −0.49%).
- No setting was changed on the basis of this run.

De-noised τ² (method sweep test #1, pre-registered, 2026-12-15): **failed**
its gate, passing in 2 of 5 categories against 4 needed. It is available as
the opt-in `adjusted_reviews` argument of `compute_shrinkage_params_ewa` and as
`validate_settings.py --denoised-tau`, but it is not used by the pipeline. It
fixed the interval width (mean z² ≈ 1) but worsened PIT shape in music and
books through a location bias. Details are in
`docs/sweeps/method_sweep_2026-12-15.md`.

Joint crossed-effects ridge (method sweep test #2, pre-registered, 2026-12-15;
`scripts/joint_effects.py`, `validate_settings.py --joint-ridge`): **failed**
its gate. It passed in 2 of 5 categories against 3 needed, and the movie score
change was 3.8 points against a cap of 1.0, almost all a uniform upward shift.
Error was lower in every category (movies −0.82%, t −4.7), but not
significantly so in TV, games or music. It is not used by the pipeline.

Settings judged with these tools are fixed in advance: see
`docs/sweeps/method_sweep_2026-12-15.md` (false-discovery budget).

## Known gaps

- Effects are looked up as of the *review* date in the live pipeline
  (`metacritic_adjusted_scores_v2.py`), but fitted at quarter-ends from items
  released before then. A review written after a quarter-end that follows
  its item's release gets an effect that already includes that item's
  reviews, including the critic's own. Validation and diagnostics look up as
  of release, so they don't have this leak.
- τ² is the variance of observed metascores (`compute_shrinkage_params_ewa`),
  which still contains within-item sampling noise, so it overstates
  between-item variance and thin items are shrunk slightly too little.

- The validation grids themselves (which values to try) were chosen by
  judgment. The prior half-life choice (500) was made after seeing results
  through 2026.
- Settings inherited from movies were applied to the newer categories without
  re-checking. Only `coverage_prior` and the book grade mapping were checked
  separately for each category.
