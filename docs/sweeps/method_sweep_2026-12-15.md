# Method sweep — 2026-12-15

Scope: methods outside the current toolkit that could improve the adjusted scores, screened against `docs/sweeps/project_card.md`. Four parallel research passes: (A+C) broad statistics and ML catalogs, (F) methods from other fields, (B+E) time series and causal inference, (G) evaluation and inference. Nothing was run; no code or scores changed. About 60 methods were triaged and 30 screened in detail.

## Code findings (verified by reading the code, not methods)

1. **τ² is not de-noised.** `scripts/metacritic_adjusted_scores_v2.py:164` sets τ² to the weighted variance of *observed* metascores. That variance still contains sampling noise (≈σ²/n) and critic-mix noise, so between-item variance is overstated and thin items are under-shrunk. Rough size for movies: σ²≈196, median n=13 → ≈15 of τ²≈225 (~7%); larger for TV and books. Found independently by two passes.
2. **The live effect lookup can include the item itself.** Effects are fitted at quarter-ends from items released before then (`compute_hierarchical_effects.py:82,104`), and the live pipeline looks them up as of the *review* date (`metacritic_adjusted_scores_v2.py:264-279`). A review written after a quarter-end that follows its item's release gets an effect that contains that item's reviews, including the critic's own deviation. This mostly affects sparse critics and pulls their adjusted score slightly back toward the metascore. A docstring already notes it (`analyze_categories.py:242`); `docs/MODEL_SETTINGS.md` does not list it under known gaps. Diagnostic test C already uses release-date lookups.
3. **The evaluation harness has no clustered uncertainty and no multiplicity control.**
   - `validate_settings.py:229-236`: the SE treats items as independent, although all of an outlet's reviews share one fitted effect.
   - About 43 grid t-stats per category are reported with no correction.
   - `improvement_pct` and the era table carry no SE.
   - Only point squared error is scored, so shrinkage calibration is never checked.
4. **The held-out target rewards predicting a critic's lean.** `validate_settings.py:114` adds the held-out review's own effect back into the prediction. That is legitimate for predicting the raw review, but it means the effects test partly scores critic-lean prediction, not only how accurate the displayed item score is.

## Ranked candidates

Ranked by whether the method addresses a named, confirmed weakness and fits the data, then by overfitting risk, then by effort.

| # | Method | Stage | Weakness addressed | Overfit | Effort | Evidence | Strongest reason it fails |
|---|---|---|---|---|---|---|---|
| 1 | **De-noised τ²** (Bühlmann–Straub credibility / DerSimonian–Laird moment estimator: τ² = Var(means) − mean(σ²/nᵢ), on adjusted means) | Shrinkage prior | Finding 1 | Low (no new parameters) | 2–3 h, numpy | Bühlmann–Straub (actuarial); DerSimonian & Laird 1986 via metafor docs. UNVERIFIED (primary not read) | Score changes concentrate on 1–4-review items, which held-out review MSE barely weights; σ² from raw scores partly offsets the bias |
| 2 | **Joint crossed-effects ridge**: score = μ + q_item + b_outlet + b_critic\|outlet + ε, time-weighted, refit quarterly walk-forward. Cheap precursor: a leave-self-out metascore as the effect target | Effects | Circularity (critic's own review in the target), Metacritic's secret weights, metascore revisions; handles outlets that review only prestige items | Low (2–3 variance ratios, fixable from current τ², σ², shrinkage-n) | 1 h precursor; 8–12 h full; scipy.sparse `lsqr`/CG, seconds per quarter | NeurIPS 2014 reviewer calibration (https://ar5iv.labs.arxiv.org/html/2109.09774) VERIFIED; MacKay et al. 2017 (https://pmc.ncbi.nlm.nih.gov/articles/PMC5367308/) VERIFIED; Piech et al. 2013 (https://ar5iv.labs.arxiv.org/html/1307.2579) VERIFIED. Found by 3 of 4 passes | Self-contamination is ~1/13 at the median n; gain may fall under the 0.3% noise floor seen in the grids |
| 3 | **Calibration scoring**: randomised PIT histogram, Gaussian CRPS / log score on the shrinkage predictive distribution | Evaluation | Finding 3: MSE cannot see a mis-sized τ² (and so cannot judge #1) | Low | ~3 h, scipy.stats | Gneiting & Raftery 2007, JASA (https://apps.dtic.mil/sti/pdfs/ADA459827.pdf). UNVERIFIED beyond abstract | Discretisation and non-normal tails (books) can look like miscalibration with no clean fix |
| 4 | **Two-way clustered SEs / pigeonhole bootstrap + model confidence set** over the setting grids | Evaluation | Finding 3 | Low; reduces forking paths | 4–8 h, numpy | Owen 2007 pigeonhole bootstrap (https://arxiv.org/pdf/0712.1111) VERIFIED abstract; Hansen–Lunde–Nason 2011 MCS VERIFIED abstract | May just confirm the status quo (the whole grid is in the confidence set) |
| 5 | **Variance decomposition** (generalizability theory: item / outlet / critic / item×critic / residual) | Diagnostic | Decides whether #6–#7 have anything to capture | Low | ~2 h, almost free from #2 | NeurIPS 2014 decomposition (46% quality / 9% reviewer / 46% noise) VERIFIED | Changes no scores |
| 6 | **Per-outlet scale (discrimination)** a_o + β_o·q, β shrunk toward 1 | Effects | Offsets are additive only; star-to-100 conversions and compressed-scale critics (e.g. The Complete Review in books) are not corrected | Medium (per outlet), high (per critic) | 5–10 h, numpy ALS | Cao & Stokes 2010 wine-judge bias/discrimination/variation (UNVERIFIED); LSC arXiv 2110.12607 VERIFIED (only modest real-data gain) | Bounded/discrete scales make β < 1 near the ends; confounded with #7 |
| 7 | **Per-critic reliability weights** 1/σ²_c, inverse-gamma shrunk toward the outlet | Scoring | One σ² for all critics | Medium (prior strength is a forking path) | 4–6 h, numpy | immer HRM docs VERIFIED; Piech PG1 VERIFIED (small gain) | Residual variance is mostly shared item×critic taste; compressed-scale critics would be wrongly upweighted unless #6 is fitted too |
| 8 | **Local-level Kalman filter for effects** (forward filter only, drift/noise ratio q by maximum likelihood) | Effects | One fixed decay for all; hard outlet n≥10 cutoff; ad hoc n/(n+20); quarterly grid. Combines decay and shrinkage in one posterior | Low (global q) | 6–10 h, numpy | fpp3 §8.1/8.5 (SES = ETS(A,N,N)) VERIFIED; Uto 2022 rater drift (https://pmc.ncbi.nlm.nih.gov/articles/PMC10615980/) VERIFIED | The half-life grid was flat from 125 d to no decay: little drift to capture |
| 9 | **Damped-trend (Holt) prior mean** | Shrinkage prior | Exponentially weighted mean lags grade inflation; the prior half-life optimum sat at the grid edge, the classic lag-bias signature | Low–medium | 3–4 h | fpp3 §8.2 VERIFIED | Prior half-life changes moved scores only 0.1–0.2 points |

Also screened, lower priority:
- **Per-review outlet instead of whole-career outlet**, checked with an event study of critics who change outlet. Low risk, 3–5 h. Fixes a documented look-ahead.
- **Predicting later reviews from the earliest k** instead of random k in test C. Targets the selected early-review set the public actually sees.
- **SNIPS propensity-weighted evaluation** (Schnabel et al. 2016, VERIFIED). Test B shows little selection outside games.
- **Split-half reliability across disjoint outlets.** Halves share effect history, which inflates agreement.
- **Conformal intervals for display.** Changes no scores.
- **Robust Huber means.** Would squeeze divisiveness.
- **Ordinal / many-facet Rasch for books.** Thresholds poorly identified at 94% Positive/Rave.
- **Change-point detection, Koren per-critic drift.** Drift looks small.
- **Excerpt text embeddings.** High overfitting risk; pull quotes are chosen to match the score.
- **Heckman selection.** No credible instrument.

## Dropped as already tried or variants of rejected methods
- Any single global half-life, REML/EB estimation of half-life or shrinkage-n: the grids were flat within 0.3%.
- MNAR rating models (Marlin–Zemel, Steck), Copas, PET-PEESE, RoBMA: covered by file-drawer tests A/B/C and the coverage prior.
- Matrix factorisation taste factors, critic×genre or critic×nationality interactions: variants of the genre adjustment the owner removed, and too thin at a median of 13 reviews.
- Elo/Glicko/TrueSkill (paired comparisons), Dawid–Skene/GLAD/MACE (categorical labels, too few Pans), Wang–Shah (one review per reviewer).
- DiD, synthetic control, IV, RD at TV's 4-review cutoff, double ML: no treatment question.
- Kirkus-style external grades: source blocked.

## False-discovery budget
- **Test at most 2 score-changing methods: #1 (de-noised τ²) and #2 (joint model, leave-self-out precursor first).** Treat #3–#5 as infrastructure, built and checked *before* either test is run, so the tests can actually detect what they target. Build #6–#9 only if #5 shows enough variance for them to capture.
- **Pre-register before looking.** For each test, write the metric and the gate into `docs/MODEL_SETTINGS.md` first. Suggested gates:
  - #1: CRPS improves *and* the PIT histogram becomes flatter in ≥4 of 5 categories, with no category's MSE worse by >0.1%.
  - #2: walk-forward held-out MSE improves with two-way clustered t > 3 in ≥3 of 5 categories, *and* movie scores move less than X points (owner sets X).
- **Correct for multiplicity.** Use Holm across 2 tests × 5 categories = 10 comparisons. For the record, about 30 methods were screened in this sweep, which is why only 2 go forward.
- **Held-out period.** No clean holdout exists: the prior half-life was chosen on data through 2026. Develop on items released through 2024, and evaluate the pre-registered gate once on 2025–2026. Any further tuning after that must wait for data arriving after 2026-12-15.
- **The project's funnel:** walk-forward test in `scripts/validate_settings.py` → owner approval → entry in `docs/MODEL_SETTINGS.md` marked "Fitted" (not "User choice").
  - #1 next step: add the estimator behind a flag and score it with #3.
  - #2 next step: implement the leave-self-out target as a `validate_settings.py` variant; only if it clears the gate, build the full joint ridge.
- **Fixes, not tests.** Findings 2 and 4 are bugs or design notes. Finding 2 can be fixed by looking up effects as of release, which test C already does. It changes scores, so it needs owner approval, and it should be logged as a fix rather than counted against the budget.

## Catalog coverage
- **Read:** CRAN task views (Bayesian, Psychometrics, MissingData, Robust, MetaAnalysis, MixedModels, MachineLearning) headings and package lists; scikit-learn and statsmodels user-guide tables of contents; fpp3 table of contents and §8.1, 8.2, 8.5; ruptures documentation; The Effect table of contents and chapters 20–22; key papers via ar5iv/PMC.
- **Table of contents only:** Mixtape.
- **Unreadable:** several PDFs (CGM 2011, Koren 2009, Atanasiu 2007, Marlin–Zemel), so those citations are UNVERIFIED.

## Follow-up (same day): evaluation upgrades built

Candidates #3 and #4 were added to `scripts/validate_settings.py` and run once
on all categories. Results are in `docs/MODEL_SETTINGS.md` (Uncertainty and
calibration). The finding that bears on #1: the prior's predictive intervals
are too wide in every category (mean z² 0.83–0.92), the direction the τ²
overstatement predicts. σ² from raw rather than bias-corrected scores pushes
the same way, so a test of #1 should state in advance whether σ² is also
recomputed on adjusted scores. The gate written above was set before this run;
it stands unchanged.

## Pre-registration: test #1, de-noised τ² (written 2026-12-15, before any run)

**Variant (one specification, no alternatives will be tried).** The prior
describes the quantity that gets shrunk: an item's *bias-corrected* mean. So
all three prior parameters are computed from bias-corrected reviews (effects
looked up as of release), with the same half-life (500 days), quarterly grid
and item set (items with a metascore) as today:
- grand mean = time-weighted mean of item adjusted means ȳᵢ;
- σ² = time-weighted mean of within-item variance of adjusted reviews;
- τ² = time-weighted variance of ȳᵢ − σ² × time-weighted mean of 1/nᵢ (the
  method-of-moments / Bühlmann–Straub correction for sampling noise), with a
  floor of 1.0 (as `MIN_TAU_B_SQ` in `tv_show_scores.py`). With the coverage
  prior (games), the same correction applies to the residual variance.

This answers the open question above: σ² is recomputed on adjusted scores, as
part of the same variant, not as a separate test.

**Comparison.** The prior test in `validate_settings.py` (3 random reviews per
item with ≥8, 5 draws), current method vs variant, both at half-life 500.

**Gate, evaluated on items released 2025–2026 only.** Pass if, in at least 4 of
5 categories, all of these hold:
1. CRPS is lower than the current method's;
2. the PIT histogram is flatter: smaller L1 distance from uniform (sum over 10
   bins of |share − 0.1|);
3. squared error is not worse by more than 0.1%.

**Reporting.** The full-period results are reported as secondary and are not
part of the gate. For each category the bootstrap t of the CRPS difference is
reported, together with a Bonferroni p over the 10 planned comparisons (p × 10).
This is conservative and stands in for the planned Holm until test #2 exists.

**No tuning.** Code correctness is checked only on synthetic data with a known
τ². If the gate fails, the variant is not adjusted and rerun; it is recorded as
failed.

## Result: test #1, de-noised τ² — FAILED the gate (run 2026-12-15)

`python scripts/validate_settings.py --denoised-tau --boot 200`, run once.
A reporting crash after the verdict was fixed, and the identical
(deterministic) rerun wrote the JSON. The variant was not changed.

| Gate period (2025–26) | items | CRPS | t | PIT L1, current → new | squared error | gate |
|---|---|---|---|---|---|---|
| Movies | 778 | −0.36% | −0.7 | 0.102 → 0.065 | −0.53% | pass |
| TV | 343 | −0.28% | −0.9 | 0.098 → 0.098 (tie, not flatter) | −0.41% | fail |
| Games | 820 | −0.39% | −4.5 | 0.191 → 0.150 | −0.13% | pass |
| Music | 389 | −1.14% | −0.9 | 0.096 → 0.141 | −1.79% | fail |
| Books | 491 | −2.61% | −2.1 | 0.241 → 0.327 | −3.47% | fail |

**Verdict: 2 of 5 pass (4 needed). Test #1 is recorded as failed, and no
production setting changes.**

**Secondary (not part of the gate, not to be used to rescue it):**
- Full period: CRPS improves in all five categories, with t from −3.0 to
  −6.1. Squared error improves by 0.15–4.2%, except games (+0.01%).
- The interval *width* is fixed everywhere: mean z² goes from 0.83–0.92 to
  0.96–1.04.
- Where the PIT gets worse (music, books), the histogram tilts toward high
  values. The held-out means come in above the prediction, so this is a
  *location* bias, not a width problem. That is consistent with stronger
  shrinkage toward a prior mean that lags rising scores (candidate #9,
  damped-trend prior mean).
- Any follow-up is a new test that counts against the budget: it would need
  its own pre-registration and a holdout that does not reuse 2025–26.

## Pre-registration: test #2, joint crossed-effects ridge (written 2026-12-15, before any code)

The owner asked for the full joint model, not the leave-self-out precursor, so
this is the one specification tested. Two gate choices were set by the owner
before writing this: a 1.0-point cap on score movement, and a full-period
gate with a 2025–26 check. The reason for the second: the expected gain is about
0.3%, while the minimum detectable effect on 2025–26 alone is about 2%.

**Model.** At each quarter-end T (the same quarterly grid as today), fit on the
reviews of items released strictly before T, each weighted
w = exp(−ln2 · age / 500 days), where age = T − release (as today):

  minimise Σ w (score − μ − q_item − b_outlet − d_critic)²
           + λ_q Σ w_item q_item² + λ_o Σ b_outlet² + λ_c Σ d_critic²

- μ = weighted mean score (unpenalised).
- b_outlet is the outlet on *that review*, not the critic's whole-career
  outlet. d_critic is the critic's deviation; it is absent when no critic is
  named (games, music, unnamed reviews).
- Penalties are fixed from existing settings, with no tuning:
  - λ_c = 20: in weighted-count units this gives exactly today's
    n/(n+20) critic shrinkage;
  - λ_o = 10: today's minimum outlet weight. Large outlets are unaffected;
    small ones are shrunk instead of being dropped;
  - λ_q = σ²/τ² from the current walk-forward prior as of T (500-day
    half-life). The item penalty is scaled by the item's own time weight, so
    item shrinkage does not depend on age.
- The model is solved by backfitting, warm-started from the previous quarter,
  until the maximum parameter change is below 1e-4 or 300 sweeps.

A review's effect is b_outlet + d_critic as of its item's release, looked up in
the same way as the current effects in `validate_settings.py`.

**Comparison.** The effects test in `validate_settings.py`: predict each review
of an item with ≥5 reviews from the item's other reviews. Joint model vs the
current default (500 days, shrinkage 20; outlet-only for games and music).

**Gate.** A category passes if both hold:
1. the full-period squared error is lower, with a clustered (pigeonhole
   bootstrap) t below −3;
2. squared error is not higher on items released 2025–26.

Test #2 passes if at least 3 of 5 categories pass, **and** the mean absolute
change in movies' bias-corrected scores (mean of score − effect, as of release,
joint vs current) is at most 1.0 point.

**Reporting.** Bonferroni p over the 10 planned comparisons (p × 10), the
score movement per category (mean and max), and convergence. If the gate
fails, the model is not changed and rerun.

**Amendment (2026-12-15, before any real-data run).** A synthetic check found
a problem with the specification. In the simulation, 10 of 30 outlets review
only items above quality 65, and the true effects are known.

| Item penalty | Bias, selective outlets | Bias, other outlets | Effect RMSE |
|---|---|---|---|
| Pre-registered λ_q = σ²/τ² | +0.89 | −0.11 | 1.61 |
| λ_q = 0 (item fixed effects) | −0.05 | +0.01 | 1.58 |

The pre-registered λ_q pulls item quality toward the mean, so outlets that
cover only good items absorb the shortfall and look generous. That
reintroduces the selection bias the joint model is meant to remove. **The
item penalty is changed to λ_q = 0 (item fixed effects); nothing else
changes.** The change is made on synthetic evidence only, before real data
was looked at.

## Result: test #2, joint crossed-effects ridge — FAILED the gate (run 2026-12-15)

`python scripts/validate_settings.py --joint-ridge --boot 200`, run once, with
the amended specification (item fixed effects). Every quarter converged
(median 12–60 sweeps). The movies fit takes about 5 minutes.

| Category | Full-period error | t | 2025–26 error (items) | Score change, mean \|Δ\| (signed; p95; max) | Gate |
|---|---|---|---|---|---|
| Movies | −0.82% | −4.7 | −0.32% (980) | 3.77 (+3.77; 5.4; 8.2) | pass |
| TV | −0.48% | −2.2 | −0.64% (449) | 0.46 (+0.35; 1.0; 3.0) | fail: t |
| Games | −0.16% | −1.5 | −0.02% (923) | 0.32 (+0.24; 0.7; 1.2) | fail: t |
| Music | −0.21% | −2.1 | −0.03% (883) | 0.96 (−0.94; 2.0; 3.5) | fail: t |
| Books | −0.57% | −3.3 | −0.49% (1,234) | 0.29 (+0.19; 0.8; 4.3) | pass |

**Verdict: 2 of 5 categories pass (3 needed), and the movie score change is
3.77 points against a cap of 1.0. Test #2 is recorded as failed, and no
production setting changes.**

**Secondary (not part of the gate, not to be used to rescue it):**
- The point estimate improves in every category, both in the full period and
  in 2025–26. For movies, the joint model beats every grid setting (the best
  grid setting gains only −0.12%). The gates that failed were power gates
  (t), not error getting worse.
- The movie score change is almost all a uniform level shift (signed +3.77 ≈
  mean absolute 3.77). Current effects are measured against Metacritic's
  weighted metascore; joint effects are measured against the fitted item
  level, so every adjusted movie score would rise by about 4 points. That
  changes the displayed scores and colour bands, though it barely reorders
  rankings. It counts against the cap as written.

## Budget status

Both planned tests are used up and both failed their gates. Any further test
(a damped-trend prior mean, the joint model with level re-centring, a
games/music half-life of 250) is outside this sweep's budget. It would need a
new pre-registration that names this sweep's 2 failures in its multiplicity
count, and a holdout that does not reuse 2025–26. The best holdout is data
arriving after 2026-12-15.

**Later test (2026-12-23):** outlet noise weighting is pre-registered in
`outlet_noise_weighting_prereg.md`, on items released from 2026-12-24, to be
run once on or after 2029-01-31.
