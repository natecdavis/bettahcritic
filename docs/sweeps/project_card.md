# Project card — adjusted critic scores (method sweep, 2026-12-15)

**Question and decision.** Estimate each item's "true" critical reception (movies, TV seasons, games, music albums, books) from the reviews it got, correcting for *which* critics/outlets happened to review it and shrinking thin items toward a prior. Output: a 0–100 adjusted score + divisiveness per item, shown on a public web app and refreshed daily. Decision fed: the ranking/colour band a reader sees. No money at stake; the cost of error is wrong rankings, and the cost of complexity is a daily cron job that must stay fast (~seconds to minutes) and maintainable.

**Data shape.** Reviews: movies ~407k (21.6k items, median 13 reviews/item, 115 outlets, 87% named critic), games ~383k, music ~176k, TV ~72k (seasons), books ~122k (17.4k books). Games/music have **no critic names** (outlet-only). Books: Book Marks' 4-level grades (Rave/Positive/Mixed/Pan → 90/80/68/43), no review dates, 94% Positive/Rave. Scores are often converted from stars/letters/10-pt scales, so heavily discretised. History back to 1930s (sparse) but dense from ~2000. Quirks: bulk-imported old reviews carry import date; Metacritic metascore is itself a weighted mean with secret outlet weights; critics choose what to review (non-random missingness; file-drawer tests found none except a prominence gradient in games); Metacritic only scores TV seasons with 4+ reviews.

**Current pipeline.**
1. Effects: two-stage, not joint. Outlet effect = exp-weighted (half-life 500d) mean of (review − item metascore), re-estimated quarterly; critic deviation from outlet shrunk with n/(n+20). Purely additive offsets.
2. Scoring: adjusted reviews averaged; normal–normal empirical-Bayes shrinkage to a walk-forward grand mean with τ², σ² (half-life 500d). Games optionally use a review-count-dependent prior mean.
3. Divisiveness: SD of adjusted reviews, variance shrunk toward an EWA prior (strength 10).
4. TV shows: show→season hierarchical posterior.
5. Evaluation: walk-forward held-out review prediction error (`validate_settings.py`), file-drawer tests A/B/C (`analyze_categories.py`).

**Already tried / settled.** Half-lives 125d–∞ and shrinkage 2.5–outlet-only (defaults within 0.3%); prior half-life 250–2000 (500 chosen); coverage prior (file drawer) per category; book grade calibration from outlets' own ratings; genre adjustment (removed by owner request); (slug,year) keying (reverted to slug). Kirkus stars source dropped (blocked).

**Already held.** Review excerpts and URLs for every review; platform for games; release descriptions for music; listed seasons for TV; diagnostics JSON per category; walk-forward validation harness.

**Evaluation rules.** A change must beat current settings on walk-forward held-out review error (items scored only from earlier data), consistently across years/categories; settings chosen after seeing results are flagged as overfit risk in `docs/MODEL_SETTINGS.md`. Owner approves any score-changing change.

**Compute limits.** Single Mac laptop; full pipeline ~18 s per category; numpy/pandas/scipy only (statsmodels broken in env); daily cron at 7am must stay well under minutes. Serial runs.
