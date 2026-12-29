"""Private, offline movie and TV audit. Run with uv run --with duckdb --with pandas scripts/audit_screen.py.
Inputs in data/blended/screen_audit, see sources below. Never edits live rankings.
"""

from pathlib import Path
import json
import unicodedata
import zipfile
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/blended/screen_audit"
# Kaggle dataset handles, downloaded via /api/v1/datasets/download/{handle}.
SOURCES = {
    "latest": "alanvourch/tmdb-movies-daily-updates",
    "tv": "asaniczka/full-tmdb-tv-shows-dataset-2023-150k-shows",
    "cine": "muhammetyorulmaz1/cinegraph-tmdb-movies-tv-and-people-dataset",
    "lb": "titouann/letterboxd-140m-movies-ratings-2026",
    "ml": "justsahil/movielens-32m",
    "rt2": "stefanoleone992/rotten-tomatoes-movies-and-critic-reviews-dataset",
    "maze": "edudev-commons-org/tv-series-catalogue",
}


def read(archive, suffix, fields):
    with zipfile.ZipFile(OUT / f"{archive}.zip") as z:
        (path,) = [n for n in z.namelist() if n.endswith(suffix)]
        return pd.read_csv(z.open(path), usecols=fields.split(), low_memory=False)


def key(s):
    return "".join(
        x
        for x in unicodedata.normalize("NFKD", str(s).casefold().replace("&", "and"))
        if x.isalnum()
    )


def source_data(tv):
    if not (OUT / "films.parquet").exists():
        with zipfile.ZipFile(OUT / "lb.zip") as z:
            z.extract("films.parquet", OUT)
    lb = duckdb.sql(
        f"""select imdb_id, regexp_replace(title,' [(][0-9]{{4}}[)]$', '') as title, year,
                    letterboxd_rating score, letterboxd_rating_count votes from '{OUT}/films.parquet'"""
    ).df()
    data = {} if tv else {"lb": lb}
    if tv:
        full = read(
            "tv", ".csv", "id name first_air_date vote_average vote_count"
        ).rename(columns={"name": "title"})
        update = read(
            "cine",
            "/tv_shows.csv",
            "tmdb_id imdb_id title first_air_date vote_average vote_count",
        ).rename(columns={"tmdb_id": "id"})
        tm = pd.concat([update, full]).drop_duplicates("id")
        tm["year"] = tm.first_air_date.str[:4]
        data["maze"] = read(
            "maze", "tv_series.csv", "name premiered_year imdb_id rating_average"
        ).rename(
            columns={
                "name": "title",
                "premiered_year": "year",
                "rating_average": "score",
            }
        )
    else:
        tm = read(
            "latest", ".csv", "id title release_date imdb_id vote_average vote_count"
        )
        tm["year"] = tm.release_date.str[:4]
        rt = read(
            "rt2",
            "_movies.csv",
            "movie_title original_release_date audience_rating audience_count",
        )
        rt["year"] = rt.original_release_date.str[:4]
        data["rt"] = rt.rename(
            columns={
                "movie_title": "title",
                "audience_rating": "score",
                "audience_count": "votes",
            }
        )
        ml = read("ml", "links.csv", "movieId imdbId")
        ml["imdb_id"] = ml.imdbId.map(lambda v: f"tt{v:07d}")
        if not (OUT / "ml_scores.csv").exists():
            with zipfile.ZipFile(OUT / "ml.zip") as z:
                z.extract("ml-32m/ratings.csv", OUT)
            duckdb.sql(
                f"""copy (select movieId,avg(rating) score,count(*) votes from
                read_csv_auto('{OUT}/ml-32m/ratings.csv') group by movieId) to '{OUT}/ml_scores.csv' (header)"""
            )
        data["ml"] = ml.merge(pd.read_csv(OUT / "ml_scores.csv"))
    data["tm"] = tm.rename(columns={"vote_average": "score", "vote_count": "votes"})
    return data


def attach(d, s, name):
    s = s.copy()
    if "votes" not in s:
        s["votes"] = np.nan
    if "imdb_id" not in s:
        s["imdb_id"] = None
    s = s[s.score.notna() & (s.votes.isna() | (s.votes > 0))].copy()
    s["imdb_id"] = s.imdb_id.where(s.imdb_id.str.fullmatch("tt[0-9]+", na=False))
    ids = s[s.imdb_id.notna() & ~s.imdb_id.duplicated(False)].set_index("imdb_id")
    cols = ["score", "votes"]
    hits = d[["tconst"]].join(ids[cols], on="tconst")
    hits["method"] = np.where(hits.score.notna(), "id", "")
    if "title" in s:
        # Conservative fallback. Never replace a conflicting IMDb identity.
        s["year"] = pd.to_numeric(s.year, errors="coerce")
        s = s[s.year.isin(d.year) & s.title.notna()].copy()
        s["key"] = s.title.map(key)
        k = ["key", "year"]
        exact = s[~s.duplicated(k, False) & (s.key != "")].set_index(k)
        j = d[k].join(exact[["imdb_id", *cols]], on=k)
        ok = (
            ~d.duplicated(k, False)
            & hits.score.isna()
            & j.score.notna()
            & (j.imdb_id.isna() | (d.tconst.isna() & ~j.imdb_id.isin(d.tconst)))
        )
        hits.loc[ok, cols] = j.loc[ok, cols]
        hits.loc[ok, "method"] = "title"
    d[name], d[name + "_n"], d[name + "_via"] = hits.score, hits.votes, hits.method
    d[name + "_imdb"] = d.tconst.where(hits.method == "id")
    if "title" in s:
        d.loc[ok, name + "_imdb"] = j.loc[ok, "imdb_id"]


def load(tv):
    cat = "tv" if tv else "movies"
    d = pd.DataFrame(
        json.loads(
            (
                ROOT
                / "public/data"
                / ("tv_shows_all.json" if tv else "movies_all.json")
            ).read_text()
        )["items"]
    )
    if tv:
        d["year"] = d.first_year
    d["key"] = d.title.map(key)
    old = pd.read_csv(OUT.parent / f"{cat}_blended.csv").rename(
        columns={"movie_slug": "slug"}
    )
    d = d.merge(
        old[["slug", "tconst", "averageRating", "imdb_adjusted", "numVotes"]],
        how="left",
        validate="1:1",
    )
    for name, s in source_data(tv).items():
        attach(d, s, name)
    path = OUT.parent / "tv_user_scores.csv" if tv else OUT / "mc.csv"
    if path.exists():
        u = pd.read_csv(path).drop_duplicates("slug").set_index("slug")
        d["mc"] = d.slug.map(u.user_score)
        d["mc_n"] = np.nan
        d["mc_via"] = np.where(d.mc.notna(), "slug", "")
    d.to_csv(OUT / f"{cat}_matches.csv", index=False)
    return d


def residual(y, x):
    return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def evaluate(t, source, target):
    if len(t) < 60:
        return {}
    s = t[source].to_numpy()
    y = t[target].to_numpy()
    c = t.adjusted_score.to_numpy()
    i = t.averageRating.to_numpy()
    x = np.column_stack(
        [
            np.ones(len(t)),
            c,
            i,
            np.log10(t.numVotes),
            np.log1p(t.n_reviews),
            t.year - 2000,
        ]
    )
    if t[source + "_n"].notna().all():
        x = np.column_stack([x, np.log10(t[source + "_n"])])
    if t[target + "_n"].notna().all():
        x = np.column_stack([x, np.log10(t[target + "_n"])])
    errors = []
    for m in (x, np.column_stack([x, s])):
        pred = np.zeros(len(t))
        for fold in range(5):
            test = (t.year.to_numpy() % 5) == fold
            pred[test] = m[test] @ np.linalg.lstsq(m[~test], y[~test], rcond=None)[0]
        errors.append((pred - y) ** 2)
    base, plus = np.sqrt(np.mean(errors, axis=1))
    # Resample whole release years, keeping paired out-of-fold predictions.
    sums = (
        pd.DataFrame({"a": errors[0], "b": errors[1], "year": t.year.to_numpy()})
        .groupby("year")
        .sum()
        .to_numpy()
    )
    rng = np.random.default_rng(42)
    a, b = sums[rng.integers(len(sums), size=(2000, len(sums)))].sum(axis=1).T
    lo, hi = np.percentile(100 * (1 - np.sqrt(b / a)), [2.5, 97.5])
    return dict(
        n=len(t),
        partial=corr(residual(s, x), residual(y, x)),
        base=base,
        plus=plus,
        gain=100 * (1 - plus / base),
        lo=lo,
        hi=hi,
    )


def analyze(d, tv):
    names = (["tm", "maze"] if tv else ["tm", "lb", "ml", "rt"]) + (
        ["mc"] if "mc" in d else []
    )
    cat = "tv" if tv else "movies"
    print(cat, len(d), d.tconst.count(), (d.year >= 2025).sum())
    rows = []
    comparisons = []
    for name in names:
        n = d[name + "_n"]
        for low, high in (
            [(0, np.inf)]
            if n.isna().all()
            else [(1, 49), (50, 99), (100, 499), (500, np.inf), (100, np.inf)]
        ):
            ok = d[name].notna() & (n.between(low, high) if low else True)
            t = d[ok & (d.numVotes >= 1000)]
            pop = np.nan
            if low and len(t) > 30:
                x = np.column_stack(
                    [
                        np.ones(len(t)),
                        t.adjusted_score,
                        t.averageRating,
                        t.year,
                        np.log10(t.numVotes),
                    ]
                )
                pop = corr(
                    residual(t[name].values, x),
                    residual(np.log10(t[name + "_n"]).values, x),
                )
            rows.append(
                dict(
                    source=name,
                    low=low,
                    high=high,
                    total=ok.sum(),
                    new=(ok & d.tconst.isna()).sum(),
                    recent=(ok & (d.year >= 2025)).sum(),
                    core=len(t),
                    ids=(ok & (d[name + "_via"] == "id")).sum(),
                    critics=t[name].corr(t.adjusted_score),
                    imdb=t[name].corr(t.averageRating),
                    pop=pop,
                )
            )
            for target in names:
                if target == name:
                    continue
                test = t[
                    t[target].notna()
                    & (t[target + "_n"].isna().all() | (t[target + "_n"] >= 100))
                ]
                result = evaluate(test, name, target)
                if result:
                    comparisons.append(
                        dict(source=name, target=target, low=low, high=high, **result)
                    )
    for filename, table in [
        ("coverage", pd.DataFrame(rows)),
        ("validation", pd.DataFrame(comparisons)),
    ]:
        table.to_csv(OUT / f"{cat}_{filename}.csv", index=False)
        print(
            table[(table.low.isin([0, 100])) & (table.high == np.inf)]
            .round(3)
            .to_string(index=False)
        )


def checks(cat):
    d = pd.read_csv(OUT / f"{cat}_matches.csv")
    pairs = (
        [("tm", "maze"), ("tm", "mc"), ("maze", "mc")]
        if cat == "tv"
        else [
            ("lb", "mc"),
            ("lb", "ml"),
            ("lb", "tm"),
            ("tm", "rt"),
            ("tm", "mc"),
            ("rt", "lb"),
        ]
    )
    rows = []
    for s, t in pairs:
        mask = (d.numVotes >= 1000) & d[s].notna() & d[t].notna()
        for name in [s, t]:
            if d[name + "_n"].notna().any():
                mask &= d[name + "_n"] >= 100
        a = d[mask].copy()
        for label, v in [
            ("all", a),
            ("2015+", a[a.year >= 2015]),
            ("2022+", a[a.year >= 2022]),
        ]:
            if len(v) < 60:
                continue
            c = np.column_stack([np.ones(len(v)), v.adjusted_score, v.imdb_adjusted])
            result = evaluate(v, s, t)
            rows.append(
                dict(
                    source=s,
                    target=t,
                    period=label,
                    simple=corr(residual(v[s].values, c), residual(v[t].values, c)),
                    **result,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / f"{cat}_checks.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    if cat == "movies":
        for floor in [100, 500, 1000]:
            h = d.lb_n >= floor
            print(
                "LB",
                floor,
                h.sum(),
                (h & d.tconst.isna()).sum(),
                (h & (d.year == 2026)).sum(),
                (h & (d.numVotes >= 1000)).sum(),
            )
        missing = d.tconst.isna()
        print("combined", (missing & ((d.lb_n >= 500) | (d.tm_n >= 100))).sum())
        print(
            "union",
            (missing & ((d.lb_n >= 100) | (d.tm_n >= 100) | (d.rt_n >= 100))).sum(),
        )
        print("both", (missing & (d.lb_n >= 500) & (d.tm_n >= 100)).sum())
        candidates = d[missing & ((d.lb_n >= 500) | (d.tm_n >= 100))].copy()
        candidates["same_external_id"] = candidates.lb_imdb.notna() & (
            candidates.lb_imdb == candidates.tm_imdb
        )
        ratings = pd.read_csv(
            OUT.parent / "imdb/title.ratings.tsv.gz",
            sep="\t",
            usecols=["tconst", "numVotes"],
        ).set_index("tconst")
        candidates["candidate_id"] = candidates.lb_imdb.fillna(candidates.tm_imdb)
        candidates["candidate_votes"] = candidates.candidate_id.map(ratings.numVotes)
        overrides = pd.read_csv(ROOT / "config/imdb_overrides.csv", comment="#")
        candidates["override"] = candidates.slug.isin(overrides.movie_slug)
        candidates["review_first"] = (
            candidates.same_external_id
            & (candidates.lb_n >= 500)
            & (candidates.tm_n >= 100)
            & (candidates.candidate_votes >= 100)
            & ~candidates.override
        )
        candidates.sort_values(
            ["review_first", "candidate_votes"], ascending=False
        ).to_csv(OUT / "movie_candidates.csv", index=False)
        print(
            "corroborated",
            (
                candidates.same_external_id
                & (candidates.lb_n >= 500)
                & (candidates.tm_n >= 100)
            ).sum(),
        )
        print("recent", ((d.lb_n >= 500) & (d.year >= 2025)).sum())
    print(
        "2026",
        d[d.year == 2026][["tm", "mc"]].count(),
        (d[d.year == 2026].tm_n >= 100).sum(),
    )


if __name__ == "__main__":
    for tv in (True, False):
        analyze(load(tv), tv)
        checks("tv" if tv else "movies")
