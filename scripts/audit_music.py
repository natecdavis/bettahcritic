"""Private music audience audit. Run with uv run --with pandas --with requests --with tqdm --with orjson scripts/audit_music.py.
Download release-group.tar.xz from https://data.metabrainz.org/pub/musicbrainz/data/json-dumps/20261226-001001/
into data/blended/music_audit/ and run audit_music_bea.py first. No ranking writes.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import unicodedata

import numpy as np
import orjson
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/blended/music_audit"
SHA = "0b869ada7ec6cc0fdb4c09f307acce1371a0e14d8f6fcf621807730b5a9a647e"


def key(s):
    s = unicodedata.normalize("NFKD", s.casefold().replace("&", "and"))
    return "".join(c for c in s if c.isalnum())


def groups(path, checksum):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError("MusicBrainz checksum mismatch")
    with subprocess.Popen(
        ["tar", "-xOf", str(path), "mbdump/release-group"], stdout=subprocess.PIPE
    ) as p:
        for line in p.stdout:
            if not line.startswith(b'{"'):
                continue
            try:
                d = orjson.loads(line)
            except orjson.JSONDecodeError:
                # Detect concatenated objects without silently losing candidates.
                raw = line.decode()
                decoder = json.JSONDecoder()
                while raw.strip():
                    obj, end = decoder.raw_decode(raw.lstrip())
                    raw = raw.lstrip()[end:]
                    yield obj
                continue
            yield d
        if p.wait():
            raise RuntimeError("Incomplete MusicBrainz extraction")


def musicbrainz(catalog, path=OUT / "release-group.tar.xz", checksum=SHA):
    titles = set(catalog.k)
    rows = []
    for d in groups(path, checksum):

        year = d["first-release-date"][:4] if d["first-release-date"] else ""
        if not year.isdigit() or d["primary-type"] not in ("Album", "EP"):
            continue
        if key(d["title"]) not in titles:
            continue
        artist = "".join(a["name"] + a["joinphrase"] for a in d["artist-credit"])
        rating = d["rating"]
        rows.append(
            dict(
                year=int(year),
                title=d["title"],
                artist=artist,
                id=d["id"],
                score=rating["value"],
                votes=rating["votes-count"],
            )
        )

    return pd.DataFrame(rows)


def match(catalog, source):
    s = source.drop_duplicates("id").copy()
    s["k"], s["a"] = s.title.map(key), s.artist.map(key)
    pairs = catalog.merge(
        s[(s.k != "") & (s.a != "")], on=["a", "k"], suffixes=("", "_src")
    )
    pairs = pairs[(pairs.year - pairs.year_src).abs() <= 1]
    return pairs[~pairs.slug.duplicated(False) & ~pairs.id.duplicated(False)].copy()


def residual(x, controls):
    design = np.column_stack([np.ones(len(x)), *controls])
    return x - design @ np.linalg.lstsq(design, x, rcond=None)[0]


def stats(d):
    if len(d) < 10:
        return dict(n=len(d))
    c, x = d.adjusted_score, d.score
    controls = [c, d.year, np.log1p(d.n_reviews)]
    result = dict(
        n=len(d),
        critic=x.corr(c),
        spread=x.std(),
        popularity=residual(x, controls).corr(residual(np.log(d.votes), controls)),
    )
    for name, count in [("aoty", "aoty_n"), ("user_score", "user_n")]:
        t = d[d[count] >= 20].dropna(subset=[name])
        result[name + "_n"] = len(t)
        if len(t) >= 10:
            result[name] = t.score.corr(t[name])
            result[name + "_partial"] = residual(t.score, [t.adjusted_score]).corr(
                residual(t[name], [t.adjusted_score])
            )
    # Out-of-year prediction of AOTY. Compare the same records with and without
    # the new score, controlling for both number of critics and audience size.
    t = d[d.aoty_n >= 20].dropna(subset=["aoty"])
    if len(t) >= 30 and t.year.nunique() >= 3:
        X = np.column_stack(
            [
                np.ones(len(t)),
                t.adjusted_score,
                np.log(t.votes),
                np.log1p(t.n_reviews),
                t.score,
            ]
        )
        y = t.aoty.to_numpy()
        errors = []
        for design in (X[:, :-1], X):
            pred = np.empty(len(y))
            for year in t.year.unique():
                test = (t.year == year).to_numpy()
                beta = np.linalg.lstsq(design[~test], y[~test], rcond=None)[0]
                pred[test] = design[test] @ beta
            errors.append((pred - y) ** 2)
        result["base_rmse"], result["plus_rmse"] = np.sqrt(np.mean(errors, axis=1))
        # Paired album resampling conditional on the fitted out-of-year predictions.
        rng = np.random.default_rng(20261228)
        gain = []
        for batch in range(20):
            idx = rng.integers(len(y), size=(100, len(y)))
            gain.extend(
                np.sqrt(errors[0][idx].mean(axis=1))
                - np.sqrt(errors[1][idx].mean(axis=1))
            )
        result["gain_lo"], result["gain_hi"] = np.percentile(gain, [2.5, 97.5])
    return result


def main():
    cat = pd.DataFrame(
        json.loads((ROOT / "public/data/music_all.json").read_text())["items"]
    )
    from blend_music import load_legacy, legacy_eligible

    baseline = load_legacy()
    baseline = baseline[legacy_eligible(baseline)]
    cat["k"], cat["a"] = cat.title.map(key), cat.subtitle.fillna("").map(key)
    cat["ranked"] = cat.slug.isin(baseline.slug)
    cat["recent"] = cat.release_date > "2025-04-13"
    cat = cat.merge(
        baseline[["slug", "aoty", "aoty_n", "user_score", "user_n"]],
        how="left",
        validate="1:1",
    )
    print(
        "catalog, ranked, recent, recent ranked",
        len(cat),
        cat.ranked.sum(),
        cat.recent.sum(),
        (cat.recent & cat.ranked).sum(),
    )
    sources = {}
    files = sorted((OUT / "bea").glob("*.json"))
    if files:
        sources["bea"] = pd.DataFrame(
            [r for f in files for r in json.loads(f.read_text())]
        )
    # https://huggingface.co/datasets/reapxdev/discogs-scraper/resolve/main/discogs-scraper.csv
    if (OUT / "discogs.csv").exists():
        disc = pd.read_csv(
            OUT / "discogs.csv",
            low_memory=False,
            usecols=[
                "releaseId",
                "artistName",
                "releaseTitle",
                "year",
                "ratingAverage",
                "ratingCount",
            ],
        )
        disc.columns = [
            dict(
                releaseId="id",
                artistName="artist",
                releaseTitle="title",
                ratingAverage="score",
                ratingCount="votes",
            ).get(c, c)
            for c in disc
        ]
        disc = disc.dropna().drop_duplicates("id")
        disc.artist = disc.artist.str.replace(r" \(\d+\)$", "", regex=True)
        disc["a"], disc["k"] = disc.artist.map(key), disc.title.map(key)
        # One edition per artist/title/year, never sum potentially overlapping raters.
        sources["discogs"] = (
            disc.sort_values("votes", ascending=False)
            .drop_duplicates(["a", "k", "year"])
            .drop(columns=["a", "k"])
        )
    cache = OUT / "mb_candidates.csv"
    if (
        not cache.exists()
        and (OUT / "release-group.tar.xz").exists()
        and (OUT / "release-group.tar.xz").stat().st_size == 1263379744
    ):
        musicbrainz(cat).to_csv(cache, index=False)
    if cache.exists():
        sources["mb"] = pd.read_csv(
            cache, keep_default_na=False, na_values={"score": [""]}
        )
    coverage = cat[["slug", "year", "recent", "ranked"]].copy()
    for name, source in sources.items():
        d = match(cat, source)
        d.to_csv(OUT / f"{name}_matches.csv", index=False)
        coverage[name] = coverage.slug.map(d.set_index("slug").votes)
        print(name, "rows, unique, matches", len(source), source.id.nunique(), len(d))
        print(d.groupby("year_src").size().tail(8))
        results = {}
        for low, high in [
            (1, 4),
            (1, 1),
            (2, 2),
            (3, 4),
            (3, 99999999),
            (10, 99999999),
            (5, 9),
            (10, 19),
            (20, 49),
            (50, 99999999),
            (5, 99999999),
            (20, 99999999),
        ]:
            t = d[d.votes.between(low, high) & d.score.notna()]
            results[f"{low}-{high}"] = stats(t)
        table = pd.DataFrame(results).T
        print(table.round(3).to_string())
        table.to_csv(OUT / f"{name}_stats.csv")
    for n in [1, 3, 5, 10, 20, 50]:
        for name in [*sources, "union"]:
            hit = (
                coverage[list(sources)].max(axis=1) >= n
                if name == "union"
                else coverage[name] >= n
            )
            print(
                name,
                n,
                "total, new, recent, 2026",
                hit.sum(),
                (hit & ~cat.ranked).sum(),
                (hit & cat.recent).sum(),
                (hit & (cat.year == 2026)).sum(),
            )
    for source in sources:
        d = pd.read_csv(OUT / f"{source}_matches.csv")
        print(source, "most recent by vote floor")
        for low in (1, 5, 10, 20):
            t = d[d.votes >= low]
            print(
                low,
                t.release_date.max(),
                "recent 2025",
                (t.recent & (t.year == 2025)).sum(),
            )
    coverage.to_csv(OUT / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
