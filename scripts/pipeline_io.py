"""
Shared loading for the scoring pipeline across categories.

The movies pipeline stores data/metacritic_data/{movies,reviews}.csv keyed by
`movie_slug`. The TV / games / music scraper stores
data/<category>/metacritic_data/{items,reviews}.csv keyed by `item_slug`.
The effects and scoring code was written against `movie_slug`, so items are
normalized to that column name on load (it means "item id" everywhere
downstream).
"""

import os
import re

import pandas as pd


def resolve_items_path(input_dir: str, items_file: str | None = None) -> str:
    if items_file:
        return os.path.join(input_dir, items_file)
    for name in ('movies.csv', 'items.csv'):
        path = os.path.join(input_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No movies.csv or items.csv in {input_dir}")


def load_items_and_reviews(input_dir: str, items_file: str | None = None,
                           exclude_release_types=None):
    """exclude_release_types: e.g. ['reissue', 'compilation', 'archival'] to
    drop those music releases (see release_types.py) and their reviews, so
    they are neither scored nor used to estimate outlet effects."""
    items = pd.read_csv(resolve_items_path(input_dir, items_file), low_memory=False)
    reviews = pd.read_csv(os.path.join(input_dir, 'reviews.csv'), low_memory=False)
    if exclude_release_types:
        from release_types import classify_items
        slug_col = 'item_slug' if 'item_slug' in items.columns else 'movie_slug'
        types = classify_items(items, slug_col)
        drop = types.isin(set(exclude_release_types))
        print(f"Excluding {int(drop.sum()):,} items by release type "
              f"({types[drop].value_counts().to_dict()})")
        dropped = set(items.loc[drop, slug_col])
        items = items.loc[~drop]
        reviews = reviews[~reviews[slug_col].isin(dropped)]
    if 'grade' in reviews.columns and 'score' not in reviews.columns:
        items, reviews = apply_grade_scores(items, reviews)
    items = items.rename(columns={'item_slug': 'movie_slug'})
    reviews = reviews.rename(columns={'item_slug': 'movie_slug'})
    # The new scraper writes '' for unnamed critics; the movie CSVs have NaN.
    # Downstream code treats NaN as "no critic", so normalize.
    for col in ('critic_slug', 'outlet_slug', 'critic'):
        if col in reviews.columns:
            reviews[col] = reviews[col].replace('', pd.NA)
    return items, reviews


def grade_scores() -> dict:
    """Book Marks grade -> 0-100 score, from config/categories.json (books.grade_scores)."""
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'categories.json')
    with open(path) as f:
        return json.load(f)['books']['grade_scores']


def apply_grade_scores(items, reviews):
    """Books: reviews carry a categorical `grade` (Rave/Positive/Mixed/Pan)
    instead of a score. Convert grades to scores, and give each book a
    `metascore` equal to the mean of its review scores (Book Marks publishes
    only a verdict label, not a number)."""
    mapping = grade_scores()
    reviews = reviews.copy()
    reviews['score'] = reviews['grade'].map(mapping)
    reviews = reviews.dropna(subset=['score'])
    # Book Marks spells some outlets several ways ("The Irish Times (IRE)" /
    # "Irish Times (IRE)", "Ron Charles Substack" / "Ron Charles on Substack").
    # Pool the variants under their most common spelling.
    key = (reviews['outlet'].fillna('').str.lower()
           .str.replace(r'^the\s+', '', regex=True)
           .str.replace(r'\bon substack\b', 'substack', regex=True)
           .str.replace(r'[^a-z0-9]+', '', regex=True))
    canonical = reviews.groupby(key)['outlet'].agg(
        lambda s: s.value_counts().index[0] if s.notna().any() else None)
    reviews['outlet'] = key.map(canonical).where(key != '', reviews['outlet'])
    reviews['outlet_slug'] = key.where(key != '')
    slug_col = 'item_slug' if 'item_slug' in items.columns else 'movie_slug'
    means = reviews.groupby(slug_col)['score'].mean().round().rename('metascore')
    items = items.drop(columns=['metascore'], errors='ignore').merge(
        means, left_on=slug_col, right_index=True, how='left')
    if 'author' in items.columns and 'subtitle' not in items.columns:
        items['subtitle'] = items['author']
    if 'genre' in items.columns:
        # Downstream keeps only the first genre; prefer the specific one
        # ("Literary", "History") over the broad Fiction / Non-Fiction.
        broad = {'Fiction', 'Non-Fiction'}
        def split(g):
            if pd.isna(g):
                return []
            # Book Marks' "Mystery, Crime, & Thriller" is one genre with commas
            g = str(g).replace('Mystery, Crime, & Thriller', 'Mystery/Crime/Thriller')
            # Drop editorial labels that aren't genres ("Lithub", "Award
            # Winners", "2018 Film & TV Adaptations", "Spooktacular Reads")
            parts = [p.strip() for p in g.split(',') if p.strip()
                     and not re.search(r'\d|Lithub|Award Winners|Spooktacular', p.strip())]
            return ['Literature in Translation' if p == 'Lit in Translation' else p for p in parts]
        parts = items['genre'].apply(split)
        # Broad form for the Fiction / Nonfiction / Poetry filter, from Book
        # Marks' own tags; a book with several tags is listed under each
        items['form'] = parts.apply(lambda ps: ', '.join(
            f for f, tag in (('Fiction', 'Fiction'), ('Nonfiction', 'Non-Fiction'), ('Poetry', 'Poetry'))
            if tag in ps)).replace('', pd.NA)
        items['genre'] = parts.apply(lambda ps: ', '.join(
            [p for p in ps if p not in broad] + [p for p in ps if p in broad])).replace('', pd.NA)
    return items, reviews


def parse_type_list(value: str | None):
    return [t.strip() for t in value.split(',') if t.strip()] if value else None
