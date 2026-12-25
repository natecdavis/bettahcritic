"""
Amazon reader ratings for the books in the books ranking.

    python scripts/fetch_amazon_books.py

Streams the Books metadata of the Amazon Reviews 2023 research dataset (4.9 GB,
https://amazon-reviews-2023.github.io/, data through September 2023) and saves
only listings that could match, never the whole file. The dataset is a fixed
snapshot, so this needs running again only when older books are added.
Personal use: writes data/blended/amazon/listings.csv (gitignored).
"""

import csv
import itertools
import json
import os
import re
import subprocess
from multiprocessing import Pool

import pandas as pd

from blend_imdb import norm

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
OUT = os.path.join(ROOT, 'data', 'blended', 'amazon')
URL = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Books.jsonl.gz'
WORKERS = 5
CHUNK = 4000
FIELDS = ['asin', 'isbn13', 'title', 'subtitle', 'author', 'rating', 'rating_number', 'slugs', 'how']


def isbn10(isbn13):
    """Amazon's ID for a print book is usually its ISBN-10."""
    if not re.fullmatch(r'978\d{10}', str(isbn13)):
        return None
    body = isbn13[3:12]
    check = -sum((10 - i) * int(c) for i, c in enumerate(body)) % 11
    return body + ('X' if check == 10 else str(check))


def short_title(title):
    """Main title only: Amazon appends subtitles, series and edition notes."""
    return norm(re.split(r'[:(\[]', str(title))[0])


def last_name(author):
    words = norm(re.split(r',|\band\b|\bwith\b|&', str(author))[0]).split()
    return words[-1] if words else None


def load_books():
    b = pd.read_csv(os.path.join(ROOT, 'data/books/metacritic_data/items.csv'), dtype={'isbn': str})
    b = b.drop_duplicates('item_slug')
    ids, titles = {}, {}
    for r in b.itertuples():
        if pd.notna(r.isbn):
            for i in (r.isbn, isbn10(r.isbn)):
                if i:
                    ids.setdefault(i, []).append(r.item_slug)
        key, name = short_title(r.title), last_name(r.author) if pd.notna(r.author) else None
        if key and name:
            titles.setdefault(key, []).append((name, r.item_slug))
    return ids, titles


def start(ids, titles):
    global IDS, TITLES
    IDS, TITLES = ids, titles


def scan(lines):
    out = []
    for line in lines:
        j = json.loads(line)
        if not j.get('rating_number'):
            continue
        details = j.get('details') or {}
        isbn13 = str(details.get('ISBN 13') or '').replace('-', '')
        slugs = IDS.get(j.get('parent_asin')) or IDS.get(isbn13)
        how = 'isbn'
        author = j.get('author')
        author = author.get('name') if isinstance(author, dict) else author
        if not slugs:
            books = TITLES.get(short_title(j.get('title')))
            if books:
                who = set(norm(f"{author or ''} {j.get('store') or ''}").split())
                slugs, how = [s for name, s in books if name in who], 'title'
        if slugs:
            out.append([j.get('parent_asin'), isbn13, j.get('title'), j.get('subtitle'), author,
                        j.get('average_rating'), j.get('rating_number'), '|'.join(slugs), how])
    return len(lines), out


def chunks(stream):
    while lines := list(itertools.islice(stream, CHUNK)):
        yield lines


def main():
    ids, titles = load_books()
    os.makedirs(OUT, exist_ok=True)
    curl = subprocess.Popen(['curl', '-fsS', URL], stdout=subprocess.PIPE)
    gz = subprocess.Popen(['gzip', '-dc'], stdin=curl.stdout, stdout=subprocess.PIPE)
    curl.stdout.close()
    part = os.path.join(OUT, 'listings.csv.part')
    seen = kept = 0
    with open(part, 'w', newline='') as f, Pool(WORKERS, start, (ids, titles)) as pool:
        w = csv.writer(f)
        w.writerow(FIELDS)
        # imap reads ahead without limit, so hand it a bounded group at a time
        stream = chunks(gz.stdout)
        while group := list(itertools.islice(stream, WORKERS * 4)):
            for n, rows in pool.imap_unordered(scan, group):
                seen, kept = seen + n, kept + len(rows)
                w.writerows(rows)
            if seen // 500000 != (seen - CHUNK * len(group)) // 500000:
                print(f'{seen:,} listings read, {kept:,} kept', flush=True)
    if gz.wait() or curl.wait():
        raise SystemExit('The download was cut off; nothing kept')
    os.replace(part, os.path.join(OUT, 'listings.csv'))
    print(f'Done: {seen:,} listings read, {kept:,} kept')


if __name__ == '__main__':
    main()
