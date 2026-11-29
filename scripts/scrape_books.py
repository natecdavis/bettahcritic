"""
Book Marks (bookmarks.reviews, Literary Hub) scraper for the Books category.

Writes the same two-file layout as the other categories:

    data/books/metacritic_data/items.csv     one row per book
    data/books/metacritic_data/reviews.csv   one row per critic review

Book Marks does not give numeric scores. Each review carries one of four
editor-assigned grades (Rave, Positive, Mixed, Pan), stored here in the
`grade` column; `scripts/book_grade_scores.py` turns grades into the 0-100
`score` column the rest of the pipeline reads. Book Marks shows no review
dates, so a review's `date` is the book's publication date.

Pages fetched per book:
  /reviews/<slug>/       metadata (author, publisher, date, ISBN, categories,
                         overall verdict, review count) and the first 3 reviews
  /reviews/all/<slug>/   every review; only fetched when the book has more
                         reviews than the main page shows

Book Marks' robots.txt asks for a 10 second crawl delay, which this scraper
honours (--delay). A full scrape of ~16k books therefore takes days; it is
resumable (books already in items.csv are skipped) and appends in chunks.

Modes:
    --mode full         Every book in the sitemap not yet stored.
    --mode incremental  Books that are new, or whose sitemap lastmod is newer
                        than when we last scraped them.

Usage:
    python scrape_books.py --mode full
    python scrape_books.py --mode incremental
"""

import argparse
import os
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://bookmarks.reviews"
SITEMAP_INDEX = f"{BASE}/wp-sitemap.xml"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
}

ITEM_COLUMNS = ['item_slug', 'title', 'author', 'publisher', 'release_date', 'year', 'isbn',
                'genre', 'bm_verdict', 'listed_review_count', 'url', 'lastmod', 'scraped_at']
REVIEW_COLUMNS = ['item_slug', 'grade', 'outlet', 'outlet_slug', 'critic', 'critic_slug',
                  'date', 'excerpt', 'review_url']
GRADES = {'rave': 'Rave', 'positive': 'Positive', 'mixed': 'Mixed', 'pan': 'Pan'}
MAX_ATTEMPTS = 4

# Category pages that are editorial lists, not genres
NON_GENRE_CATEGORIES = re.compile(r'hottest|best|biggest|season|year|most|favorite', re.I)


class Fetcher:
    """Sequential fetcher that keeps at least `delay` seconds between requests."""

    def __init__(self, delay: float):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last = 0.0

    def get(self, url: str):
        attempt = 0
        while attempt < MAX_ATTEMPTS:
            wait = self._last + self.delay - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.session.get(url, timeout=30)
            except requests.RequestException as e:
                if isinstance(e, requests.ConnectionError) and not isinstance(e, requests.Timeout):
                    # Offline (DNS failure, no route): wait for the network
                    # instead of spending attempts and skipping books.
                    self._wait_for_network()
                    continue
                attempt += 1
                print(f"  request error ({e}); retrying", flush=True)
                time.sleep(30 * attempt)
                continue
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                attempt += 1
                print(f"  HTTP {r.status_code} for {url}; backing off", flush=True)
                time.sleep(60 * attempt)
                continue
            r.raise_for_status()
            return r.text
        raise RuntimeError(f"Giving up on {url}")

    def _wait_for_network(self):
        started = time.time()
        print("  connection lost; waiting for the network...", flush=True)
        while True:
            time.sleep(60)
            try:
                self.session.head(BASE + '/robots.txt', timeout=15)
            except requests.ConnectionError:
                continue
            print(f"  network back after {(time.time() - started) / 60:.0f} min", flush=True)
            return


def slugify(text: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def list_books(fetcher: Fetcher) -> pd.DataFrame:
    """All book slugs with their sitemap lastmod."""
    index = fetcher.get(SITEMAP_INDEX)
    maps = sorted(set(re.findall(r'<loc>([^<]*wp-sitemap-posts-bookmark-\d+\.xml)</loc>', index)))
    rows = []
    for m in maps:
        xml = fetcher.get(m)
        for loc, lastmod in re.findall(r'<loc>([^<]+)</loc><lastmod>([^<]+)</lastmod>', xml):
            slug = loc.rstrip('/').rsplit('/', 1)[-1]
            rows.append({'item_slug': slug, 'lastmod': lastmod})
    df = pd.DataFrame(rows).drop_duplicates('item_slug', keep='last')
    print(f"Sitemap: {len(df):,} books in {len(maps)} sitemaps", flush=True)
    return df


def parse_reviews(soup: BeautifulSoup, slug: str, release_date) -> list:
    reviews = []
    for head in soup.select('div.bookmarks_pullquote_reviewer'):
        rating = head.select_one('span.review_rating')
        if rating is None:
            continue
        classes = [c for c in rating.get('class', []) if c != 'review_rating']
        grade = next((GRADES[c] for c in classes if c in GRADES), None)
        if grade is None:
            grade = GRADES.get(rating.get_text(strip=True).lower())
        if grade is None:
            continue

        critic_el = head.select_one('a.reviewer_permalink')
        critic = critic_el.get_text(strip=True).rstrip(',').strip() if critic_el else ''
        critic_slug = ''
        if critic_el and critic_el.get('href'):
            critic_slug = critic_el['href'].rstrip('/').rsplit('/', 1)[-1]

        outlet_el = head.select_one('a.bookmarks_source_link')
        if outlet_el is not None:
            outlet = outlet_el.get_text(strip=True)
            review_url = outlet_el.get('href', '')
        else:
            # Outlet given as plain text: whatever is left after grade and critic
            text = head.get_text(' ', strip=True)
            text = text.replace(rating.get_text(strip=True), '', 1)
            if critic_el:
                text = text.replace(critic_el.get_text(strip=True), '', 1)
            outlet = text.strip(' ,')
            review_url = ''

        body = head.find_next_sibling('div', class_='bookmarks_pullquote')
        excerpt = ''
        if body is not None:
            q = body.select_one('div.bookmarks_a_review_pullquote')
            excerpt = q.get_text(' ', strip=True) if q else ''

        reviews.append({
            'item_slug': slug, 'grade': grade, 'outlet': outlet, 'outlet_slug': slugify(outlet),
            'critic': critic, 'critic_slug': critic_slug, 'date': release_date,
            'excerpt': excerpt, 'review_url': review_url,
        })
    return reviews


def parse_book(html: str, slug: str) -> tuple:
    soup = BeautifulSoup(html, 'lxml')
    title_el = soup.select_one('h1.book_detail_title') or soup.select_one('div.book_detail_title')
    author_el = soup.select_one('div.book_detail_author')
    details = {}
    for box in soup.select('div.book_detail_container'):
        k = box.select_one('div.detail_container_left')
        v = box.select_one('div.detail_container_right')
        if k and v:
            details[k.get_text(strip=True).lower()] = v.get_text(' ', strip=True)
    date = pd.to_datetime(details.get('date'), errors='coerce')
    genres = [a.get_text(strip=True) for a in soup.select('div.book_detail_category a')]
    genres = [g for g in genres if not NON_GENRE_CATEGORIES.search(g)]
    verdict_el = soup.select_one('div.stat_total')
    count_el = soup.select_one('a.bookmarks_detail_see_all_reviews span')
    isbn = re.search(r'data-isbn="(\d{13})"', html) or re.search(r'bookshop\.org/a/\d+/(\d{13})', html)

    release_date = date.strftime('%Y-%m-%d') if pd.notna(date) else ''
    item = {
        'item_slug': slug,
        'title': title_el.get_text(' ', strip=True) if title_el else slug,
        'author': author_el.get_text(' ', strip=True) if author_el else '',
        'publisher': details.get('publisher', ''),
        'release_date': release_date,
        'year': date.year if pd.notna(date) else None,
        'isbn': isbn.group(1) if isbn else '',
        'genre': ', '.join(genres),
        'bm_verdict': verdict_el.get_text(' ', strip=True) if verdict_el else '',
        'listed_review_count': int(count_el.get_text(strip=True)) if count_el else 0,
        'url': f"/reviews/{slug}/",
    }
    return item, parse_reviews(soup, slug, release_date)


def scrape_book(fetcher: Fetcher, slug: str, lastmod: str):
    html = fetcher.get(f"{BASE}/reviews/{slug}/")
    if html is None:
        return None, []
    item, reviews = parse_book(html, slug)
    if item['listed_review_count'] > len(reviews):
        try:
            all_html = fetcher.get(f"{BASE}/reviews/all/{slug}/")
        except RuntimeError as e:
            # Some all-reviews pages error persistently on Book Marks' side.
            # Keep the main page's reviews, and leave lastmod empty so the
            # incremental mode retries the full list later.
            print(f"  {e}; keeping the {len(reviews)} reviews on the main page", flush=True)
            lastmod = ''
            all_html = None
        if all_html is not None:
            reviews = parse_reviews(BeautifulSoup(all_html, 'lxml'), slug, item['release_date'])
    item['lastmod'] = lastmod
    item['scraped_at'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    return item, reviews


def load(path, columns):
    if os.path.exists(path):
        return pd.read_csv(path, dtype={'isbn': str})
    return pd.DataFrame(columns=columns)


def save(items, reviews, items_path, reviews_path):
    items = items.drop_duplicates('item_slug', keep='last')
    items.to_csv(items_path + '.tmp', index=False)
    reviews.to_csv(reviews_path + '.tmp', index=False)
    os.replace(items_path + '.tmp', items_path)
    os.replace(reviews_path + '.tmp', reviews_path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['full', 'incremental'], default='incremental')
    p.add_argument('--output-dir', default='data/books/metacritic_data')
    p.add_argument('--delay', type=float, default=10.0, help="seconds between requests (robots.txt crawl-delay)")
    p.add_argument('--limit', type=int, default=None, help="stop after this many books (testing)")
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--newest-first', action='store_true', help="full mode: scrape most recently modified books first")
    p.add_argument('--shuffle', action='store_true',
                   help="full mode: random order, so a partial scrape already spans all years and outlets")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    items_path = os.path.join(args.output_dir, 'items.csv')
    reviews_path = os.path.join(args.output_dir, 'reviews.csv')
    items = load(items_path, ITEM_COLUMNS)
    reviews = load(reviews_path, REVIEW_COLUMNS)

    fetcher = Fetcher(args.delay)
    books = list_books(fetcher)

    stored = items.set_index('item_slug')['lastmod'].to_dict() if len(items) else {}
    if args.mode == 'full':
        todo = books[~books['item_slug'].isin(stored)]
    else:
        scraped = items.set_index('item_slug')['scraped_at'].to_dict() if len(items) else {}

        def stale(row):
            slug = row['item_slug']
            if slug not in stored:
                return True
            old = stored[slug]
            if pd.isna(old) or old == '':
                # Saved with only the main page's reviews because its
                # all-reviews page was broken: retry once Book Marks has
                # updated the book since we scraped it, not every day.
                return pd.Timestamp(row['lastmod']) > pd.Timestamp(scraped[slug], tz='UTC')
            return pd.Timestamp(row['lastmod']) > pd.Timestamp(old)
        todo = books[books.apply(stale, axis=1)]
    if args.newest_first or args.mode == 'incremental':
        todo = todo.assign(_t=pd.to_datetime(todo['lastmod'], utc=True)).sort_values('_t', ascending=False)
    if args.shuffle and args.mode == 'full':
        todo = todo.sample(frac=1, random_state=0)
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(todo):,} books to fetch ({len(stored):,} already stored)", flush=True)

    new_items, new_reviews, done, failed = [], [], 0, 0
    started = time.time()

    def flush():
        nonlocal items, reviews, new_items, new_reviews
        if not new_items:
            return
        slugs = {it['item_slug'] for it in new_items}
        items = pd.concat([items[~items['item_slug'].isin(slugs)], pd.DataFrame(new_items)], ignore_index=True)
        reviews = pd.concat([reviews[~reviews['item_slug'].isin(slugs)], pd.DataFrame(new_reviews)],
                            ignore_index=True)
        save(items[ITEM_COLUMNS], reviews[REVIEW_COLUMNS], items_path, reviews_path)
        new_items, new_reviews = [], []

    for _, row in todo.iterrows():
        try:
            item, revs = scrape_book(fetcher, row['item_slug'], row['lastmod'])
        except Exception as e:
            failed += 1
            print(f"  FAILED {row['item_slug']}: {e}", flush=True)
            continue
        done += 1
        if item is not None:
            new_items.append(item)
            new_reviews.extend(revs)
        if done % args.save_every == 0:
            flush()
            rate = (time.time() - started) / done
            eta_h = rate * (len(todo) - done) / 3600
            print(f"{done:,}/{len(todo):,} books, {len(reviews):,} reviews stored, "
                  f"ETA {eta_h:.1f}h", flush=True)
    flush()
    print(f"Done: {done:,} fetched, {failed} failed. {len(items):,} books, {len(reviews):,} reviews.",
          flush=True)
    return 1 if failed and failed > done * 0.05 else 0


if __name__ == '__main__':
    sys.exit(main())
