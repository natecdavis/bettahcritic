"""
Record which Kirkus reviews logged by Book Marks carry a Kirkus Star.

Book Marks grades every review Rave / Positive / Mixed / Pan and does not
record trade-review stars, so a starred Kirkus review and an ordinary Kirkus
rave look the same. This reads the star from each Kirkus review page: the
main book's cover is drawn with class "cover-container kirkus-star" when the
review is starred. (Covers of other books in the sidebar carry the class too,
so only the cover linking to the page's own book counts.)

Kirkus' robots.txt allows /book-reviews/<author>/<title>/ pages with a
10-second crawl delay. Results are cached in data/books/kirkus_stars.csv;
each run fetches only reviews not seen yet, so it resumes after an
interruption and doubles as the incremental update.

Usage:
    python scrape_kirkus_stars.py                  # fetch everything not yet cached
    python scrape_kirkus_stars.py --limit 50       # a few, for testing
    python scrape_kirkus_stars.py --retry-failed   # also refetch earlier errors
"""

import argparse
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
REVIEWS = os.path.join(ROOT, 'data/books/metacritic_data/reviews.csv')
CACHE = os.path.join(ROOT, 'data/books/kirkus_stars.csv')
COLUMNS = ['review_url', 'fetched_url', 'http_status', 'starred', 'fetched_at']
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
}
COVER = re.compile(r'class="cover-container([^"]*)"(.{0,800}?)href="([^"]+)"', re.S)


def is_kirkus(url):
    host = urlparse(str(url)).netloc.lower()
    return host == 'kirkusreviews.com' or host.endswith('.kirkusreviews.com')


def read_star(html, page_url):
    """True / False for the page's own book, or None if its cover isn't found."""
    path = urlparse(page_url).path.rstrip('/') + '/'
    for m in COVER.finditer(html):
        if urlparse(m.group(3)).path.rstrip('/') + '/' == path:
            return 'kirkus-star' in m.group(1)
    return None


# Hosts unrelated to Kirkus, to tell our own network failing apart from
# Kirkus dropping our connections
NEUTRAL_HOSTS = ['https://www.wikipedia.org/', 'https://www.google.com/']


class Blocked(Exception):
    """Kirkus refused or dropped our requests. Its firewall blocked this
    connection on 2026-11-29 after ~105 pages at the 10s robots.txt delay,
    and again on 2026-11-30 after ~250 pages at one a minute (first by
    dropping connections, then with 403s). Stop rather than retry or work
    around it."""


def network_up():
    for url in NEUTRAL_HOSTS:
        try:
            requests.head(url, timeout=20)
            return True
        except requests.RequestException:
            pass
    return False


def wait_for_network():
    while not network_up():
        print("  network down; retrying in 60s", flush=True)
        time.sleep(60)


def fetch(session, url, delay):
    """(status, final_url, html); retries server errors and rate limits.

    Raises Blocked on a 403 or 429, or when Kirkus fails to answer while
    other sites do: a failed connection only means our network is down if
    the neutral hosts fail too."""
    attempt = 0
    while True:
        try:
            resp = session.get(url, timeout=60)
        except requests.ConnectionError as e:
            # requests' ConnectTimeout is both a ConnectionError and a Timeout
            if network_up():
                raise Blocked(f"connection failed while other sites respond: {type(e).__name__}")
            wait_for_network()      # our network was down; doesn't use up an attempt
            continue
        except requests.exceptions.Timeout:
            resp = None
        attempt += 1
        if resp is not None and resp.status_code in (403, 429):
            raise Blocked(f"HTTP {resp.status_code}")
        if resp is not None and (resp.ok or resp.status_code in (404, 410)):
            return resp.status_code, resp.url, resp.text if resp.ok else ''
        if attempt >= 4:
            if resp is None:
                raise Blocked("timed out 4 times in a row")
            return resp.status_code, url, ''
        time.sleep(delay * 3 * attempt)


def save(cache):
    tmp = CACHE + '.tmp'
    cache.to_csv(tmp, index=False)
    os.replace(tmp, CACHE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--delay', type=float, default=60.0,
                   help="seconds between requests (robots.txt asks for 10, but Kirkus blocked that pace)")
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--save-every', type=int, default=25)
    p.add_argument('--retry-failed', action='store_true',
                   help="refetch reviews whose earlier fetch ended in an error")
    args = p.parse_args()

    reviews = pd.read_csv(REVIEWS, usecols=['review_url'])
    urls = reviews['review_url'].dropna().drop_duplicates()
    urls = urls[urls.map(is_kirkus)]
    cache = pd.read_csv(CACHE) if os.path.exists(CACHE) else pd.DataFrame(columns=COLUMNS)
    if args.retry_failed:
        ok = cache['http_status'].astype(str).str.match(r'^(200|404|410)(\.0)?$')
        print(f"Retrying {(~ok).sum()} earlier failures")
        cache = cache[ok]
    todo = urls[~urls.isin(set(cache['review_url']))]
    todo = todo.sample(frac=1, random_state=0)     # spread across years and genres
    if args.limit:
        todo = todo.head(args.limit)
    print(f"{len(urls):,} Kirkus reviews; {len(cache):,} cached; fetching {len(todo):,} "
          f"(~{len(todo) * args.delay / 3600:.1f} h)", flush=True)

    session = requests.Session()
    session.headers.update(HEADERS)
    rows, last = [], 0.0
    for i, url in enumerate(todo, 1):
        wait = last + args.delay - time.time()
        if wait > 0:
            time.sleep(wait)
        last = time.time()
        try:
            status, final_url, html = fetch(session, url, args.delay)
        except Blocked as e:
            cache = pd.concat([cache, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            save(cache)
            raise SystemExit(f"Kirkus refused or dropped a request ({e}) after {i - 1:,} pages this run; "
                             f"stopping. {len(cache):,} reviews cached.")
        rows.append({'review_url': url, 'fetched_url': final_url, 'http_status': status,
                     'starred': read_star(html, final_url) if html else None,
                     'fetched_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')})
        if i % args.save_every == 0 or i == len(todo):
            cache = pd.concat([cache, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
            save(cache)
            rows = []
            s = cache['starred']
            print(f"  {i:,}/{len(todo):,}  starred {(s == True).sum():,}, "
                  f"unstarred {(s == False).sum():,}, unreadable {s.isna().sum():,}", flush=True)
    print("Done.")


if __name__ == '__main__':
    main()
