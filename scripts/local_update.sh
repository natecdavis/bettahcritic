#!/bin/bash
set -e

cd "$(dirname "$0")/.."

echo "Starting update: $(date)"

# ---- Movies -------------------------------------------------------------
# Walks the listing back --months-back months, adding new movies and
# refreshing metadata (metascores, dates) for known ones. --max-pages
# must be large enough to cover that window (24 movies per page).
python scripts/scrape_new_movies.py \
  --input-dir ./data/metacritic_data \
  --max-pages 25 \
  --months-back 3 \
  --delay 0.5

python scripts/daily_update.py \
  --category movies \
  --webapp-dir ./public/data \
  --scripts-dir ./scripts \
  --skip-fetch

# ---- TV, games, music ---------------------------------------------------
# Paths and model settings come from config/categories.json. A failure in
# one category is logged and skipped so it can't block the others or the
# movies update from being pushed.
for category in tv games music; do
  echo ""
  echo "==== $category ===="
  if python scripts/scrape_category.py --category "$category" --mode incremental --months-back 3 \
     && python scripts/daily_update.py --category "$category" --webapp-dir ./public/data \
          --scripts-dir ./scripts --skip-fetch; then
    echo "$category updated"
  else
    echo "WARNING: $category update failed; its previous data stays live"
  fi
done

# ---- Books ----------------------------------------------------------------
# From Book Marks (bookmarks.reviews), not Metacritic. The incremental scrape
# reads the sitemaps and refetches books that are new or updated since we
# last saw them, at Book Marks' robots.txt crawl delay (10s per request).
echo ""
echo "==== books ===="
if python scripts/scrape_books.py --mode incremental \
   && python scripts/daily_update.py --category books --webapp-dir ./public/data \
        --scripts-dir ./scripts --skip-fetch; then
  echo "books updated"
else
  echo "WARNING: books update failed; its previous data stays live"
fi

# Commit and push
git add public/data/
if git diff --staged --quiet; then
  echo "No changes to commit"
else
  git commit -m "Update data $(date +'%Y-%m-%d')"
  git push
fi

# Private snapshots and rankings stay under data/blended/, outside the push.
echo "==== private book ratings ===="
if ! ./scripts/refresh_hardcover.sh; then
  echo "WARNING: private book refresh incomplete. See warnings above."
fi

echo "==== private movie and TV ratings ===="
if ! python -u scripts/refresh_imdb.py; then
  echo "WARNING: private movie or TV refresh incomplete. See warnings above. Will retry tomorrow."
fi

echo "==== private music ratings ===="
if ! python -u scripts/refresh_music.py; then
  echo "WARNING: private music refresh incomplete. See warnings above. Will retry tomorrow."
fi

echo "==== private game ratings ===="
if ! python -u scripts/refresh_games.py; then
  echo "WARNING: private game refresh incomplete. Will retry tomorrow."
fi

echo "Done: $(date)"
