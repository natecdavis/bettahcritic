#!/bin/bash
# Monthly refresh of Hardcover ratings and the local blended books ranking.
#
#   ./scripts/refresh_hardcover.sh          # only if the ratings are 30+ days old
#   ./scripts/refresh_hardcover.sh --now    # regardless of age
#
# Cron runs this every day because it skips jobs while the Mac is asleep; the age
# check makes it monthly, and a failed refresh is tried again the next day.
# Everything it writes is in data/blended/ (gitignored): nothing is committed or pushed.
set -e
cd "$(dirname "$0")/.."

RATINGS=data/blended/hardcover/ratings.csv
RANKING=data/blended/books_blended.json

if [ "$1" = "--now" ] || [ ! -f "$RATINGS" ] || [ -n "$(find "$RATINGS" -mtime +29)" ]; then
  echo "Refreshing Hardcover ratings: $(date)"
  python scripts/fetch_hardcover_ratings.py
fi

# Also catches a ranking that failed to rebuild after an earlier download
if [ ! -f "$RANKING" ] || [ "$RATINGS" -nt "$RANKING" ]; then
  python scripts/blend_books.py
  echo "Books ranking rebuilt: $(date)"
fi
