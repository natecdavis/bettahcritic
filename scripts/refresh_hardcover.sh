#!/bin/bash
# Called by local_update.sh and the 8 AM fallback. --now forces a Hardcover refresh.
set -e
cd "$(dirname "$0")/.."
exec python -u scripts/refresh_books.py "$@"
