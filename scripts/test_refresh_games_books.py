"""Offline scheduling and cache checks for the private game and book rankings."""

from datetime import date, datetime, timedelta
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call

import pandas as pd
import refresh_games as games
import refresh_books as books


class RefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.today = date(2026, 12, 28)
        for obj, attr, val in [
            (games, "OUT", self.root),
            (games.games, "USERS", self.root / "users.csv"),
            (books, "OUT", self.root),
            (books, "ROOT", self.root),
        ]:
            p = patch.object(obj, attr, val)
            p.start()
            self.addCleanup(p.stop)

    def seed(self, name, age):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        t = datetime.combine(
            self.today - timedelta(days=age), datetime.min.time()
        ).timestamp()
        os.utime(p, (t, t))

    def test_steam_due(self):
        links = pd.DataFrame({"slug": list("abcdef"), "appid": list("123456")})
        catalog = pd.DataFrame(
            {
                "item_slug": list("abcdef"),
                "release_date": [
                    "2026-09-29",
                    "2026-09-28",
                    "2026-11-02",
                    "2019-01-02",
                    "2010-03-04",
                    "2026-10-12",
                ],
            }
        )
        reviews = pd.DataFrame(
            {
                "appid": list("12345"),
                "fetched_at": [
                    "2026-12-27",
                    "2026-12-27",
                    "2026-12-28",
                    "2026-11-28",
                    "2026-11-29",
                ],
            }
        )
        self.assertEqual(
            games.steam_due(links, reviews, catalog, self.today), list("146")
        )

    def test_partial_steam_batch_keeps_failed_game(self):
        folder = self.root / "steam"
        folder.mkdir()
        catalog = self.root / "data/games/metacritic_data/items.csv"
        catalog.parent.mkdir(parents=True)
        catalog.write_text("item_slug,release_date\na,2026-12-01\nb,2026-12-02\n")
        links, reviews = folder / "links.csv", folder / "reviews.csv"
        links.write_text("slug,appid\na,1\nb,2\n")
        reviews.write_text(
            "appid,positive,negative,fetched_at\n1,6,2,2026-12-27\n2,9,3,2026-12-27\n"
        )

        def partial(todo, path):
            path.write_text("appid,positive,negative,fetched_at\n1,8,2,2026-12-28\n")
            return False

        with patch.multiple(
            games.steam, OUT=folder, LINKS=links, REVIEWS=reviews
        ), patch.object(games.games, "ROOT", self.root), patch.object(
            games.steam, "fetch", side_effect=partial
        ), patch.object(
            games.steam, "build_links"
        ):
            self.assertFalse(games.refresh_steam(self.today))
            self.assertEqual(
                pd.read_csv(reviews).set_index("appid").positive.to_dict(), {1: 8, 2: 9}
            )

    def test_weekly_rawg_and_daily_mc(self):
        self.seed("users.csv", 0)
        self.seed("rawg/ratings.csv", 6)
        with patch.object(games.games, "refresh_users") as mc, patch.object(
            games, "refresh_steam"
        ), patch.object(games, "run") as run:
            self.assertEqual(games.refresh(self.today), 0)
            mc.assert_not_called()
            run.assert_called_once_with("blend_games.py")
            run.reset_mock()
            mc.side_effect = RuntimeError("offline")
            self.assertEqual(games.refresh(self.today + timedelta(days=1)), 1)
            mc.assert_called_once()
            self.assertEqual(
                run.call_args_list,
                [call("fetch_rawg_ratings.py"), call("blend_games.py")],
            )

    def test_monthly_hardcover_failure_and_daily_rebuild(self):
        self.seed("hardcover/ratings.csv", 29)
        self.seed("books_blended.json", 1)
        with patch.object(books, "run", side_effect=[0, 1, 0]) as run:
            self.assertEqual(books.refresh(self.today), 0)
            self.assertEqual(books.refresh(self.today + timedelta(days=1)), 1)
            self.assertEqual(
                run.call_args_list,
                [
                    call("blend_books.py"),
                    call("fetch_hardcover_ratings.py"),
                    call("blend_books.py"),
                ],
            )

    def test_same_day_fallback(self):
        for name in [
            "books_blended.json",
            "public/data/books_all.json",
            "hardcover/ratings.csv",
            "amazon/listings.csv",
        ]:
            self.seed(name, 0)
        with patch.object(books, "run") as run:
            self.assertEqual(books.refresh(self.today), 0)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
