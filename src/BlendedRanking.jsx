import React, { useState, useMemo, useEffect } from 'react';
import { Search, ChevronDown, ChevronUp, ChevronLeft, ChevronRight, Loader } from 'lucide-react';

// Rankings that average the adjusted critic score with an audience score.
// Personal use: IMDb's terms bar republishing its data, so App.jsx loads this
// only on the local dev server and the data (scripts/blend_*.py) stays out of
// public/. Keep both that way.

const PER_PAGE = 25;
const VOTE_FLOORS = [100, 1000, 10000, 100000];
const DEFAULT_FLOOR = 1000;

const externalLink = (href, text) => (
  <a href={href} target="_blank" rel="noopener noreferrer" className="hover:text-blue-700 hover:underline">{text}</a>
);

const imdbColumn = {
  field: 'imdb_rating', label: 'IMDb', title: 'IMDb user rating out of 10',
  cellTitle: (m, popAdjust) => `${m.imdb_votes.toLocaleString()} votes${popAdjust ? `; counted as ${m.imdb_adjusted.toFixed(1)}` : ''}`,
  cell: m => externalLink(`https://www.imdb.com/title/${m.imdb_id}/`, m.imdb_rating.toFixed(1)),
};

const CONFIG = {
  movies: {
    noun: 'movies', column: 'Movie', audience: 'Audiences', script: 'python scripts/blend_imdb.py',
    votes: true,
    bands: [60.5, 39.5], // same cutoffs as SCORE_BANDS in App.jsx
    criticRankNote: 'Rank by critic score alone, among movies with 1,000+ IMDb votes',
    itemUrl: m => `/movie/${m.slug}/`,
    columns: [imdbColumn, {
      field: 'lb_score', label: 'Letterboxd', title: 'Letterboxd rating out of 5',
      cellTitle: m => m.lb_score == null ? undefined :
        `${m.lb_votes.toLocaleString()} ratings · ${Math.round(100 * m.lb_weight)}% of the audience score`,
      cell: m => m.lb_score == null ? '—' :
        externalLink(`https://letterboxd.com/film/${encodeURIComponent(m.lb_slug)}/`, m.lb_score.toFixed(2)),
    }],
    notes: data => [
      <>Critics and audiences each contribute half. Movies need a clear IMDb match and at least {data.min_votes.toLocaleString()} IMDb
        votes. The list starts at {DEFAULT_FLOOR.toLocaleString()} votes. The votes menu shows the rest.</>,
      <>IMDb supplies the audience score when Letterboxd has fewer than 500 ratings or no unique IMDb match.
        Otherwise Letterboxd contributes 25% of the audience score, reduced to 5% for films released from 2015
        onward with fewer than 10,000 Letterboxd ratings. We put the ratings on a common scale within each
        period and vote range. Hover over a Letterboxd rating for its count and weight.</>,
      <>Gap compares percentiles. “Audiences +20” means the movie ranks 20 percentiles higher with viewers than
        with critics. Fan campaigns and protest votes aren’t filtered out.</>,
      <>Adjust for popularity: movies with more votes tend to rate higher on IMDb than critics’ scores predict. A test on
        MovieLens ratings suggested most of that comes from who rates popular movies, so{' '}
        {Math.round(data.popularity_removed * 100)}% of it is removed. Movies under{' '}
        {DEFAULT_FLOOR.toLocaleString()} votes are left as they are. The IMDb column shows the original rating; hover to
        see what it counts as.</>,
      <>Private to this computer. The daily update checks the{' '}
        {externalLink('https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026', 'Letterboxd dataset')}.
        {data.lb_release && ` Release dated ${data.lb_release}. `}Individual ratings can be older.{' '}
        IMDb file downloaded {new Date(data.imdb_downloaded).toLocaleDateString()}.
        Information courtesy of IMDb (https://www.imdb.com). Used with permission.</>,
    ],
  },
  tv: {
    noun: 'shows', column: 'Show', audience: 'Audiences', script: 'python scripts/blend_tv.py',
    votes: true,
    bands: [60.5, 39.5],
    criticRankNote: 'Rank by critic score alone, among shows with 1,000+ IMDb votes',
    itemUrl: m => m.url,
    columns: [imdbColumn],
    notes: data => [
      <>Half the score is this site’s adjusted critic score for the whole show, the average of its seasons. The other half
        is the show’s IMDb user rating, rescaled to the same average and spread as the critic scores. Shows need{' '}
        {data.min_votes.toLocaleString()} IMDb votes and a clear IMDb match; the list starts at{' '}
        {DEFAULT_FLOOR.toLocaleString()}+ votes, and the votes menu shows the rest. Ratings with few votes are pulled
        slightly toward the average before blending.</>,
      <>Gap compares percentiles: “Audiences +20” means the show sits 20 percentiles higher with IMDb voters than with
        critics. The two don’t always judge the same episodes: critics often review only the early ones, or only some seasons.</>,
      <>Adjust for popularity: shows with more votes tend to rate higher on IMDb than critics’ scores predict. How much of
        that to remove was tested on movies, not TV, so the same amount is used here. The IMDb column shows the original
        rating; hover to see what it counts as.</>,
      <>Private to this computer. IMDb file downloaded {new Date(data.imdb_downloaded).toLocaleDateString()}.
        Information courtesy of IMDb (https://www.imdb.com). Used with permission.</>,
    ],
  },
  music: {
    noun: 'albums', column: 'Album', audience: 'Listeners', script: 'python scripts/blend_music.py',
    bands: [60.5, 39.5],
    searchLabel: 'Search albums or artists...',
    banner: data => `Listener ratings cover ${data.items.length.toLocaleString()} of ${data.catalog_size.toLocaleString()} albums. The latest qualifying release is from ${data.covers_through}. Recent coverage is partial.`,
    criticRankNote: 'Rank by critic score alone, among the albums in this list',
    itemUrl: m => m.url,
    columns: [{
      field: 'aoty_score', label: 'AOTY', title: 'Album of the Year user score out of 100',
      cellTitle: m => (m.aoty_score == null ? undefined : `${m.aoty_ratings.toLocaleString()} ratings`),
      cell: m => m.aoty_score ?? '—',
    }, {
      field: 'user_score', label: 'Users', title: 'Metacritic user score out of 10. * = limited for being far from what critics predict',
      cellTitle: m => (m.user_score == null ? undefined : `${m.user_ratings.toLocaleString()} ratings${m.user_limited
        ? `; counted as less extreme: far ${m.user_limited > 0 ? 'below' : 'above'} what critics’ scores predict` : ''}`),
      cell: m => (m.user_score == null ? '—' : `${m.user_score.toFixed(1)}${m.user_limited ? '*' : ''}`),
    }, {
      field: 'bea_score', label: 'BEA', title: 'Best Ever Albums listener rating out of 100',
      cellTitle: m => m.bea_score == null ? undefined : `${m.bea_ratings.toLocaleString()} ratings`,
      cell: m => m.bea_score == null ? '—' : externalLink(`https://www.besteveralbums.com/thechart.php?a=${m.bea_id}`, m.bea_score),
    }, {
      field: 'mb_score', label: 'MB', title: 'MusicBrainz release group rating out of 5',
      cellTitle: m => m.mb_score == null ? undefined : `${m.mb_ratings.toLocaleString()} ratings`,
      cell: m => m.mb_score == null ? '—' : externalLink(`https://musicbrainz.org/release-group/${m.mb_id}`, m.mb_score.toFixed(1)),
    }],
    notes: data => [
      <>Adjusted critics and listeners each contribute half of the blend. An album needs at least 5 Album of the Year
        ratings, 15 Metacritic user ratings, 20 Best Ever Albums ratings or 5 MusicBrainz ratings.</>,
      <>The listener estimate uses the available audiences. Sparse Album of the Year and Metacritic ratings draw on
        critics and the other audience. We calibrate Best Ever Albums and MusicBrainz against albums with established
        listener scores. MusicBrainz gets less weight, especially below 10 votes. Best Ever Albums already adjusts
        for small samples.</>,
      <>Users marked * are far from what critics’ scores predict, sometimes because of a fan campaign, so they count as less
        extreme.</>,
      <>Gap compares percentiles: “Listeners +20” means the album sits 20 percentiles higher with listeners than with critics.</>,
      <>Private to this computer. The daily update checks for new ratings from {externalLink('https://www.besteveralbums.com/howitworks', 'Best Ever Albums')} and{' '}
        {externalLink('https://musicbrainz.org/', 'MusicBrainz')}. The original sources are two Kaggle datasets, {externalLink('https://www.kaggle.com/datasets/matteodelseppia/album-of-the-year-best-albums-1965-2025', 'one')}{' '}
        with Album of the Year scores through April 2025, and {externalLink('https://www.kaggle.com/datasets/kauvinlucas/30000-albums-aggregated-review-ratings', 'an older one')}{' '}
        with Album of the Year and Metacritic user scores through October 2020. Not affiliated with or endorsed by Album of the
        Year or Metacritic.</>,
    ],
  },
  books: {
    noun: 'books', column: 'Book', audience: 'Readers',
    script: 'python scripts/fetch_hardcover_ratings.py && python scripts/fetch_amazon_books.py && python scripts/blend_books.py',
    siteBase: 'https://bookmarks.reviews',
    facet: { field: 'form', label: 'Form', all: 'All Forms', multiple: true },
    bands: [74.5, 57.5],
    searchLabel: 'Search books or authors...',
    criticRankNote: 'Rank by critic score alone, among the books in this list',
    itemUrl: m => m.url,
    columns: [{
      field: 'hardcover_rating', label: 'Hardcover', title: 'Hardcover reader rating out of 5',
      cellTitle: m => (m.hardcover_rating == null ? undefined : `${m.hardcover_ratings.toLocaleString()} ratings`),
      cell: m => (m.hardcover_rating == null ? '—' : externalLink(`https://hardcover.app/books/${m.hc_slug}`, m.hardcover_rating.toFixed(1))),
    }, {
      field: 'amazon_rating', label: 'Amazon', title: 'Amazon customer rating out of 5, as of September 2023',
      cellTitle: m => (m.amazon_rating == null ? undefined : `${m.amazon_ratings.toLocaleString()} ratings`),
      cell: m => (m.amazon_rating == null ? '—' : externalLink(`https://www.amazon.com/dp/${m.asin}`, m.amazon_rating.toFixed(1))),
    }],
    notes: data => [
      <>Half the score is this site’s adjusted critic score. The other half is readers: Hardcover and Amazon ratings, counted
        equally and rescaled to the same average and spread as the critic scores.</>,
      <>Books need {data.hardcover_min} Hardcover ratings or {data.amazon_min} Amazon ratings, and scores with few ratings count
        for less. A missing score is filled with a best guess from the critic score and the other source. Amazon ratings stop
        in September 2023, so newer books rely on Hardcover.</>,
      <>Hardcover and Amazon readers mostly agree with each other, but much less with critics, so this list differs a lot from
        the critics’. Gap compares percentiles: “Readers +20” means the book sits 20 percentiles higher with readers than with
        critics.</>,
      <>Readers rate nonfiction higher than fiction, so each book’s rating is compared with others of its kind.</>,
      <>Later books in a series may rank too high: readers who didn’t like the earlier ones have usually stopped.</>,
      <>Private to this computer. {externalLink('https://hardcover.app/', 'Hardcover')} ratings refresh every 30 days. Last update{' '}
        {new Date(data.hardcover_downloaded).toLocaleDateString()}. Amazon ratings come from the fixed{' '}
        {externalLink('https://amazon-reviews-2023.github.io/', 'Amazon Reviews 2023')} dataset. Not affiliated with or
        endorsed by Hardcover, Amazon or Book Marks.</>,
    ],
  },
  games: {
    noun: 'games', column: 'Game', audience: 'Players',
    script: 'python scripts/fetch_steam_reviews.py && python scripts/fetch_rawg_ratings.py && python scripts/blend_games.py',
    facet: { field: 'subtitle', label: 'Platform', all: 'All Platforms' },
    bands: [74.5, 49.5],
    criticRankNote: 'Rank by critic score alone, among the games in this list',
    itemUrl: m => m.url,
    columns: [{
      field: 'user_score', label: 'Users', title: 'Metacritic user score out of 10. * = limited for being far from what critics predict',
      cellTitle: m => (m.user_limited ? `Counted as less extreme: far ${m.user_limited > 0 ? 'below' : 'above'} what critics’ scores predict` : undefined),
      cell: m => (m.user_score == null ? '—' : `${m.user_score.toFixed(1)}${m.user_limited ? '*' : ''}`),
    }, {
      field: 'steam_pct', label: 'Steam', title: 'Share of Steam reviews that are positive',
      cellTitle: m => (m.steam_pct == null ? undefined : `${m.steam_reviews.toLocaleString()} reviews`),
      cell: m => (m.steam_pct == null ? '—' : externalLink(`https://store.steampowered.com/app/${m.steam_id}/`, `${m.steam_pct}%`)),
    }, {
      field: 'rawg_rating', label: 'RAWG', title: 'RAWG user rating out of 5, all platforms',
      cellTitle: m => (m.rawg_rating == null ? undefined : `${m.rawg_ratings.toLocaleString()} ratings`),
      cell: m => (m.rawg_rating == null ? '—' : externalLink(`https://rawg.io/games/${m.rawg_slug}`, m.rawg_rating.toFixed(1))),
    }],
    notes: data => [
      <>Half the score is this site’s adjusted critic score. The other half is players: Metacritic’s user score, Steam’s
        share of positive reviews and RAWG’s user rating, counted equally and rescaled to the same average and spread as
        the critic scores. RAWG counts for less when a game has few ratings there.</>,
      <>Many games are missing one or two of the three. A missing one is filled with a best guess from the critic score and
        the others. Steam isn’t used for console games from before 2008, because its page is usually a later version, or for
        games with under 50 Steam reviews. RAWG needs at least 5 ratings.</>,
      <>Users marked * are far from what critics’ scores predict, often because of a protest campaign, so they count as less
        extreme. Steam leaves out the review bombs it has flagged.</>,
      <>Gap compares percentiles: “Players +20” means the game sits 20 percentiles higher with players than with critics.</>,
      <>Private to this computer. Metacritic user scores refresh daily. Steam totals refresh daily for games
        released in the last 90 days and every 30 days for older games. The last Steam update was{' '}
        {new Date(data.steam_downloaded).toLocaleDateString()}. {externalLink('https://rawg.io/', 'RAWG')} ratings refresh weekly. Last update{' '} {new Date(data.rawg_downloaded).toLocaleDateString()}. Not
        affiliated with or endorsed by Valve, RAWG or Metacritic.</>,
    ],
  },
};

const facetValues = (m, { facet }) => {
  const value = m[facet.field];
  if (!value) return [];
  return facet.multiple ? value.split(', ') : [value];
};

const scoreColor = (s, [green, yellow]) => (s >= green ? 'bg-green-600' : s >= yellow ? 'bg-yellow-500' : 'bg-red-600');
const input = 'border border-gray-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500';

export default function BlendedRanking({ category }) {
  const cfg = CONFIG[category];
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState('');
  const [genre, setGenre] = useState('all');
  const [platform, setPlatform] = useState('all');
  const [years, setYears] = useState({ min: '', max: '' });
  const [minVotes, setMinVotes] = useState(DEFAULT_FLOOR);
  const [popAdjust, setPopAdjust] = useState(true);
  const [sort, setSort] = useState({ by: 'blended_score', desc: true });
  const [page, setPage] = useState(1);

  useEffect(() => {
    fetch(`/data/blended/${category}_blended.json`)
      .then(r => r.json())
      .then(setData)
      .catch(() => setError(`No blended data yet. Run: ${cfg.script}`));
  }, []);

  // Without the popularity adjustment, swap in the plain blend under the same names
  const items = useMemo(() => (popAdjust || !cfg.votes ? data?.items || [] : (data?.items || []).map(m => ({
    ...m, blended_score: m.plain_score, gap: m.plain_gap, blended_rank: m.plain_rank,
  }))), [data, popAdjust]);
  const genres = useMemo(() => [...new Set(items.map(m => m.genre))].sort(), [data]);
  // Platform or form filter, most common first; a book can have several forms
  const platforms = useMemo(() => {
    const n = {};
    if (cfg.facet) items.forEach(m => facetValues(m, cfg).forEach(v => { n[v] = (n[v] || 0) + 1; }));
    return Object.keys(n).sort((a, b) => n[b] - n[a]);
  }, [data]);

  const list = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = items.filter(m =>
      (!q || m.title.toLowerCase().includes(q) || (cfg.searchLabel && m.subtitle?.toLowerCase().includes(q)))
      && (genre === 'all' || m.genre === genre)
      && (!years.min || m.year >= +years.min)
      && (!years.max || m.year <= +years.max)
      && (platform === 'all' || facetValues(m, cfg).includes(platform))
      && (!cfg.votes || m.imdb_votes >= minVotes));
    const dir = sort.desc ? -1 : 1;
    // Equal rounded scores keep their exact blended order
    return out.sort((a, b) => {
      if (sort.by === 'title') return dir * a.title.localeCompare(b.title) || a.blended_rank - b.blended_rank;
      // Missing values go last whichever way the column is sorted
      const missing = (a[sort.by] == null) - (b[sort.by] == null);
      return missing || dir * (a[sort.by] - b[sort.by]) || a.blended_rank - b.blended_rank;
    });
  }, [items, query, genre, platform, years, minVotes, sort]);

  useEffect(() => setPage(1), [query, genre, platform, years, minVotes, sort, popAdjust]);

  if (error) return <div className="bg-red-50 border border-red-200 rounded-xl p-4 text-red-700">{error}</div>;
  if (!data) return <div className="flex justify-center py-12"><Loader className="animate-spin text-gray-400" size={32} /></div>;

  const pages = Math.max(1, Math.ceil(list.length / PER_PAGE));
  const start = (page - 1) * PER_PAGE;

  const header = (field, label, title, cls = 'text-center') => (
    <th className={`py-3 px-3 ${cls}`} title={title}
      aria-sort={sort.by === field ? (sort.desc ? 'descending' : 'ascending') : undefined}>
      <button
        onClick={() => setSort(s => ({ by: field, desc: s.by === field ? !s.desc : field !== 'title' }))}
        className={`inline-flex items-center gap-1 uppercase ${sort.by === field ? 'text-blue-600' : ''}`}
      >
        {label}
        {sort.by === field && (sort.desc ? <ChevronDown size={14} /> : <ChevronUp size={14} />)}
      </button>
    </th>
  );

  return (
    <>
      {cfg.banner && (
        <p className="bg-amber-50 border border-amber-200 rounded-xl px-4 py-3 mb-4 text-sm text-amber-900">{cfg.banner(data)}</p>
      )}
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-4 mb-6 flex flex-wrap gap-3 items-center">
        <div className="relative flex-grow max-w-xs">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" size={18} />
          <input type="text" placeholder={cfg.searchLabel || `Search ${cfg.noun}...`} value={query}
            onChange={e => setQuery(e.target.value)} className={`${input} w-full !pl-10`} />
        </div>
        <select value={genre} onChange={e => setGenre(e.target.value)} aria-label="Genre" className={input}>
          <option value="all">All Genres</option>
          {genres.map(g => <option key={g} value={g}>{g}</option>)}
        </select>
        {cfg.votes && (
          <select value={minVotes} onChange={e => setMinVotes(+e.target.value)} aria-label="Minimum IMDb votes" className={input}>
            {VOTE_FLOORS.map(v => <option key={v} value={v}>{v.toLocaleString()}+ IMDb votes</option>)}
          </select>
        )}
        {cfg.facet && (
          <select value={platform} onChange={e => setPlatform(e.target.value)} aria-label={cfg.facet.label} className={input}>
            <option value="all">{cfg.facet.all}</option>
            {platforms.map(p => <option key={p} value={p}>{p}</option>)}
          </select>
        )}
        <div className="flex items-center gap-2">
          <input type="number" placeholder="From" aria-label="From year" value={years.min}
            onChange={e => setYears(y => ({ ...y, min: e.target.value }))} className={`${input} w-20 !px-2`} />
          <span className="text-gray-400">-</span>
          <input type="number" placeholder="To" aria-label="To year" value={years.max}
            onChange={e => setYears(y => ({ ...y, max: e.target.value }))} className={`${input} w-20 !px-2`} />
        </div>
        {cfg.votes && (
          <label className="flex items-center gap-2 text-sm text-gray-600">
            <input type="checkbox" checked={popAdjust} onChange={e => setPopAdjust(e.target.checked)} />
            Adjust for popularity
          </label>
        )}
      </div>

      <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-x-auto">
        <table className="w-full">
          <thead className="bg-gray-50 border-b border-gray-200 text-xs font-semibold text-gray-500">
            <tr>
              <th className="py-3 px-3 w-12">#</th>
              {header('title', cfg.column, undefined, 'text-left')}
              {header('blended_score', 'Blend', `Critics and ${cfg.audience.toLowerCase()}, 50/50`)}
              {header('adjusted_score', 'Critics', 'This site’s adjusted critic score')}
              {cfg.columns.map(c => <React.Fragment key={c.field}>{header(c.field, c.label, c.title)}</React.Fragment>)}
              {header('gap', 'Gap', `${cfg.audience}’ percentile minus critics’`)}
              {header('critic_rank', 'Critic #', cfg.criticRankNote)}
            </tr>
          </thead>
          <tbody>
            {list.slice(start, start + PER_PAGE).map((m, i) => (
              <tr key={m.slug} className="hover:bg-gray-50 border-b border-gray-100 text-center text-gray-600">
                <td className="py-3 px-3 text-gray-500 font-medium">{start + i + 1}</td>
                <td className="py-3 px-3 text-left">
                  <a href={`${cfg.siteBase || 'https://www.metacritic.com'}${cfg.itemUrl(m)}`} target="_blank" rel="noopener noreferrer"
                    className="font-medium text-gray-900 hover:text-blue-700 hover:underline">{m.title}</a>
                  <div className="text-sm text-gray-500">{[m.subtitle, m.year, m.genre].filter(Boolean).join(' · ')}</div>
                </td>
                <td className="py-3 px-3">
                  <span className={`inline-flex items-center justify-center w-10 h-10 rounded-lg text-white font-bold text-sm ${scoreColor(m.blended_score, cfg.bands)}`}>
                    {Math.round(m.blended_score)}
                  </span>
                </td>
                <td className="py-3 px-3" title={`${m.n_reviews} reviews`}>{Math.round(m.adjusted_score)}</td>
                {cfg.columns.map(c => (
                  <td key={c.field} className="py-3 px-3" title={c.cellTitle(m, popAdjust)}>{c.cell(m)}</td>
                ))}
                <td className="py-3 px-3 text-sm whitespace-nowrap">
                  {m.gap === 0 ? 'Even' : `${m.gap > 0 ? cfg.audience : 'Critics'} +${Math.abs(m.gap)}`}
                </td>
                <td className="py-3 px-3 text-gray-500">{m.critic_rank.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {list.length === 0 && <p className="text-center py-12 text-gray-500">No {cfg.noun} found.</p>}
      </div>

      <div className="flex items-center justify-between mt-6 px-2 text-sm text-gray-500">
        <span>{list.length.toLocaleString()} {cfg.noun}</span>
        <div className="flex items-center gap-2">
          <button onClick={() => setPage(p => p - 1)} disabled={page === 1} aria-label="Previous page"
            className="p-2 rounded-lg hover:bg-gray-100 disabled:opacity-50"><ChevronLeft size={20} /></button>
          <span>Page {page} of {pages.toLocaleString()}</span>
          <button onClick={() => setPage(p => p + 1)} disabled={page === pages} aria-label="Next page"
            className="p-2 rounded-lg hover:bg-gray-100 disabled:opacity-50"><ChevronRight size={20} /></button>
        </div>
      </div>

      <div className="mt-8 bg-blue-50 rounded-xl p-5 border border-blue-100 text-sm text-blue-800 space-y-2">
        <h3 className="font-semibold text-blue-900 text-base">How the blend works</h3>
        {cfg.notes(data).map((note, i) => <p key={i}>{note}</p>)}
      </div>
    </>
  );
}
