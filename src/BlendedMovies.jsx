import React, { useState, useMemo, useEffect } from 'react';
import { Search, ChevronDown, ChevronUp, ChevronLeft, ChevronRight, Loader } from 'lucide-react';

// Personal-use ranking: adjusted critic score averaged with IMDb's audience
// score. IMDb's terms bar republishing its data, so App.jsx loads this only on
// the local dev server and the data (scripts/blend_imdb.py) stays out of
// public/. Keep both that way.

const PER_PAGE = 25;
const VOTE_FLOORS = [100, 1000, 10000, 100000];
const DEFAULT_FLOOR = 1000;

const scoreColor = (s) => (s >= 60.5 ? 'bg-green-600' : s >= 39.5 ? 'bg-yellow-500' : 'bg-red-600');
const input = 'border border-gray-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500';

export default function BlendedMovies() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [query, setQuery] = useState('');
  const [genre, setGenre] = useState('all');
  const [years, setYears] = useState({ min: '', max: '' });
  const [minVotes, setMinVotes] = useState(DEFAULT_FLOOR);
  const [popAdjust, setPopAdjust] = useState(true);
  const [sort, setSort] = useState({ by: 'blended_score', desc: true });
  const [page, setPage] = useState(1);

  useEffect(() => {
    fetch('/data/blended/movies_blended.json')
      .then(r => r.json())
      .then(setData)
      .catch(() => setError('No blended data yet. Run: python scripts/blend_imdb.py'));
  }, []);

  // Without the popularity adjustment, swap in the plain blend under the same names
  const items = useMemo(() => (popAdjust ? data?.items || [] : (data?.items || []).map(m => ({
    ...m, blended_score: m.plain_score, gap: m.plain_gap, blended_rank: m.plain_rank,
  }))), [data, popAdjust]);
  const genres = useMemo(() => [...new Set(items.map(m => m.genre))].sort(), [data]);

  const list = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out = items.filter(m =>
      (!q || m.title.toLowerCase().includes(q))
      && (genre === 'all' || m.genre === genre)
      && (!years.min || m.year >= +years.min)
      && (!years.max || m.year <= +years.max)
      && m.imdb_votes >= minVotes);
    const dir = sort.desc ? -1 : 1;
    // Equal rounded scores keep their exact blended order
    return out.sort((a, b) => dir * (sort.by === 'title'
      ? a.title.localeCompare(b.title)
      : a[sort.by] - b[sort.by]) || a.blended_rank - b.blended_rank);
  }, [items, query, genre, years, minVotes, sort]);

  useEffect(() => setPage(1), [query, genre, years, minVotes, sort, popAdjust]);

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
      <div className="bg-white rounded-xl shadow-sm border border-gray-100 p-4 mb-6 flex flex-wrap gap-3 items-center">
        <div className="relative flex-grow max-w-xs">
          <Search className="absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" size={18} />
          <input type="text" placeholder="Search movies..." value={query}
            onChange={e => setQuery(e.target.value)} className={`${input} w-full !pl-10`} />
        </div>
        <select value={genre} onChange={e => setGenre(e.target.value)} aria-label="Genre" className={input}>
          <option value="all">All Genres</option>
          {genres.map(g => <option key={g} value={g}>{g}</option>)}
        </select>
        <select value={minVotes} onChange={e => setMinVotes(+e.target.value)} aria-label="Minimum IMDb votes" className={input}>
          {VOTE_FLOORS.map(v => <option key={v} value={v}>{v.toLocaleString()}+ IMDb votes</option>)}
        </select>
        <div className="flex items-center gap-2">
          <input type="number" placeholder="From" aria-label="From year" value={years.min}
            onChange={e => setYears(y => ({ ...y, min: e.target.value }))} className={`${input} w-20 !px-2`} />
          <span className="text-gray-400">-</span>
          <input type="number" placeholder="To" aria-label="To year" value={years.max}
            onChange={e => setYears(y => ({ ...y, max: e.target.value }))} className={`${input} w-20 !px-2`} />
        </div>
        <label className="flex items-center gap-2 text-sm text-gray-600">
          <input type="checkbox" checked={popAdjust} onChange={e => setPopAdjust(e.target.checked)} />
          Adjust for popularity
        </label>
      </div>

      <div className="bg-white rounded-xl shadow-sm border border-gray-100 overflow-x-auto">
        <table className="w-full">
          <thead className="bg-gray-50 border-b border-gray-200 text-xs font-semibold text-gray-500">
            <tr>
              <th className="py-3 px-3 w-12">#</th>
              {header('title', 'Movie', undefined, 'text-left')}
              {header('blended_score', 'Blend', 'Critics and audiences, 50/50')}
              {header('adjusted_score', 'Critics', 'This site’s adjusted critic score')}
              {header('imdb_rating', 'IMDb', 'IMDb user rating out of 10')}
              {header('gap', 'Gap', 'Audience percentile minus critic percentile')}
              {header('critic_rank', 'Critic #', 'Rank by critic score alone, among movies with 1,000+ IMDb votes')}
            </tr>
          </thead>
          <tbody>
            {list.slice(start, start + PER_PAGE).map((m, i) => (
              <tr key={m.slug} className="hover:bg-gray-50 border-b border-gray-100 text-center text-gray-600">
                <td className="py-3 px-3 text-gray-500 font-medium">{start + i + 1}</td>
                <td className="py-3 px-3 text-left">
                  <a href={`https://www.metacritic.com/movie/${m.slug}/`} target="_blank" rel="noopener noreferrer"
                    className="font-medium text-gray-900 hover:text-blue-700 hover:underline">{m.title}</a>
                  <div className="text-sm text-gray-500">{m.year} · {m.genre}</div>
                </td>
                <td className="py-3 px-3">
                  <span className={`inline-flex items-center justify-center w-10 h-10 rounded-lg text-white font-bold text-sm ${scoreColor(m.blended_score)}`}>
                    {Math.round(m.blended_score)}
                  </span>
                </td>
                <td className="py-3 px-3" title={`${m.n_reviews} reviews`}>{Math.round(m.adjusted_score)}</td>
                <td className="py-3 px-3" title={`${m.imdb_votes.toLocaleString()} votes${popAdjust ? `; counted as ${m.imdb_adjusted.toFixed(1)}` : ''}`}>
                  <a href={`https://www.imdb.com/title/${m.imdb_id}/`} target="_blank" rel="noopener noreferrer"
                    className="hover:text-blue-700 hover:underline">{m.imdb_rating.toFixed(1)}</a>
                </td>
                <td className="py-3 px-3 text-sm whitespace-nowrap">
                  {m.gap === 0 ? 'Even' : `${m.gap > 0 ? 'Audiences' : 'Critics'} +${Math.abs(m.gap)}`}
                </td>
                <td className="py-3 px-3 text-gray-500">{m.critic_rank.toLocaleString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {list.length === 0 && <p className="text-center py-12 text-gray-500">No movies found.</p>}
      </div>

      <div className="flex items-center justify-between mt-6 px-2 text-sm text-gray-500">
        <span>{list.length.toLocaleString()} movies</span>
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
        <p>
          Half the score is this site’s adjusted critic score. The other half is the IMDb user rating, rescaled
          to the same average and spread as the critic scores. Movies need {data.min_votes.toLocaleString()} IMDb
          votes and a clear IMDb match; the list starts at {DEFAULT_FLOOR.toLocaleString()}+ votes, and the votes menu
          shows the rest. Ratings with few votes are pulled slightly toward the average before blending.
        </p>
        <p>
          Gap compares percentiles: “Audiences +20” means the movie sits 20 percentiles higher with IMDb voters than
          with critics. Fan campaigns and protest votes aren’t filtered out.
        </p>
        <p>
          Adjust for popularity: movies with more votes tend to rate higher on IMDb than critics’ scores predict. A test on
          MovieLens ratings suggested most of that comes from who rates popular movies, so{' '}
          {Math.round(data.popularity_removed * 100)}% of it is removed. Movies under{' '}
          {DEFAULT_FLOOR.toLocaleString()} votes are left as they are. The IMDb column shows the original rating; hover to
          see what it counts as.
        </p>
        <p>
          Private to this computer. IMDb file downloaded {new Date(data.imdb_downloaded).toLocaleDateString()}.
          Information courtesy of IMDb (https://www.imdb.com). Used with permission.
        </p>
      </div>
    </>
  );
}
