<script>
  import { leagueStats, learnerEntry, tournamentStats, displayElo, leagueCapacity } from '../stores/league.js'
  import LeagueTable from './LeagueTable.svelte'
  import MatchupMatrix from './MatchupMatrix.svelte'
  import RecentMatches from './RecentMatches.svelte'
  import LeagueEventLog from './LeagueEventLog.svelte'
  import EntryDetail from './EntryDetail.svelte'
  import HistoricalLibrary from './HistoricalLibrary.svelte'
  import { focusedEntryId } from '../stores/league.js'
  import { tick } from 'svelte'
  import { navigation, selectEntry, watchLatestMatch } from '../stores/navigation.js'
  import { connectionState } from './ws.js'

  $: stats = $leagueStats
  $: tStats = $tournamentStats
  $: worker = tStats?.sidecar
  $: round = worker?.round
  $: connected = $connectionState === 'connected'
  $: learner = $learnerEntry
  $: learnerName = learner?.display_name || null

  let entryDetailHeading
  let leaderboardHeading
  let originEntryId = null
  let originControl = null
  let focusStatus = ''
  let leagueRoot

  $: if ($navigation.view === 'league' && $focusedEntryId !== $navigation.entryId) focusedEntryId.set($navigation.entryId)

  function openEntry(id, origin) {
    if ($focusedEntryId === id) { closeDetail(); return }
    originEntryId = id
    originControl = origin
    focusStatus = ''
    selectEntry(id)
  }

  function closeDetail() { selectEntry(null) }

  async function restoreOrigin() {
    await tick()
    if ($focusedEntryId != null) return
    const currentRow = [...(leagueRoot?.querySelectorAll('[data-entry-id]') || [])]
      .find(row => row.dataset.entryId === String(originEntryId))
    if (originControl?.isConnected && originControl.dataset.entryId === String(originEntryId) && currentRow) originControl.focus()
    else if (currentRow) currentRow.focus()
    else {
      focusStatus = originEntryId == null
        ? 'Entry details closed. Focus returned to the leaderboard heading.'
        : 'Entry details closed. The originating entry is no longer in the leaderboard. Focus returned to the leaderboard heading.'
      leaderboardHeading?.focus()
    }
    originControl = null
    originEntryId = null
  }
  function handleMainKeydown(e) {
    if (e.key === 'Escape' && $focusedEntryId != null) {
      e.preventDefault()
      closeDetail()
    }
  }

  // Focus EntryDetail heading only when focusedEntryId actually changes value
  let prevFocusedId = $navigation.view === 'league' ? $navigation.entryId : null
  $: {
    const currentId = $focusedEntryId
    if (currentId !== prevFocusedId) {
      prevFocusedId = currentId
      if (currentId != null) {
        tick().then(() => { if ($focusedEntryId === currentId) entryDetailHeading?.focus() })
      } else if (currentId == null) {
        restoreOrigin()
      }
    }
  }
</script>

<!-- svelte-ignore a11y-no-noninteractive-element-interactions -->
<!-- Esc-to-close-detail handler — needs to be on the focused main region so it
     only fires while the user is engaged with the league view, not globally. -->
<div id="league-main" role="tabpanel" bind:this={leagueRoot} class="league-view" aria-labelledby="tab-league" tabindex="-1" on:keydown={handleMainKeydown}>
  <p class="sr-only" role="status">{focusStatus}</p>
  {#if stats}
    <div class="stats-banner" role="region" aria-label="League summary">
      <div class="stat-card highlight">
        <span class="stat-value">{stats.topEntry?.display_name || stats.topEntry?.architecture || '—'}</span>
        <span class="stat-label">Top Rated · {Math.round(stats.topEntry ? displayElo(stats.topEntry).value : 0)}</span>
      </div>
      <div class="stat-card">
        <span class="stat-value">{stats.poolSize} / {$leagueCapacity.total}</span>
        <span class="stat-label">Pool Size</span>
      </div>
      <div class="stat-card stat-trio">
        <div class="trio-item">
          <span class="stat-value">{(worker?.completed_rounds ?? stats.totalRounds)?.toLocaleString() ?? '—'}</span>
          <span class="stat-label">{worker ? 'Completed rounds' : 'Rounds'}</span>
        </div>
        <span class="trio-sep" aria-hidden="true"></span>
        <div class="trio-item">
          <span class="stat-value">{stats.totalMatches?.toLocaleString() ?? '—'}</span>
          <span class="stat-label">Matches</span>
        </div>
        <span class="trio-sep" aria-hidden="true"></span>
        <div class="trio-item">
          <span class="stat-value">{stats.totalGames?.toLocaleString() ?? '—'}</span>
          <span class="stat-label">Games</span>
        </div>
      </div>
      <div class="stat-card">
        <span class="stat-value">{stats.eloMin ?? '—'} – {stats.eloMax ?? '—'}</span>
        <span class="stat-label">Composite Elo · {stats.eloSpread ?? '—'} spread</span>
      </div>
      {#if worker?.games_last_5m != null}
        <div class="stat-card completed-round">
          <span class="stat-label">All workers · last 5 min</span>
          <span class="stat-value">{(worker.games_last_5m / 5).toFixed(1)} <span class="round-unit">games/min</span></span>
          <span class="stat-label">{worker.games_last_5m} rated games</span>
        </div>
      {:else if tStats?.games_per_min != null}
        <div class="stat-card completed-round">
          <span class="stat-label">{worker ? 'Last worker batch' : 'Last completed round'}</span>
          <span class="stat-value">{Math.round(tStats.games_per_min)} <span class="round-unit">games/min</span></span>
          <span class="stat-label">Capacity · {tStats.active_slots} concurrent slots</span>
          {#if tStats.pairings_completed != null && tStats.pairings_requested != null}
            <span class="stat-label">{tStats.pairings_completed}/{tStats.pairings_requested} pairings completed</span>
          {/if}
          {#if tStats.updated_at}
            <time datetime={tStats.updated_at}>{new Date(tStats.updated_at).toLocaleString()}</time>
          {/if}
        </div>
      {/if}
    </div>
  {/if}

  <section class="tournament-strip" aria-label="League tournaments">
    <div>
      <strong>League tournaments</strong>
      {#if !connected}
        <span class="warning">Reconnecting — results may be stale</span>
      {:else if worker}
        {#if worker.online_workers}
          <span class="online">{worker.online_workers} {worker.online_workers === 1 ? 'worker' : 'workers'} online</span>
        {:else}
          <span class="warning">No recent worker heartbeat</span>
        {/if}
        {#if worker.benchmark_epoch != null}
          <span>Historical benchmark · epoch {worker.benchmark_epoch}</span>
        {/if}
        {#if round}
          <span>Round {round.round_id} · {round.completed}/{round.requested} pairings completed</span>
          {#if round.failed || round.expired}
            <span class="warning">{round.failed} failed · {round.expired} expired</span>
          {/if}
        {:else if stats && stats.poolSize < 3}
          <span>Waiting for three active league players</span>
        {:else}
          <span>Waiting for the first round</span>
        {/if}
        <span>{worker.claimed} claimed · {worker.pending} queued</span>
      {:else if !tStats}
        <span>No tournament activity reported</span>
      {/if}
      <p>Rated rounds run automatically. Play an unrated exhibition in Watch match.</p>
    </div>
    <button class="watch-match" on:click={watchLatestMatch}>Watch match</button>
  </section>

  <div class="league-grid" class:has-detail={$focusedEntryId != null}>
    <div class="left-col">
      <div class="table-wrapper">
        <LeagueTable totalSlots={$leagueCapacity.total} roleCapacities={$leagueCapacity.roles} bind:headingEl={leaderboardHeading} onEntryOpen={openEntry} />
      </div>
      <section class="historical-library-wrapper" aria-label="Historical benchmarks">
        <HistoricalLibrary />
      </section>
      {#if $focusedEntryId != null}
        <div class="entry-detail-wrapper" role="region" aria-label="Entry detail">
          <div class="detail-close-anchor">
            <button class="detail-close-btn" on:click={closeDetail} aria-label="Close entry detail">✕</button>
          </div>
          <EntryDetail entryId={$focusedEntryId} bind:headingEl={entryDetailHeading} />
        </div>
      {/if}
    </div>
    <div class="right-col">
      <MatchupMatrix {learnerName} totalSlots={$leagueCapacity.total} />
    </div>
    <div class="bottom-right-split">
      <div class="event-log-wrapper">
        <LeagueEventLog />
      </div>
      <div class="recent-matches-wrapper">
        <RecentMatches />
      </div>
    </div>
  </div>
</div>

<style>
  .league-view {
    display: flex;
    flex-direction: column;
    gap: 12px;
    padding: 12px 16px;
    min-height: 0;
    overflow: visible;
  }
  .league-view:focus { outline: none; }

  .tournament-strip, .tournament-strip > div {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px 16px;
  }
  .tournament-strip {
    padding: 10px 14px;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 13px;
  }
  .tournament-strip > div { flex: 1 1 460px; }
  .tournament-strip p { flex-basis: 100%; color: var(--text-muted); margin: 0; }
  .online { color: var(--accent-teal); }
  .warning { color: var(--accent-gold); }
  .watch-match {
    padding: 8px 14px;
    min-height: 44px;
    border: 1px solid var(--accent-gold);
    color: var(--text-primary);
    background: var(--bg-secondary);
    border-radius: 5px;
    cursor: pointer;
  }
  .watch-match:hover { background: var(--bg-tertiary); }

  .stats-banner {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    flex-shrink: 0;
  }

  .stat-card {
    flex: 1;
    min-width: 150px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
    padding: 14px 16px;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 6px;
  }

  .stat-card.highlight {
    border-color: var(--accent-gold);
    background: rgba(200, 150, 46, 0.06);
  }

  .stat-card.completed-round {
    border-color: var(--accent-teal);
  }
  .completed-round time { font-size: 11px; color: var(--text-muted); }

  .round-unit {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-muted);
  }

  .stat-value {
    font-size: 18px;
    font-weight: 700;
    color: var(--text-primary);
    font-family: monospace;
  }

  .stat-card.highlight .stat-value {
    color: var(--accent-gold);
  }

  .stat-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .stat-trio {
    flex-grow: 1.6;
    min-width: 280px;
    text-align: center;
    flex-direction: row;
    justify-content: center;
    gap: 0;
    padding: 10px 8px;
  }

  .trio-item {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 4px;
  }

  .trio-sep {
    width: 1px;
    align-self: stretch;
    margin: 4px 0;
    background: var(--border);
  }

  /* Allow for the full leaderboard plus its card padding before sharing extra space. */
  .league-grid {
    display: grid;
    grid-template-columns: minmax(680px, 2fr) minmax(0, 3fr);
    grid-template-rows: auto auto;
    gap: 12px;
    min-height: 0;
    overflow: visible;
    align-items: start;
  }

  /* Left column: table + optional detail. Spans both rows so the leaderboard
     extends down to where the event log used to live. */
  .left-col {
    grid-column: 1;
    grid-row: 1 / span 2;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
    overflow: hidden;
  }

  .table-wrapper {
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }

  .historical-library-wrapper {
    flex: 0 1 auto;
    max-height: 460px;
    min-height: 100px;
    overflow: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--bg-secondary);
  }

  /* When detail is open, table shrinks to share space */
  .has-detail .table-wrapper {
    flex: 1;
    min-height: 180px;
  }

  .entry-detail-wrapper {
    flex: 0 1 auto;
    min-height: 120px;
    max-height: 600px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: var(--bg-secondary);
    position: relative;
  }

  /* Sticky anchor row: zero-height container that pins to the top of the
     scrolling wrapper, allowing the close button to float in the top-right
     corner while EntryDetail content scrolls underneath. */
  .detail-close-anchor {
    position: sticky;
    top: 0;
    height: 0;
    z-index: 2;
    display: flex;
    justify-content: flex-end;
    pointer-events: none;
  }

  .detail-close-btn {
    pointer-events: auto;
    margin: 4px 4px 0 0;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text-secondary);
    cursor: pointer;
    min-width: 44px;
    min-height: 44px;
    padding: 2px 4px;
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .detail-close-btn:hover {
    color: var(--text-primary);
    border-color: var(--text-secondary);
    background: var(--bg-card);
  }

  .detail-close-btn:focus-visible {
    outline: 2px solid var(--focus-ring);
    outline-offset: 2px;
  }

  /* Right column: matchup matrix, always visible */
  .right-col {
    grid-column: 2;
    grid-row: 1;
    min-height: 0;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }

  /* Bottom-right cell: 50/50 split between event log and recent matches. */
  .bottom-right-split {
    grid-column: 2;
    grid-row: 2;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    min-height: 0;
    overflow: hidden;
  }

  .recent-matches-wrapper,
  .event-log-wrapper {
    min-height: 0;
    max-height: clamp(320px, 54vh, 560px);
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }

  .recent-matches-wrapper {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 6px;
  }

  @media (max-width: 1200px) {
    .league-view { height: auto; overflow-y: auto; }
    .league-grid {
      flex: none;
      height: auto;
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto auto auto;
      overflow: visible;
    }
    .league-grid > *, .left-col > *, .bottom-right-split > * { min-width: 0; }

    .left-col {
      grid-column: 1;
      grid-row: 1;
      overflow: visible;
    }
    .table-wrapper, .has-detail .table-wrapper {
      flex: none;
      min-height: 260px;
      max-height: 60vh;
      overflow: auto;
    }
    .historical-library-wrapper { flex: none; max-height: 50vh; }
    .right-col {
      grid-column: 1;
      grid-row: 2;
      overflow: visible;
    }
    .bottom-right-split {
      grid-column: 1;
      grid-row: 3;
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto auto;
    }
  }

  @media (max-width: 600px) {
    .league-view { padding: 10px; }
    .stat-card, .stat-card.highlight { flex: 1 1 calc(50% - 8px); min-width: 0; padding: 8px; align-items: flex-start; gap: 2px; }
    .stat-card.highlight { flex-basis: 100%; flex-direction: row; align-items: baseline; justify-content: space-between; flex-wrap: wrap; }
    .stat-card.highlight .stat-value { font-size: 14px; overflow-wrap: anywhere; }
    .stat-value { font-size: 14px; }
    .stat-label { font-size: 11px; letter-spacing: 0; text-transform: none; }
    .stat-card:nth-child(2) { order:1; }
    .stat-card:nth-child(4) { order:2; }
    .stat-card.stat-trio { flex-basis:100%; order:3; }
    .stat-card.completed-round { order:4; flex-basis: 100%; flex-direction: row; align-items: baseline; flex-wrap: wrap; gap: 6px; }
    .completed-round time { margin-left: auto; }
    .stats-banner { gap: 6px; }
    .league-grid, .bottom-right-split { overflow: visible; }
  }
</style>
