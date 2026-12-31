<script>
  import { createEventDispatcher } from 'svelte'
  import { leagueRanked } from '../stores/league.js'
  import {
    showcaseTournamentStats as tournament, showcaseTournamentStalled, showcaseReconnecting,
    showcaseSpeed, showcaseSpeedDelays, queueDepth, SHOWCASE_QUEUE_LIMIT, sidecarAlive,
  } from '../stores/showcase.js'
  import { connectionState, sendShowcaseCommand, showcaseCommandPending } from './ws.js'

  const dispatch = createEventDispatcher()
  const slots = ['A', 'B', 'C']
  const speeds = Object.entries(showcaseSpeedDelays)
  const results = {
    pending: 'Queued', black_win: 'Black won', white_win: 'White won', draw: 'Draw',
    cancelled: 'Cancelled', abandoned: 'Abandoned', failed: 'Failed',
  }
  let replacingId = null
  let players = ['', '', '']
  let roster = []
  let rosterChanged = false

  // Keep picks through Elo/rank changes, not retirement or IDs reused in a new run.
  function updateRoster(entries) {
    for (let i = 0; i < players.length; i++) {
      const id = players[i]
      if (!id) continue
      const previous = roster.find(entry => String(entry.id) === id)
      if (!entries.some(entry => String(entry.id) === id && entry.display_name === previous?.display_name)) {
        players[i] = ''
        rosterChanged = true
      }
    }
    roster = entries
  }
  $: updateRoster($leagueRanked)
  $: configuring = !$tournament || (!$tournament.active && replacingId === $tournament.id)
  $: connected = $connectionState === 'connected' && !$showcaseReconnecting
  $: freeSlots = SHOWCASE_QUEUE_LIMIT - $queueDepth
  $: disabledReason = (() => {
    if (!connected) return 'Connect to the server to queue a tournament.'
    if ($showcaseCommandPending) return 'Waiting for server confirmation.'
    if (!$sidecarAlive) return 'The match engine must be online to play a tournament.'
    if (freeSlots < 3) return `A tournament needs 3 open queue slots. ${freeSlots} of ${SHOWCASE_QUEUE_LIMIT} are free.`
    if ($leagueRanked.length < 3) return 'At least 3 active league players are needed.'
    if (players.includes('')) return rosterChanged ? 'A selected player is no longer available. Pick a replacement.' : 'Choose 3 different players.'
    if (new Set(players).size !== 3) return 'Each player must be different.'
    return ''
  })()

  function queueTournament() {
    if (disabledReason) return
    sendShowcaseCommand({ type: 'request_showcase_tournament', entry_ids: [...players], speed: $showcaseSpeed })
  }

  function newTournament() {
    replacingId = $tournament.id
    players = ['', '', '']
    rosterChanged = false
  }

  function watch(event, gameId) {
    // Preserve the browser's copy-link and open-in-new-tab actions.
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    dispatch('watch', gameId)
  }
</script>

<section id="showcase-tournament" aria-label="Exhibition tournament">
  <header>
    <h2>{configuring ? 'Round robin' : `Tournament #${$tournament.id}`}</h2>
    <span class="badge">Unrated</span>
    {#if $tournament && configuring}
      <button on:click={() => replacingId = null}>Back to results</button>
    {:else if $tournament && !$tournament.active}
      <button on:click={newTournament}>+ New tournament</button>
    {/if}
  </header>
  {#if configuring}
    <form aria-label="Tournament setup" on:submit|preventDefault={queueTournament}>
      <p>3 games, Black first: A vs B, B vs C, C vs A. Each player gets both colors. League Elo and training are unchanged.</p>
      <div class="fields">
        {#each slots as slot, i}
          <label>Player {slot}
            <select bind:value={players[i]} disabled={!!$showcaseCommandPending}>
              <option value="">Choose player…</option>
              {#each roster as entry (entry.id)}
                <option value={String(entry.id)}>{entry.display_name || `#${entry.id}`} ({entry.elo_rating?.toFixed(0) ?? '?'})</option>
              {/each}
            </select>
          </label>
        {/each}
        <label>Move delay
          <select bind:value={$showcaseSpeed} disabled={!!$showcaseCommandPending}>
            {#each speeds as [speed, seconds]}
              <option value={speed}>{speed[0].toUpperCase() + speed.slice(1)} · {seconds} s</option>
            {/each}
          </select>
        </label>
        <button class="primary" type="submit" disabled={!!disabledReason} aria-describedby="tournament-hint">Queue tournament</button>
      </div>
      <p id="tournament-hint" role="status" class:warning={!!disabledReason}>{disabledReason || `3 games will join the match queue · ${freeSlots} slots free.`}</p>
    </form>
  {:else}
    <p role="status">
      {$tournament.played} of 3 played
      {#if $tournament.incomplete}
        <strong class="warning"> · Incomplete — no winner</strong>
      {:else if $tournament.winners.length}
        <strong> · {$tournament.winners.length === 1 ? 'Winner' : 'Joint winners'}: {$tournament.winners.map(player => player.name).join(', ')}</strong>
      {/if}
      {#if $tournament.active}
        {#if !connected}<span class="warning"> · Reconnecting — showing last known results.</span>
        {:else if !$sidecarAlive}<span class="warning"> · Stalled — waiting for the match engine.</span>
        {:else if $showcaseTournamentStalled}<span class="warning"> · No progress for 30 seconds. The engine may be stalled.</span>
        {:else if !$tournament.running} · Waiting in the match queue
        {:else if !$tournament.running.game_id} · Starting the next game…
        {:else} · Game in progress{/if}
      {/if}
    </p>
    <div class="tables">
      <table class="fixtures">
        <caption>Fixtures</caption>
        <thead><tr><th>Black</th><th>White</th><th>Status</th><th><span class="sr-only">Watch</span></th></tr></thead>
        <tbody>
          {#each $tournament.games as game (game.queue_id)}
            {@const running = game.status === 'running'}
            {@const live = running && connected && !$showcaseTournamentStalled}
            {@const action = live ? 'Watch live' : running ? 'View game' : 'Replay'}
            <tr class:live>
              <td>{game.name_black}</td>
              <td>{game.name_white}</td>
              <td>{running ? (!live ? 'Stalled' : game.game_id ? 'Live' : 'Starting') : results[game.status]}</td>
              <td>
                {#if game.game_id != null}
                  <a href={`?view=showcase&match=${game.game_id}`} aria-label={`${action}: ${game.name_black} vs ${game.name_white}`}
                    on:click={event => watch(event, game.game_id)}>{action}</a>
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
      <table class="standings">
        <caption>Standings <span>Win 1 · Draw 0.5 · Loss 0</span></caption>
        <thead><tr><th>Player</th><th>W</th><th>D</th><th>L</th><th>Points</th></tr></thead>
        <tbody>
          {#each $tournament.standings as player}
            <tr>
              <th scope="row">{player.name}</th>
              <td>{player.wins}</td><td>{player.draws}</td><td>{player.losses}</td><td><strong>{player.points}</strong></td>
            </tr>
          {/each}
        </tbody>
      </table>
    </div>
  {/if}
</section>

<style>
  section { padding: 8px 12px 12px; background: var(--bg-secondary); border-bottom: 1px solid var(--border); color: var(--text-primary); font-size: 13px; overflow-wrap: anywhere; }
  header { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  h2 { font-size: 15px; }
  .badge { color: var(--accent-ink); background: var(--badge-bg-ink); border-radius: 4px; padding: 3px 6px; font-weight: 600; font-size: 12px; }
  p { margin-top: 6px; line-height: 1.5; color: var(--text-secondary); }
  .warning { color: var(--accent-gold); }
  .fields { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)) 140px auto; gap: 8px; align-items: end; max-width: 1160px; margin-top: 10px; }
  label { font-size: 12px; color: var(--text-secondary); min-width: 0; }
  select, button { min-height: 44px; border: 1px solid var(--border); border-radius: 4px; font-size: 13px; }
  select { display: block; width: 100%; margin-top: 4px; color: var(--text-primary); background: var(--bg-primary); padding: 6px; }
  button { padding: 6px 12px; cursor: pointer; font-weight: 600; border-color: var(--accent-teal); color: var(--accent-teal); background: transparent; }
  button:hover { background: var(--badge-bg-teal); }
  .primary { color: var(--action-text); background: var(--accent-teal); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .tables { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr); gap: 12px 24px; margin-top: 10px; }
  table { table-layout: fixed; width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
  caption { text-align: left; font-weight: 700; }
  caption span, thead th { font-weight: 400; color: var(--text-secondary); font-size: 12px; }
  caption span { margin-left: 6px; }
  th, td { text-align: left; padding: 5px 4px; border-bottom: 1px solid var(--border); }
  .standings th:first-child { width: 48%; }
  .standings th:last-child { width: 20%; }
  .standings :is(th, td):not(:first-child), .fixtures td:last-child { text-align: right; }
  .fixtures td:last-child { padding: 0; }
  strong, a { color: var(--accent-teal); }
  a { display: inline-flex; min-height: 44px; align-items: center; justify-content: center; padding: 0 4px; text-underline-offset: 3px; }
  .live { background: var(--badge-bg-teal); }
  @media (max-width: 800px) {
    .fields { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .primary { grid-column: 1 / -1; }
    .tables { grid-template-columns: minmax(0, 1fr); }
    th, td { padding: 6px 2px; }
  }
</style>
