import { writable, derived } from 'svelte/store'

/** Active showcase game metadata */
export const showcaseGame = writable(null)

/** All moves in the current showcase game */
export const showcaseMoves = writable([])

/** Queue of pending/running showcase matches */
export const showcaseQueue = writable([])
export const SHOWCASE_QUEUE_LIMIT = 5

/** Latest unrated round robin, independent of the rated league rounds. */
export const showcaseTournament = writable(null)

// The server keeps results even after individual games leave the live queue.
export const showcaseTournamentStats = derived(showcaseTournament, tournament => {
  if (!tournament) return null
  const { id, games } = tournament
  const players = new Map()
  // Each player appears exactly once as Black, in the original selection order.
  for (const game of games) {
    players.set(game.entry_id_1, { name: game.name_black, wins: 0, draws: 0, losses: 0, points: 0 })
  }
  let played = 0
  let running = null
  let pending = false
  let incomplete = false
  for (const game of games) {
    const black = players.get(game.entry_id_1)
    const white = players.get(game.entry_id_2)
    if (game.status === 'black_win' || game.status === 'white_win') {
      const winner = game.status === 'black_win' ? black : white
      const loser = game.status === 'black_win' ? white : black
      winner.wins++
      winner.points++
      loser.losses++
      played++
    } else if (game.status === 'draw') {
      black.draws++
      white.draws++
      black.points += 0.5
      white.points += 0.5
      played++
    } else if (game.status === 'running') running = game
    else if (game.status === 'pending') pending = true
    else incomplete = true
  }
  const standings = [...players.values()].sort((a, b) => b.points - a.points)
  const winners = played === 3 ? standings.filter(player => player.points === standings[0].points) : []
  return { id, games, standings, winners, played, active: pending || !!running, running, incomplete }
})

/** The connection banner is debounced; don't submit cached selections during that gap. */
export const showcaseReconnecting = writable(false)

/** Whether the sidecar process is alive */
export const sidecarAlive = writable(false)

// Heartbeats run independently of inference. Track moves in the current
// game too: a queued tournament can legitimately wait behind a long match.
const tournamentProgress = derived([showcaseTournamentStats, showcaseGame], ([tournament, game]) =>
  tournament?.active
    ? `${tournament.id}:${tournament.played}:${tournament.running?.queue_id}:${game?.id}:${game?.total_ply}`
    : null
)

export const showcaseTournamentStalled = derived(
  [tournamentProgress, sidecarAlive, showcaseReconnecting],
  ([progress, alive, reconnecting], set) => {
    set(!!progress && (!alive || reconnecting))
    if (!progress || !alive || reconnecting) return
    const timer = setTimeout(() => set(true), 30000)
    return () => clearTimeout(timer)
  },
  false,
)

/**
 * Selected ply index (0-based), or null to follow the latest move ("live").
 * When set, the spectator is scrubbing through history. Reset to null when
 * the active game changes — see resetShowcaseSelectionOnGameChange below.
 */
export const showcaseSelectedPly = writable(null)

/** Most recent move (last entry in showcaseMoves), or null if no moves yet. */
export const showcaseCurrentMove = derived(showcaseMoves, moves => {
  if (moves.length === 0) return null
  return moves[moves.length - 1]
})

/**
 * The move actually being displayed: the selected ply if scrubbing, else the
 * latest move. Use this everywhere the board/eval/commentary should reflect
 * what the user is *looking at*, not what's necessarily live.
 */
export const showcaseDisplayedMove = derived(
  [showcaseMoves, showcaseSelectedPly],
  ([moves, selectedIdx]) => {
    if (moves.length === 0) return null
    if (selectedIdx == null) return moves[moves.length - 1]
    const clamped = Math.max(0, Math.min(selectedIdx, moves.length - 1))
    return moves[clamped]
  }
)

/** True when the user has scrubbed off "live" — i.e. selectedPly is set. */
export const isScrubbing = derived(
  [showcaseMoves, showcaseSelectedPly],
  ([moves, selectedIdx]) => selectedIdx != null
)

/** Win probability history for the graph */
export const winProbHistory = derived(showcaseMoves, moves => {
  return moves.map(m => ({ ply: m.ply, value: m.value_estimate }))
})

/** Number of pending matches in queue */
export const queueDepth = derived(showcaseQueue, q =>
  q.filter(e => e.status === 'pending').length
)

/** Persisted toggle for the showcase board's policy heatmap overlay. */
const HEATMAP_KEY = 'showcaseHeatmapEnabled'

function loadHeatmapInitial() {
  if (typeof localStorage === 'undefined') return false
  return localStorage.getItem(HEATMAP_KEY) === 'true'
}

export const showcaseHeatmapEnabled = writable(loadHeatmapInitial())

showcaseHeatmapEnabled.subscribe((val) => {
  if (typeof localStorage !== 'undefined') {
    localStorage.setItem(HEATMAP_KEY, val ? 'true' : 'false')
  }
})

/** Persisted speed setting for the showcase engine. */
const SPEED_KEY = 'showcaseSpeed'
// Delay added after each move by SPEED_DELAYS in keisei/showcase/runner.py.
export const showcaseSpeedDelays = { slow: 4, normal: 2, fast: 0.5 }

function loadSpeedInitial() {
  if (typeof localStorage === 'undefined') return 'normal'
  const v = localStorage.getItem(SPEED_KEY)
  return Object.hasOwn(showcaseSpeedDelays, v) ? v : 'normal'
}

export const showcaseSpeed = writable(loadSpeedInitial())

showcaseSpeed.subscribe((val) => {
  if (typeof localStorage !== 'undefined' && Object.hasOwn(showcaseSpeedDelays, val)) {
    localStorage.setItem(SPEED_KEY, val)
  }
})

/**
 * Reset the scrub selection back to "live" whenever a new game starts. Call
 * this from the WS handler after assigning showcaseGame; otherwise a stale
 * index pinned during the previous match would point into the wrong move
 * history (or would index out of bounds during the gap).
 */
export function resetShowcaseSelectionOnGameChange(newGameId) {
  // Always clear on new/null game; the previous selection has no meaning.
  showcaseSelectedPly.set(null)
}
