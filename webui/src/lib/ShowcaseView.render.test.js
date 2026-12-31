// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { tick } from 'svelte'
import { get } from 'svelte/store'
import ShowcaseView from './ShowcaseView.svelte'
import { navigation } from '../stores/navigation.js'
import { leagueEntries } from '../stores/league.js'
import {
  showcaseGame, showcaseMoves, showcaseQueue, sidecarAlive, showcaseHeatmapEnabled,
  showcaseReconnecting, showcaseSpeed, showcaseTournament,
} from '../stores/showcase.js'
import { sendShowcaseCommand, showcaseCommandPending, showcaseCommandFeedback } from './ws.js'

vi.hoisted(() => { globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} }) })
vi.mock('./ws.js', async () => {
  const { writable } = await import('svelte/store')
  return { sendShowcaseCommand: vi.fn(), connectionState: writable('connected'), showcaseCommandPending: writable(null), showcaseCommandFeedback: writable(null) }
})
vi.mock('uplot', () => ({ default: class {
  setData() {} redraw() {} destroy() {} setSize() {}
} }))

// Use browser lifecycle hooks; Vitest's Node export conditions otherwise
// resolve the public Svelte module to its SSR no-op lifecycle functions.
vi.mock('svelte', async () => import('svelte/internal'))

let component
const match = (id = 9) => ({ id, queue_id: id === 9 ? 42 : 41, status: id === 9 ? 'in_progress' : 'black_wins', name_black: 'Black player', name_white: 'White player', total_ply: 3 })
const move = ply => ({ game_id: 9, ply, current_player: ply % 2 ? 'white' : 'black', board_json: '[]', hands_json: '{}', usi_notation: ['7g7f', '3c3d', '2g2f', '8c8d'][ply - 1], move_usi: ['7g7f', '3c3d', '2g2f', '8c8d'][ply - 1] })
const settle = async () => { await Promise.resolve(); await tick(); await tick(); await Promise.resolve(); await tick() }
const button = text => [...document.querySelectorAll('button')].find(node => node.textContent.trim() === text)
const stateLabel = () => document.querySelector('.viewer-toolbar strong')?.textContent
const key = (target, value, options = {}) => {
  const event = new KeyboardEvent('keydown', { key: value, bubbles: true, cancelable: true, ...options })
  target.dispatchEvent(event)
  return event
}

beforeEach(async () => {
  sendShowcaseCommand.mockClear()
  showcaseCommandPending.set(null)
  showcaseCommandFeedback.set(null)
  showcaseReconnecting.set(false)
  showcaseTournament.set(null)
  leagueEntries.set([])
  history.replaceState(null, '', '/?view=showcase')
  window.dispatchEvent(new PopStateEvent('popstate'))
  showcaseGame.set(match()); showcaseMoves.set([move(1), move(2), move(3)])
  showcaseQueue.set([{ id: 42, status: 'running', speed: 'normal' }]); sidecarAlive.set(true); showcaseHeatmapEnabled.set(false)
  vi.stubGlobal('fetch', vi.fn(async url => {
    const id = Number(String(url).split('/').at(-1))
    return { ok: true, json: async () => ({ game: match(id), moves: [move(1), move(2), move(3)].map(row => ({ ...row, game_id: id })) }) }
  }))
  Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText: vi.fn().mockResolvedValue(undefined) } })
  component = new ShowcaseView({ target: document.body })
  await settle()
})
afterEach(() => { component.$destroy(); document.body.innerHTML = ''; vi.restoreAllMocks(); vi.unstubAllGlobals() })

it('labels a paused tail immediately and keeps it pinned when another move arrives', async () => {
  expect(stateLabel()).toBe('Live')
  button('Pause following').click(); await settle()
  expect(stateLabel()).toBe('Paused at ply 3')
  expect(get(navigation)).toMatchObject({ matchId: 9, ply: 3 })
  showcaseMoves.set([move(1), move(2), move(3), move(4)]); await settle()
  expect(stateLabel()).toBe('Paused at ply 3')
  expect(document.querySelector('input[type="range"]').value).toBe('2')
  button('Resume following').click(); await settle()
  expect(stateLabel()).toBe('Live')
  expect(document.querySelector('input[type="range"]').value).toBe('3')
})

it('clamps Previous and Shift+Left at the first stored position without resuming', async () => {
  document.querySelector('[aria-label="Jump to first stored ply"]').click(); await settle()
  expect(stateLabel()).toBe('Paused at ply 1')
  document.querySelector('[aria-label="Previous ply"]').click(); await settle()
  expect(stateLabel()).toBe('Paused at ply 1')
  key(document.querySelector('[aria-label="Replay keyboard controls"]'), 'ArrowLeft', { shiftKey: true }); await settle()
  expect(stateLabel()).toBe('Paused at ply 1')
  expect(get(navigation).ply).toBe(1)
})

it('keeps following when Next or a forward shortcut is used at the live tail', async () => {
  document.querySelector('[aria-label="Next ply"]').click(); await settle()
  const region = document.querySelector('[aria-label="Replay keyboard controls"]')
  key(region, 'ArrowRight'); key(region, 'ArrowRight', { shiftKey: true }); await settle()
  expect(stateLabel()).toBe('Live')
  expect(get(navigation)).toMatchObject({ matchId: null, ply: null })
  showcaseMoves.set([move(1), move(2), move(3), move(4)]); await settle()
  expect(document.querySelector('input[type="range"]').value).toBe('3')
  button('Pause following').click(); await settle()
  document.querySelector('[aria-label="Next ply"]').click(); await settle()
  expect(stateLabel()).toBe('Paused at ply 4')
})

it.each(['draw', 'black_win', 'white_win', 'abandoned'])('does not claim a next turn for a %s match', async status => {
  showcaseGame.set({ ...match(), status }); await settle()
  const footer = document.querySelector('.footer-strip')
  expect(footer.textContent).toContain(status.replaceAll('_', ' '))
  expect(footer.textContent).toContain('Ply 3')
  expect(footer.textContent).not.toContain('to move')
})

it('offers useful recovery without a no-op retry for a malformed route', async () => {
  history.replaceState(null, '', '/?view=showcase&match=9&ply=bad')
  window.dispatchEvent(new PopStateEvent('popstate')); await settle()
  expect(document.querySelector('.notice[role="alert"]')).not.toBeNull()
  expect(button('Retry saved match')).toBeUndefined()
  expect(fetch).not.toHaveBeenCalled()
  button('Watch latest match').click(); await settle()
  expect(stateLabel()).toBe('Live')
})

it('keeps Retry available for saved-match request failures', async () => {
  fetch.mockRejectedValueOnce(new Error('Connection failed'))
  history.replaceState(null, '', '/?view=showcase&match=8')
  window.dispatchEvent(new PopStateEvent('popstate')); await settle()
  expect(button('Retry saved match')).toBeDefined()
  button('Retry saved match').click(); await settle()
  expect(stateLabel()).toBe('Replay · ply 3')
})

it('scopes keyboard shortcuts to the region and preserves native buttons, summaries and move-history navigation', async () => {
  const region = document.querySelector('[aria-label="Replay keyboard controls"]')
  const summary = region.querySelector('summary')
  const heatmap = button('Heatmap: Off')
  expect(key(summary, ' ').defaultPrevented).toBe(false)
  expect(key(heatmap, ' ').defaultPrevented).toBe(false)
  expect(key(document.querySelector('[data-move-log]'), 'Home').defaultPrevented).toBe(false)
  expect(key(window, ' ').defaultPrevented).toBe(false)
  await settle()
  expect(stateLabel()).toBe('Live')
  expect(get(showcaseHeatmapEnabled)).toBe(false)
  heatmap.click(); await settle()
  expect(get(showcaseHeatmapEnabled)).toBe(true)
  expect(key(region, ' ').defaultPrevented).toBe(true)
  await settle()
  expect(stateLabel()).toBe('Paused at ply 3')
})

it('selects a historical move with Space once and stays pinned', async () => {
  const cell = [...document.querySelectorAll('[data-move-log] [role="button"]')].find(node => node.textContent === '7g7f')
  key(cell, ' '); await settle()
  expect(get(navigation)).toMatchObject({ matchId: 9, ply: 1 })
  expect(stateLabel()).toBe('Paused at ply 1')
})

it('copies an actual-ply saved link without changing following mode or browser history', async () => {
  const before = location.href
  const push = vi.spyOn(history, 'pushState'), replace = vi.spyOn(history, 'replaceState')
  button('Copy link to this position').click(); await settle()
  const copied = new URL(navigator.clipboard.writeText.mock.calls[0][0])
  expect(copied.searchParams.get('match')).toBe('9')
  expect(copied.searchParams.get('ply')).toBe('3')
  expect(location.href).toBe(before)
  expect(get(navigation)).toMatchObject({ matchId: null, ply: null })
  expect(stateLabel()).toBe('Live')
  expect(push).not.toHaveBeenCalled(); expect(replace).not.toHaveBeenCalled()
  expect(document.querySelector('.viewer-toolbar').textContent).toContain('Link copied.')
})

it('disables playback-speed commands while viewing an archived match', async () => {
  history.replaceState(null, '', '/?view=showcase&match=8&ply=2')
  window.dispatchEvent(new PopStateEvent('popstate')); await settle()
  expect(stateLabel()).toBe('Replay · ply 2')
  const speeds = document.querySelector('[aria-label="Playback speed"]').querySelectorAll('button')
  expect(speeds).toHaveLength(3)
  expect([...speeds].every(node => node.disabled)).toBe(true)
  speeds[2].click(); await settle()
  expect(sendShowcaseCommand).not.toHaveBeenCalled()
})

it.each(['Resume following', 'Live', '← Live', 'End', 'Space'])('restores the latest feed through %s after pausing and follows the next match', async control => {
  button('Pause following').click(); await settle()
  if (control === 'End' || control === 'Space') key(document.querySelector('[aria-label="Replay keyboard controls"]'), control === 'Space' ? ' ' : 'End')
  else button(control).click()
  await settle()
  expect(get(navigation)).toMatchObject({ matchId: null, ply: null })
  showcaseGame.set({ ...match(), id: 10 }); showcaseMoves.set([{ ...move(1), game_id: 10 }]); await settle()
  expect(stateLabel()).toBe('Live')
  button('Copy link to this position').click(); await settle()
  expect(new URL(navigator.clipboard.writeText.mock.calls.at(-1)[0]).searchParams.get('match')).toBe('10')
})

it('keeps an explicit match on resume, including history navigation to the same match after a latest-feed pause', async () => {
  button('Pause following').click(); await settle()
  history.replaceState(null, '', '/?view=showcase&match=9&ply=2')
  window.dispatchEvent(new PopStateEvent('popstate')); await settle()
  button('Resume following').click(); await settle()
  expect(get(navigation)).toMatchObject({ matchId: 9, ply: null })
  showcaseGame.set({ ...match(), id: 10 }); showcaseMoves.set([{ ...move(1), game_id: 10 }]); await settle()
  expect(stateLabel()).toBe('Replay · ply 3')
})

it('pauses a populated live match without downloading its archive', async () => {
  button('Pause following').click(); await settle()
  expect(fetch).not.toHaveBeenCalled()
})

it('resumes the latest feed after the match changes while paused', async () => {
  button('Pause following').click(); await settle()
  showcaseGame.set({ ...match(), id: 10 }); showcaseMoves.set([{ ...move(1), game_id: 10 }]); await settle()
  expect(stateLabel()).toBe('Replay · ply 3')
  button('Resume following').click(); await settle()
  expect(get(navigation)).toMatchObject({ matchId: null, ply: null })
  expect(stateLabel()).toBe('Live')
  expect(document.querySelector('input[type="range"]').value).toBe('0')
})

const roster = ['Jun', 'Kei', 'Sora', 'Rei'].map((display_name, i) => ({
  id: i + 1, display_name, elo_rating: 1400 - i, status: 'active',
}))
const tournament = (...statuses) => ({
  id: 7,
  games: statuses.map((status, i) => {
    const black = roster[i], white = roster[(i + 1) % 3]
    return {
      queue_id: 41 + i, status, game_id: ['pending', 'cancelled', 'failed'].includes(status) ? null : 8 + i,
      entry_id_1: String(black.id), entry_id_2: String(white.id), name_black: black.display_name, name_white: white.display_name,
    }
  }),
})
const tournamentPanel = () => document.querySelector('#showcase-tournament')
const tournamentToggle = () => [...document.querySelectorAll('button')].find(node => node.textContent.startsWith('Tournament'))
const pick = (field, value) => {
  field.value = value
  field.dispatchEvent(new Event('change', { bubbles: true }))
}
const standings = () => [...tournamentPanel().querySelectorAll('.standings tbody tr')].map(row =>
  [...row.cells].map(cell => cell.textContent.trim()))

it('keeps tournament setup separate from a normal match and requires three free pending slots', async () => {
  leagueEntries.set(roster)
  showcaseGame.set(null)
  await settle()
  expect(document.querySelector('[aria-label="Match setup"]')).not.toBeNull()
  expect(tournamentPanel()).toBeNull()
  tournamentToggle().click(); await settle()
  expect(document.querySelector('[aria-label="Match setup"]')).toBeNull()
  expect(tournamentPanel().textContent).toContain('Unrated')
  const [a, b, c, speed] = tournamentPanel().querySelectorAll('select')
  const submit = button('Queue tournament')
  expect(submit.disabled).toBe(true)
  pick(a, '3'); pick(b, '1'); pick(c, '1'); await settle()
  expect(submit.disabled).toBe(true)
  expect(tournamentPanel().textContent).toContain('must be different')
  pick(c, '2'); pick(speed, 'fast')
  const busy = [{ id: 41, status: 'running' }, ...[42, 43, 44].map(id => ({ id, status: 'pending' }))]
  showcaseQueue.set(busy); await settle()
  expect(submit.disabled).toBe(true)
  expect(tournamentPanel().textContent).toContain('3 open queue slots')
  showcaseQueue.set(busy.slice(0, 3)); await settle()
  expect(submit.disabled).toBe(false)
  submit.click(); await settle()
  expect(sendShowcaseCommand).toHaveBeenCalledWith({ type: 'request_showcase_tournament', entry_ids: ['3', '1', '2'], speed: 'fast' })
  expect(get(showcaseSpeed)).toBe('fast')
  showcaseCommandPending.set({ type: 'request_showcase_tournament', request_id: '42' })
  await settle()
  expect(submit.disabled).toBe(true)
  showcaseCommandPending.set(null)
  showcaseCommandFeedback.set({ kind: 'error', message: 'Tournament already active' }); await settle()
  expect(document.querySelector('[role="alert"]').textContent).toContain('Tournament already active')
  expect([a.value, b.value, c.value]).toEqual(['3', '1', '2'])
  button('+ New match').click(); await settle()
  expect(tournamentPanel()).toBeNull()
  expect(document.querySelector('[aria-label="Match setup"]')).not.toBeNull()
})

it('keeps picks through rank changes, blocks them during reconnect, and discards retired or reused IDs', async () => {
  leagueEntries.set(roster)
  tournamentToggle().click(); await settle()
  const [a, b, c] = tournamentPanel().querySelectorAll('select')
  pick(a, '1'); pick(b, '2'); pick(c, '3'); await settle()
  const submit = button('Queue tournament')
  leagueEntries.set(roster.map(player => ({ ...player, elo_rating: player.id * 100 }))); await settle()
  expect([a.value, b.value, c.value]).toEqual(['1', '2', '3'])
  expect(submit.disabled).toBe(false)
  showcaseReconnecting.set(true); await settle()
  expect(submit.disabled).toBe(true)
  leagueEntries.set([{ ...roster[0], display_name: 'New player' }, ...roster.slice(1)])
  showcaseReconnecting.set(false); await settle()
  expect(a.value).toBe('')
  expect(submit.disabled).toBe(true)
  expect(tournamentPanel().textContent).toContain('no longer available')
  pick(a, '4'); await settle()
  expect(submit.disabled).toBe(false)
  leagueEntries.set(roster.slice(0, 3)); await settle()
  expect(a.value).toBe('')
  expect(submit.disabled).toBe(true)
  leagueEntries.set(roster.slice(0, 2)); await settle()
  expect(tournamentPanel().textContent).toContain('At least 3 active')
})

it('links to actual game IDs for live fixtures and replays, not their queue IDs', async () => {
  showcaseTournament.set(tournament('black_win', 'running', 'pending')); await settle()
  tournamentToggle().click(); await settle()
  const live = tournamentPanel().querySelector('a[aria-label="Watch live: Kei vs Sora"]')
  expect(new URL(live.href).searchParams.get('match')).toBe('9')
  live.click(); await settle()
  expect(get(navigation)).toMatchObject({ matchId: 9, ply: null })
  expect(stateLabel()).toBe('Live')
  expect(fetch).not.toHaveBeenCalled()
  showcaseTournament.set(tournament('black_win', 'draw', 'black_win')); await settle()
  tournamentToggle().click(); await settle()
  expect(standings()).toEqual([
    ['Sora', '1', '1', '0', '1.5'],
    ['Jun', '1', '0', '1', '1'],
    ['Kei', '0', '1', '1', '0.5'],
  ])
  expect(tournamentPanel().textContent).toContain('Winner: Sora')
  tournamentPanel().querySelector('a[aria-label="Replay: Jun vs Kei"]').click(); await settle()
  expect(get(navigation)).toMatchObject({ matchId: 8, ply: null })
  expect(stateLabel()).toBe('Replay · ply 3')
})

it('updates the scoreboard from a live game to tied winners, with a way to return from new setup', async () => {
  showcaseTournament.set(tournament('black_win', 'white_win', 'running')); await settle()
  tournamentToggle().click(); await settle()
  expect(tournamentPanel().textContent).not.toContain('winners')
  expect(button('+ New tournament')).toBeUndefined()
  showcaseTournament.set(tournament('black_win', 'white_win', 'draw')); await settle()
  expect(tournamentPanel().textContent).toContain('Joint winners: Jun, Sora')
  expect(standings().map(row => row.at(-1))).toEqual(['1.5', '1.5', '0'])
  button('+ New tournament').click(); await settle()
  expect(button('Queue tournament')).toBeDefined()
  button('Back to results').click(); await settle()
  expect(tournamentPanel().textContent).toContain('Joint winners: Jun, Sora')
})

it.each(['cancelled', 'abandoned', 'failed'])('does not crown a winner after a %s fixture', async status => {
  showcaseTournament.set(tournament('white_win', 'black_win', status)); await settle()
  tournamentToggle().click(); await settle()
  expect(tournamentPanel().textContent).toContain('Incomplete — no winner')
  expect(tournamentPanel().textContent).not.toContain('Winner: Kei')
  expect(standings()[0]).toEqual(['Kei', '2', '0', '0', '2'])
})

it('distinguishes queue and engine stalls from live play and recovers when moves resume', async () => {
  vi.useFakeTimers()
  try {
    showcaseTournament.set(tournament('draw', 'running', 'pending')); await settle()
    tournamentToggle().click(); await settle()
    vi.advanceTimersByTime(30000); await settle()
    expect(tournamentPanel().textContent).toContain('No progress')
    expect(tournamentPanel().querySelector('a[aria-label^="Watch live"]')).toBeNull()
    showcaseGame.set({ ...match(), total_ply: 4 }); await settle()
    expect(tournamentPanel().querySelector('a[aria-label^="Watch live"]')).not.toBeNull()
    sidecarAlive.set(false); await settle()
    expect(tournamentPanel().textContent).toContain('Stalled')
    expect(tournamentPanel().querySelector('a[aria-label^="Watch live"]')).toBeNull()
  } finally { vi.useRealTimers() }
})
