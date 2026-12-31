// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { get } from 'svelte/store'
import { connect, disconnect, handleMessage, sendShowcaseCommand, showcaseCommandPending, showcaseCommandFeedback } from './ws.js'
import { showcaseQueue, showcaseTournament, showcaseReconnecting, queueDepth } from '../stores/showcase.js'

let socket
beforeEach(() => {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', class {
    static OPEN = 1
    constructor() { this.readyState = 1; this.send = vi.fn(); socket = this }
    close() {}
  })
  showcaseQueue.set([])
  showcaseTournament.set(null)
  connect()
})
afterEach(() => { disconnect(); vi.useRealTimers(); vi.unstubAllGlobals() })

it('does not send duplicate commands while awaiting confirmation', () => {
  expect(sendShowcaseCommand({ type: 'request_showcase_match' })).toBe(true)
  expect(sendShowcaseCommand({ type: 'request_showcase_match' })).toBe(false)
  expect(socket.send).toHaveBeenCalledTimes(1)
})

it('ignores an unrelated acknowledgement and releases the pending state on timeout', () => {
  sendShowcaseCommand({ type: 'request_showcase_match' })
  handleMessage({ type: 'showcase_match_queued', request_id: 'unrelated', queue_id: 123 })
  expect(get(showcaseCommandPending)).not.toBeNull()
  expect(get(showcaseQueue)).toEqual([])
  vi.advanceTimersByTime(10000)
  expect(get(showcaseCommandPending)).toBeNull()
  expect(get(showcaseCommandFeedback).message).toContain('Check the match queue')
})

it('shows loss of confirmation on disconnect and never retries the command', () => {
  sendShowcaseCommand({ type: 'request_showcase_match' })
  socket.onclose()
  expect(get(showcaseCommandPending)).toBeNull()
  expect(get(showcaseCommandFeedback).message).toContain('Connection lost before confirmation')
  expect(socket.send).toHaveBeenCalledTimes(1)
})

it('updates the queue from a correlated acknowledgement', () => {
  sendShowcaseCommand({ type: 'request_showcase_match', entry_id_1: '1', entry_id_2: '2', speed: 'slow' })
  const command = JSON.parse(socket.send.mock.calls[0][0])
  handleMessage({ ...command, type: 'showcase_match_queued', queue_id: 123 })
  expect(get(showcaseQueue)).toEqual([{ id: 123, entry_id_1: '1', entry_id_2: '2', speed: 'slow', status: 'pending' }])
  expect(get(showcaseCommandPending)).toBeNull()
})

it('adds the three color-balanced fixtures only on a matching tournament receipt', () => {
  sendShowcaseCommand({ type: 'request_showcase_tournament', entry_ids: [1, '2', '3'], speed: 'fast' })
  const { request_id } = JSON.parse(socket.send.mock.calls[0][0])
  const receipt = { type: 'showcase_tournament_queued', tournament_id: 12, queue_ids: [11, 15, 18] }
  handleMessage({ ...receipt, request_id: 'unrelated' })
  expect(get(showcaseCommandPending)?.request_id).toBe(request_id)
  expect(get(showcaseTournament)).toBeNull()
  handleMessage({ ...receipt, request_id })
  expect(get(showcaseCommandFeedback)).toMatchObject({ kind: 'success', message: expect.stringContaining('#12') })
  expect(get(showcaseCommandPending)).toBeNull()
  expect(get(showcaseTournament)).toMatchObject({
    id: 12,
    games: [
      { queue_id: 11, entry_id_1: '1', entry_id_2: '2', game_id: null, status: 'pending' },
      { queue_id: 15, entry_id_1: '2', entry_id_2: '3', game_id: null, status: 'pending' },
      { queue_id: 18, entry_id_1: '3', entry_id_2: '1', game_id: null, status: 'pending' },
    ],
  })
  expect(get(queueDepth)).toBe(3)
  expect(get(showcaseQueue).map(q => q.speed)).toEqual(['fast', 'fast', 'fast'])
})

it('does not rewind a live fixture if the queue status arrives before its receipt', () => {
  sendShowcaseCommand({ type: 'request_showcase_tournament', entry_ids: ['1', '2', '3'], speed: 'normal' })
  const { request_id } = JSON.parse(socket.send.mock.calls[0][0])
  const tournament = {
    id: 4,
    games: [
      { queue_id: 11, entry_id_1: '1', entry_id_2: '2', game_id: 9, status: 'running' },
      { queue_id: 12, entry_id_1: '2', entry_id_2: '3', game_id: null, status: 'pending' },
      { queue_id: 13, entry_id_1: '3', entry_id_2: '1', game_id: null, status: 'pending' },
    ],
  }
  const queue = tournament.games.map(game => ({ id: game.queue_id, status: game.status }))
  handleMessage({ type: 'showcase_status', tournament, queue, active_game_id: 9, sidecar_alive: true })
  handleMessage({ type: 'showcase_tournament_queued', request_id, tournament_id: 4, queue_ids: [11, 12, 13] })
  expect(get(showcaseTournament)).toEqual(tournament)
  expect(get(showcaseQueue)).toEqual(queue)
  expect(get(showcaseCommandPending)).toBeNull()
  handleMessage({ type: 'showcase_status', tournament: null, queue: [], sidecar_alive: false })
  expect(get(showcaseTournament)).toBeNull()
})

it('preserves rejected tournament feedback without adding speculative fixtures', () => {
  sendShowcaseCommand({ type: 'request_showcase_tournament', entry_ids: [1, 2, 3], speed: 'slow' })
  const { request_id } = JSON.parse(socket.send.mock.calls[0][0])
  handleMessage({ type: 'showcase_error', request_id, error: 'Queue is full' })
  expect(get(showcaseCommandFeedback)).toEqual({ kind: 'error', message: 'Queue is full' })
  expect(get(showcaseCommandPending)).toBeNull()
  expect(get(queueDepth)).toBe(0)
  expect(get(showcaseTournament)).toBeNull()
})

it('restores tournament results on init and clears stale data on reconnect to another run', () => {
  const tournament = {
    id: 19,
    games: [
      { queue_id: 61, entry_id_1: '1', entry_id_2: '2', game_id: 100, status: 'draw' },
      { queue_id: 62, entry_id_1: '2', entry_id_2: '3', game_id: 102, status: 'black_win' },
      { queue_id: 63, entry_id_1: '3', entry_id_2: '1', game_id: 104, status: 'white_win' },
    ],
  }
  handleMessage({ type: 'init', showcase: { tournament, sidecar_alive: true } })
  expect(get(showcaseTournament)).toEqual(tournament)
  socket.onclose()
  expect(get(showcaseReconnecting)).toBe(true)
  handleMessage({ type: 'init' })
  expect(get(showcaseReconnecting)).toBe(false)
  expect(get(showcaseTournament)).toBeNull()
})

it('reports offline commands without pretending they were sent', () => {
  disconnect()
  expect(sendShowcaseCommand({ type: 'request_showcase_match' })).toBe(false)
  expect(get(showcaseCommandFeedback).kind).toBe('error')
  expect(socket.send).not.toHaveBeenCalled()
})
