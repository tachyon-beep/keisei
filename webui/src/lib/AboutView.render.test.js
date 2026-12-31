// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { tick } from 'svelte'
import AboutView from './AboutView.svelte'
import { aboutLevel } from '../stores/aboutLevel.js'
import { trainingState } from '../stores/training.js'
import { metrics } from '../stores/metrics.js'
import { leagueTotals } from '../stores/league.js'
import { connectionState } from './ws.js'

vi.mock('svelte', async () => import('svelte/internal'))

let component
const summary = () => document.querySelector('.snapshot').textContent
const chapter = () => document.querySelector('article:not([hidden])')
const model = { architecture: 'se_resnet', params: { num_blocks: 7, channels: 96, policy_channels: 12 } }
const run = {
  display_name: 'Katsura', status: 'running', current_epoch: 0, total_epochs: 45,
  heartbeat_at: new Date().toISOString(), config_json: JSON.stringify({ model, training: { num_games: 24 } }),
}

beforeEach(() => {
  history.replaceState(null, '', '/?view=about')
  aboutLevel.set(1)
  connectionState.set('connected')
  trainingState.set(null)
  leagueTotals.set(null)
  metrics.set([])
  component = new AboutView({ target: document.body })
})

afterEach(() => {
  component.$destroy()
  trainingState.set(null)
  metrics.set([])
  leagueTotals.set(null)
  aboutLevel.set(1)
  connectionState.set('connecting')
  history.replaceState(null, '', '/')
  vi.restoreAllMocks()
})

it('updates the report on connection, keeps real zeros and stops claiming a live run on disconnect', async () => {
  expect(summary()).toContain('Waiting for run data')
  trainingState.set(run)
  leagueTotals.set({ games: 0 })
  await tick()
  expect(document.querySelector('h1').textContent).toContain('Katsura')
  expect(summary()).toContain('Training live')
  expect(summary()).toContain('Epoch 0 / 45')
  expect([...document.querySelectorAll('.snapshot dd')].map(node => node.textContent)).toEqual([
    'Epoch 0 / 45', '24', 'SE-ResNet 7 × 96', '0',
  ])
  connectionState.set('reconnecting')
  await tick()
  expect(summary()).toContain('Last report')
  expect(summary()).not.toContain('Training live')
  trainingState.set({ ...run, status: 'completed', config_json: '{' })
  await tick()
  expect(summary()).toContain('Training complete')
  expect(summary()).not.toContain('7 × 96')
})

it('keeps the selected head while a different model arrives without borrowing old dimensions', async () => {
  trainingState.set(run)
  document.querySelector('[aria-label="Inside the brain"]').click()
  await tick()
  expect(chapter().textContent).toContain('7 blocks × 96 channels')
  document.querySelector('#about-heads').click()
  await tick()
  const selected = () => chapter().querySelector('#stage-detail section:not([hidden])').textContent
  expect(selected()).toContain('Hidden channels: 12.')
  trainingState.set({ ...run, config_json: { model: { ...model, params: { policy_channels: 28 } } } })
  await tick()
  expect(selected()).toContain('Hidden channels: 28.')
  trainingState.set({ ...run, config_json: { model: { architecture: 'mlp', params: { policy_channels: 28 } } } })
  await tick()
  expect(chapter().textContent).toContain('SE-ResNet example')
  expect(selected()).not.toContain('Hidden channels')
})

it('separates zero calibration error from missing measurements and legacy combined loss', async () => {
  aboutLevel.set(5)
  trainingState.set(run)
  metrics.set([{ epoch: 3, value_accuracy: 0.5, value_ece: 0, value_loss: 0.8 }])
  await tick()
  const reading = name => [...chapter().querySelectorAll('tr')]
    .find(row => row.querySelector('th').textContent === name).querySelector('td').textContent
  expect(reading('Calibration error')).toBe('0.0%')
  expect(reading('Outcome loss')).toBe('0.8')
  expect(reading('Approximate KL')).toBe('—')
  metrics.set([{ epoch: 4, value_loss: 2.17 }])
  await tick()
  expect(reading('Outcome loss')).toBe('—')
  expect(reading('Calibration error')).toBe('—')
})

it('opens a shared chapter instead of the saved chapter and focuses the requested section', async () => {
  component.$destroy()
  history.replaceState(null, '', '/?view=about#about-limitations')
  aboutLevel.set(2)
  // jsdom has no layout engine.
  const original = HTMLElement.prototype.scrollIntoView
  HTMLElement.prototype.scrollIntoView = vi.fn()
  try {
    component = new AboutView({ target: document.body })
    await tick(); await tick()
    expect(chapter().contains(document.getElementById('about-limitations'))).toBe(true)
    expect(document.activeElement.id).toBe('about-limitations')
  } finally {
    if (original) HTMLElement.prototype.scrollIntoView = original
    else delete HTMLElement.prototype.scrollIntoView
  }
})
