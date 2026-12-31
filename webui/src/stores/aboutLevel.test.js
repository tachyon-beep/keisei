// @vitest-environment jsdom
import { describe, it, expect, vi, beforeEach } from 'vitest'
import { get } from 'svelte/store'

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
})

describe('aboutLevel store', () => {
  it('starts with the introduction when nothing is stored', async () => {
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(1)
  })

  it('rehydrates a valid stored level', async () => {
    localStorage.setItem('aboutLevel', '4')
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(4)
  })

  it('rehydrates the new top level (5)', async () => {
    localStorage.setItem('aboutLevel', '5')
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(5)
  })

  it('falls back to default for out-of-range values', async () => {
    localStorage.setItem('aboutLevel', '99')
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(1)
  })

  it('falls back to default for the now-out-of-range value 6', async () => {
    localStorage.setItem('aboutLevel', '6')
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(1)
  })

  it('falls back to default for non-numeric values', async () => {
    localStorage.setItem('aboutLevel', 'banana')
    const { aboutLevel } = await import('./aboutLevel.js')
    expect(get(aboutLevel)).toBe(1)
  })

  it('persists set values to localStorage', async () => {
    const { aboutLevel } = await import('./aboutLevel.js')
    aboutLevel.set(3)
    expect(localStorage.getItem('aboutLevel')).toBe('3')
  })

  it('allows reading and changing chapters when storage is blocked', async () => {
    vi.stubGlobal('localStorage', {
      getItem() { throw new Error('Storage disabled') },
      setItem() { throw new Error('Storage disabled') },
    })
    try {
      const { aboutLevel } = await import('./aboutLevel.js')
      expect(get(aboutLevel)).toBe(1)
      aboutLevel.set(4)
      expect(get(aboutLevel)).toBe(4)
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
