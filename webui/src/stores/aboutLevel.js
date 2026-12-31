import { writable } from 'svelte/store'

export const ABOUT_LEVELS = [
  { id: 1, label: 'Meet the learner', short: 'Start', anchor: 'about-big-idea' },
  { id: 2, label: 'How it learns', short: 'Learn', anchor: 'about-self-play' },
  { id: 3, label: 'Inside the brain', short: 'Model', anchor: 'about-architecture' },
  { id: 4, label: 'The league', short: 'League', anchor: 'about-league' },
  { id: 5, label: 'Research', short: 'Research', anchor: 'about-ppo' },
]

const KEY = 'aboutLevel'

function loadInitial() {
  try {
    const saved = Number(localStorage.getItem(KEY))
    return ABOUT_LEVELS.some(level => level.id === saved) ? saved : 1
  } catch { return 1 }
}

export const aboutLevel = writable(loadInitial())

aboutLevel.subscribe((val) => {
  try { localStorage.setItem(KEY, String(val)) } catch { /* Reading doesn't require storage. */ }
})
