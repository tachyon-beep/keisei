<script>
  import { onDestroy, afterUpdate, onMount } from 'svelte'
  import { getRoleInfo } from './roleIcons.js'

  /** @type {'learner' | 'opponent'} */
  export let role = 'learner'
  /** @type {string | null} Tier role: frontier_static, recent_fixed, dynamic, historical */
  export let tierRole = null
  /** @type {string} */
  export let name = ''
  /** @type {number | null} */
  export let elo = null
  /** @type {string} */
  export let detail = ''
  /** @type {Array<[string, string]>} Hard metrics / structured stats */
  export let stats = []
  /** @type {Array<[string, string]>} Whimsical flavour facts shown below stats */
  export let facts = []
  /** @type {object | null} Style profile from StyleProfiler */
  export let styleProfile = null

  $: icon = role === 'learner' ? '☗' : '☖'
  $: roleLabel = role === 'learner' ? 'Learner' : 'Opponent'
  $: colorClass = role === 'learner' ? 'learner' : 'opponent'
  $: tierInfo = tierRole ? getRoleInfo(tierRole) : null

  // Style profile data
  $: hasStyle = styleProfile && styleProfile.profile_status !== 'insufficient'
  $: primaryStyle = hasStyle ? styleProfile.primary_style : null
  $: secondaryTraits = hasStyle ? (styleProfile.secondary_traits || []) : []
  $: commentary = hasStyle ? (styleProfile.commentary || []) : []
  $: profileStatus = styleProfile ? styleProfile.profile_status : null

  // Rotating commentary — uses afterUpdate instead of reactive side-effect
  // block for Svelte 5 compatibility.
  let commentaryIdx = 0
  $: currentCommentary = commentary.length > 0 ? commentary[commentaryIdx % commentary.length] : null

  let rotationInterval = null
  let prevCommentaryLen = 0
  let commentaryPaused = false

  // Live prefers-reduced-motion tracking — flips on/off if the user toggles
  // the OS-level preference after the page loads.
  let prefersReducedMotion = false
  let mediaQuery = null

  function handleMotionChange(e) {
    prefersReducedMotion = e.matches
    if (prefersReducedMotion) {
      stopRotation()
    } else {
      startRotation()
    }
  }

  function startRotation() {
    if (rotationInterval || prefersReducedMotion) return
    if (commentary.length > 1) {
      rotationInterval = setInterval(() => {
        if (!commentaryPaused) {
          commentaryIdx = (commentaryIdx + 1) % commentary.length
        }
      }, 20000)
    }
  }

  function stopRotation() {
    if (rotationInterval) clearInterval(rotationInterval)
    rotationInterval = null
  }

  onMount(() => {
    if (typeof window !== 'undefined' && window.matchMedia) {
      mediaQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
      prefersReducedMotion = mediaQuery.matches
      mediaQuery.addEventListener('change', handleMotionChange)
    }
  })

  afterUpdate(() => {
    if (commentary.length !== prevCommentaryLen) {
      prevCommentaryLen = commentary.length
      stopRotation()
      startRotation()
    }
  })
  onDestroy(() => {
    stopRotation()
    if (mediaQuery) mediaQuery.removeEventListener('change', handleMotionChange)
  })
</script>

<div
  class="player-card {colorClass}"
  aria-label="{roleLabel}: {name}{elo != null ? ', Elo ' + Math.round(elo) : ''}"
>
  <div class="header">
    <span class="role">{icon} {roleLabel}</span>
    {#if elo != null}
      <span class="elo-badge">{Math.round(elo)}</span>
    {/if}
  </div>
  {#if tierInfo}
    <span class="tier-badge {tierInfo.cssClass}" title={tierInfo.tooltip}>{tierInfo.icon} {tierInfo.label}</span>
  {/if}
  <div class="name">{name || '—'}</div>
  <details class="player-details"><summary>Player details</summary>
  {#if primaryStyle}
    <div class="style-label">{primaryStyle}</div>
  {/if}
  {#if secondaryTraits.length > 0}
    <div class="traits">
      {#each secondaryTraits as trait}
        <span class="trait-badge">{trait}</span>
      {/each}
    </div>
  {/if}
  {#if detail}
    <div class="detail">{detail}</div>
  {/if}
  {#if currentCommentary}
    <div
      class="commentary-row"
      role="group"
      aria-label="Style commentary carousel"
      on:mouseenter={() => commentaryPaused = true}
      on:mouseleave={() => commentaryPaused = false}
      on:focusin={() => commentaryPaused = true}
      on:focusout={() => commentaryPaused = false}
    >
      {#if commentary.length > 1}
        <button class="commentary-nav" on:click={() => { commentaryIdx = (commentaryIdx - 1 + commentary.length) % commentary.length }} aria-label="Previous commentary">‹</button>
      {/if}
      <div class="commentary" title="{currentCommentary.confidence} confidence">
        {currentCommentary.text}
      </div>
      {#if commentary.length > 1}
        <button class="commentary-nav" on:click={() => { commentaryIdx = (commentaryIdx + 1) % commentary.length }} aria-label="Next commentary">›</button>
      {/if}
    </div>
  {/if}
  {#if profileStatus === 'provisional'}
    <div class="profile-status">provisional profile</div>
  {/if}
  {#if stats.length > 0}
    <div class="facts">
      {#each stats as [label, value]}
        <div class="fact-row">
          <span class="fact-label">{label}</span>
          <span class="fact-value">{value}</span>
        </div>
      {/each}
    </div>
  {/if}
  {#if facts.length > 0}
    <div class="facts facts-flavour" aria-label="Flavour facts">
      <div class="facts-heading">Flavour</div>
      {#each facts as [label, value]}
        <div class="fact-row">
          <span class="fact-label">{label}</span>
          <span class="fact-value">{value}</span>
        </div>
      {/each}
    </div>
  {/if}
  </details>
</div>

<style>
  summary { min-height:44px; padding:12px 0; cursor:pointer; font-size:12px; color:var(--text-secondary); }
  .fact-row { gap:8px; overflow-wrap:anywhere; }
  .player-details { width:100%; }
  .player-card {
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px;
    min-width: 0;
    background: var(--bg-secondary);
    flex: 1;
    display: flex;
    flex-direction: column;
  }

  .header {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    justify-content: space-between;
    align-items: center;
  }

  .role {
    font-weight: 700;
    font-size: 16px;
  }

  .player-card.learner .role { color: var(--player-learner); }
  .player-card.opponent .role { color: var(--player-opponent); }

  .elo-badge {
    padding: 4px 12px;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 700;
    font-family: monospace;
  }

  .player-card.learner .elo-badge {
    background: var(--elo-bg-learner);
    color: var(--player-learner);
  }

  .player-card.opponent .elo-badge {
    background: var(--elo-bg-opponent);
    color: var(--player-opponent);
  }

  .tier-badge {
    display: inline-block;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.3px;
    padding: 2px 8px;
    border-radius: 3px;
    margin-top: 6px;
  }
  .tier-badge.role-frontier { color: var(--accent-frontier); background: rgba(123, 143, 168, 0.12); }
  .tier-badge.role-recent { color: var(--accent-gold); background: var(--badge-bg-gold); }
  .tier-badge.role-dynamic { color: var(--accent-teal); background: var(--badge-bg-teal); }
  .tier-badge.role-historical { color: var(--accent-historical); background: rgba(155, 126, 200, 0.12); }
  .tier-badge.role-unknown { color: var(--text-muted); background: rgba(128, 128, 128, 0.12); }

  .name {
    font-size: 14px;
    color: var(--text-primary);
    overflow-wrap:anywhere;
    margin-top:4px;
  }

  .style-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--accent-teal);
    margin-top: 4px;
  }

  .traits {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 4px;
  }

  .trait-badge {
    font-size: 12px;
    padding: 1px 6px;
    border-radius: 3px;
    color: var(--text-secondary);
    background: rgba(128, 128, 128, 0.12);
    white-space: nowrap;
  }

  .commentary-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-top: 6px;
  }

  .commentary {
    font-size: 12px;
    font-style: italic;
    color: var(--text-muted);
    min-height: 1.4em;
    flex: 1;
    transition: opacity 0.3s ease;
  }

  .commentary-nav {
    background: none;
    border: 1px solid var(--border);
    border-radius: 3px;
    color: var(--text-muted);
    cursor: pointer;
    font-size: 16px;
    min-width: 44px;
    min-height: 44px;
    padding: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
  }

  .commentary-nav:hover {
    color: var(--text-primary);
    border-color: var(--text-secondary);
  }

  .commentary-nav:focus-visible {
    outline: 2px solid var(--focus-ring);
    outline-offset: 2px;
  }

  .profile-status {
    font-size: 12px;
    color: var(--text-muted);
    margin-top: 2px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  .detail {
    font-size: 13px;
    color: var(--text-muted);
    margin-top: 4px;
  }

  .facts {
    margin-top: 10px;
    border-top: 1px solid var(--border);
    padding-top: 8px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1;
    justify-content: space-evenly;
  }

  .facts-flavour {
    flex: 0 0 auto;
    border-top-style: dashed;
  }

  .facts-heading {
    font-size: 11px;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 2px;
  }

  .fact-row {
    display: flex;
    justify-content: space-between;
    font-size: 14px;
  }

  .fact-label {
    color: var(--text-muted);
  }

  .fact-value {
    color: var(--text-secondary);
    text-align: right;
  }
</style>
