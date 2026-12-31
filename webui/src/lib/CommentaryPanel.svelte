<script>
  import { showcaseDisplayedMove, isScrubbing } from '../stores/showcase.js'
  import { notationStyle } from '../stores/notation.js'
  import { toJapanese } from './moveRows.js'
  import { safeParse } from './safeParse.js'
  import NotationToggle from './NotationToggle.svelte'
  import { validateEvaluation } from './showcaseEvaluation.js'

  export let displayedMove = undefined
  export let scrubbing = undefined
  $: move = displayedMove === undefined ? $showcaseDisplayedMove : displayedMove
  $: paused = scrubbing === undefined ? $isScrubbing : scrubbing
  $: candidates = safeParse(move?.top_candidates, [])
  $: topCandidates = Array.isArray(candidates) ? candidates.filter(c => isProbability(c?.probability)) : []
  $: chosen = topCandidates.find(c => Number.isInteger(c.action) && Number.isInteger(move.action_index)
    ? c.action === move.action_index
    : c.usi && (c.usi === move.move_usi || c.usi === move.usi_notation))
  // The heatmap includes the sampled move even when it wasn't in the top three.
  $: sampled = move?.move_usi ? safeParse(move.move_heatmap_json, null)?.[move.move_usi] : null
  $: probability = isProbability(sampled) ? sampled : chosen?.probability
  $: evaluation = validateEvaluation(move)

  function isProbability(value) {
    return Number.isFinite(value) && value >= 0 && value <= 1
  }

  function formatMove(usi, style) {
    if (!usi || /^a\d+$/.test(usi)) return 'Notation unavailable'
    return style === 'japanese' ? toJapanese(usi) : usi
  }

  $: lastMoveText = formatMove(($notationStyle === 'usi' && move?.move_usi) || move?.usi_notation || move?.move_usi, $notationStyle)
</script>

<div class="commentary" class:scrubbing={paused}>
  <h3 class="section-label">
    <span class="title">Commentary</span>
    {#if paused}<span class="scrub-tag" title="Showing analysis for the selected ply, not the live position">REPLAY</span>{/if}
    <span class="spacer"></span>
    <NotationToggle />
  </h3>
  <div class="eval-display">
    <span class="label">{evaluation.label}</span>
    {#if evaluation.available}
      <div class="eval-bar-container" aria-hidden="true">
        <div class="eval-bar-fill" style="width: {evaluation.blackScore * 100}%"></div>
      </div>
      <span class="eval-value">{(evaluation.blackScore * 100).toFixed(1)}%</span>
      <span class="estimate-note">Model estimate; draws receive half credit. Estimates alternate between the players’ models.</span>
    {:else}
      <span class="estimate-note">{evaluation.reason}</span>
    {/if}
  </div>
  {#if move}
    <div class="last-move">
      <span class="label">Last move</span>
      <span class="value">{lastMoveText}
        {#if probability != null}
          ({probability > 0 && probability < 0.001 ? '<0.1' : (probability * 100).toFixed(1)}%)
        {/if}
      </span>
    </div>
    <div class="candidates">
      <span class="label">Policy preferences before this move</span>
      {#each topCandidates as c, i}
        <div class="candidate" class:chosen={c === chosen}>
          <span class="rank">{i + 1}.</span>
          <span class="move-name">{formatMove(c.usi, $notationStyle)}</span>
          <span class="prob">{(c.probability * 100).toFixed(1)}%</span>
        </div>
      {/each}
    </div>
    {#if move.move_time_ms != null}
      <div class="inference-time">
        <span class="label">Inference</span>
        <span class="value">{move.move_time_ms}ms</span>
      </div>
    {/if}
  {:else}
    <div class="no-data">Waiting for moves...</div>
  {/if}
</div>

<style>
  .commentary { display: flex; flex-direction: column; gap: 10px; padding: 8px; }
  .section-label { font-size: 13px; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 1px; margin: 0; display: flex; align-items: center; gap: 8px; }
  .section-label .title { flex: 0 0 auto; }
  .section-label .spacer { flex: 1; }
  .scrub-tag { font-size: 10px; font-weight: 700; letter-spacing: 1px; padding: 1px 6px; border-radius: 3px; background: var(--badge-bg-gold); color: var(--accent-gold); }
  .label { font-size: 12px; color: var(--text-secondary); display: block; margin-bottom: 2px; }
  .value { font-size: 13px; color: var(--text-primary); }
  .eval-display { display: flex; flex-direction: column; gap: 4px; }
  .eval-bar-container { height: 8px; background: var(--bg-secondary, #333); border-radius: 4px; overflow: hidden; }
  .eval-bar-fill { height: 100%; background: var(--accent-teal); transition: width 0.3s ease; }
  @media (prefers-reduced-motion: reduce) {
    .eval-bar-fill { transition: none; }
  }
  .eval-value { font-size: 14px; font-weight: 600; color: var(--text-primary); }
  .estimate-note { font-size: 12px; color: var(--text-secondary); line-height: 1.4; }
  .candidates { display: flex; flex-direction: column; gap: 2px; }
  .candidate { display: flex; gap: 6px; font-size: 13px; padding: 2px 4px; border-radius: 3px; }
  .candidate.chosen { background: var(--tab-active-bg); }
  .rank { color: var(--text-muted); width: 1.5em; }
  .move-name { color: var(--text-primary); flex: 1; font-family: monospace; }
  .prob { color: var(--text-secondary); }
  .inference-time { font-size: 12px; color: var(--text-muted); }
  .no-data { font-size: 13px; color: var(--text-muted); font-style: italic; }
</style>
