<script>
  export let architecture
  export let params

  let selected = 'tower'
  $: matches = architecture === 'se_resnet'
  $: sizes = matches ? params : {}
  $: stages = [
    { key: 'input', anchor: 'about-observation', label: 'Position', size: `${sizes.obs_channels ?? 50} × 9 × 9` },
    { key: 'tower', anchor: 'about-block', label: 'Residual tower', size: sizes.num_blocks && sizes.channels ? `${sizes.num_blocks} blocks × ${sizes.channels} channels` : 'Shared features' },
    { key: 'policy', anchor: 'about-heads', label: 'Policy', size: '11,259 actions' },
    { key: 'value', anchor: 'about-value', label: 'Outcome', size: 'Win / draw / loss' },
    { key: 'score', anchor: 'about-score', label: 'Material', size: 'One estimate' },
  ]
</script>

{#if matches}
  <p>The learner uses an <strong>SE-ResNet</strong>. It reads the board once, then uses what it found to answer three different questions. Select a stage to see what it does.</p>
{:else}
  <p><strong>SE-ResNet example.</strong> {architecture ? `The reported model is ${architecture}.` : 'No model has been reported yet.'} This diagram explains Keisei’s three-head network, not the dimensions of a live player.</p>
{/if}

<div class="map" role="group" aria-label="Explore the SE-ResNet stages">
  {#each stages as stage}
    <button id={stage.anchor} class:shared={stage.key === 'input' || stage.key === 'tower'}
      aria-pressed={selected === stage.key} aria-controls="stage-detail"
      on:focus={() => selected = stage.key} on:click={() => selected = stage.key}>
      <strong>{stage.label}</strong><span>{stage.size}</span>
    </button>
  {/each}
</div>

<div id="stage-detail" aria-live="polite" aria-atomic="true">
  <section hidden={selected !== 'input'}>
    <h3>What does the player see?</h3>
    <p>Keisei turns the board to face the player about to move. It stacks maps of the same 81 squares, one for each feature. A map is also called a plane.</p>
    <dl>
      <dt>0–27</dt><dd>Pieces on the board: 14 types per side, including promoted pieces.</dd>
      <dt>28–41</dt><dd>Pieces in hand: seven counts per side, each divided by its maximum.</dd>
      <dt>42–43</dt><dd>Player colour and fraction of the ply limit used.</dd>
      <dt>44–47</dt><dd>Prior appearances of this position: one, two, three or four-plus. All four planes are zero the first time.</dd>
      <dt>48–49</dt><dd>Whether the player is in check, then a reserved zero plane.</dd>
    </dl>
  </section>
  <section hidden={selected !== 'tower'}>
    <h3>Which patterns matter?</h3>
    <p>A channel is a map of a pattern the network has learned. Each block can add information to the maps it receives without erasing the originals. That shortcut is the <strong>residual</strong> connection.</p>
    <p>Two 3 × 3 filters look at nearby squares. Between them, a summary of the whole board shifts each channel. A squeeze-and-excitation (SE) gate then adjusts its scale and offset before the shortcut is added.</p>
    {#if sizes.global_pool_channels || sizes.se_reduction}
      <p class="dimensions">{#if sizes.global_pool_channels}Global pooling: {sizes.global_pool_channels} hidden units.{/if} {#if sizes.se_reduction}SE reduction: {sizes.se_reduction}×.{/if}</p>
    {/if}
  </section>
  <section hidden={selected !== 'policy'}>
    <h3>Which move should I try?</h3>
    <p>The policy gives a score to each of 139 action types per square: 128 direction, distance and promotion combinations, four knight jumps with or without promotion, and seven drops. Board moves use their starting square; drops use their destination.</p>
    <p>The Rust engine rules out illegal actions. A softmax turns the remaining scores into probabilities for sampling a move.</p>
    <p class="dimensions">{#if sizes.policy_channels}Hidden channels: {sizes.policy_channels}.{/if} Output: 9 × 9 × 139 logits per position.</p>
  </section>
  <section hidden={selected !== 'value'}>
    <h3>How might this game end?</h3>
    <p>The outcome head predicts win, draw and loss probabilities from the player’s perspective. Subtracting the loss probability from the win probability gives a value between −1 and +1.</p>
    <p>A certain draw and a 50–50 chance of winning or losing both give zero. The three probabilities preserve the difference. A 50% chance of winning and 50% chance of drawing instead gives <strong>+0.5</strong>.</p>
    <p class="dimensions">{#if sizes.value_fc_size}Hidden units: {sizes.value_fc_size}.{/if} Output: three logits per position.</p>
  </section>
  <section hidden={selected !== 'score'}>
    <h3>Who has more material?</h3>
    <p>The outcome and material heads share a summary of each channel’s mean, maximum and standard deviation across the board. The material head estimates the normalised difference in piece values.</p>
    <p>Being ahead in pieces is useful information, but a player with fewer pieces can still give checkmate. The network learns this estimate separately from the result.</p>
    <p class="dimensions">{#if sizes.score_fc_size}Hidden units: {sizes.score_fc_size}.{/if} Output: one normalised score per position.</p>
  </section>
</div>

<style>
  .map { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px 14px; margin: 24px 0 16px; }
  button { position: relative; min-height: 74px; border-radius: 6px; padding: 8px; background: var(--bg-secondary); color: var(--text-primary); border: 1px solid var(--border); font-size: 16px; cursor: pointer; }
  .shared { grid-column: 1 / -1; justify-self: center; width: min(100%, 290px); }
  button::before { content: ''; position: absolute; bottom: 100%; height: 13px; left: 50%; border-left: 1px solid var(--text-secondary); }
  button:first-child::before { display: none; }
  button:nth-child(2)::before { height: 25px; }
  button:nth-child(4)::before { height: 25px; }
  button:nth-child(4)::after { content: ''; position: absolute; bottom: calc(100% + 12px); left: calc(-50% - 17px); right: calc(-50% - 17px); border-top: 1px solid var(--text-secondary); }
  button:hover { border-color: var(--accent-teal); }
  button[aria-pressed=true] { color: var(--accent-teal); background: var(--badge-bg-teal); border-color: currentColor; }
  button span { display: block; font-size: 14px; margin-top: 4px; color: var(--text-secondary); }
  #stage-detail { background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 8px; padding: clamp(16px, 3vw, 26px); }
  #stage-detail h3 { margin: 0 0 10px; }
  #stage-detail p:last-child { margin-bottom: 0; }
  .dimensions { font-size: 14px; color: var(--accent-ink); }
  dl { display: grid; grid-template-columns: max-content 1fr; gap: 8px 16px; font-size: 15px; }
  dt { font-variant-numeric: tabular-nums; color: var(--accent-teal); }
  @media (max-width: 520px) {
    .map { display: flex; flex-direction: column; gap: 12px; }
    button, .shared { width: 100%; display: flex; align-items: center; text-align: left; justify-content: space-between; gap: 12px; padding: 10px 12px; min-height: 50px; font-size: 15px; }
    button span { margin: 0; text-align: right; }
    button:not(.shared) { width: calc(100% - 24px); margin-left: 24px; }
    button:nth-child(2)::before { height: 13px; }
    button:not(.shared)::before { bottom: 50%; left: -13px; width: 12px; height: calc(100% + 14px); border-bottom: 1px solid var(--text-secondary); }
    button:nth-child(3)::before { height: calc(50% + 13px); }
    button:nth-child(4)::after { display: none; }
  }
  @media print {
    .map { display: none; }
    section[hidden] { display: block; }
    section + section { margin-top: 18px; }
  }
</style>
