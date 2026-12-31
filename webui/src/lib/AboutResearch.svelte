<script>
  export let metrics
  export let settings

  const diagnostics = [
    ['approx_kl', 'Approximate KL', 'How far move probabilities shifted from the policy that collected the batch.'],
    ['clip_fraction', 'Clip fraction', 'Share of probability ratios outside the clipping interval.', true],
    ['entropy_coeff', 'Entropy weight', 'Current incentive to keep exploring legal alternatives.'],
    ['value_loss', 'Outcome loss', 'Cross-entropy against completed games. Lower means more probability on the observed outcomes.'],
    ['value_accuracy', 'Outcome accuracy', 'How often the most likely outcome was correct.', true],
    ['value_ece', 'Calibration error', 'Average gap between confidence and accuracy, weighted by the number of predictions in each bin.', true],
    ['value_label_coverage', 'Label coverage', 'Share of resolved positions with a game result. Cutoffs count against coverage; ongoing games are pending.', true],
    ['explained_variance', 'Explained variance', 'How much variation in estimated returns the value prediction explains. Negative values are possible.'],
  ]

  function format(value, percent) {
    if (value == null) return '—'
    return percent ? `${(value * 100).toFixed(1)}%` : value.toLocaleString(undefined, { maximumSignificantDigits: 4 })
  }
</script>

<p>Keisei uses a Rust rules engine and a Python trainer. Its three-head player borrows global pooling from <a href="https://arxiv.org/abs/1902.10565">KataGo</a>. Instead of using tree search to choose a training target, it learns a move policy directly from play using <a href="https://arxiv.org/abs/1707.06347">proximal policy optimisation (PPO)</a>.</p>

<h3 id="about-knobs" tabindex="-1">Reading the training signals</h3>
<p>These measurements describe training positions, not a held-out strength test. A dash means the trainer did not report a value.</p>
<table>
  <caption>{metrics?.epoch != null ? `Epoch ${metrics.epoch.toLocaleString()} · training metrics` : metrics ? 'Last reported training metrics' : 'Waiting for training metrics'}</caption>
  <tbody>
    {#each diagnostics as [key, label, explanation, percent]}
      <tr>
        <th scope="row">{label}</th>
        <td>{format(key === 'value_loss' && metrics?.value_accuracy == null ? null : metrics?.[key], percent)}</td>
        <td>{explanation}</td>
      </tr>
    {/each}
  </tbody>
</table>

<h3>What the trainer minimises</h3>
<p>For a sampled legal move, <var>r</var> is its probability under the updated policy divided by its probability during play. The advantage <var>A</var> estimates how much better that decision was than expected. Clipping limits the incentive to change the probability too far in one update.</p>
<div class="math">
  <p>Policy loss = −mean[min(rA, clip(r, 1 − ε, 1 + ε) A)]</p>
  <p>Total loss = λ<sub>policy</sub> · policy loss + λ<sub>value</sub> · outcome loss + λ<sub>score</sub> · material loss − λ<sub>entropy</sub> · entropy</p>
</div>
<p>The outcome head learns from win, draw and loss labels in the mover’s perspective. The material loss is the mean squared error against a normalised material balance. Entropy is computed over legal moves only.</p>
<h3>How much credit goes to earlier moves?</h3>
<p>Generalised advantage estimation (GAE) combines prediction errors over successive decisions. Its baseline mixes the win–loss probability difference with the <em>already normalised</em> score prediction <var>s</var>.</p>
<p class="math">V = (1 − α) · [P(win) − P(loss)] + α · clip(s, −1, 1)</p>
<p>At a true game end the result is final. At the ply limit, the trainer estimates the remaining return from the last position, not the reset board. Neither case lets the next game’s rewards leak backwards.</p>

{#if settings?.learning_rate != null}
  <p>Reported starting learning rate: <strong>{settings.learning_rate}</strong>.</p>
{/if}
<details>
  <summary>Worked example · league recipe</summary>
  <p>These are reference settings from <a href="https://github.com/tachyon-beep/keisei/blob/main/keisei-league.toml">keisei-league.toml</a>, not measurements of this run.</p>
  <ul>
    <li>Adam starts at 0.0001. Four passes use batches of 1,024 positions, with a clipping range of 0.8 to 1.2.</li>
    <li>GAE uses discount γ = 0.99 and trace factor λ = 0.95. Divide the material target by 76 once; the score head then contributes 10% of the blended value.</li>
    <li>Policy, outcome and material losses have weights of 1, 1.5 and 0.1. After any warm-up, the entropy weight falls linearly from 0.05 to 0.01 over 200 epochs and stays there.</li>
  </ul>
</details>

<h3 id="about-framing" tabindex="-1">How to test a strength claim</h3>
<p>Freeze two checkpoints before comparing them. Use the same rules, move limit and sampling conditions. Give each player equal games as Black and White. Report the game count, outcomes, cutoffs and uncertainty alongside the score.</p>
<p>The standalone evaluator awards one point for a win, half for a draw or cutoff, and zero for a loss. It reports cutoffs separately. Its confidence interval describes this matchup, not how much results would vary across independent training runs.</p>

<h3 id="about-limitations" tabindex="-1">What remains uncertain</h3>
<ul>
  <li><strong>Position history.</strong> Repetition planes count previous visits to the current position. They do not capture the full sequence of checks. The rules engine uses that history to distinguish a repetition draw from perpetual check.</li>
  <li><strong>Opponent selection.</strong> A changing pool can move ratings even if playing strength is unchanged. Include opponents outside the practice pool and repeat comparisons across seeds before generalising.</li>
  <li><strong>Cause and effect.</strong> Better predictions do not prove better play. To isolate the contribution of a score head or a network block, compare runs with and without it under the same compute budget.</li>
</ul>

<style>
  a { color: var(--accent-teal); text-underline-offset: 3px; }
  table { width: 100%; font-size: 14px; line-height: 1.45; text-align: left; border-collapse: collapse; }
  caption { text-align: left; color: var(--accent-ink); padding-block: 8px; font-weight: 600; }
  th, td { padding: 12px 10px 12px 0; border-top: 1px solid var(--border); vertical-align: top; }
  th { width: 25%; font-weight: 600; }
  td:first-of-type { width: 16%; color: var(--accent-teal); font-variant-numeric: tabular-nums; }
  td:last-child { color: var(--text-secondary); }
  .math, details { margin-block: 16px; background: var(--bg-secondary); padding: 16px 20px; border-radius: 4px; }
  .math { font: 17px/1.65 var(--serif); border-left: 2px solid var(--accent-teal); }
  .math p:last-child { margin-bottom: 0; }
  details { padding-block: 0; }
  summary { min-height: 44px; padding-block: 12px; color: var(--accent-teal); cursor: pointer; font-weight: 600; }
  ul { padding-left: 22px; padding-bottom: 10px; }
  li + li { margin-top: 10px; }
  li::marker { color: var(--accent-gold); }
  @media (max-width: 640px) {
    table, caption, tbody { display: block; }
    tr { display: grid; grid-template-columns: 1fr auto; border-top: 1px solid var(--border); padding-block: 10px; gap: 6px; }
    th, td, td:first-of-type { width: auto; border: 0; padding: 0; }
    td:last-child { grid-column: 1 / -1; }
  }
</style>
