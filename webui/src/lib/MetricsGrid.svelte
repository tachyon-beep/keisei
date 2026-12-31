<script>
  import { metrics } from '../stores/metrics.js'
  import { theme } from '../stores/theme.js'
  import MetricsChart from './MetricsChart.svelte'
  import { extractColumns } from './metricsColumns.js'

  $: columns = extractColumns($metrics)

  let expandedIndex = 0

  // Resolve chart colors from CSS variables so they adapt to the active theme
  function chartColor(varName) {
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim()
  }

  // Re-read colors whenever the theme store changes
  let chartColors = {}
  $: if ($theme || $metrics) {
    chartColors = {
      gold: chartColor('--chart-gold'),
      ink: chartColor('--chart-ink'),
      cream: chartColor('--chart-cream'),
      teal: chartColor('--chart-teal'),
      moss: chartColor('--chart-moss'),
    }
  }

  $: charts = [
    { title: 'Training losses', xKey: 'steps', xLabel: 'Step', series: (c) => [
      { label: 'Policy', data: c.policyLoss, color: chartColors.gold },
      { label: 'Value', data: c.valueLoss, color: chartColors.ink, scale: 'y2' },
      { label: 'Material', data: c.scoreLoss, color: chartColors.teal, scale: 'y2', dash: [4, 4] },
    ], annotation: 'Right axis: W/D/L cross-entropy and material MSE. Older runs recorded only their weighted sum as Value.' },
    { title: 'Game outcomes', xKey: 'epochs', xLabel: 'Epoch', series: (c) => [
      { label: 'Black wins', data: c.blackWinRate, color: chartColors.cream },
      { label: 'White wins', data: c.whiteWinRate, color: chartColors.ink },
      { label: 'Draws', data: c.drawRate, color: chartColors.gold },
      { label: 'Ply limit', data: c.truncationRate, color: chartColors.teal, dash: [4, 4] },
    ], annotation: 'Fractions of ended games. Reaching the ply limit is not a draw. These are color outcomes, not model strength.' },
    { title: 'Critic diagnostics', xKey: 'epochs', xLabel: 'Epoch', series: (c) => [
      { label: 'Accuracy', data: c.valueAccuracy, color: chartColors.ink },
      { label: 'Calibration error', data: c.valueEce, color: chartColors.gold },
      { label: 'Label coverage', data: c.labelCoverage, color: chartColors.teal },
      { label: 'Explained variance', data: c.explainedVariance, color: chartColors.cream, scale: 'y2' },
    ], annotation: 'Training positions only. Coverage excludes ongoing games. Right axis: variance explained in estimated returns.' },
    { title: 'PPO update', xKey: 'epochs', xLabel: 'Epoch', series: (c) => [
      { label: 'Approx. KL', data: c.approxKl, color: chartColors.ink },
      { label: 'Clip fraction', data: c.clipFraction, color: chartColors.gold, scale: 'y2' },
    ], annotation: 'Policy change from rollout. Right axis: fraction of action probability ratios outside the clipping range.' },
    { title: 'Average game length', xKey: 'epochs', xLabel: 'Epoch', series: (c) => [
      { label: 'Plies', data: c.avgEpLen, color: chartColors.teal },
    ], annotation: 'Includes games stopped at the ply limit. Longer games alone do not indicate better play.' },
    { title: 'Policy entropy', xKey: 'steps', xLabel: 'Step', series: (c) => [
      { label: 'Entropy', data: c.entropy, color: chartColors.moss },
      { label: 'Bonus weight', data: c.entropyCoeff, color: chartColors.gold, scale: 'y2' },
    ], annotation: 'Lower entropy means a more concentrated move distribution. Right axis: scheduled exploration bonus weight.' },
  ]

  function handleClick(index) {
    expandedIndex = expandedIndex === index ? null : index
  }
</script>

<div class="metrics-grid">
  <h2 class="grid-header">
    Training Metrics {#if $metrics.length > 0}— Epoch {$metrics[$metrics.length - 1]?.epoch ?? '?'}{/if}
  </h2>

  {#if $metrics.length === 0}
    <div class="empty-state">
      <p>Metrics will appear once training begins.</p>
      <p class="empty-state-hint">Connect a training session to see live charts.</p>
    </div>
  {:else}
  <div class="layout">
    <div class="mini-column">
      {#each charts as chart, i}
        <button
          class="mini-chart-btn"
          class:active={expandedIndex === i}
          on:click={() => handleClick(i)}
          aria-expanded={expandedIndex === i}
          aria-label="{chart.title} — click to {expandedIndex === i ? 'collapse' : 'expand'}"
        >
          <MetricsChart
            title={chart.title}
            xData={columns[chart.xKey]}
            series={chart.series(columns)}
            height={140}
            compact={true}
            xLabel={chart.xLabel || null}
          />
        </button>
      {/each}
    </div>

    <div class="expanded-area">
      {#key expandedIndex}
        {#if expandedIndex != null}
          {@const chart = charts[expandedIndex]}
          <div class="expanded-chart">
            <button class="collapse-btn" on:click={() => expandedIndex = null} aria-label="Collapse chart">✕</button>
            <MetricsChart
              title={chart.title}
              xData={columns[chart.xKey]}
              series={chart.series(columns)}
              height={280}
              annotation={chart.annotation || null}
              compact={false}
              xLabel={chart.xLabel || null}
            />
          </div>
        {:else}
          <p class="expand-hint">Click a chart to expand</p>
        {/if}
      {/key}
    </div>
  </div>
  {/if}
</div>

<style>
  .metrics-grid {
    background: var(--bg-secondary);
    border-radius: 8px;
    padding: 12px;
  }

  h2.grid-header {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
  }

  .layout {
    display: flex;
    gap: 10px;
  }

  .mini-column {
    flex: 0 0 clamp(400px, 60%, 880px);
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    align-content: start;
  }

  .expanded-area {
    flex: 1 1 auto;
    min-width: 0;
  }

  .empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 300px;
    color: var(--text-muted);
    gap: 8px;
  }

  .empty-state-hint {
    font-size: 13px;
    color: var(--text-muted);
  }

  .expand-hint {
    color: var(--text-muted);
    font-size: 13px;
    text-align: center;
    padding-top: 40px;
  }

  .mini-chart-btn {
    background: none;
    color: inherit;
    font: inherit;
    padding: 0;
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow: hidden;
    transition: border-color 0.15s;
    text-align: left;
  }

  .mini-chart-btn:hover {
    border-color: var(--text-secondary);
  }

  .mini-chart-btn:focus-visible {
    outline: 2px solid var(--focus-ring);
    outline-offset: 2px;
  }

  .mini-chart-btn.active {
    border-color: var(--accent-teal);
  }

  .expanded-chart {
    position: relative;
  }

  .collapse-btn {
    position: absolute;
    top: 4px;
    right: 4px;
    z-index: 1;
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: 4px;
    color: var(--text-secondary);
    cursor: pointer;
    min-width: 44px;
    min-height: 44px;
    padding: 4px 8px;
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
  }

  .collapse-btn:hover {
    color: var(--text-primary);
    border-color: var(--text-secondary);
    background: var(--bg-card);
  }

  .collapse-btn:focus-visible {
    outline: 2px solid var(--focus-ring);
    outline-offset: 2px;
  }

  @media (max-width: 768px) {
    .layout {
      flex-direction: column;
    }

    .mini-column {
      flex: 0 0 auto;
      grid-template-columns: 1fr 1fr;
    }
  }

  @media (max-width: 480px) {
    .mini-column {
      grid-template-columns: 1fr;
    }
  }

  @media (prefers-reduced-motion: reduce) {
    .mini-chart-btn { transition: none; }
  }
</style>
