<script>
  import { onDestroy } from 'svelte'
  import { trainingState, trainingAlive } from '../stores/training.js'
  import { connectionState } from './ws.js'
  import { getIndicator } from './indicator.js'
  import { safeParse } from './safeParse.js'
  import { parseUTC, formatElapsed } from './timeFormat.js'
  import TabBar from './TabBar.svelte'

  $: state = $trainingState
  $: config = safeParse(state?.config_json, null)
  $: architecture = state?.model_arch || config?.model?.architecture
  $: algorithm = state?.algorithm_name || config?.training?.algorithm
  $: stats = state?.system_stats
  $: alive = $trainingAlive && $connectionState === 'connected'
  $: targetReached = !alive && state?.status === 'running' && state.total_epochs > 0 && state.current_epoch >= state.total_epochs
  $: indicator = getIndicator(alive, state?.status)
  $: startedAt = parseUTC(state?.started_at)
  $: heartbeatAt = parseUTC(state?.heartbeat_at)
  const count = value => value == null ? '—' : value.toLocaleString()
  let now = Date.now()
  const clock = setInterval(() => now = Date.now(), 1000)
  onDestroy(() => clearInterval(clock))
</script>

<header class="status-bar">
  <div class="identity">
    <img src="/favicon.svg" alt="" class="app-icon" />
    <div class="brand">
      <h1>Keisei</h1>
      <span class="connection">{$connectionState}</span>
    </div>
    <div class="progress">
      <span class="phase-badge" class:stale={!alive && !targetReached}>{!state ? 'Waiting for data' : targetReached ? 'Epoch target reached' : indicator.text}</span>
      <span class="epoch">Epoch {count(state?.current_epoch)}{#if state?.total_epochs}{' / '}{count(state.total_epochs)}{/if}</span>
    </div>
  </div>
  {#if state}
    <dl class="run-details" aria-label="Run details">
      <div><dt>Learner</dt><dd>{state.display_name || '—'}</dd></div>
      <div><dt>Architecture</dt><dd>{architecture === 'se_resnet' ? 'SE-ResNet' : architecture || '—'}</dd></div>
      {#if algorithm}<div><dt>Algorithm</dt><dd>{algorithm === 'katago_ppo' ? 'KataGo PPO' : algorithm}</dd></div>{/if}
      <div><dt>{alive ? 'Phase' : 'Last phase'}</dt><dd>{state.phase || state.status || '—'}</dd></div>
      <div><dt>Step</dt><dd>{count(state.current_step)}</dd></div>
      <div><dt>Games played</dt><dd>{count(state.episodes)}</dd></div>
      {#if config?.training?.num_games != null}<div><dt>Boards</dt><dd>{count(config.training.num_games)}</dd></div>{/if}
      {#if startedAt}<div><dt>Wall clock</dt><dd>{formatElapsed(now - startedAt)}</dd></div>{/if}
      {#if startedAt && heartbeatAt}<div><dt>Training clock</dt><dd>{formatElapsed(heartbeatAt - startedAt)}</dd></div>{/if}
      {#if stats?.cpu_percent != null}<div><dt>CPU</dt><dd>{stats.cpu_percent}%</dd></div>{/if}
      {#each stats?.gpus || [] as gpu, i}
        <div><dt>GPU {i}</dt><dd>{gpu.util_percent}% · {count(gpu.mem_used_mb)} MB</dd></div>
      {/each}
    </dl>
  {/if}
  <TabBar />
</header>
{#if $connectionState === 'connecting'}
  <div class="connecting-banner" role="status">
    Connecting to training server&hellip;
  </div>
{:else if $connectionState === 'reconnecting'}
  <div class="reconnect-banner" role="alert">
    Disconnected from server — reconnecting&hellip;
  </div>
{/if}

<style>
  .status-bar {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 8px 18px;
    padding: 8px 12px;
    background: var(--bg-secondary);
    border-bottom: 1px solid var(--border);
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
  .identity { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .brand, .progress { display: grid; gap: 2px; }
  .progress { margin-left: 6px; }
  .app-icon { width: 26px; height: 26px; }
  h1 { font: 600 17px Georgia, serif; }
  .phase-badge { color: var(--accent-teal); }
  .stale { color: var(--accent-gold); }
  .connection, dt { font-size: 11px; color: var(--text-muted); }
  .run-details {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 6px 12px;
    padding-inline: 18px;
    border-inline: 1px solid var(--border);
  }
  .run-details > div { min-width: 0; }
  dd { margin-top: 3px; font-weight: 600; overflow-wrap: anywhere; }
  .status-bar > :global(nav) { grid-column: 3; }
  @media (max-width: 1450px) {
    .status-bar { grid-template-columns: 1fr auto; }
    .status-bar > :global(nav) { grid-area: 1 / 2; }
    .run-details { grid-column: 1 / -1; padding: 7px 0 0; border: 0; border-top: 1px solid var(--border); }
  }
  .connecting-banner,.reconnect-banner { padding:6px 12px; font-size:13px; text-align:center; color:var(--accent-teal); background:var(--bg-secondary); border-bottom:1px solid currentColor; }
  .reconnect-banner { color:var(--danger); }
  @media (max-width: 700px) {
    .status-bar { grid-template-columns: minmax(0, 1fr); padding: 8px; }
    .status-bar > :global(nav) { grid-area: auto; }
    .progress { margin-left: auto; text-align: right; }
    .run-details { display: grid; grid-template-columns: repeat(auto-fit, minmax(100px, 1fr)); gap: 8px; }
  }
</style>
