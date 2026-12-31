<script>
  import { onMount, tick } from 'svelte'
  import { aboutLevel, ABOUT_LEVELS } from '../stores/aboutLevel.js'
  import { trainingState, trainingAlive } from '../stores/training.js'
  import { latestMetrics } from '../stores/metrics.js'
  import { leagueStats, leagueTotals, tournamentStats } from '../stores/league.js'
  import { navigation } from '../stores/navigation.js'
  import { connectionState } from './ws.js'
  import { safeParse } from './safeParse.js'
  import AboutPieces from './AboutPieces.svelte'
  import AboutNetwork from './AboutNetwork.svelte'
  import AboutResearch from './AboutResearch.svelte'

  const count = value => value == null ? '—' : value.toLocaleString()
  const repo = 'https://github.com/tachyon-beep/keisei'
  let reader
  let dropped = false

  $: state = $trainingState
  $: rawConfig = state?.config_json
  $: config = safeParse(rawConfig, null)
  $: model = config?.model
  $: params = model?.params ?? config?.model_params ?? {}
  $: architecture = model?.architecture || state?.model_arch
  $: name = state?.display_name || 'the learner'
  $: live = $connectionState === 'connected' && $trainingAlive && state?.status === 'running'
  $: status = !state ? 'Waiting for run data' : live ? 'Training live'
    : state.status === 'completed' ? 'Training complete' : state.status === 'paused' ? 'Training paused' : 'Last report'
  $: worker = $tournamentStats?.sidecar
  $: metrics = state ? $latestMetrics : null
  $: previous = ABOUT_LEVELS[$aboutLevel - 2]
  $: next = ABOUT_LEVELS[$aboutLevel]

  // An explicit chapter link takes precedence over the saved reading position.
  async function followFragment() {
    const target = document.getElementById(location.hash.slice(1))
    const chapter = target?.closest('[data-chapter]')
    if (!chapter || !reader.contains(chapter)) return
    $aboutLevel = Number(chapter.dataset.chapter)
    await tick()
    target.focus({ preventScroll: true })
    target.scrollIntoView({ block: 'start' })
  }
  onMount(followFragment)

  function selectChapter(id) {
    $aboutLevel = id
    const url = new URL(location.href)
    url.hash = ABOUT_LEVELS[id - 1].anchor
    history.replaceState(history.state, '', url)
    if (reader.getBoundingClientRect().top < 0) reader.scrollIntoView({ block: 'start' })
  }
</script>

<svelte:window on:hashchange={followFragment} />
<div id="about-main" class="guide" role="tabpanel" aria-labelledby="tab-about" tabindex="-1">
  <header class="intro">
    <div>
      <p class="eyebrow">About Keisei</p>
      <h1>Meet <em>{name}</em></h1>
      <p class="lead">Keisei teaches a computer to play <strong>shogi</strong>, Japanese chess. The player learns by trying moves, seeing how games end and taking on earlier versions of itself.</p>
    </div>
    <AboutPieces />
  </header>

  <dl class="snapshot" aria-label="Training summary">
    <div>
      <dt class:live><span class="dot"></span>{status}</dt>
      <dd>{#if state?.current_epoch != null}Epoch {count(state.current_epoch)}{#if state.total_epochs}{' '}<small>/ {count(state.total_epochs)}</small>{/if}{:else}—{/if}</dd>
    </div>
    <div><dt>Parallel boards</dt><dd>{count(config?.training?.num_games)}</dd></div>
    <div>
      <dt>Model</dt>
      <dd>{architecture === 'se_resnet' ? 'SE-ResNet' : architecture || '—'}{#if params.num_blocks && params.channels}{' '}<small>{params.num_blocks} × {params.channels}</small>{/if}</dd>
    </div>
    <div><dt>Rated league games</dt><dd>{count($leagueTotals?.games)}</dd></div>
  </dl>

  <div class="reader" bind:this={reader}>
    <fieldset class="chapters">
      <legend>Reading guide</legend>
      {#each ABOUT_LEVELS as chapter}
        <label class:current={$aboutLevel === chapter.id}>
          <input class="sr-only" type="radio" name="about-chapter" value={chapter.id}
            checked={$aboutLevel === chapter.id} aria-label={chapter.label}
            on:change={() => selectChapter(chapter.id)} />
          <span class="number">0{chapter.id}</span>
          <span class="full">{chapter.label}</span><span class="short">{chapter.short}</span>
        </label>
      {/each}
    </fieldset>

    <div class="pages">
      <article data-chapter="1" hidden={$aboutLevel !== 1} aria-labelledby="about-big-idea">
        <h2 id="about-big-idea" tabindex="-1">What am I watching?</h2>
        <p>Each board in <button class="link" on:click={() => navigation.selectView('training')}>Training</button> is a practice game. Pick one to follow the moves. When a game ends, the same board starts a new game.</p>
        <p>The learner plays both sides in self-play, or faces a saved player in league training. A saved copy is called a <strong>checkpoint</strong>. Beating the same checkpoints more often over many games is better evidence of progress than a single brilliant win.</p>

        <section class="example" aria-labelledby="drop-title">
          <div class="position" role="img" aria-label={dropped ? 'Board detail: a pawn directly below the opposing king gives check.' : 'Board detail: the square directly below the opposing king is empty.'}>
            <span class="king" lang="ja">玉</span>
            <span class="target" class:dropped>{dropped ? '歩' : ''}</span>
          </div>
          <div>
            <h3 id="drop-title">A second life for a pawn</h3>
            <p>In shogi, a piece you capture joins your hand. Instead of moving a piece, you can put one from your hand back on the board. That’s a <strong>drop</strong>.</p>
            <p class="outcome" aria-live="polite">{dropped ? 'Check! The pawn attacks one square straight ahead.' : 'Try dropping a pawn just below the king.'}</p>
            <button class="action" on:click={() => dropped = !dropped}>{dropped ? 'Reset example' : 'Drop the pawn'}</button>
          </div>
        </section>
        <p>Keisei is a research project. Its ratings compare players within this league, not against people or professional shogi engines.</p>
      </article>

      <article data-chapter="2" hidden={$aboutLevel !== 2} aria-labelledby="about-self-play">
        <h2 id="about-self-play" tabindex="-1">How does a game become a lesson?</h2>
        <p>Keisei can start with <strong>supervised learning</strong>: replay recorded games and practise predicting the move played, the outcome and the balance of pieces. That gives the player a starting point. In <strong>reinforcement learning</strong>, it learns from the consequences of its own choices.</p>
        <ol class="loop">
          <li><h3>Read the position</h3><p>The engine supplies the board, the pieces in hand and the legal moves. The network assigns each legal move a probability and estimates how the game will end.</p></li>
          <li><h3>Play and remember</h3><p>The player samples a legal move, so it can try alternatives. Against a checkpoint, the trainer saves the learner’s decision and waits for the opponent’s reply. The frozen opponent doesn’t learn from that game.</p></li>
          <li><h3>Compare the result with the prediction</h3><p>A win earns +1, a draw 0 and a loss −1. A move that worked out better than expected gets more support, even if it came long before the final move.</p></li>
          <li><h3>Update the player</h3><p>One training cycle, or <strong>epoch</strong>, collects a batch of play across the boards and uses it to adjust the network. Many games span more than one batch. Later checkpoints preserve what the learner knew at that point.</p></li>
        </ol>
        <h3>What happens at the move limit?</h3>
        <p>The limit counts <strong>plies</strong> — one move by one player. A game stopped by this limit is <strong>truncated</strong>, not a draw. The trainer uses the estimated value of the final position for learning, but gives it no win, draw or loss label.</p>
        {#if metrics?.avg_episode_length != null || metrics?.truncation_rate != null}
          <p class="reading">
            {#if metrics.epoch != null}Epoch {count(metrics.epoch)} ·{/if}
            {#if metrics.avg_episode_length != null}Average length: <strong>{Math.round(metrics.avg_episode_length)} plies</strong>, including cutoffs.{/if}
            {#if metrics.truncation_rate != null}<strong>{(metrics.truncation_rate * 100).toFixed(1)}%</strong> of games that ended hit the limit.{/if}
          </p>
        {/if}
      </article>

      <article data-chapter="3" hidden={$aboutLevel !== 3} aria-labelledby="about-architecture">
        <h2 id="about-architecture" tabindex="-1">Inside the brain</h2>
        <AboutNetwork {architecture} {params} />
      </article>

      <article data-chapter="4" hidden={$aboutLevel !== 4} aria-labelledby="about-league">
        <h2 id="about-league" tabindex="-1">How strong is the learner?</h2>
        <p>A new player can learn one opponent’s weaknesses and still struggle against others. The league keeps a changing pool of opponents so we can ask a harder question: <strong>which players can it beat consistently?</strong></p>
        {#if $leagueStats || worker}
          <dl class="league-readings" aria-label="League report">
            {#if $leagueStats}<div><dt>Active players</dt><dd>{$leagueStats.poolSize}</dd></div>{/if}
            {#if worker?.completed_rounds != null}<div><dt>Completed rounds</dt><dd>{count(worker.completed_rounds)}</dd></div>{/if}
            {#if worker?.games_last_5m != null}<div><dt>Games in 5 min</dt><dd>{count(worker.games_last_5m)}</dd></div>{/if}
          </dl>
        {/if}
        <h3>Practice opponents</h3>
        <p>Recent snapshots preserve earlier versions. Stronger fixed players provide a reference as the pool changes. Some runs also allow opponents to keep learning. A retired player leaves the active pool, but its past results still count.</p>
        <h3>Rated tournaments</h3>
        <p>Keisei schedules matches between league entries. Players alternate colours across games. The side with more wins takes the match; equal wins are a tie. Elo moves more for an upset than for an expected win. The head-to-head table keeps the individual game results.</p>
        <p>League workers can play in the background. A queued pairing is waiting for a worker; a claimed pairing has been assigned. Games per minute measures throughput, not playing strength.</p>
        <h3>Historical gauntlets</h3>
        <p>A gauntlet tests a checkpoint against a selection of older, frozen players. Each win counts for one point and each draw for half. Compare the actual opponent epochs: a different set of opponents makes two scores harder to compare.</p>
        <p>League matches and gauntlets group zero-reward cutoffs with draws for scoring. The standalone evaluator reports them separately, so you can tell how many games actually reached a result.</p>
        <button class="action" on:click={() => navigation.selectView('league')}>Explore the league →</button>
        <h3>Unrated exhibitions</h3>
        <p>In Watch match, choose two players for a game or three for a round robin. Each pair plays once. You can replay the moves without changing training or league ratings.</p>
        <button class="action" on:click={() => navigation.watchLatestMatch()}>Watch a match →</button>
      </article>

      <article data-chapter="5" hidden={$aboutLevel !== 5} aria-labelledby="about-ppo">
        <h2 id="about-ppo" tabindex="-1">Research notes</h2>
        <AboutResearch {metrics} settings={config?.training?.algorithm_params} />
      </article>

      <nav class="paging" aria-label="Chapter navigation">
        {#if previous}<a href={'#' + previous.anchor}>← {previous.label}</a>{/if}
        {#if next}<a class="next" href={'#' + next.anchor}>Next: {next.label} →</a>{/if}
      </nav>
    </div>
  </div>
  <footer>
    <span>Keisei · Shogi research</span>
    <a href={repo} target="_blank" rel="noopener noreferrer">Source code ↗</a>
    <a href={repo + '/issues/new'} target="_blank" rel="noopener noreferrer">Report an issue ↗</a>
  </footer>
</div>

<style>
  .guide {
    max-width: 1216px;
    margin-inline: auto;
    padding: 0 clamp(18px, 4vw, 48px) 24px;
    color: var(--text-primary);
    overflow-wrap: anywhere;
    --serif: Georgia, 'Times New Roman', serif;
  }
  .intro { display: grid; grid-template-columns: minmax(0, 1.6fr) minmax(0, 1fr); gap: 24px; align-items: center; padding-block: 28px; }
  .eyebrow, legend, dt { color: var(--text-secondary); font-size: 12px; font-weight: 600; line-height: 1.4; letter-spacing: .09em; text-transform: uppercase; }
  .eyebrow { display: flex; align-items: center; gap: 10px; color: var(--accent-gold); letter-spacing: .17em; }
  .eyebrow::before { content: ''; width: 28px; height: 1px; background: currentColor; }
  h1 { margin: 12px 0 14px; font: 400 clamp(40px, 5vw, 68px)/1.05 var(--serif); letter-spacing: -.035em; }
  em { color: var(--accent-teal); }
  .lead { font-size: clamp(16px, 1.45vw, 19px); line-height: 1.55; max-width: 55ch; }
  .snapshot, .league-readings { display: grid; grid-template-columns: 1.15fr 1fr 1.3fr 1fr; padding: 20px 0; border: 1px solid var(--border); border-radius: 8px; background: var(--bg-secondary); }
  .snapshot > div, .league-readings > div { min-width: 0; padding: 0 clamp(16px, 2.2vw, 32px); }
  dl > div + div { border-left: 1px solid var(--border); }
  dd { margin-top: 6px; font: 500 clamp(19px, 1.8vw, 24px)/1.2 var(--serif); font-variant-numeric: tabular-nums; }
  small { font: 400 15px system-ui, sans-serif; color: var(--text-secondary); white-space: nowrap; }
  .live, .current .number, .next, .link, .outcome { color: var(--accent-teal); }
  .dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: currentColor; margin-right: 7px; vertical-align: 1px; }
  .reader { display: grid; grid-template-columns: 232px minmax(0, 1fr); align-items: start; gap: clamp(36px, 6vw, 88px); margin: 42px 0 28px; scroll-margin-top: 18px; }
  .chapters { border: none; min-width: 0; position: sticky; top: 24px; }
  legend { margin: 0 0 14px 12px; }
  label { display: flex; align-items: center; gap: 14px; min-height: 50px; border-left: 2px solid var(--border); padding: 10px 16px; color: var(--text-secondary); cursor: pointer; font-size: 15px; font-weight: 500; }
  label:hover { background: var(--bg-secondary); color: var(--text-primary); }
  label.current { background: var(--badge-bg-teal); color: var(--accent-teal); border-color: currentColor; font-weight: 600; }
  label:has(:focus-visible) { outline: 2px solid var(--focus-ring); outline-offset: 2px; }
  .number { font: 13px ui-monospace, monospace; color: var(--text-muted); }
  .short { display: none; }
  .pages { min-width: 0; }
  article { font-size: 16px; line-height: 1.65; }
  h2 { margin-bottom: 14px; font: 500 clamp(29px, 3vw, 38px)/1.15 var(--serif); letter-spacing: -.02em; }
  h2, article :global([id]) { scroll-margin-top: 28px; }
  h2:focus { outline: none; }
  article :global(h3) { margin: 26px 0 6px; font: 600 20px/1.3 var(--serif); }
  article :global(p) { max-width: 74ch; margin-bottom: 14px; }
  article :global(strong) { font-weight: 600; }
  a, button { color: inherit; }
  button { cursor: pointer; }
  .link { background: none; border: none; text-decoration: underline; text-underline-offset: 3px; }
  .action { min-height: 44px; padding: 8px 16px; border: 1px solid var(--accent-teal); background: var(--badge-bg-teal); color: var(--accent-teal); border-radius: 5px; font-size: 14px; font-weight: 600; }
  .action:hover { background: var(--accent-teal); color: var(--action-text); }
  .example { margin: 24px 0; display: grid; grid-template-columns: 144px 1fr; align-items: center; gap: 28px; padding: 24px; background: var(--bg-secondary); border: 1px solid var(--border); border-radius: 8px; }
  .example h3, .loop h3 { margin-top: 0; }
  .example p { font-size: 15px; margin-bottom: 10px; }
  .position { width: 100%; aspect-ratio: 1; display: grid; grid-template: repeat(3, 1fr) / repeat(3, 1fr); background: var(--bg-board); color: var(--text-piece); border: 2px solid var(--border-board); border-radius: 2px; }
  .position::before, .position::after { content: ''; grid-area: 1/2/4/3; border-inline: 1px solid var(--border-board); }
  .position::after { grid-area: 2/1/3/4; border-inline: none; border-block: 1px solid var(--border-board); }
  .king, .target { display: grid; place-items: center; grid-area: 1/2; font: 30px/1 serif; transform: rotate(180deg); }
  .target { grid-area: 2/2; transform: none; background: var(--bg-last-move); }
  .target:not(.dropped)::before { content: ''; width: 12px; height: 12px; border: 2px dashed var(--border-board); border-radius: 50%; }
  .loop { list-style: none; margin: 26px 0; }
  .loop li { padding: 0 0 18px 32px; border-left: 1px solid var(--border); position: relative; }
  .loop li::before { content: counter(list-item, decimal-leading-zero); position: absolute; left: -1px; top: 2px; padding: 3px 0; font: 14px ui-monospace, monospace; color: var(--accent-teal); background: var(--bg-primary); }
  .loop li:last-child { border: none; padding-bottom: 0; }
  .loop p { margin-bottom: 0; }
  .reading { padding: 14px 18px; background: var(--badge-bg-teal); border-left: 2px solid var(--accent-teal); }
  .league-readings { grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); margin: 24px 0; row-gap: 16px; }
  .paging, footer { display: flex; align-items: center; flex-wrap: wrap; gap: 8px 22px; color: var(--text-secondary); font-size: 14px; }
  .paging { margin-top: 30px; padding-top: 16px; border-top: 1px solid var(--border); }
  .next { margin-left: auto; font-weight: 600; }
  a { text-decoration: none; display: inline-flex; min-height: 44px; align-items: center; }
  a:hover, .link:hover { color: var(--text-primary); text-decoration: underline; }
  footer { border-top: 1px solid var(--border); padding-top: 12px; font-size: 13px; }
  footer span { margin-right: auto; }
  @media (max-width: 920px) {
    .snapshot { grid-template-columns: 1fr 1fr; row-gap: 20px; }
    .snapshot > div:nth-child(3) { border: 0; }
    .reader { grid-template-columns: minmax(0,1fr); gap: 28px; margin-top: 24px; }
    .chapters { display: flex; position: static; }
    .chapters legend, .full { display: none; }
    .short { display: block; }
    label { flex: 1; padding: 8px 2px; border: none; border-bottom: 2px solid var(--border); justify-content: center; font-size: 14px; gap: 8px; }
  }
  @media (max-width: 680px) {
    .intro { grid-template-columns: 1fr; padding-block: 26px 22px; position: relative; }
    h1 { max-width: 72%; font-size: clamp(32px, 7.6vw, 44px); }
    .intro :global(svg) { position: absolute; top: 18px; right: -12px; width: min(34%, 158px); }
    dt { font-size: 11px; letter-spacing: .05em; }
    .snapshot { padding-block: 16px; }
    .snapshot > div { padding-inline: 12px; }
    small { font-size: 13px; }
    label { flex-direction: column; font-size: clamp(12px, 3vw, 14px); gap: 5px; }
    .number { font-size: 11px; }
    .example { display: block; padding: 18px; }
    .position { width: 104px; float: right; margin: 0 0 12px 14px; }
    .king, .target { font-size: 24px; }
    .league-readings { grid-template-columns: 1fr; }
    .league-readings > div { display: flex; align-items: center; justify-content: space-between; border: none; }
    .league-readings dd { margin: 0; }
  }
  @media print {
    .reader, article[hidden] { display: block; }
    .chapters, .paging, .action, .intro :global(svg) { display: none; }
    .intro { display: block; }
    article { margin-top: 24px; }
    h2, h3 { break-after: avoid; }
    .example, dl { break-inside: avoid; }
  }
</style>
