/**
 * Extract columnar arrays from metrics rows for charting.
 * @param {Array<Object>} rows - Metrics row objects from the store.
 * @returns {Object} Columnar arrays keyed by chart-friendly names.
 */
export function extractColumns(rows) {
  const steps = [],
    policyLoss = [],
    valueLoss = [],
    scoreLoss = [],
    valueAccuracy = [],
    valueEce = [],
    labelCoverage = [],
    explainedVariance = [],
    approxKl = [],
    clipFraction = [],
    entropyCoeff = [],
    truncationRate = [],
    winRate = [],
    lossRate = [],
    blackWinRate = [],
    whiteWinRate = [],
    drawRate = [],
    avgEpLen = [],
    entropy = [],
    epochs = []
  for (const r of rows) {
    steps.push(r.step || 0)
    policyLoss.push(r.policy_loss ?? null)
    valueLoss.push(r.value_loss ?? null)
    scoreLoss.push(r.score_loss ?? null)
    valueAccuracy.push(r.value_accuracy ?? null)
    valueEce.push(r.value_ece ?? null)
    labelCoverage.push(r.value_label_coverage ?? null)
    explainedVariance.push(r.explained_variance ?? null)
    approxKl.push(r.approx_kl ?? null)
    clipFraction.push(r.clip_fraction ?? null)
    entropyCoeff.push(r.entropy_coeff ?? null)
    truncationRate.push(r.truncation_rate ?? null)
    winRate.push(r.win_rate ?? null)
    lossRate.push(r.loss_rate ?? null)
    blackWinRate.push(r.black_win_rate ?? null)
    whiteWinRate.push(r.white_win_rate ?? null)
    drawRate.push(r.draw_rate ?? null)
    avgEpLen.push(r.avg_episode_length ?? null)
    entropy.push(r.entropy ?? null)
    epochs.push(r.epoch || 0)
  }
  return {
    steps,
    policyLoss,
    valueLoss,
    winRate,
    lossRate,
    blackWinRate,
    whiteWinRate,
    drawRate,
    avgEpLen,
    entropy,
    epochs,
    scoreLoss,
    valueAccuracy,
    valueEce,
    labelCoverage,
    explainedVariance,
    approxKl,
    clipFraction,
    entropyCoeff,
    truncationRate,
  }
}
