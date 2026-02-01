/**
 * KTC Prediction Model - Feature Engineering
 */

import {
  ModelFeatures,
  BaseModelFeatures,
  EnhancedModelFeatures,
  CompleteModelFeatures,
  PFFModelFeatures,
  PlayerSeason,
  Position,
  KTC_MAX_VALUE,
  MAX_YEARS_EXP,
  GAMES_PER_SEASON,
  MAX_POSITION_RANK,
  FP_THRESHOLDS,
  AGE_CURVES,
  AGE_CLIFFS,
  STAT_THRESHOLDS,
  DRAFT_VALUE,
  FEATURE_NAMES,
  BASE_FEATURE_NAMES,
  ENHANCED_FEATURE_NAMES,
  PFF_FEATURE_NAMES,
} from './types.js';

/**
 * Normalize KTC value to 0-1 range
 */
export function normalizeKtc(ktc: number): number {
  return Math.min(Math.max(ktc / KTC_MAX_VALUE, 0), 1);
}

/**
 * Denormalize KTC value from 0-1 back to actual value
 */
export function denormalizeKtc(normalized: number): number {
  return normalized * KTC_MAX_VALUE;
}

/**
 * Calculate age factor based on position-specific curves
 * Returns value from 0-1 where 1 = peak age, declining towards edges
 */
export function getAgeFactor(age: number, position: Position): number {
  const curve = AGE_CURVES[position];

  if (age >= curve.peakStart && age <= curve.peakEnd) {
    // Peak years - return 1.0
    return 1.0;
  } else if (age < curve.peakStart) {
    // Pre-peak: linear ramp up from 0.5 at age 21 to 1.0 at peakStart
    const minAge = 21;
    const range = curve.peakStart - minAge;
    const progress = (age - minAge) / range;
    return 0.5 + (progress * 0.5);
  } else {
    // Post-peak: QUADRATIC decline (steeper cliff pattern)
    // This better models real-world "cliff" behavior where RBs/WRs drop sharply
    const range = curve.careerEnd - curve.peakEnd;
    const decline = (age - curve.peakEnd) / range;
    return Math.max(1.0 - (decline * decline), 0);
  }
}

/**
 * Calculate years-past-cliff penalty (continuous, not binary)
 * Returns 0 for players before cliff, scales VERY aggressively after
 * Uses (years/2)^1.5 formula: 1yr=0.35, 2yr=1.0 (max)
 */
export function getCliffYearsPenalty(age: number, position: Position): number {
  const cliff = AGE_CLIFFS[position];
  if (age < cliff) return 0;
  const yearsOver = age - cliff;
  // Steeper formula: (yearsOver / 2)^1.5
  return Math.min((yearsOver / 2) ** 1.5, 1);
}

/**
 * Calculate age-experience gap (identifies late bloomers vs early arrivals)
 * High value = late bloomer (high age, low exp)
 * Low value = early arrival (low age, high exp)
 */
export function getAgeExpGap(age: number, yearsExp: number): number {
  const gap = (age - 21) - yearsExp;
  return Math.max(0, Math.min(gap / 5, 1));
}

/**
 * Normalize years of experience to 0-1 range
 */
export function normalizeYearsExp(yearsExp: number): number {
  return Math.min(yearsExp / MAX_YEARS_EXP, 1);
}

/**
 * Normalize fantasy points based on position thresholds
 * Returns value where 0 = min, 0.5 = average, 1.0 = elite
 */
export function normalizeFP(fp: number, position: Position): number {
  const thresholds = FP_THRESHOLDS[position];

  if (fp >= thresholds.elite) {
    // Elite tier: 1.0 and above (cap at 1.2 for super elite)
    return Math.min(1.0 + ((fp - thresholds.elite) / thresholds.elite) * 0.2, 1.2);
  } else if (fp >= thresholds.average) {
    // Above average: 0.5 to 1.0
    const range = thresholds.elite - thresholds.average;
    return 0.5 + ((fp - thresholds.average) / range) * 0.5;
  } else if (fp >= thresholds.min) {
    // Below average: 0 to 0.5
    const range = thresholds.average - thresholds.min;
    return ((fp - thresholds.min) / range) * 0.5;
  } else {
    // Below minimum threshold
    return Math.max(fp / thresholds.min * 0.25, 0);
  }
}

/**
 * Calculate games played factor (injury consideration)
 */
export function getGamesPlayedFactor(gamesPlayed: number): number {
  return Math.min(gamesPlayed / GAMES_PER_SEASON, 1);
}

/**
 * One-hot encode position
 */
export function encodePosition(position: Position): { is_qb: number; is_rb: number; is_wr: number; is_te: number } {
  return {
    is_qb: position === 'QB' ? 1 : 0,
    is_rb: position === 'RB' ? 1 : 0,
    is_wr: position === 'WR' ? 1 : 0,
    is_te: position === 'TE' ? 1 : 0,
  };
}

/**
 * Normalize position rank (lower is better, so invert)
 */
export function normalizePositionRank(rank: number | null): number {
  if (rank === null || rank === 0) return 0.5; // Unknown/missing
  // Invert so higher = better (rank 1 → 1.0, rank 100 → 0.0)
  return Math.max(0, 1 - (rank - 1) / MAX_POSITION_RANK);
}

/**
 * Normalize KTC volatility
 * Typical volatility is 0.01-0.05 (1-5% daily std dev)
 */
export function normalizeVolatility(volatility: number): number {
  // Cap at 0.1 (10% daily std dev)
  return Math.min(volatility / 0.1, 1);
}

/**
 * Normalize year-over-year FP change
 * Clamp to reasonable range (-50% to +100%)
 */
export function normalizeFpChangeYoY(change: number | null): number {
  if (change === null) return 0; // No prior year data
  // Map -0.5 to +1.0 → 0 to 1
  const clamped = Math.max(-0.5, Math.min(change, 1.0));
  return (clamped + 0.5) / 1.5;
}

/**
 * Extract base features (without position encoding) from a player season
 */
export function extractBaseFeatures(season: PlayerSeason, position: Position): BaseModelFeatures {
  const gamesPlayedFactor = getGamesPlayedFactor(season.games_played);
  const fpNormalized = normalizeFP(season.fantasy_points, position);

  // Calculate fp_per_game normalized
  const fpPerGame = season.games_played > 0
    ? season.fantasy_points / season.games_played * GAMES_PER_SEASON
    : 0;

  // Prior year FP normalized
  const priorFpNormalized = season.prior_year_fp !== null
    ? normalizeFP(season.prior_year_fp, position)
    : fpNormalized * 0.8; // Default to 80% of current if unknown

  // Prior FP per game (normalized to match fp_per_game)
  const priorYearGames = season.prior_year_games ?? 0;
  const priorFpPerGameRaw = priorYearGames > 0 && season.prior_year_fp !== null
    ? season.prior_year_fp / priorYearGames * GAMES_PER_SEASON
    : 0;
  const priorFpPerGame = priorYearGames > 0
    ? normalizeFP(priorFpPerGameRaw, position)
    : 0.5; // Neutral default if no prior year data

  // FP per game change (current - prior, in normalized space)
  const fpPerGameNorm = normalizeFP(fpPerGame, position);
  const fpPerGameChange = priorYearGames > 0
    ? fpPerGameNorm - priorFpPerGame
    : 0; // No change if no prior data

  return {
    start_ktc: normalizeKtc(season.start_ktc),
    ktc_30d_trend: season.ktc_30d_trend,
    ktc_90d_trend: season.ktc_90d_trend,
    age_factor: getAgeFactor(season.age, position),
    years_exp_normalized: normalizeYearsExp(season.years_exp),
    fp_normalized: fpNormalized,
    games_played_factor: gamesPlayedFactor,
    fp_per_game: fpPerGameNorm,
    // New features
    prior_fp_normalized: priorFpNormalized,
    prior_fp_per_game: priorFpPerGame,
    fp_per_game_change: fpPerGameChange,
    fp_change_yoy: normalizeFpChangeYoY(season.fp_change_yoy),
    position_rank_normalized: normalizePositionRank(season.start_position_rank),
    ktc_volatility: normalizeVolatility(season.ktc_volatility),
    is_breakout_candidate: season.is_breakout_candidate,
  };
}

/**
 * Extract all features (with position encoding) from a player season
 */
export function extractFeatures(season: PlayerSeason, position: Position): ModelFeatures {
  const baseFeatures = extractBaseFeatures(season, position);
  const positionEncoding = encodePosition(position);

  return {
    ...baseFeatures,
    ...positionEncoding,
  };
}

/**
 * Convert ModelFeatures object to array in consistent order
 */
export function featuresToArray(features: ModelFeatures): number[] {
  return FEATURE_NAMES.map(name => features[name]);
}

/**
 * Convert BaseModelFeatures object to array in consistent order
 */
export function baseFeaturestoArray(features: BaseModelFeatures): number[] {
  return BASE_FEATURE_NAMES.map(name => features[name]);
}

/**
 * Convert feature array back to ModelFeatures object
 */
export function arrayToFeatures(arr: number[]): ModelFeatures {
  const features: Partial<ModelFeatures> = {};
  FEATURE_NAMES.forEach((name, i) => {
    features[name] = arr[i];
  });
  return features as ModelFeatures;
}

/**
 * Calculate KTC change percentage (target variable)
 */
export function calculateKtcChange(startKtc: number, endKtc: number): number {
  if (startKtc === 0) return 0;
  return (endKtc - startKtc) / startKtc;
}

/**
 * Clamp KTC change to reasonable bounds (-50% to +100%)
 */
export function clampKtcChange(change: number): number {
  return Math.max(-0.5, Math.min(change, 1.0));
}

/**
 * Calculate KTC trend (percentage change over a period)
 */
export function calculateTrend(currentValue: number, previousValue: number): number {
  if (previousValue === 0) return 0;
  return (currentValue - previousValue) / previousValue;
}

// ============================================
// Enhanced Features for Random Forest
// ============================================

/**
 * Normalize a stat value to 0-1 range using threshold
 */
export function normalizeStat(value: number | undefined, threshold: { elite: number; average: number; max: number }): number {
  if (value === undefined || value === null) return 0;
  return Math.min(Math.max(value / threshold.max, 0), 1);
}

/**
 * Calculate yards per target
 */
export function calcYardsPerTarget(yards: number | undefined, targets: number | undefined): number {
  if (!yards || !targets || targets === 0) return 0;
  const ypt = yards / targets;
  return normalizeStat(ypt, STAT_THRESHOLDS.yards_per_target);
}

/**
 * Calculate yards per carry
 */
export function calcYardsPerCarry(yards: number | undefined, carries: number | undefined): number {
  if (!yards || !carries || carries === 0) return 0;
  const ypc = yards / carries;
  return normalizeStat(ypc, STAT_THRESHOLDS.yards_per_carry);
}

/**
 * Calculate draft round value (higher = better)
 */
export function calcDraftRoundValue(round: number | null | undefined): number {
  if (round === null || round === undefined || round === 0) return 0.5; // Undrafted gets middle value
  // Round 1 = 1.0, Round 7 = 0.14
  return Math.max(0, (DRAFT_VALUE.maxRound - round + 1) / DRAFT_VALUE.maxRound);
}

/**
 * Calculate draft pick value (normalized inverse)
 */
export function calcDraftPickValue(pick: number | null | undefined): number {
  if (pick === null || pick === undefined || pick === 0) return 0.5; // Undrafted
  // Pick 1 = 1.0, Pick 256 = ~0
  return Math.max(0, 1 - (pick - 1) / DRAFT_VALUE.maxPick);
}

/**
 * Extract enhanced features for Random Forest model
 */
export function extractEnhancedFeatures(season: PlayerSeason, position: Position): CompleteModelFeatures {
  // Start with base features
  const baseFeatures = extractBaseFeatures(season, position);
  const positionEncoding = encodePosition(position);

  // Receiving stats
  const receptions_normalized = normalizeStat(season.receptions, STAT_THRESHOLDS.receptions);
  const targets_normalized = normalizeStat(season.targets, STAT_THRESHOLDS.targets);
  const receiving_yards_normalized = normalizeStat(season.receiving_yards, STAT_THRESHOLDS.receiving_yards);
  const receiving_tds_normalized = normalizeStat(season.receiving_tds, STAT_THRESHOLDS.receiving_tds);
  const yards_per_target = calcYardsPerTarget(season.receiving_yards, season.targets);
  const target_share = normalizeStat(season.target_share, STAT_THRESHOLDS.target_share);

  // Rushing stats
  const carries_normalized = normalizeStat(season.carries, STAT_THRESHOLDS.carries);
  const rushing_yards_normalized = normalizeStat(season.rushing_yards, STAT_THRESHOLDS.rushing_yards);
  const rushing_tds_normalized = normalizeStat(season.rushing_tds, STAT_THRESHOLDS.rushing_tds);
  const yards_per_carry = calcYardsPerCarry(season.rushing_yards, season.carries);

  // Passing stats
  const passing_yards_normalized = normalizeStat(season.passing_yards, STAT_THRESHOLDS.passing_yards);
  const passing_tds_normalized = normalizeStat(season.passing_tds, STAT_THRESHOLDS.passing_tds);
  // Interceptions: lower is better, so invert (1 - normalized)
  const interceptions_normalized = 1 - normalizeStat(season.interceptions, STAT_THRESHOLDS.interceptions);

  // Draft capital
  const draft_round_value = calcDraftRoundValue(season.draft_round);
  const draft_pick_value = calcDraftPickValue(season.draft_pick);

  // Enhanced age features
  const age_fp_interaction = baseFeatures.age_factor * baseFeatures.fp_normalized;
  const cliff_years_penalty = getCliffYearsPenalty(season.age, position);
  const age_exp_gap = getAgeExpGap(season.age, season.years_exp);

  // Snap count features
  const snap_pct_normalized = normalizeStat(season.snap_pct, STAT_THRESHOLDS.snap_pct);
  // FP per snap: calculate efficiency (FP / snaps), then normalize
  const rawFpPerSnap = season.offensive_snaps && season.offensive_snaps > 0
    ? season.fantasy_points / season.offensive_snaps
    : 0;
  const fp_per_snap = normalizeStat(rawFpPerSnap, STAT_THRESHOLDS.fp_per_snap);

  // Dynasty premium features
  // elite_youth_premium: captures dynasty value for young + elite performers
  // This addresses Puka Nacua-type undervaluations where young elite players
  // should command significant dynasty premium
  //
  // Formula creates EXPONENTIAL relationship for truly elite young players:
  // - Age factor: peaks at 21, declines smoothly to 0 at 28
  // - Elite factor: only activates above average (0.5 normalized), scales quadratically
  // - Combined effect creates strong signal for "Puka-type" players
  const ageYouthFactor = Math.max(0, (28 - season.age) / 7); // 1.0 at 21, 0 at 28
  const eliteFactor = Math.max(0, baseFeatures.fp_normalized - 0.5); // 0 at average, 0.7 at super elite
  // Quadratic scaling: young + elite creates multiplicative dynasty premium
  // A 23yo with 1.0 normalized FP gets: (5/7)² × 0.5² × 4 = 0.51 × 0.25 × 4 = 0.51
  // A 23yo with 1.2 normalized FP gets: (5/7)² × 0.7² × 4 = 0.51 × 0.49 × 4 = 1.0
  const elite_youth_premium = Math.min((ageYouthFactor ** 2) * (eliteFactor ** 2) * 4, 1.0);

  // fp_trajectory: momentum from prior year improvement
  // Positive if improving, negative if declining
  // Uses the already-calculated fp_change_yoy but preserves sign
  const rawFpChange = season.fp_change_yoy ?? 0;
  // Clamp to -0.5 to +1.0 range, normalize to -0.33 to +0.67
  const clampedChange = Math.max(-0.5, Math.min(rawFpChange, 1.0));
  const fp_trajectory = (clampedChange + 0.5) / 1.5; // Same as normalizeFpChangeYoY but keeping for clarity

  // === NEW FEATURES FOR ACCURACY IMPROVEMENT ===

  // QB-specific features (4)
  const passingTds = season.passing_tds ?? 0;
  const interceptions = season.interceptions ?? 0;
  const passingYards = season.passing_yards ?? 0;
  const rushingYards = season.rushing_yards ?? 0;
  const rushingTds = season.rushing_tds ?? 0;
  const isQb = position === 'QB';

  const qb_td_int_ratio = isQb ? Math.min((passingTds / Math.max(interceptions, 1)) / 5, 1) : 0;
  const qb_rushing_bonus = isQb ? Math.min((rushingYards + rushingTds * 60) / 1000, 1) : 0;
  const qb_age_premium = isQb ? Math.max(0, 1 - (season.age - 26) / 10) : 0;
  const qb_efficiency = isQb ? Math.min(passingYards / Math.max(interceptions * 100, 1) / 50, 1) : 0;

  // Elite tier features (4)
  const startKtcNormalized = normalizeKtc(season.start_ktc);
  const is_elite_tier = startKtcNormalized > 0.6 ? 1 : 0; // 0.6 normalized = 6000 KTC
  const elite_age_interaction = is_elite_tier * baseFeatures.age_factor;
  const elite_trajectory_interaction = is_elite_tier * fp_trajectory;
  const elite_volatility_dampener = is_elite_tier * (1 - baseFeatures.ktc_volatility);

  // Interaction & efficiency features (5)
  const efficiency_volume = fp_per_snap * target_share;

  const carries = season.carries ?? 0;
  const targets = season.targets ?? 0;
  const games = season.games_played || 1;
  const workload_intensity = Math.min((carries + targets) / games / 20, 1);

  const receivingTds = season.receiving_tds ?? 0;
  const totalTouches = carries + targets;
  const td_conversion_rate = (receivingTds + rushingTds) / Math.max(totalTouches, 1);

  const trajectory_cliff_interaction = fp_trajectory * (1 - cliff_years_penalty);
  const draft_performance_ratio = draft_round_value * baseFeatures.fp_normalized;

  // === PHASE 2: CRASH DETECTION FEATURES (4) ===
  // Note: Breakout detection features were removed as they added noise

  // 5. yoy_decline_severity - Severe FP decline + age risk
  let yoy_decline_severity = 0;
  const fpChangeRaw = season.fp_change_yoy ?? null;
  if (fpChangeRaw !== null && fpChangeRaw < 0) {
    const declineMagnitude = Math.min(Math.abs(fpChangeRaw) / 0.5, 1.0);
    const ageAmplifier = season.age >= AGE_CLIFFS[position] ? 1.5 : (season.age >= AGE_CLIFFS[position] - 2 ? 1.2 : 1.0);
    yoy_decline_severity = Math.min(declineMagnitude * ageAmplifier, 1.0);
  }

  // 6. games_played_collapse - Sharp reduction in games (proxy for injury/benching)
  const games_played_collapse = games < 8 ? Math.max(0, (8 - games) / 8) : 0;

  // 7. gap_year_penalty - Missed season penalty
  let gap_year_penalty = 0;
  const priorFp = season.prior_year_fp ?? 0;
  if (games <= 4) {
    const hadPriorProduction = priorFp > 50;
    const basePenalty = hadPriorProduction ? 0.6 : 0.3;
    const agePenalty = season.age >= AGE_CLIFFS[position] ? 0.4 : (season.age >= AGE_CLIFFS[position] - 2 ? 0.2 : 0);
    gap_year_penalty = Math.min(basePenalty + agePenalty, 1.0);
  }

  // 4. qb_age_cliff_40plus - QBs 40+ special case
  let qb_age_cliff_40plus = 0;
  if (isQb && season.age >= 40) {
    const baseRisk = (season.age - 40) / 5;
    const injuryRisk = games < 14 ? ((14 - games) / 14 * 0.5) : 0;
    const declineRisk = (fpChangeRaw !== null && fpChangeRaw < -0.1) ? (Math.abs(fpChangeRaw) * 0.5) : 0;
    qb_age_cliff_40plus = Math.min(baseRisk + injuryRisk + declineRisk, 1.0);
  }

  // === PHASE 4: ELITE PARTIAL SEASON RESILIENCE ===
  // Elite players (high KTC) with partial seasons but high FP/game maintain value
  // This counteracts the games_played_factor penalty for elite performers
  let elite_partial_season_resilience = 0;
  const startKtcNorm = normalizeKtc(season.start_ktc);
  const gamesFactorVal = getGamesPlayedFactor(games);
  if (startKtcNorm > 0.5 && games < 15) { // KTC > 5000 and partial season
    // Higher FP/game = more resilience
    const fpPerGameSignal = Math.min((season.fantasy_points / Math.max(games, 1)) / 20, 1.0);
    // More elite = more resilience
    const eliteSignal = Math.min((startKtcNorm - 0.5) * 2, 1.0);
    // Fewer games (but still meaningful sample) = higher resilience signal
    const gamesFactorInv = 1 - gamesFactorVal;
    elite_partial_season_resilience = Math.min(fpPerGameSignal * eliteSignal * gamesFactorInv * 2, 1.0);
  }

  // === NEW FEATURES (55-124 to match Python) ===

  // Rookie year features
  const rookieYear = season.rookie_year ?? 0;
  const currentYear = season.year ?? 2025;
  const yearsSinceRookie = rookieYear > 0 ? Math.max(0, currentYear - rookieYear) : season.years_exp;
  // Young careers (2-4 years) are most valuable for growth
  const career_prime_factor = (yearsSinceRookie >= 2 && yearsSinceRookie <= 4)
    ? 1.0
    : (yearsSinceRookie < 2 ? 0.8 : Math.max(0, 1 - (yearsSinceRookie - 4) / 8));

  // Red zone features
  const redZoneTargets = season.red_zone_targets ?? 0;
  const redZoneTouches = season.red_zone_touches ?? 0;
  const redZoneTds = season.red_zone_tds ?? 0;
  const red_zone_targets_norm = Math.min(redZoneTargets / 30, 1.0);
  const red_zone_touches_norm = Math.min(redZoneTouches / 50, 1.0);
  const red_zone_efficiency_norm = redZoneTouches > 0 ? Math.min(redZoneTds / redZoneTouches, 1.0) : 0;

  // Advanced receiving features
  const airYards = season.air_yards ?? 0;
  const yardsAfterCatch = season.yards_after_catch ?? 0;
  const drops = season.drops ?? 0;
  const receivingFirstDowns = season.receiving_first_downs ?? 0;
  const air_yards_normalized = Math.min(airYards / 1500, 1.0);
  const yac_normalized = Math.min(yardsAfterCatch / 800, 1.0);
  const yac_per_rec_norm = Math.min((season.yac_per_reception ?? 0) / 10, 1.0);
  const air_yards_per_tgt_norm = Math.min((season.air_yards_per_target ?? 0) / 15, 1.0);
  const drop_rate_normalized = Math.min((season.drop_rate ?? 0) * 10, 1.0);
  const receiving_fd_norm = Math.min(receivingFirstDowns / 60, 1.0);

  // Advanced rushing features
  const rushingFirstDowns = season.rushing_first_downs ?? 0;
  const brokenTackles = season.broken_tackles ?? 0;
  const rushShare = season.rush_share ?? 0;
  const rushing_fd_norm = Math.min(rushingFirstDowns / 70, 1.0);
  const broken_tackles_norm = Math.min(brokenTackles / 50, 1.0);
  const rush_share_norm = Math.min(rushShare, 1.0);

  // Advanced passing features
  const passAttempts = season.pass_attempts ?? 0;
  const passCompletions = season.pass_completions ?? 0;
  const passSacks = season.pass_sacks ?? 0;
  const passingFirstDowns = season.passing_first_downs ?? 0;
  const completionRate = season.completion_rate ?? 0;
  const completion_rate_norm = Math.max(0, Math.min((completionRate - 0.55) / 0.15, 1.0));
  const sackRate = passAttempts + passSacks > 0 ? passSacks / (passAttempts + passSacks) : 0;
  const sack_rate_norm = Math.min(sackRate * 10, 1.0);
  const passing_fd_norm = Math.min(passingFirstDowns / 200, 1.0);

  // Weekly-derived features (from pre-computed values in training data)
  const weekly_fp_cv = season.weekly_fp_cv ?? 0.5;
  const momentum_ratio = season.momentum_ratio ?? 0.5;
  const boom_rate = season.boom_rate ?? 0;
  const bust_rate = season.bust_rate ?? 0;
  const last_4_vs_season = season.last_4_vs_season ?? 0.5;
  const max_games_missed_streak = season.max_games_missed_streak ?? 0;
  const ktc_weekly_volatility = season.ktc_weekly_volatility ?? 0;

  // Team volume features
  const teamPassAttempts = season.team_pass_attempts ?? 550;
  const teamRushAttempts = season.team_rush_attempts ?? 420;
  const leagueAvgPass = 550;
  const leagueAvgRush = 420;
  const team_pass_factor = teamPassAttempts / leagueAvgPass;
  const team_rush_factor = teamRushAttempts / leagueAvgRush;
  const opportunity_ceiling = target_share * team_pass_factor;
  const rush_opportunity = carries_normalized * team_rush_factor;
  const team_volume_combined = (team_pass_factor + team_rush_factor) / 2;

  // Snap trend features (from weekly data if available)
  let snap_trend = 0;
  let snap_collapse = 0;
  let snap_consistency = 1.0;

  const weeklyStats = season.weekly_stats ?? [];
  if (weeklyStats.length >= 8) {
    const snapValues = weeklyStats
      .filter(w => w.snap_pct !== undefined && w.snap_pct !== null)
      .map(w => w.snap_pct);
    if (snapValues.length >= 8) {
      const first4Snaps = snapValues.slice(0, 4).reduce((a, b) => a + b, 0) / 4;
      const last4Snaps = snapValues.slice(-4).reduce((a, b) => a + b, 0) / 4;
      snap_trend = last4Snaps - first4Snaps;

      if (snapValues.length >= 9) {
        const first8Snaps = snapValues.slice(0, 8).reduce((a, b) => a + b, 0) / 8;
        const lastPortion = snapValues.slice(8);
        if (lastPortion.length > 0) {
          const lastAvg = lastPortion.reduce((a, b) => a + b, 0) / lastPortion.length;
          snap_collapse = Math.max(0, first8Snaps - lastAvg);
        }
      }

      if (snapValues.length > 2) {
        const mean = snapValues.reduce((a, b) => a + b, 0) / snapValues.length;
        const variance = snapValues.reduce((sum, v) => sum + Math.pow(v - mean, 2), 0) / snapValues.length;
        snap_consistency = Math.max(0, 1 - Math.sqrt(variance));
      }
    }
  }

  // Weekly KTC market features
  let ktc_trend_acceleration = 0;
  let mid_season_correction = 0;
  let ktc_momentum = 0;

  const weeklyKtc = season.weekly_ktc ?? [];
  if (weeklyKtc.length >= 12) {
    const ktcValues = weeklyKtc.filter(w => w.ktc).map(w => w.ktc);
    if (ktcValues.length >= 12) {
      const earlyKtc = ktcValues.slice(0, 4).reduce((a, b) => a + b, 0) / 4;
      const midKtc = ktcValues.slice(4, 8).reduce((a, b) => a + b, 0) / 4;
      const lateKtc = ktcValues.slice(8, 12).reduce((a, b) => a + b, 0) / 4;

      ktc_trend_acceleration = Math.max(-1, Math.min((lateKtc - midKtc) / Math.max(midKtc, 100), 1));
      mid_season_correction = Math.min(Math.abs(midKtc - earlyKtc) / Math.max(earlyKtc, 100), 1.0);
      ktc_momentum = Math.max(-1, Math.min((lateKtc - earlyKtc) / Math.max(earlyKtc, 100), 1));
    }
  }

  // PFF features (extract from existing function)
  const pffFeatures = extractPFFFeatures(season, position);

  // Bias correction features (extract from existing function)
  const biasCorrectionFeatures = extractBiasCorrectionFeatures(season, position);

  // Phase 2 calibration features (12 new features)
  const phase2Features = extractPhase2CalibrationFeatures(season, position);

  return {
    ...baseFeatures,
    ...positionEncoding,
    receptions_normalized,
    targets_normalized,
    receiving_yards_normalized,
    receiving_tds_normalized,
    yards_per_target,
    target_share,
    carries_normalized,
    rushing_yards_normalized,
    rushing_tds_normalized,
    yards_per_carry,
    passing_yards_normalized,
    passing_tds_normalized,
    interceptions_normalized,
    draft_round_value,
    draft_pick_value,
    age_fp_interaction,
    cliff_years_penalty,
    age_exp_gap,
    snap_pct_normalized,
    fp_per_snap,
    elite_youth_premium,
    fp_trajectory,
    // Phase 1 features (13)
    qb_td_int_ratio,
    qb_rushing_bonus,
    qb_age_premium,
    qb_efficiency,
    is_elite_tier,
    elite_age_interaction,
    elite_trajectory_interaction,
    elite_volatility_dampener,
    efficiency_volume,
    workload_intensity,
    td_conversion_rate,
    trajectory_cliff_interaction,
    draft_performance_ratio,
    // Phase 2 crash detection features (4)
    yoy_decline_severity,
    games_played_collapse,
    gap_year_penalty,
    qb_age_cliff_40plus,
    // Phase 4: Partial season resilience (1)
    elite_partial_season_resilience,
    // Rookie year and red zone features (4)
    career_prime_factor,
    red_zone_targets_norm,
    red_zone_touches_norm,
    red_zone_efficiency_norm,
    // Advanced receiving features (6)
    air_yards_normalized,
    yac_normalized,
    yac_per_rec_norm,
    air_yards_per_tgt_norm,
    drop_rate_normalized,
    receiving_fd_norm,
    // Advanced rushing features (3)
    rushing_fd_norm,
    broken_tackles_norm,
    rush_share_norm,
    // Advanced passing features (3)
    completion_rate_norm,
    sack_rate_norm,
    passing_fd_norm,
    // Weekly-derived features (7)
    weekly_fp_cv,
    momentum_ratio,
    boom_rate,
    bust_rate,
    last_4_vs_season,
    max_games_missed_streak,
    ktc_weekly_volatility,
    // Team volume features (5)
    team_pass_factor,
    team_rush_factor,
    opportunity_ceiling,
    rush_opportunity,
    team_volume_combined,
    // Snap trend features (3)
    snap_trend,
    snap_collapse,
    snap_consistency,
    // Weekly KTC market features (3)
    ktc_trend_acceleration,
    mid_season_correction,
    ktc_momentum,
    // PFF features (20)
    ...pffFeatures,
    // Bias correction features (11)
    ...biasCorrectionFeatures,
    // Phase 2 calibration features (12)
    ...phase2Features,
  };
}

/**
 * Convert EnhancedModelFeatures to array in consistent order
 */
export function enhancedFeaturesToArray(features: EnhancedModelFeatures): number[] {
  return ENHANCED_FEATURE_NAMES.map(name => features[name]);
}

// ============================================
// PFF Features for Breakout/Bust Detection
// ============================================

/**
 * Normalize PFF grade (0-100) to 0-1 range
 * Uses elite-weighted normalization to emphasize separation at the top
 */
export function normalizePFFGrade(grade: number | undefined): number {
  if (grade === undefined || grade === null) return 0.5; // Neutral default

  // Elite-weighted normalization (emphasizes elite tier separation)
  // < 60:  grade / 200        → 0-0.3  (replacement level)
  // 60-90: 0.3 + (grade-60)/75 → 0.3-0.7 (starter to pro bowl)
  // 90+:   0.7 + (grade-90)/33 → 0.7-1.0 (elite tier)
  if (grade < 60) {
    return grade / 200;
  } else if (grade < 90) {
    return 0.3 + (grade - 60) / 75;
  } else {
    return Math.min(0.7 + (grade - 90) / 33, 1.0);
  }
}

/**
 * Calculate standard deviation for grade volatility
 */
function calcStdDev(values: number[]): number {
  if (!values || values.length < 2) return 0;
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const squaredDiffs = values.map(v => (v - mean) ** 2);
  return Math.sqrt(squaredDiffs.reduce((a, b) => a + b, 0) / values.length);
}

/**
 * Extract PFF features for improved breakout/bust detection
 *
 * The most valuable feature is `pff_grade_divergence`:
 * - High value (>0.5) = high grade + low production → BREAKOUT candidate
 * - Low value (<0.5) = low grade + high production → BUST candidate
 */
export function extractPFFFeatures(season: PlayerSeason, position: Position): PFFModelFeatures {
  const hasData = season.pff_overall_grade !== undefined && season.pff_overall_grade !== null;

  // Core grade normalization
  const gradeNorm = hasData ? normalizePFFGrade(season.pff_overall_grade!) : 0.5;

  // Confidence based on snap count (more snaps = more reliable grade)
  const totalSnaps = season.pff_total_snaps ?? season.offensive_snaps ?? 0;
  const gradeConfidence = Math.min(totalSnaps / 500, 1.0);

  // Position-specific grade
  let positionGrade = 0.5;
  if (hasData) {
    if (position === 'QB' && season.pff_pass_grade !== undefined) {
      positionGrade = normalizePFFGrade(season.pff_pass_grade);
    } else if (position === 'RB' && season.pff_run_grade !== undefined) {
      positionGrade = normalizePFFGrade(season.pff_run_grade);
    } else if ((position === 'WR' || position === 'TE') && season.pff_receiving_grade !== undefined) {
      positionGrade = normalizePFFGrade(season.pff_receiving_grade);
    } else {
      positionGrade = gradeNorm; // Fallback to overall
    }
  }

  // CRITICAL: Grade-Production Divergence (BREAKOUT DETECTOR)
  // Positive = good grade, low production (breakout candidate)
  // Negative = bad grade, high production (regression candidate)
  const fpNorm = normalizeFP(season.fantasy_points, position);
  const divergence = hasData
    ? ((gradeNorm - fpNorm) + 1) / 2  // Map -1 to +1 → 0 to 1
    : 0.5; // Neutral when no PFF data

  // Grade trajectory (YoY change)
  let trajectory = 0.5; // Neutral default
  if (hasData && season.pff_prior_year_grade !== undefined) {
    const gradeChange = season.pff_overall_grade! - season.pff_prior_year_grade;
    // Normalize: -30 to +30 point change → 0 to 1
    trajectory = Math.min(Math.max((gradeChange + 30) / 60, 0), 1);
  }

  // Position-specific skill features
  const isWr = position === 'WR';
  const isTe = position === 'TE';
  const isRb = position === 'RB';
  const isQb = position === 'QB';

  // WR/TE features
  const wrSeparation = (isWr || isTe) && hasData && season.pff_separation_pct !== undefined
    ? season.pff_separation_pct
    : 0.5;
  const wrContestedCatch = (isWr || isTe) && hasData && season.pff_contested_catch_pct !== undefined
    ? season.pff_contested_catch_pct
    : 0.5;

  // RB features
  const rbElusive = isRb && hasData && season.pff_elusive_rating !== undefined
    ? Math.min(season.pff_elusive_rating, 1.0)
    : 0.5;
  // RB receiving grade for pass-catching backs (dynasty gold)
  const rbReceiving = isRb && hasData && season.pff_receiving_grade !== undefined
    ? normalizePFFGrade(season.pff_receiving_grade)
    : 0.5;

  // QB features
  const qbAccuracy = isQb && hasData && season.pff_accuracy_grade !== undefined
    ? normalizePFFGrade(season.pff_accuracy_grade)
    : 0.5;
  const qbPressure = isQb && hasData && season.pff_pressure_grade !== undefined
    ? normalizePFFGrade(season.pff_pressure_grade)
    : 0.5;

  // Grade volatility (consistency signal)
  let gradeVolatility = 0.5;
  if (season.pff_weekly_grades && season.pff_weekly_grades.length >= 4) {
    const stdDev = calcStdDev(season.pff_weekly_grades);
    // Typical std is 5-15 points; normalize with cap at 20
    gradeVolatility = Math.min(stdDev / 20, 1.0);
  }

  // Youth premium (grade × youth factor)
  const ageYouthFactor = Math.max(0, (28 - season.age) / 7); // 1.0 at 21, 0 at 28
  const youthPremium = hasData ? gradeNorm * ageYouthFactor : 0.5;

  // Decline alert (prior grade significantly higher than current)
  let declineAlert = 0;
  if (hasData && season.pff_prior_year_grade !== undefined) {
    const decline = season.pff_prior_year_grade - season.pff_overall_grade!;
    if (decline > 10) {
      declineAlert = Math.min(decline / 20, 1.0);
    }
  }

  // Grade-snap divergence (underutilized talent)
  // High grade + low snaps = player not getting opportunity
  const snapPct = season.snap_pct ?? 0.5;
  const gradeSnapDivergence = hasData
    ? Math.max(0, (gradeNorm - snapPct + 1) / 2)
    : 0.5;

  // Elite indicator (grade > 85)
  const eliteIndicator = hasData && season.pff_overall_grade! > 85 ? 1 : 0;

  // Bust risk (declining grade + aging + high KTC)
  const ktcNorm = normalizeKtc(season.start_ktc);
  const cliffPenalty = getCliffYearsPenalty(season.age, position);
  let bustRisk = 0;
  if (hasData) {
    const gradeDecline = trajectory < 0.4 ? (0.4 - trajectory) * 2 : 0;
    bustRisk = Math.min(gradeDecline * cliffPenalty * ktcNorm * 3, 1.0);
  }

  // Breakout probability (multi-factor)
  let breakoutProbability = 0;
  if (hasData) {
    // High grade + low production + young + low KTC
    const lowProduction = Math.max(0, 0.5 - fpNorm);
    const lowKtc = Math.max(0, 0.5 - ktcNorm);
    breakoutProbability = Math.min(
      gradeNorm * ageYouthFactor * (lowProduction + 0.1) * (lowKtc + 0.1) * 10,
      1.0
    );
  }

  // Dynasty score (combined signal)
  const dynastyScore = hasData
    ? (gradeNorm * 0.3 + positionGrade * 0.2 + youthPremium * 0.3 + (1 - gradeVolatility) * 0.2)
    : 0.5;

  return {
    // Core grades
    pff_grade_normalized: gradeNorm,
    pff_has_data: hasData ? 1 : 0,
    pff_grade_confidence: gradeConfidence,
    pff_position_grade: positionGrade,
    // Derived features
    pff_grade_divergence: divergence,
    pff_grade_trajectory: trajectory,
    // Position-specific
    pff_wr_separation: wrSeparation,
    pff_wr_contested_catch: wrContestedCatch,
    pff_rb_elusive_rating: rbElusive,
    pff_rb_receiving_grade: rbReceiving,
    pff_qb_accuracy: qbAccuracy,
    pff_qb_pressure_grade: qbPressure,
    // Composite
    pff_grade_volatility: gradeVolatility,
    pff_youth_premium: youthPremium,
    pff_decline_alert: declineAlert,
    pff_grade_snap_divergence: gradeSnapDivergence,
    pff_elite_indicator: eliteIndicator,
    pff_bust_risk: bustRisk,
    pff_breakout_probability: breakoutProbability,
    pff_dynasty_score: dynastyScore,
  };
}

/**
 * Convert PFFModelFeatures to array in consistent order
 */
export function pffFeaturesToArray(features: PFFModelFeatures): number[] {
  return PFF_FEATURE_NAMES.map(name => features[name]);
}

// ============================================
// Bias Correction Features (Fix Over-Prediction)
// ============================================

import { BiasCorrectionFeatures, BIAS_CORRECTION_FEATURE_NAMES } from './types.js';

/**
 * Extract bias correction features to reduce over-prediction bias
 *
 * These features specifically target the model's weakness in predicting:
 * - Veteran decline (31+ players over-predicted by 82%)
 * - Mid-tier depreciation (2000-6000 KTC most over-predicted)
 * - Value loss cases (99.2% predicted to GAIN when they lost)
 */
export function extractBiasCorrectionFeatures(season: PlayerSeason, position: Position): BiasCorrectionFeatures {
  const age = season.age;
  const startKtcNorm = normalizeKtc(season.start_ktc);
  const fpNorm = normalizeFP(season.fantasy_points, position);
  const rawFpChange = season.fp_change_yoy ?? null;
  const snapPct = season.snap_pct ?? 0.8;
  const priorSnapPct = season.prior_snap_pct ?? null;
  const cliffPenalty = getCliffYearsPenalty(age, position);
  const fpTrajectory = normalizeFpChangeYoY(rawFpChange);

  const isRb = position === 'RB';
  const isWr = position === 'WR';
  const isTe = position === 'TE';

  // 1. Veteran decline risk: combines age risk with decline signals
  let veteran_decline_risk = 0;
  if (age >= 28) {
    const ageRisk = Math.min((age - 28) / 8, 1.0); // Gradual from 28, max at 36
    // Amplify if FP is declining
    let declineAmplifier = 1.0;
    if (rawFpChange !== null && rawFpChange < 0) {
      declineAmplifier = 1.0 + Math.abs(rawFpChange);
    }
    // Dampen if still producing at elite level
    const productionDamper = Math.max(0.3, 1 - fpNorm);
    veteran_decline_risk = Math.min(ageRisk * declineAmplifier * productionDamper, 1.0);
  }

  // 2. RB age penalty (position-specific, RBs cliff earlier)
  let rb_age_penalty = 0;
  if (isRb && age >= 27) {
    const basePenalty = (age - 27) / 3; // 27: 0, 28: 0.33, 29: 0.67, 30: 1.0
    // Amplify by workload (more carries = faster decline)
    const carries = season.carries ?? 0;
    const carriesNorm = Math.min(carries / 350, 1.0);
    const workloadAmplifier = 1.0 + (carriesNorm * 0.5);
    rb_age_penalty = Math.min(basePenalty * workloadAmplifier, 1.0);
  }

  // 3. WR/TE age penalty
  let wr_te_age_penalty = 0;
  if ((isWr || isTe) && age >= 30) {
    wr_te_age_penalty = Math.min((age - 30) / 4, 1.0); // 30: 0, 31: 0.25, 32: 0.5, etc.
  }

  // 4. Binary age flag
  const age_31_plus_flag = age >= 31 ? 1 : 0;

  // 5. Age decline signal: combines age and production decline
  let age_decline_signal = 0;
  const ageComponent = Math.max(0, (age - 28) / 10); // Starts at 28
  let fpDeclineComponent = 0;
  if (rawFpChange !== null && rawFpChange < 0) {
    fpDeclineComponent = Math.min(Math.abs(rawFpChange), 0.5);
  }
  age_decline_signal = Math.min(ageComponent + fpDeclineComponent, 1.0);

  // 6. Value depreciation risk: comprehensive depreciation score
  const yoyDeclineSeverity = rawFpChange !== null && rawFpChange < 0
    ? Math.min(Math.abs(rawFpChange) / 0.5, 1.0)
    : 0;
  const cliffRisk = cliffPenalty * 0.3;
  const valueRisk = Math.max(0, startKtcNorm - 0.3) * 0.2; // Higher start KTC = more to lose
  const declineRisk = yoyDeclineSeverity * 0.3;
  const trajectoryRisk = Math.max(0, 0.5 - fpTrajectory) * 0.2; // Negative trajectory
  const value_depreciation_risk = Math.min(cliffRisk + valueRisk + declineRisk + trajectoryRisk, 1.0);

  // 7. Veteran with declining FP (binary)
  let veteran_with_declining_fp = 0;
  if (age >= 31 && rawFpChange !== null && rawFpChange < 0) {
    veteran_with_declining_fp = 1;
  }

  // 8. Mid-tier depreciation signal (targets the most over-predicted tier)
  let mid_tier_depreciation_signal = 0;
  if (startKtcNorm >= 0.2 && startKtcNorm <= 0.6) { // 2000-6000 KTC range
    const baseSignal = 0.3;
    // Amplify by age
    const ageAmplifier = 1.0 + Math.max(0, (age - 26) / 10);
    // Stronger in the middle of the range (3000-5000)
    const rangeCenter = 0.4; // 4000 KTC
    const distanceFromCenter = Math.abs(startKtcNorm - rangeCenter) / 0.2;
    const rangeFactor = Math.max(0.5, 1 - distanceFromCenter);
    mid_tier_depreciation_signal = Math.min(baseSignal * ageAmplifier * rangeFactor, 1.0);
  }

  // 9. Snap percentage decline (if we have prior data)
  let snap_pct_decline = 0;
  if (priorSnapPct !== null && priorSnapPct > 0) {
    const snapChange = priorSnapPct - snapPct;
    if (snapChange > 0) { // Lost snaps
      snap_pct_decline = Math.min(snapChange * 2, 1.0); // Amplify signal
    }
  }

  // 10. Starter to backup risk
  let starter_to_backup_risk = 0;
  if (snapPct < 0.5 && startKtcNorm > 0.3) { // Low snaps but decent KTC
    const ageRiskComponent = Math.max(0, (age - 26) / 10);
    const declineComponent = snap_pct_decline * 0.5;
    const marginalStarterComponent = (snapPct >= 0.4 && snapPct < 0.6) ? 0.3 : 0;
    starter_to_backup_risk = Math.min(ageRiskComponent + declineComponent + marginalStarterComponent, 1.0);
  }

  // 11. Mid-tier regression factor (baseline optimism fix)
  let mid_tier_regression_factor = 0;
  if (startKtcNorm >= 0.2 && startKtcNorm <= 0.6) { // 2000-6000 KTC range
    // How far below elite production?
    const eliteFpThreshold = 0.6; // ~240 FP
    const productionGap = Math.max(0, eliteFpThreshold - fpNorm);
    // Stronger regression for players closer to middle of range
    const rangeCenter = 0.4;
    const distanceFromCenter = Math.abs(startKtcNorm - rangeCenter) / 0.2;
    mid_tier_regression_factor = productionGap * Math.max(0.3, 1 - distanceFromCenter);
  }

  return {
    veteran_decline_risk,
    rb_age_penalty,
    wr_te_age_penalty,
    age_31_plus_flag,
    age_decline_signal,
    value_depreciation_risk,
    veteran_with_declining_fp,
    mid_tier_depreciation_signal,
    snap_pct_decline,
    starter_to_backup_risk,
    mid_tier_regression_factor,
  };
}

/**
 * Convert BiasCorrectionFeatures to array in consistent order
 */
export function biasCorrectionFeaturesToArray(features: BiasCorrectionFeatures): number[] {
  return BIAS_CORRECTION_FEATURE_NAMES.map(name => features[name]);
}

// ============================================
// Phase 2 Calibration Features (Fix Remaining Gaps)
// ============================================

import { Phase2CalibrationFeatures, PHASE2_FEATURE_NAMES } from './types.js';

/**
 * Extract Phase 2 calibration features to fix remaining prediction gaps:
 * - QB under-prediction (-270 pts avg)
 * - Veteran 31+ still over-predicted (+128 pts, 71% rate)
 * - Elite tier under-predicted (-602 pts)
 * - Tier-2 over-predicted (+370 pts, 76.9% rate)
 * - Health/injury asymmetry
 */
export function extractPhase2CalibrationFeatures(season: PlayerSeason, position: Position): Phase2CalibrationFeatures {
  const age = season.age;
  const startKtcNorm = normalizeKtc(season.start_ktc);
  const fpNorm = normalizeFP(season.fantasy_points, position);
  const gamesPlayed = season.games_played ?? 0;
  const yearsExp = season.years_exp ?? 0;
  const snapPct = season.snap_pct ?? 0.8;
  const fpPerGame = gamesPlayed > 0 ? (season.fantasy_points / gamesPlayed) / 25 : 0; // Normalized to ~0-1
  const priorFp = season.prior_year_fp ?? 0;
  const priorFpNorm = normalizeFP(priorFp, position);

  const isQb = position === 'QB';
  const isRb = position === 'RB';

  // Get age factor and cliff penalty from existing calculations
  const ageFactor = Math.max(0, Math.min((age - 21) / 15, 1.0));
  const cliffPenalty = getCliffYearsPenalty(age, position);

  // Get RB age penalty (already calculated in bias correction)
  const rbAgePenalty = isRb && age >= 27 ? Math.min((age - 27) / 3, 1.0) : 0;

  // Get KTC momentum from weekly data
  let ktcMomentum = 0;
  const weeklyKtc = season.weekly_ktc ?? [];
  if (weeklyKtc.length >= 12) {
    const ktcValues = weeklyKtc.filter((w: { ktc?: number }) => w.ktc).map((w: { ktc?: number }) => w.ktc!);
    if (ktcValues.length >= 12) {
      const earlyKtc = ktcValues.slice(0, 4).reduce((a: number, b: number) => a + b, 0) / 4;
      const lateKtc = ktcValues.slice(8, 12).reduce((a: number, b: number) => a + b, 0) / 4;
      ktcMomentum = Math.max(-1, Math.min((lateKtc - earlyKtc) / Math.max(earlyKtc, 100), 1));
    }
  }

  // --- Position-Specific Calibration (4 features) ---

  // 1. QB stability premium: Reduce age penalty by 50% for QBs
  const qb_stability_premium = isQb ? 0.5 * (1 - ageFactor) : 0;

  // 2. QB scarcity factor: Top-12 QB value floor protection
  const qb_scarcity_factor = (isQb && startKtcNorm > 0.7) ? 0.15 : 0;

  // 3. RB accelerated decline: 1.5x age penalty for RBs 28+
  const rb_accelerated_decline = (isRb && age >= 28) ? Math.min(1.5 * rbAgePenalty, 1.0) : 0;

  // 4. Position cliff multiplier: Position-specific exponential cliff
  const positionCliffMultipliers: Record<Position, number> = { QB: 0.8, RB: 1.5, WR: 1.2, TE: 1.1 };
  const position_cliff_multiplier = positionCliffMultipliers[position] * cliffPenalty;

  // --- Elite Tier Correction (3 features) ---

  // 5. Elite young upside: Bonus for elite players under 27
  const elite_young_upside = (startKtcNorm > 0.8 && age < 27) ? 0.15 : 0;

  // 6. Elite momentum amplifier: 1.5x weight on KTC trend for elite players
  const elite_momentum_amplifier = (startKtcNorm > 0.8) ? ktcMomentum * 1.5 : 0;

  // 7. Breakout trajectory: Identifies rapid value ascent (young player KTC jumped significantly)
  const breakout_trajectory = (age <= 25 && ktcMomentum > 0.1) ? 1.0 : 0;

  // --- Tier-2 Regression (3 features) ---

  // 8. Tier-2 hope discount: Base 15% regression risk for 4000-6000 KTC
  const tier2_hope_discount = (startKtcNorm >= 0.4 && startKtcNorm < 0.6) ? 0.15 : 0;

  // 9. Non-starter depreciation: Penalty for <70% snap share at mid value
  const non_starter_depreciation = (snapPct < 0.7 && startKtcNorm > 0.4) ? 0.1 : 0;

  // 10. One-hit wonder risk: First big season + age 26+ = regression signal
  const one_hit_wonder_risk = (age >= 26 && yearsExp <= 3 && fpNorm > 0.4 && priorFpNorm < 0.3) ? 0.2 : 0;

  // --- Health/Peak Signals (2 features) ---

  // 11. Peak season risk: High GP + high FP = potential ceiling/regression
  const peak_season_risk = (gamesPlayed >= 16 && fpPerGame > 0.6) ? 0.1 : 0;

  // 12. Buy low recovery: Injured young players have upside
  const buy_low_recovery = (gamesPlayed < 10 && age < 28 && startKtcNorm > 0.3) ? 0.1 : 0;

  return {
    qb_stability_premium,
    qb_scarcity_factor,
    rb_accelerated_decline,
    position_cliff_multiplier,
    elite_young_upside,
    elite_momentum_amplifier,
    breakout_trajectory,
    tier2_hope_discount,
    non_starter_depreciation,
    one_hit_wonder_risk,
    peak_season_risk,
    buy_low_recovery,
  };
}

/**
 * Convert Phase2CalibrationFeatures to array in consistent order
 */
export function phase2FeaturesToArray(features: Phase2CalibrationFeatures): number[] {
  return PHASE2_FEATURE_NAMES.map(name => features[name]);
}
