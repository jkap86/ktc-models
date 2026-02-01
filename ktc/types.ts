/**
 * KTC Prediction Model - Type Definitions
 */

// ============================================
// Training Data Types
// ============================================

// Weekly stat snapshot for a single week
export interface WeeklyStat {
  week: number;
  fantasy_points: number;
  games_played: number;  // 0 or 1
  snap_pct: number;      // Snap percentage (0-1)
}

// Weekly KTC snapshot
export interface WeeklyKtc {
  week: number;
  ktc: number;
  date: string;
}

// Derived weekly features (computed from weekly arrays)
export interface WeeklyDerivedFeatures {
  weekly_fp_cv: number;        // Coefficient of variation (std/mean) - 0 = consistent, 1 = volatile
  momentum_ratio: number;      // second_half_fp / first_half_fp - >0.5 = improving
  boom_rate: number;           // % of games with FP > 1.5x average
  bust_rate: number;           // % of games with FP < 0.5x average
  last_4_vs_season: number;    // Last 4 weeks avg / season avg - recent form
  max_games_missed_streak: number; // Longest consecutive missed games (normalized 0-1)
  ktc_weekly_volatility: number;   // Std dev of weekly KTC changes (normalized)
}

export interface PlayerSeason {
  year: number;
  age: number;
  years_exp: number;
  start_ktc: number;
  end_ktc: number;
  fantasy_points: number;
  games_played: number;
  ktc_30d_trend: number;
  ktc_90d_trend: number;
  // Weekly data arrays (NEW)
  weekly_stats?: WeeklyStat[];
  weekly_ktc?: WeeklyKtc[];
  // Derived weekly features (NEW)
  weekly_fp_cv?: number;
  momentum_ratio?: number;
  boom_rate?: number;
  bust_rate?: number;
  last_4_vs_season?: number;
  max_games_missed_streak?: number;
  ktc_weekly_volatility?: number;
  // Existing features
  prior_year_fp: number | null;        // Previous season fantasy points
  prior_year_games: number | null;     // Previous season games played
  fp_change_yoy: number | null;        // Year-over-year FP change %
  start_position_rank: number | null;  // Position rank at season start
  ktc_volatility: number;              // Std dev of daily KTC changes (90 days)
  is_breakout_candidate: number;       // Young player + low KTC + decent prior FP
  // New granular stats (for Random Forest)
  receptions?: number;
  targets?: number;
  receiving_yards?: number;
  receiving_tds?: number;
  carries?: number;
  rushing_yards?: number;
  rushing_tds?: number;
  passing_yards?: number;
  passing_tds?: number;
  interceptions?: number;
  // Advanced receiving stats (NEW)
  air_yards?: number;              // Total air yards (rec_air_yd)
  yards_after_catch?: number;      // Total YAC (rec_yac)
  drops?: number;                  // Dropped passes (rec_drop)
  receiving_first_downs?: number;  // First downs receiving (rec_fd)
  // Advanced rushing stats (NEW)
  rushing_first_downs?: number;    // First downs rushing (rush_fd)
  broken_tackles?: number;         // Broken tackles (rush_brkn_tkl)
  // Advanced passing stats (NEW)
  pass_attempts?: number;          // Pass attempts (pass_att)
  pass_completions?: number;       // Completions (pass_cmp)
  pass_sacks?: number;             // Times sacked (pass_sack)
  passing_first_downs?: number;    // First downs passing (pass_fd)
  pass_air_yards?: number;         // Air yards thrown (pass_air_yd)
  // Team-level context (NEW)
  team_pass_attempts?: number;     // Team pass attempts (tm_pass_att)
  team_rush_attempts?: number;     // Team rush attempts (tm_rush_att)
  // Derived efficiency metrics (NEW)
  target_share?: number;           // targets / team_pass_attempts
  rush_share?: number;             // carries / team_rush_attempts
  yac_per_reception?: number;      // yards_after_catch / receptions
  air_yards_per_target?: number;   // air_yards / targets
  completion_rate?: number;        // pass_completions / pass_attempts
  drop_rate?: number;              // drops / targets
  // Draft info
  draft_round?: number | null;
  draft_pick?: number | null;
  rookie_year?: number | null;  // Year player entered NFL (from Sleeper metadata)
  // Advanced metrics
  yards_per_target?: number;
  yards_per_carry?: number;
  // Snap count data
  offensive_snaps?: number;      // Player's offensive snaps
  team_offensive_snaps?: number; // Team's total offensive snaps
  snap_pct?: number;             // Player snaps / team snaps (0-1)
  prior_snap_pct?: number;       // Previous year's snap % (for decline detection)
  // Red zone stats
  red_zone_targets?: number;     // Red zone receiving targets
  red_zone_touches?: number;     // Total red zone touches (rush + rec targets)
  red_zone_tds?: number;         // Red zone touchdowns
  // Playoff stats
  playoff_games?: number;        // Playoff games played
  playoff_fp?: number;           // Playoff fantasy points
  // PFF Grades (0-100 scale)
  pff_overall_grade?: number;      // Overall PFF grade
  pff_receiving_grade?: number;    // Receiving grade (WR/TE/RB)
  pff_run_grade?: number;          // Rushing grade (RB)
  pff_pass_grade?: number;         // Passing grade (QB)
  pff_pass_block_grade?: number;   // Pass blocking grade (for TE evaluation)
  pff_prior_year_grade?: number;   // Previous season overall grade
  pff_weekly_grades?: number[];    // Weekly grades for volatility calc
  // PFF Skill Metrics
  pff_separation_pct?: number;     // WR route separation rate (0-1)
  pff_contested_catch_pct?: number; // Contested catch success rate (0-1)
  pff_elusive_rating?: number;     // RB elusiveness (broken tackles / attempts)
  pff_pressure_grade?: number;     // QB grade under pressure (0-100)
  pff_accuracy_grade?: number;     // QB adjusted accuracy grade (0-100)
  pff_total_snaps?: number;        // Total graded snaps (for confidence)
}

export interface TrainingPlayer {
  player_id: string;
  name: string;
  position: Position;
  seasons: PlayerSeason[];
}

export interface TrainingData {
  players: TrainingPlayer[];
  metadata: {
    generated_at: string;
    seasons: number[];
    player_count: number;
  };
}

// ============================================
// Model Types
// ============================================

export type Position = 'QB' | 'RB' | 'WR' | 'TE';

// Base features (used by all models)
export interface BaseModelFeatures {
  start_ktc: number;
  ktc_30d_trend: number;
  ktc_90d_trend: number;
  age_factor: number;
  years_exp_normalized: number;
  fp_normalized: number;
  games_played_factor: number;
  fp_per_game: number;
  // New features
  prior_fp_normalized: number;
  prior_fp_per_game: number;
  fp_per_game_change: number;
  fp_change_yoy: number;
  position_rank_normalized: number;
  ktc_volatility: number;
  is_breakout_candidate: number;
}

// Full features including position encoding (for global model)
export interface ModelFeatures extends BaseModelFeatures {
  is_qb: number;
  is_rb: number;
  is_wr: number;
  is_te: number;
}

// Projection model features (only features available for future projections)
export interface ProjectionModelFeatures {
  // Current state (known)
  start_ktc: number;           // Current KTC normalized
  age_factor: number;          // Derived from age + position
  years_exp_normalized: number;
  historical_snap_pct: number; // Career avg snap % (0-1)
  cliff_years_penalty: number; // Age penalty for older players
  // KTC momentum (known at season start)
  ktc_30d_trend: number;       // 30-day KTC trend (market momentum)
  ktc_90d_trend: number;       // 90-day KTC trend (stable momentum)
  // Draft capital (permanent)
  draft_round_value: number;   // Higher = better (1st round = 1.0, 7th = 0.14)
  draft_pick_value: number;    // Normalized inverse of pick (pick 1 = 1.0)
  // Position encoding
  is_qb: number;
  is_rb: number;
  is_wr: number;
  is_te: number;
  // User projection inputs
  projected_fp_normalized: number;  // Projected FP for season
  projected_games_factor: number;   // Projected games / 17
  // Breakout detection features
  baseline_fp_normalized: number;   // Historical avg FP normalized
  fp_improvement: number;           // projected_fp - baseline_fp (capped -0.5 to 1.0)
  breakout_potential: number;       // projected_fp * (1 - snap_pct), high for backup breakouts
  is_backup: number;                // 1 if snap_pct < 0.65, else 0
}

export const PROJECTION_FEATURE_NAMES: (keyof ProjectionModelFeatures)[] = [
  'start_ktc',
  'age_factor',
  'years_exp_normalized',
  'historical_snap_pct',
  'cliff_years_penalty',
  'ktc_30d_trend',       // NEW: Market momentum (30-day)
  'ktc_90d_trend',       // NEW: Market momentum (90-day)
  'draft_round_value',   // NEW: Draft capital (round)
  'draft_pick_value',    // NEW: Draft capital (pick)
  'is_qb',
  'is_rb',
  'is_wr',
  'is_te',
  'projected_fp_normalized',
  'projected_games_factor',
  'baseline_fp_normalized',
  'fp_improvement',
  'breakout_potential',
  'is_backup',
];

// Enhanced features for Random Forest model
export interface EnhancedModelFeatures extends BaseModelFeatures {
  // Position encoding
  is_qb: number;
  is_rb: number;
  is_wr: number;
  is_te: number;
  // Receiving stats (normalized)
  receptions_normalized: number;
  targets_normalized: number;
  receiving_yards_normalized: number;
  receiving_tds_normalized: number;
  yards_per_target: number;
  target_share: number;
  // Rushing stats (normalized)
  carries_normalized: number;
  rushing_yards_normalized: number;
  rushing_tds_normalized: number;
  yards_per_carry: number;
  // Passing stats (normalized, for QBs)
  passing_yards_normalized: number;
  passing_tds_normalized: number;
  interceptions_normalized: number;
  // Draft capital
  draft_round_value: number; // 8 - round (higher = better)
  draft_pick_value: number;  // Normalized inverse of pick
  // Enhanced age features
  age_fp_interaction: number;      // age_factor × fp_normalized
  cliff_years_penalty: number;     // Quadratic penalty for years past cliff age
  age_exp_gap: number;             // (age - 21) - years_exp, normalized
  // Snap count features
  snap_pct_normalized: number;     // Player snap % (0-1)
  fp_per_snap: number;             // FP efficiency per snap (normalized)
  // Dynasty premium features
  elite_youth_premium: number;     // High for young (< 27) + elite FP - captures dynasty value
  fp_trajectory: number;           // Positive if improving over prior year (momentum)
  // NEW: QB-specific features (4)
  qb_td_int_ratio: number;         // TD:INT ratio normalized (QBs only)
  qb_rushing_bonus: number;        // Mobile QB premium (QBs only)
  qb_age_premium: number;          // Young QB dynasty value (QBs only)
  qb_efficiency: number;           // Passing yards / interceptions (QBs only)
  // NEW: Elite tier features (4)
  is_elite_tier: number;           // 1 if start_ktc > 6000
  elite_age_interaction: number;   // Elite + young = premium
  elite_trajectory_interaction: number; // Elite momentum
  elite_volatility_dampener: number;    // Stability bonus for elite
  // NEW: Interaction & efficiency features (5)
  efficiency_volume: number;       // fp_per_snap × target_share
  workload_intensity: number;      // (carries + targets) / games / 20
  td_conversion_rate: number;      // (rec_tds + rush_tds) / touches
  trajectory_cliff_interaction: number; // trajectory × (1 - cliff_penalty)
  draft_performance_ratio: number; // draft_round_value × fp_normalized
  // Phase 2: Crash detection (4)
  yoy_decline_severity: number;       // Severe FP decline + age risk
  games_played_collapse: number;      // Sharp reduction in games
  gap_year_penalty: number;           // Missed season penalty
  qb_age_cliff_40plus: number;        // QBs 40+ special case
  // Phase 4: Partial season resilience
  elite_partial_season_resilience: number; // Elite players maintain value despite fewer games
  // Rookie year and red zone features (4)
  career_prime_factor: number;      // Young careers (2-4 years) are most valuable
  red_zone_targets_norm: number;    // Red zone targets normalized
  red_zone_touches_norm: number;    // Red zone touches normalized
  red_zone_efficiency_norm: number; // Red zone TDs / touches
  // Advanced receiving features (6)
  air_yards_normalized: number;     // Air yards normalized
  yac_normalized: number;           // Yards after catch normalized
  yac_per_rec_norm: number;         // YAC per reception normalized
  air_yards_per_tgt_norm: number;   // Air yards per target normalized
  drop_rate_normalized: number;     // Drop rate (inverted, lower is better)
  receiving_fd_norm: number;        // Receiving first downs normalized
  // Advanced rushing features (3)
  rushing_fd_norm: number;          // Rushing first downs normalized
  broken_tackles_norm: number;      // Broken tackles normalized
  rush_share_norm: number;          // Rush share normalized
  // Advanced passing features (3)
  completion_rate_norm: number;     // Completion rate normalized (55-70% → 0-1)
  sack_rate_norm: number;           // Sack rate (inverted, lower is better)
  passing_fd_norm: number;          // Passing first downs normalized
  // Weekly-derived features (7)
  weekly_fp_cv: number;             // Coefficient of variation (0=consistent, 1=volatile)
  momentum_ratio: number;           // >0.5 = improving season
  boom_rate: number;                // % of big games (FP > 1.5x avg)
  bust_rate: number;                // % of bad games (FP < 0.5x avg)
  last_4_vs_season: number;         // Recent form vs season avg
  max_games_missed_streak: number;  // Longest consecutive missed games (normalized)
  ktc_weekly_volatility: number;    // KTC week-to-week volatility
  // Team volume features (5)
  team_pass_factor: number;         // Team pass attempts / league avg
  team_rush_factor: number;         // Team rush attempts / league avg
  opportunity_ceiling: number;      // target_share × team_pass_factor
  rush_opportunity: number;         // carries_normalized × team_rush_factor
  team_volume_combined: number;     // (team_pass + team_rush) / 2
  // Snap trend features (3)
  snap_trend: number;               // Last 4 weeks snap % - first 4 weeks
  snap_collapse: number;            // Mid-season snap percentage drop
  snap_consistency: number;         // 1 - std(weekly snap %)
  // Weekly KTC market features (3)
  ktc_trend_acceleration: number;   // Is market accelerating or decelerating?
  mid_season_correction: number;    // Mid-season correction magnitude
  ktc_momentum: number;             // Late KTC vs early KTC
}

// Complete model interface with all 136 features (matches Python exactly)
export interface CompleteModelFeatures extends EnhancedModelFeatures, PFFModelFeatures, BiasCorrectionFeatures, Phase2CalibrationFeatures {}

export const BASE_FEATURE_NAMES: (keyof BaseModelFeatures)[] = [
  'start_ktc',
  'ktc_30d_trend',
  'ktc_90d_trend',
  'age_factor',
  'years_exp_normalized',
  'fp_normalized',
  'games_played_factor',
  'fp_per_game',
  'prior_fp_normalized',
  'prior_fp_per_game',
  'fp_per_game_change',
  'fp_change_yoy',
  'position_rank_normalized',
  'ktc_volatility',
  'is_breakout_candidate',
];

export const FEATURE_NAMES: (keyof ModelFeatures)[] = [
  ...BASE_FEATURE_NAMES,
  'is_qb',
  'is_rb',
  'is_wr',
  'is_te',
];

// COMPLETE 136 feature names matching Python train_optimized.py exactly
export const ENHANCED_FEATURE_NAMES: (keyof CompleteModelFeatures)[] = [
  // Base features (15)
  ...BASE_FEATURE_NAMES,
  // Position encoding (4)
  'is_qb',
  'is_rb',
  'is_wr',
  'is_te',
  // Receiving stats (6)
  'receptions_normalized',
  'targets_normalized',
  'receiving_yards_normalized',
  'receiving_tds_normalized',
  'yards_per_target',
  'target_share',
  // Rushing stats (4)
  'carries_normalized',
  'rushing_yards_normalized',
  'rushing_tds_normalized',
  'yards_per_carry',
  // Passing stats (3)
  'passing_yards_normalized',
  'passing_tds_normalized',
  'interceptions_normalized',
  // Draft capital (2)
  'draft_round_value',
  'draft_pick_value',
  // Enhanced age features (3)
  'age_fp_interaction',
  'cliff_years_penalty',
  'age_exp_gap',
  // Snap count features (2)
  'snap_pct_normalized',
  'fp_per_snap',
  // Dynasty premium features (2)
  'elite_youth_premium',
  'fp_trajectory',
  // QB-specific features (4)
  'qb_td_int_ratio',
  'qb_rushing_bonus',
  'qb_age_premium',
  'qb_efficiency',
  // Elite tier features (4)
  'is_elite_tier',
  'elite_age_interaction',
  'elite_trajectory_interaction',
  'elite_volatility_dampener',
  // Interaction & efficiency features (5)
  'efficiency_volume',
  'workload_intensity',
  'td_conversion_rate',
  'trajectory_cliff_interaction',
  'draft_performance_ratio',
  // Crash detection features (4)
  'yoy_decline_severity',
  'games_played_collapse',
  'gap_year_penalty',
  'qb_age_cliff_40plus',
  // Partial season resilience (1)
  'elite_partial_season_resilience',
  // Rookie year and red zone features (4)
  'career_prime_factor',
  'red_zone_targets_norm',
  'red_zone_touches_norm',
  'red_zone_efficiency_norm',
  // Advanced receiving features (6)
  'air_yards_normalized',
  'yac_normalized',
  'yac_per_rec_norm',
  'air_yards_per_tgt_norm',
  'drop_rate_normalized',
  'receiving_fd_norm',
  // Advanced rushing features (3)
  'rushing_fd_norm',
  'broken_tackles_norm',
  'rush_share_norm',
  // Advanced passing features (3)
  'completion_rate_norm',
  'sack_rate_norm',
  'passing_fd_norm',
  // Weekly-derived features (7)
  'weekly_fp_cv',
  'momentum_ratio',
  'boom_rate',
  'bust_rate',
  'last_4_vs_season',
  'max_games_missed_streak',
  'ktc_weekly_volatility',
  // Team volume features (5)
  'team_pass_factor',
  'team_rush_factor',
  'opportunity_ceiling',
  'rush_opportunity',
  'team_volume_combined',
  // Snap trend features (3)
  'snap_trend',
  'snap_collapse',
  'snap_consistency',
  // Weekly KTC market features (3)
  'ktc_trend_acceleration',
  'mid_season_correction',
  'ktc_momentum',
  // PFF features (20)
  'pff_grade_normalized',
  'pff_has_data',
  'pff_grade_confidence',
  'pff_position_grade',
  'pff_grade_divergence',
  'pff_grade_trajectory',
  'pff_wr_separation',
  'pff_wr_contested_catch',
  'pff_rb_elusive_rating',
  'pff_rb_receiving_grade',
  'pff_qb_accuracy',
  'pff_qb_pressure_grade',
  'pff_grade_volatility',
  'pff_youth_premium',
  'pff_decline_alert',
  'pff_grade_snap_divergence',
  'pff_elite_indicator',
  'pff_bust_risk',
  'pff_breakout_probability',
  'pff_dynasty_score',
  // Bias correction features (11)
  'veteran_decline_risk',
  'rb_age_penalty',
  'wr_te_age_penalty',
  'age_31_plus_flag',
  'age_decline_signal',
  'value_depreciation_risk',
  'veteran_with_declining_fp',
  'mid_tier_depreciation_signal',
  'snap_pct_decline',
  'starter_to_backup_risk',
  'mid_tier_regression_factor',
  // Phase 2 calibration features (12)
  'qb_stability_premium',
  'qb_scarcity_factor',
  'rb_accelerated_decline',
  'position_cliff_multiplier',
  'elite_young_upside',
  'elite_momentum_amplifier',
  'breakout_trajectory',
  'tier2_hope_discount',
  'non_starter_depreciation',
  'one_hit_wonder_risk',
  'peak_season_risk',
  'buy_low_recovery',
];

// PFF-based features for improved breakout/bust detection
export interface PFFModelFeatures {
  // Core grades (Tier 1)
  pff_grade_normalized: number;      // Overall grade (0-100 → 0-1)
  pff_has_data: number;              // Missing indicator (0 or 1)
  pff_grade_confidence: number;      // snaps / 500 (reliability signal)
  pff_position_grade: number;        // Position-specific grade (pass/run/recv)
  // Derived features (Tier 1 - most valuable)
  pff_grade_divergence: number;      // (grade - production) → BREAKOUT DETECTOR
  pff_grade_trajectory: number;      // YoY grade change → career arc
  // Tier 2: Position-specific
  pff_wr_separation: number;         // Route separation rate
  pff_wr_contested_catch: number;    // Contested catch success rate
  pff_rb_elusive_rating: number;     // Broken tackles per attempt
  pff_rb_receiving_grade: number;    // RB pass-catching grade
  pff_qb_accuracy: number;           // Adjusted accuracy grade
  pff_qb_pressure_grade: number;     // Performance under pressure
  // Tier 3: Derived/Composite
  pff_grade_volatility: number;      // std(weekly_grades) / 20
  pff_youth_premium: number;         // grade × youth_factor
  pff_decline_alert: number;         // prior_grade - current > 10
  pff_grade_snap_divergence: number; // High grade + low snaps = underutilized
  pff_elite_indicator: number;       // Grade > 85 (1 or 0)
  pff_bust_risk: number;             // Declining + old + high KTC
  pff_breakout_probability: number;  // Multi-factor breakout score
  pff_dynasty_score: number;         // Combined dynasty value signal
}

export const PFF_FEATURE_NAMES: (keyof PFFModelFeatures)[] = [
  // Core grades
  'pff_grade_normalized',
  'pff_has_data',
  'pff_grade_confidence',
  'pff_position_grade',
  // Derived features
  'pff_grade_divergence',
  'pff_grade_trajectory',
  // Position-specific
  'pff_wr_separation',
  'pff_wr_contested_catch',
  'pff_rb_elusive_rating',
  'pff_rb_receiving_grade',
  'pff_qb_accuracy',
  'pff_qb_pressure_grade',
  // Composite
  'pff_grade_volatility',
  'pff_youth_premium',
  'pff_decline_alert',
  'pff_grade_snap_divergence',
  'pff_elite_indicator',
  'pff_bust_risk',
  'pff_breakout_probability',
  'pff_dynasty_score',
];

// Bias Correction Features (11 features to fix over-prediction)
export interface BiasCorrectionFeatures {
  // Strong age penalties
  veteran_decline_risk: number;     // Age risk × decline amplifier × production damper
  rb_age_penalty: number;           // (age - 27) / 3 for RBs, amplified by carries
  wr_te_age_penalty: number;        // (age - 30) / 4 for WR/TE
  age_31_plus_flag: number;         // Binary: 1 if age >= 31
  // Depreciation features
  age_decline_signal: number;       // Age component + FP decline component
  value_depreciation_risk: number;  // cliff_risk + value_risk + decline_risk + trajectory_risk
  veteran_with_declining_fp: number; // Binary: 1 if age >= 31 and FP declining
  mid_tier_depreciation_signal: number; // 0.3 base × age amplifier × range factor (2000-6000 KTC)
  // Role stability features
  snap_pct_decline: number;         // (prior_snap - current_snap) * 2
  starter_to_backup_risk: number;   // Age risk + decline risk + marginal starter risk
  // Baseline optimism fix
  mid_tier_regression_factor: number; // production_gap × (1 - distance_from_center) for 2000-6000 KTC
}

export const BIAS_CORRECTION_FEATURE_NAMES: (keyof BiasCorrectionFeatures)[] = [
  'veteran_decline_risk',
  'rb_age_penalty',
  'wr_te_age_penalty',
  'age_31_plus_flag',
  'age_decline_signal',
  'value_depreciation_risk',
  'veteran_with_declining_fp',
  'mid_tier_depreciation_signal',
  'snap_pct_decline',
  'starter_to_backup_risk',
  'mid_tier_regression_factor',
];

// Phase 2 Calibration Features (12 features to fix remaining gaps)
export interface Phase2CalibrationFeatures {
  // Position-specific calibration (4)
  qb_stability_premium: number;      // 0.5 * (1 - age_factor) for QBs
  qb_scarcity_factor: number;        // 0.15 if QB and KTC > 7000
  rb_accelerated_decline: number;    // 1.5 * rb_age_penalty for RBs 28+
  position_cliff_multiplier: number; // Position-specific cliff penalty multiplier
  // Elite tier correction (3)
  elite_young_upside: number;        // 0.15 if KTC > 8000 and age < 27
  elite_momentum_amplifier: number;  // ktc_momentum * 1.5 for elite players
  breakout_trajectory: number;       // 1.0 if age <= 25 and KTC jumped significantly
  // Tier-2 regression (3)
  tier2_hope_discount: number;       // 0.15 if KTC 4000-6000
  non_starter_depreciation: number;  // 0.1 if snap < 70% and KTC > 4000
  one_hit_wonder_risk: number;       // 0.2 if first big season + age 26+
  // Health/peak signals (2)
  peak_season_risk: number;          // 0.1 if GP >= 16 and FP > 15/game
  buy_low_recovery: number;          // 0.1 if GP < 10 and age < 28
}

export const PHASE2_FEATURE_NAMES: (keyof Phase2CalibrationFeatures)[] = [
  'qb_stability_premium',
  'qb_scarcity_factor',
  'rb_accelerated_decline',
  'position_cliff_multiplier',
  'elite_young_upside',
  'elite_momentum_amplifier',
  'breakout_trajectory',
  'tier2_hope_discount',
  'non_starter_depreciation',
  'one_hit_wonder_risk',
  'peak_season_risk',
  'buy_low_recovery',
];

export interface Coefficients {
  weights: Record<keyof ModelFeatures, number>;
  bias: number;
  metadata: {
    trained_at: string;
    r2_score: number;
    mae: number;
    sample_count: number;
  };
}

// Position-specific coefficients
export interface PositionCoefficients {
  weights: Record<keyof BaseModelFeatures, number>;
  bias: number;
  metadata: {
    trained_at: string;
    r2_score: number;
    mae: number;
    sample_count: number;
    position: Position;
  };
}

// Combined model coefficients file
export interface AllCoefficients {
  global: Coefficients;
  byPosition: Record<Position, PositionCoefficients>;
}

// ============================================
// Prediction Types
// ============================================

export interface PredictionInput {
  player_id: string;
  current_ktc: number;
  position: Position;
  age: number;
  years_exp: number;
  ktc_30d_trend: number;
  ktc_90d_trend: number;
  projected_fantasy_points: number;
  projected_games_played: number;
  // Existing optional inputs
  prior_year_fp?: number;
  current_position_rank?: number;
  ktc_volatility?: number;
  // New granular stats for Random Forest
  receptions?: number;
  targets?: number;
  receiving_yards?: number;
  receiving_tds?: number;
  carries?: number;
  rushing_yards?: number;
  rushing_tds?: number;
  passing_yards?: number;
  passing_tds?: number;
  interceptions?: number;
  target_share?: number;
  // Draft info
  draft_round?: number;
  draft_pick?: number;
  // PFF grades (optional - improves breakout/bust detection)
  pff_overall_grade?: number;      // 0-100
  pff_receiving_grade?: number;    // 0-100
  pff_run_grade?: number;          // 0-100
  pff_pass_grade?: number;         // 0-100
  pff_prior_year_grade?: number;   // 0-100 (previous season)
  pff_separation_pct?: number;     // 0-1
  pff_contested_catch_pct?: number; // 0-1
  pff_elusive_rating?: number;     // 0-1
  pff_pressure_grade?: number;     // 0-100
  pff_accuracy_grade?: number;     // 0-100
  pff_total_snaps?: number;        // For confidence calculation
}

export interface FeatureContribution {
  feature: string;
  value: number;
  weight: number;
  contribution: number;
}

export interface PredictionResult {
  predicted_ktc: number;
  predicted_change: number;
  predicted_change_percent: number;
  feature_contributions: FeatureContribution[];
  model_used: 'global' | 'random-forest' | Position;
  confidence: 'high' | 'medium' | 'low';
}

// ============================================
// Database/API Types
// ============================================

export interface KtcHistoryRow {
  player_id: string;
  date: string;
  value: number;
  overall_rank: number | null;
  position_rank: number | null;
}

export interface SleeperPlayerStats {
  player_id: string;
  stats: Record<string, number>;
  player?: { team: string };
}

export interface AllplayerInfo {
  player_id: string;
  full_name: string;
  first_name: string;
  last_name: string;
  position: string;
  team: string;
  age: number;
  years_exp: number;
  active: boolean;
  // Draft info (may be present in allplayers data)
  draft_round?: number;
  draft_pick?: number;
  draft_slot?: number;
  // Metadata from Sleeper API (contains rookie_year)
  metadata?: {
    rookie_year?: string;
    [key: string]: unknown;
  };
}

// Random Forest model weights
export interface RandomForestCoefficients {
  trees: unknown[]; // Serialized tree structures
  nFeatures: number;
  featureImportances: number[];
  options: {
    nEstimators?: number;
    maxDepth?: number;
    minSamplesLeaf?: number;
  };
  metadata: {
    trained_at: string;
    r2_score: number;
    mae: number;
    sample_count: number;
    model_type: 'random_forest';
  };
}

// ============================================
// Constants
// ============================================

export const KTC_MAX_VALUE = 9999;
export const MAX_YEARS_EXP = 10;
export const GAMES_PER_SEASON = 17;
export const MAX_POSITION_RANK = 100;

// Position-specific fantasy point thresholds for normalization
export const FP_THRESHOLDS: Record<Position, { elite: number; average: number; min: number }> = {
  QB: { elite: 350, average: 250, min: 150 },
  RB: { elite: 250, average: 150, min: 80 },
  WR: { elite: 250, average: 150, min: 80 },
  TE: { elite: 200, average: 120, min: 60 },
};

// Position-specific age curves (peak age range)
export const AGE_CURVES: Record<Position, { peakStart: number; peakEnd: number; careerEnd: number }> = {
  QB: { peakStart: 28, peakEnd: 34, careerEnd: 42 },
  RB: { peakStart: 23, peakEnd: 27, careerEnd: 32 },
  WR: { peakStart: 25, peakEnd: 29, careerEnd: 35 },
  TE: { peakStart: 26, peakEnd: 30, careerEnd: 36 },
};

// Position-specific cliff ages (where value drops sharply)
export const AGE_CLIFFS: Record<Position, number> = {
  QB: 35,  // Historical QB cliff age
  RB: 27,  // Notorious RB cliff
  WR: 30,  // WR decline point
  TE: 31,  // TE decline point
};

// Breakout candidate thresholds by position
export const BREAKOUT_THRESHOLDS: Record<Position, { maxAge: number; maxKtc: number; minPriorFP: number }> = {
  QB: { maxAge: 26, maxKtc: 3000, minPriorFP: 100 },
  RB: { maxAge: 25, maxKtc: 3500, minPriorFP: 50 },
  WR: { maxAge: 26, maxKtc: 3000, minPriorFP: 50 },
  TE: { maxAge: 27, maxKtc: 2500, minPriorFP: 40 },
};

// Stat thresholds for normalizing new features (elite = ~top 5 at position)
export const STAT_THRESHOLDS = {
  receptions: { elite: 100, average: 60, max: 130 },       // WR/TE thresholds
  targets: { elite: 150, average: 90, max: 200 },
  receiving_yards: { elite: 1200, average: 700, max: 1800 },
  receiving_tds: { elite: 10, average: 5, max: 15 },
  carries: { elite: 280, average: 180, max: 400 },         // RB thresholds
  rushing_yards: { elite: 1200, average: 700, max: 1800 },
  rushing_tds: { elite: 12, average: 6, max: 18 },
  passing_yards: { elite: 4500, average: 3500, max: 5500 }, // QB thresholds
  passing_tds: { elite: 35, average: 25, max: 50 },
  interceptions: { elite: 8, average: 12, max: 20 },        // Lower is better
  yards_per_target: { elite: 10, average: 7, max: 14 },
  yards_per_carry: { elite: 5.0, average: 4.0, max: 6.5 },
  target_share: { elite: 0.25, average: 0.15, max: 0.35 },
  // Snap count thresholds
  snap_pct: { elite: 0.85, average: 0.60, max: 1.0 },           // % of team snaps
  fp_per_snap: { elite: 0.35, average: 0.20, max: 0.50 },       // FP per snap (elite ~0.35 for skill positions)
};

// Draft value calculation
export const DRAFT_VALUE = {
  maxRound: 7,
  maxPick: 256,
};
