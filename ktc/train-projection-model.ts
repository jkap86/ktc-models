/**
 * Train Projection Model for KTC Predictor
 *
 * This model is specifically designed for the projection chart, using only
 * features that are available for future projections:
 * - Current KTC (known)
 * - Age/position factors (known)
 * - Historical snap % (from chart data)
 * - Baseline FP (historical avg)
 * - Projected FP (user input)
 * - Projected games (user input)
 * - Breakout detection features
 *
 * Run with: npx tsx models/ktc/train-projection-model.ts
 */

import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

import type { TrainingData, Position, ProjectionModelFeatures } from './types.js';
import { PROJECTION_FEATURE_NAMES, KTC_MAX_VALUE, AGE_CLIFFS, GAMES_PER_SEASON, FP_THRESHOLDS, AGE_CURVES } from './types.js';
import { RandomForest } from './random-forest.js';

// ESM __dirname equivalent
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

/**
 * Normalize KTC to 0-1
 */
function normalizeKtc(ktc: number): number {
  return Math.min(Math.max(ktc / KTC_MAX_VALUE, 0), 1);
}

/**
 * Get age factor (same as features.ts)
 */
function getAgeFactor(age: number, position: Position): number {
  const curve = AGE_CURVES[position];

  if (age >= curve.peakStart && age <= curve.peakEnd) {
    return 1.0;
  } else if (age < curve.peakStart) {
    const minAge = 21;
    const range = curve.peakStart - minAge;
    const progress = (age - minAge) / range;
    return 0.5 + (progress * 0.5);
  } else {
    const range = curve.careerEnd - curve.peakEnd;
    const decline = (age - curve.peakEnd) / range;
    return Math.max(1.0 - (decline * decline), 0);
  }
}

/**
 * Get cliff years penalty (same as features.ts)
 */
function getCliffYearsPenalty(age: number, position: Position): number {
  const cliff = AGE_CLIFFS[position];
  if (age < cliff) return 0;
  const yearsOver = age - cliff;
  return Math.min((yearsOver / 2) ** 2, 1);
}

/**
 * Normalize years exp (0-10 range)
 */
function normalizeYearsExp(yearsExp: number): number {
  return Math.min(yearsExp / 10, 1);
}

/**
 * Normalize FP based on position thresholds
 */
function normalizeFP(fp: number, position: Position): number {
  const thresholds = FP_THRESHOLDS[position];

  if (fp >= thresholds.elite) {
    return Math.min(1.0 + ((fp - thresholds.elite) / thresholds.elite) * 0.2, 1.2);
  } else if (fp >= thresholds.average) {
    const range = thresholds.elite - thresholds.average;
    return 0.5 + ((fp - thresholds.average) / range) * 0.5;
  } else if (fp >= thresholds.min) {
    const range = thresholds.average - thresholds.min;
    return ((fp - thresholds.min) / range) * 0.5;
  } else {
    return Math.max(fp / thresholds.min * 0.25, 0);
  }
}

/**
 * Encode position as one-hot
 */
function encodePosition(position: Position): { is_qb: number; is_rb: number; is_wr: number; is_te: number } {
  return {
    is_qb: position === 'QB' ? 1 : 0,
    is_rb: position === 'RB' ? 1 : 0,
    is_wr: position === 'WR' ? 1 : 0,
    is_te: position === 'TE' ? 1 : 0,
  };
}

/**
 * Calculate draft round value (higher = better capital)
 * 1st round = 1.0, 7th round = 0.14, undrafted = 0.5
 */
function calcDraftRoundValue(round: number | null | undefined): number {
  if (round === null || round === undefined || round === 0) return 0.5; // Undrafted gets middle value
  return Math.max(0, (7 - round + 1) / 7);
}

/**
 * Calculate draft pick value (normalized inverse)
 * Pick 1 = 1.0, Pick 256 = ~0, undrafted = 0.5
 */
function calcDraftPickValue(pick: number | null | undefined): number {
  if (pick === null || pick === undefined || pick === 0) return 0.5; // Undrafted
  return Math.max(0, 1 - (pick - 1) / 256);
}

/**
 * Extract projection features from a season
 * For training: we use actual season data to simulate projections
 */
function extractProjectionFeatures(
  startKtc: number,
  age: number,
  yearsExp: number,
  position: Position,
  historicalSnapPct: number,
  baselineFP: number, // Historical average FP
  projectedFP: number,
  projectedGames: number,
  ktc30dTrend: number,    // NEW: 30-day KTC trend
  ktc90dTrend: number,    // NEW: 90-day KTC trend
  draftRound: number | null | undefined,  // NEW: Draft round
  draftPick: number | null | undefined    // NEW: Draft pick
): ProjectionModelFeatures {
  const positionEncoding = encodePosition(position);
  const projectedFpNormalized = normalizeFP(projectedFP, position);
  const baselineFpNormalized = normalizeFP(baselineFP, position);

  // Calculate fp_improvement: how much better than baseline (capped -0.5 to 1.0)
  const rawImprovement = projectedFpNormalized - baselineFpNormalized;
  const fpImprovement = Math.max(-0.5, Math.min(rawImprovement, 1.0));

  // Breakout potential: high projected FP + low snap % = high breakout potential
  // This feature is designed to capture backup-to-starter transitions
  const breakoutPotential = projectedFpNormalized * (1 - historicalSnapPct);

  // Is backup: binary flag for low snap %
  const isBackup = historicalSnapPct < 0.65 ? 1 : 0;

  // Draft capital features
  const draftRoundValue = calcDraftRoundValue(draftRound);
  const draftPickValue = calcDraftPickValue(draftPick);

  return {
    start_ktc: normalizeKtc(startKtc),
    age_factor: getAgeFactor(age, position),
    years_exp_normalized: normalizeYearsExp(yearsExp),
    historical_snap_pct: historicalSnapPct,
    cliff_years_penalty: getCliffYearsPenalty(age, position),
    ktc_30d_trend: ktc30dTrend,       // NEW
    ktc_90d_trend: ktc90dTrend,       // NEW
    draft_round_value: draftRoundValue, // NEW
    draft_pick_value: draftPickValue,   // NEW
    ...positionEncoding,
    projected_fp_normalized: projectedFpNormalized,
    projected_games_factor: Math.min(projectedGames / GAMES_PER_SEASON, 1),
    baseline_fp_normalized: baselineFpNormalized,
    fp_improvement: fpImprovement,
    breakout_potential: breakoutPotential,
    is_backup: isBackup,
  };
}

/**
 * Convert features to array
 */
function featuresToArray(features: ProjectionModelFeatures): number[] {
  return PROJECTION_FEATURE_NAMES.map(name => features[name]);
}

/**
 * Load training data
 */
function loadTrainingData(): TrainingData {
  const dataPath = path.resolve(__dirname, 'data/training-data.json');
  return JSON.parse(fs.readFileSync(dataPath, 'utf-8'));
}

/**
 * Main training function
 */
function main(): void {
  console.log('Loading training data...');
  const trainingData = loadTrainingData();

  // Prepare training samples
  const X: number[][] = [];
  const y: number[] = [];

  console.log(`Processing ${trainingData.players.length} players...`);

  for (const player of trainingData.players) {
    const position = player.position as Position;

    // Calculate historical snap % for this player (average across all seasons)
    const seasonsWithSnaps = player.seasons.filter(s => s.snap_pct !== undefined && s.snap_pct > 0);
    const historicalSnapPct = seasonsWithSnaps.length > 0
      ? seasonsWithSnaps.reduce((sum, s) => sum + (s.snap_pct || 0), 0) / seasonsWithSnaps.length
      : 0.8; // Default to 80% if no snap data

    // Calculate historical average FP per game for baseline
    const totalFP = player.seasons.reduce((sum, s) => sum + s.fantasy_points, 0);
    const totalGames = player.seasons.reduce((sum, s) => sum + s.games_played, 0);
    const historicalFpPerGame = totalGames > 0 ? totalFP / totalGames : 0;
    const baselineFP = historicalFpPerGame * GAMES_PER_SEASON; // Annualized baseline

    for (const season of player.seasons) {
      // Skip if missing essential data
      if (season.start_ktc <= 0 || season.end_ktc <= 0) continue;
      if (season.games_played < 1) continue;

      // For training: use actual FP as "projected" FP
      // This teaches the model the relationship between FP and end KTC
      const features = extractProjectionFeatures(
        season.start_ktc,
        season.age,
        season.years_exp,
        position,
        historicalSnapPct,
        baselineFP,
        season.fantasy_points,
        season.games_played,
        season.ktc_30d_trend,   // NEW: KTC momentum
        season.ktc_90d_trend,   // NEW: KTC momentum
        season.draft_round,     // NEW: Draft capital
        season.draft_pick       // NEW: Draft capital
      );

      X.push(featuresToArray(features));
      y.push(normalizeKtc(season.end_ktc)); // Target: normalized end KTC
    }
  }

  console.log(`\nPrepared ${X.length} training samples`);
  console.log(`Features per sample: ${PROJECTION_FEATURE_NAMES.length}`);

  // Train Random Forest
  console.log('\nTraining Random Forest...');
  const rf = new RandomForest({
    nEstimators: 100,
    maxDepth: 12,
    minSamplesLeaf: 3,
    maxFeatures: 'sqrt',
  });

  rf.train(X, y, true);

  // Evaluate
  const r2 = rf.score(X, y);
  const mae = rf.mae(X, y);
  const rmse = rf.rmse(X, y);

  console.log('\n=== Training Results ===');
  console.log(`R² Score: ${r2.toFixed(4)}`);
  console.log(`MAE (normalized): ${mae.toFixed(4)} (${Math.round(mae * KTC_MAX_VALUE)} KTC)`);
  console.log(`RMSE (normalized): ${rmse.toFixed(4)} (${Math.round(rmse * KTC_MAX_VALUE)} KTC)`);

  // Feature importances
  console.log('\n=== Feature Importances ===');
  const importances = rf.getFeatureImportanceRanking(PROJECTION_FEATURE_NAMES);
  for (const { feature, importance } of importances) {
    const bar = '█'.repeat(Math.round(importance * 50));
    console.log(`  ${feature.padEnd(25)} ${(importance * 100).toFixed(1).padStart(5)}% ${bar}`);
  }

  // Save model weights
  const weights = rf.exportWeights();
  const outputPath = path.resolve(__dirname, 'coefficients-projection.json');

  const output = {
    weights,
    metadata: {
      trained_at: new Date().toISOString(),
      r2_score: r2,
      mae: mae,
      sample_count: X.length,
      model_type: 'random_forest_projection',
      feature_names: PROJECTION_FEATURE_NAMES,
    },
  };

  fs.writeFileSync(outputPath, JSON.stringify(output, null, 2));
  console.log(`\nModel saved to: ${outputPath}`);

  // Test predictions for sanity check
  console.log('\n=== Sample Predictions ===');
  // Test cases now include baseline FP, KTC trends, and draft capital
  const testCases = [
    { name: 'Young starter elite', startKtc: 5000, age: 24, yearsExp: 2, position: 'WR' as Position, snapPct: 0.85, baselineFp: 180, fp: 250, games: 17, ktc30d: 0.05, ktc90d: 0.08, draftRnd: 1, draftPick: 15 },
    { name: 'Young backup breakout', startKtc: 2000, age: 24, yearsExp: 2, position: 'WR' as Position, snapPct: 0.35, baselineFp: 50, fp: 200, games: 17, ktc30d: 0.15, ktc90d: 0.20, draftRnd: 2, draftPick: 45 },
    { name: 'Backup big breakout', startKtc: 1500, age: 25, yearsExp: 3, position: 'WR' as Position, snapPct: 0.30, baselineFp: 40, fp: 220, games: 17, ktc30d: 0.25, ktc90d: 0.30, draftRnd: 3, draftPick: 80 },
    { name: 'Aging starter good', startKtc: 6000, age: 30, yearsExp: 8, position: 'WR' as Position, snapPct: 0.90, baselineFp: 200, fp: 180, games: 17, ktc30d: -0.05, ktc90d: -0.02, draftRnd: 1, draftPick: 10 },
    { name: 'Aging starter elite', startKtc: 6000, age: 30, yearsExp: 8, position: 'WR' as Position, snapPct: 0.90, baselineFp: 200, fp: 280, games: 17, ktc30d: 0.02, ktc90d: 0.05, draftRnd: 1, draftPick: 5 },
    { name: 'RB pre-cliff', startKtc: 7000, age: 25, yearsExp: 3, position: 'RB' as Position, snapPct: 0.80, baselineFp: 200, fp: 220, games: 17, ktc30d: 0.03, ktc90d: 0.06, draftRnd: 1, draftPick: 20 },
    { name: 'RB post-cliff', startKtc: 5000, age: 29, yearsExp: 7, position: 'RB' as Position, snapPct: 0.75, baselineFp: 180, fp: 180, games: 17, ktc30d: -0.08, ktc90d: -0.10, draftRnd: 2, draftPick: 35 },
    { name: 'QB backup breakout', startKtc: 1000, age: 26, yearsExp: 3, position: 'QB' as Position, snapPct: 0.20, baselineFp: 50, fp: 320, games: 17, ktc30d: 0.20, ktc90d: 0.25, draftRnd: 1, draftPick: 8 },
  ];

  for (const tc of testCases) {
    const features = extractProjectionFeatures(
      tc.startKtc,
      tc.age,
      tc.yearsExp,
      tc.position,
      tc.snapPct,
      tc.baselineFp,
      tc.fp,
      tc.games,
      tc.ktc30d,    // NEW
      tc.ktc90d,    // NEW
      tc.draftRnd,  // NEW
      tc.draftPick  // NEW
    );
    const predictedNorm = rf.predict(featuresToArray(features));
    const predictedKtc = Math.round(predictedNorm * KTC_MAX_VALUE);
    const change = predictedKtc - tc.startKtc;
    const changePercent = ((change / tc.startKtc) * 100).toFixed(1);
    console.log(`  ${tc.name.padEnd(25)} Start: ${tc.startKtc} -> Predicted: ${predictedKtc} (${change >= 0 ? '+' : ''}${changePercent}%)`);
  }
}

main();
