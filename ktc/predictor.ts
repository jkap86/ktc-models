/**
 * KTC Prediction Model - Predictor Class
 *
 * Makes predictions using trained models (global or position-specific).
 */

import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

import type {
  AllCoefficients,
  PredictionInput,
  PredictionResult,
  FeatureContribution,
  Position,
  PlayerSeason,
  BaseModelFeatures,
  ModelFeatures,
  EnhancedModelFeatures,
} from './types.js';
import { BASE_FEATURE_NAMES, FEATURE_NAMES, ENHANCED_FEATURE_NAMES, BREAKOUT_THRESHOLDS, KTC_MAX_VALUE } from './types.js';
import {
  extractFeatures,
  extractBaseFeatures,
  extractEnhancedFeatures,
  featuresToArray,
  baseFeaturestoArray,
  enhancedFeaturesToArray,
} from './features.js';
import { LinearRegression } from './linear-regression.js';
import { RandomForest } from './random-forest.js';

// ESM __dirname equivalent
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export type ModelType = 'linear' | 'random-forest';

export class KtcPredictor {
  private coefficients: AllCoefficients | null = null;
  private globalModel: LinearRegression | null = null;
  private positionModels: Map<Position, LinearRegression> = new Map();

  // Random Forest model
  private rfModel: RandomForest | null = null;
  private rfFeatureNames: string[] = [];
  private rfMetadata: { r2_score: number; mae: number; rmse: number } | null = null;

  // Default model type to use
  private preferredModel: ModelType = 'random-forest';

  constructor(coefficientsPath?: string, rfCoefficientsPath?: string) {
    const defaultLrPath = path.resolve(__dirname, 'coefficients.json');
    const defaultRfPath = path.resolve(__dirname, 'coefficients-rf.json');

    const lrPath = coefficientsPath || defaultLrPath;
    const rfPath = rfCoefficientsPath || defaultRfPath;

    // Load Linear Regression model
    if (fs.existsSync(lrPath)) {
      this.loadCoefficients(lrPath);
    }

    // Load Random Forest model
    if (fs.existsSync(rfPath)) {
      this.loadRfCoefficients(rfPath);
    }
  }

  /**
   * Set the preferred model type for predictions
   */
  setPreferredModel(modelType: ModelType): void {
    this.preferredModel = modelType;
  }

  /**
   * Get the current preferred model type
   */
  getPreferredModel(): ModelType {
    return this.preferredModel;
  }

  /**
   * Load coefficients from JSON file
   */
  private loadCoefficients(filePath: string): void {
    const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    this.coefficients = data;

    // Load global model
    this.globalModel = new LinearRegression();
    const globalWeights = FEATURE_NAMES.map(name => data.global.weights[name]);
    this.globalModel.loadWeights({
      weights: globalWeights,
      bias: data.global.bias,
    });

    // Load position-specific models
    const positions: Position[] = ['QB', 'RB', 'WR', 'TE'];
    for (const pos of positions) {
      if (data.byPosition && data.byPosition[pos]) {
        const model = new LinearRegression();
        const weights = BASE_FEATURE_NAMES.map(name => data.byPosition[pos].weights[name]);
        model.loadWeights({
          weights,
          bias: data.byPosition[pos].bias,
        });
        this.positionModels.set(pos, model);
      }
    }
  }

  /**
   * Load Random Forest coefficients from JSON file
   */
  private loadRfCoefficients(filePath: string): void {
    const data = JSON.parse(fs.readFileSync(filePath, 'utf-8'));

    this.rfModel = new RandomForest();
    this.rfModel.loadWeights(data.weights);
    this.rfFeatureNames = data.featureNames || ENHANCED_FEATURE_NAMES;
    this.rfMetadata = data.metadata;
  }

  /**
   * Check if Random Forest model is loaded
   */
  isRfModelLoaded(): boolean {
    return this.rfModel !== null;
  }

  /**
   * Get Random Forest model metadata
   */
  getRfMetadata(): { r2_score: number; mae: number; rmse: number } | null {
    return this.rfMetadata;
  }

  /**
   * Check if model is loaded
   */
  isModelLoaded(): boolean {
    return this.coefficients !== null && this.globalModel !== null;
  }

  /**
   * Get model metadata
   */
  getMetadata(): AllCoefficients['global']['metadata'] | null {
    return this.coefficients?.global?.metadata || null;
  }

  /**
   * Get position model metadata
   */
  getPositionMetadata(position: Position): { r2_score: number; mae: number; sample_count: number } | null {
    return this.coefficients?.byPosition?.[position]?.metadata || null;
  }

  /**
   * Convert prediction input to PlayerSeason format for feature extraction
   */
  private inputToSeason(input: PredictionInput): PlayerSeason {
    // Determine if this is a breakout candidate
    const thresholds = BREAKOUT_THRESHOLDS[input.position];
    const isBreakout =
      input.age <= thresholds.maxAge &&
      input.current_ktc <= thresholds.maxKtc &&
      (input.prior_year_fp ?? 0) >= thresholds.minPriorFP
        ? 1
        : 0;

    // Calculate FP change year-over-year
    let fpChangeYoY: number | null = null;
    if (input.prior_year_fp && input.prior_year_fp > 0) {
      fpChangeYoY = (input.projected_fantasy_points - input.prior_year_fp) / input.prior_year_fp;
    }

    return {
      year: new Date().getFullYear(),
      age: input.age,
      years_exp: input.years_exp,
      start_ktc: input.current_ktc,
      end_ktc: 0, // Not known - we're predicting this
      fantasy_points: input.projected_fantasy_points,
      games_played: input.projected_games_played,
      ktc_30d_trend: input.ktc_30d_trend,
      ktc_90d_trend: input.ktc_90d_trend,
      prior_year_fp: input.prior_year_fp ?? null,
      fp_change_yoy: fpChangeYoY,
      start_position_rank: input.current_position_rank ?? null,
      ktc_volatility: input.ktc_volatility ?? 0.02, // Default to moderate volatility
      is_breakout_candidate: isBreakout,
      // Enhanced stats for RF model
      receptions: input.receptions,
      targets: input.targets,
      receiving_yards: input.receiving_yards,
      receiving_tds: input.receiving_tds,
      carries: input.carries,
      rushing_yards: input.rushing_yards,
      rushing_tds: input.rushing_tds,
      passing_yards: input.passing_yards,
      passing_tds: input.passing_tds,
      interceptions: input.interceptions,
      draft_round: input.draft_round,
      draft_pick: input.draft_pick,
      target_share: input.target_share,
    };
  }

  /**
   * Make a prediction using the best available model
   */
  predict(input: PredictionInput, forceModelType?: ModelType): PredictionResult {
    const season = this.inputToSeason(input);
    const position = input.position;

    // Determine which model to use
    const useRf = forceModelType === 'random-forest' ||
      (forceModelType !== 'linear' && this.preferredModel === 'random-forest' && this.rfModel);

    let predictedChange: number;
    let featureContributions: FeatureContribution[];
    let modelUsed: 'global' | 'random-forest' | Position;

    if (useRf && this.rfModel) {
      // Use Random Forest model
      const enhancedFeatures = extractEnhancedFeatures(season, position);
      const featuresArray = enhancedFeaturesToArray(enhancedFeatures);

      predictedChange = this.rfModel.predict(featuresArray);

      // For RF, calculate feature contributions using feature importances
      const importances = this.rfModel.getFeatureImportances();
      featureContributions = (this.rfFeatureNames as string[])
        .map((name, i) => ({
          feature: name,
          value: featuresArray[i],
          weight: importances[i] || 0,
          contribution: featuresArray[i] * (importances[i] || 0),
        }))
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));

      modelUsed = 'random-forest';
    } else if (!this.isModelLoaded()) {
      throw new Error('Model not loaded. Ensure coefficients.json or coefficients-rf.json exists.');
    } else {
      // Use Linear Regression model
      const usePositionModel = this.positionModels.has(position);

      if (usePositionModel) {
        // Use position-specific model
        const model = this.positionModels.get(position)!;
        const baseFeatures = extractBaseFeatures(season, position);
        const featuresArray = baseFeaturestoArray(baseFeatures);

        predictedChange = model.predict(featuresArray);
        featureContributions = this.calculateContributions(
          baseFeatures,
          BASE_FEATURE_NAMES as string[],
          this.coefficients!.byPosition[position].weights as Record<string, number>
        );
        modelUsed = position;
      } else {
        // Fall back to global model
        const features = extractFeatures(season, position);
        const featuresArray = featuresToArray(features);

        predictedChange = this.globalModel!.predict(featuresArray);
        featureContributions = this.calculateContributions(
          features,
          FEATURE_NAMES as string[],
          this.coefficients!.global.weights as Record<string, number>
        );
        modelUsed = 'global';
      }
    }

    // Clamp prediction to reasonable bounds
    predictedChange = Math.max(-0.5, Math.min(predictedChange, 1.0));

    // Calculate predicted KTC value
    const predictedKtc = Math.round(input.current_ktc * (1 + predictedChange));
    const predictedChangePoints = predictedKtc - input.current_ktc;
    const predictedChangePercent = Math.round(predictedChange * 100);

    // Determine confidence based on model performance and input quality
    const confidence = this.calculateConfidence(input, modelUsed);

    return {
      predicted_ktc: Math.max(0, Math.min(predictedKtc, KTC_MAX_VALUE)),
      predicted_change: predictedChangePoints,
      predicted_change_percent: predictedChangePercent,
      feature_contributions: featureContributions,
      model_used: modelUsed,
      confidence,
    };
  }

  /**
   * Calculate feature contributions to the prediction
   */
  private calculateContributions(
    features: BaseModelFeatures | ModelFeatures,
    featureNames: string[],
    weights: Record<string, number>
  ): FeatureContribution[] {
    return featureNames
      .map(name => {
        const value = (features as any)[name];
        const weight = weights[name];
        return {
          feature: name,
          value,
          weight,
          contribution: value * weight,
        };
      })
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  }

  /**
   * Calculate confidence level based on input quality
   */
  private calculateConfidence(
    input: PredictionInput,
    modelUsed: 'global' | 'random-forest' | Position
  ): 'high' | 'medium' | 'low' {
    let score = 0;

    // More games = higher confidence
    if (input.projected_games_played >= 14) score += 2;
    else if (input.projected_games_played >= 10) score += 1;

    // Random Forest model = highest confidence (better R²)
    if (modelUsed === 'random-forest') score += 2;
    // Position-specific model = higher confidence
    else if (modelUsed !== 'global') score += 1;

    // Has prior year data = higher confidence
    if (input.prior_year_fp) score += 1;

    // Has position rank = higher confidence
    if (input.current_position_rank) score += 1;

    // Established player (higher KTC) = higher confidence
    if (input.current_ktc >= 3000) score += 1;

    if (score >= 5) return 'high';
    if (score >= 3) return 'medium';
    return 'low';
  }

  /**
   * Make predictions for multiple players
   */
  predictBatch(inputs: PredictionInput[]): PredictionResult[] {
    return inputs.map(input => this.predict(input));
  }

  /**
   * Get available positions with trained models
   */
  getAvailablePositionModels(): Position[] {
    return Array.from(this.positionModels.keys());
  }

  /**
   * Explain prediction in human-readable format
   */
  explainPrediction(input: PredictionInput): string {
    const result = this.predict(input);

    let explanation = `\n=== KTC Prediction for Player ${input.player_id} ===\n\n`;
    explanation += `Position: ${input.position}\n`;
    explanation += `Current KTC: ${input.current_ktc}\n`;
    explanation += `Predicted End-of-Season KTC: ${result.predicted_ktc}\n`;
    explanation += `Predicted Change: ${result.predicted_change >= 0 ? '+' : ''}${result.predicted_change} (${result.predicted_change_percent >= 0 ? '+' : ''}${result.predicted_change_percent}%)\n`;
    explanation += `Model Used: ${result.model_used}\n`;
    explanation += `Confidence: ${result.confidence}\n\n`;

    explanation += `Key Factors:\n`;
    explanation += '─'.repeat(50) + '\n';

    // Show top 5 most impactful features
    const topFeatures = result.feature_contributions.slice(0, 5);

    for (const feat of topFeatures) {
      const arrow = feat.contribution >= 0 ? '↑' : '↓';
      const contributionPct = Math.abs(feat.contribution * 100).toFixed(1);
      explanation += `${arrow} ${feat.feature}: ${contributionPct}% impact (weight: ${feat.weight.toFixed(3)})\n`;
    }

    return explanation;
  }
}

// Export a singleton instance for convenience
let defaultPredictor: KtcPredictor | null = null;

export function getPredictor(): KtcPredictor {
  if (!defaultPredictor) {
    defaultPredictor = new KtcPredictor();
  }
  return defaultPredictor;
}

// CLI usage example
if (import.meta.url === `file://${process.argv[1]}`) {
  const predictor = new KtcPredictor();

  if (!predictor.isModelLoaded()) {
    console.error('Model not loaded. Run train.ts first.');
    process.exit(1);
  }

  console.log('=== KTC Predictor ===\n');
  console.log('Available position models:', predictor.getAvailablePositionModels().join(', '));

  // Example predictions
  const examples: PredictionInput[] = [
    {
      player_id: 'elite_wr',
      current_ktc: 7000,
      position: 'WR',
      age: 25,
      years_exp: 3,
      ktc_30d_trend: 0.02,
      ktc_90d_trend: 0.05,
      projected_fantasy_points: 280,
      projected_games_played: 17,
      prior_year_fp: 250,
      current_position_rank: 8,
    },
    {
      player_id: 'young_rb',
      current_ktc: 2500,
      position: 'RB',
      age: 23,
      years_exp: 1,
      ktc_30d_trend: -0.05,
      ktc_90d_trend: -0.10,
      projected_fantasy_points: 200,
      projected_games_played: 15,
      prior_year_fp: 100,
      current_position_rank: 25,
    },
    {
      player_id: 'veteran_te',
      current_ktc: 4000,
      position: 'TE',
      age: 28,
      years_exp: 6,
      ktc_30d_trend: 0.01,
      ktc_90d_trend: 0.03,
      projected_fantasy_points: 180,
      projected_games_played: 16,
      prior_year_fp: 160,
      current_position_rank: 5,
    },
  ];

  console.log('\n' + '='.repeat(60));

  for (const input of examples) {
    console.log(predictor.explainPrediction(input));
    console.log('='.repeat(60));
  }
}
