/**
 * Mixture of Experts (MoE) Predictor for KTC
 *
 * Loads and runs inference on the MoE model with:
 * - 3 expert models (mass, premium, elite)
 * - Neural network router for soft weighting
 */

import type {
  MoEModel,
  MoEPredictionResult,
  RouterLayer,
  XGBoostTree,
  XGBoostModelData,
  LightGBMNode,
  LightGBMModelData,
  ExpertModel,
  ExpertName,
} from './moe-types';

export class MoEPredictor {
  private model: MoEModel | null = null;
  private nFeatures: number = 0;

  // Cached expert components
  private expertXGBTrees: Map<ExpertName, XGBoostTree[]> = new Map();
  private expertXGBBaseScore: Map<ExpertName, number> = new Map();
  private expertLGBTrees: Map<ExpertName, LightGBMModelData | null> = new Map();
  private expertWeights: Map<ExpertName, { xgb: number; lgb: number }> = new Map();

  /**
   * Load MoE model from JSON data
   */
  loadModel(modelData: MoEModel): void {
    this.model = modelData;
    this.nFeatures = modelData.metadata.n_features;

    // Pre-process expert models for faster inference
    const expertNames: ExpertName[] = ['mass', 'premium', 'elite'];

    for (const name of expertNames) {
      const expert = modelData.experts[name];

      // Load XGBoost trees
      const xgbData = expert.xgboost_model;
      this.expertXGBTrees.set(name, xgbData.learner.gradient_booster.model.trees);

      // Parse base_score
      const baseScoreStr = xgbData.learner.learner_model_param.base_score;
      const cleanedStr = baseScoreStr.replace(/[\[\]]/g, '');
      this.expertXGBBaseScore.set(name, parseFloat(cleanedStr));

      // Load LightGBM if ensemble
      if (expert.type === 'ensemble') {
        this.expertLGBTrees.set(name, expert.lightgbm_model);
        this.expertWeights.set(name, {
          xgb: expert.xgboost_weight,
          lgb: expert.lightgbm_weight,
        });
      } else {
        this.expertLGBTrees.set(name, null);
        this.expertWeights.set(name, { xgb: 1.0, lgb: 0.0 });
      }
    }

    console.log(`Loaded MoE model: ${modelData.metadata.n_experts} experts, ${this.nFeatures} features`);
    console.log(`  Router: ${modelData.router.layers.length} layers`);
    console.log(`  Validation MAE: ${modelData.metadata.validation_mae.toFixed(0)} pts`);
  }

  /**
   * Matrix-vector multiplication: z = W @ x
   * W: [out_dim][in_dim], x: [in_dim] -> z: [out_dim]
   */
  private matVecMul(W: number[][], x: number[]): number[] {
    const out = new Array(W.length).fill(0);
    for (let i = 0; i < W.length; i++) {
      for (let j = 0; j < W[i].length; j++) {
        out[i] += W[i][j] * x[j];
      }
    }
    return out;
  }

  /**
   * Apply activation function
   */
  private activate(x: number[], activation: string): number[] {
    if (activation === 'relu') {
      return x.map(v => Math.max(0, v));
    } else if (activation === 'softmax') {
      const maxVal = Math.max(...x);
      const expX = x.map(v => Math.exp(v - maxVal));
      const sumExp = expX.reduce((a, b) => a + b, 0);
      return expX.map(v => v / sumExp);
    }
    return x;
  }

  /**
   * Forward pass through router network
   * Returns softmax weights for [mass, premium, elite]
   */
  private routerForward(features: number[]): number[] {
    if (!this.model) throw new Error('Model not loaded');

    let x = features;

    for (const layer of this.model.router.layers) {
      // Dense layer: z = W @ x + b
      const z = this.matVecMul(layer.weights, x);
      for (let i = 0; i < z.length; i++) {
        z[i] += layer.bias[i];
      }
      // Apply activation
      x = this.activate(z, layer.activation);
    }

    return x; // [w_mass, w_premium, w_elite]
  }

  /**
   * Predict using XGBoost trees
   */
  private predictXGBoost(trees: XGBoostTree[], baseScore: number, features: number[]): number {
    let sum = baseScore;

    for (const tree of trees) {
      sum += this.traverseXGBTree(tree, features);
    }

    return sum;
  }

  /**
   * Traverse a single XGBoost tree
   */
  private traverseXGBTree(tree: XGBoostTree, features: number[]): number {
    let nodeIdx = 0;

    while (tree.left_children[nodeIdx] !== -1) {
      const featureIdx = tree.split_indices[nodeIdx];
      const threshold = tree.split_conditions[nodeIdx];
      const featureValue = features[featureIdx];

      if (Number.isNaN(featureValue)) {
        nodeIdx = tree.default_left[nodeIdx] === 1
          ? tree.left_children[nodeIdx]
          : tree.right_children[nodeIdx];
      } else if (featureValue < threshold) {
        nodeIdx = tree.left_children[nodeIdx];
      } else {
        nodeIdx = tree.right_children[nodeIdx];
      }
    }

    return tree.base_weights[nodeIdx];
  }

  /**
   * Predict using LightGBM trees
   */
  private predictLightGBM(modelData: LightGBMModelData, features: number[]): number {
    let sum = 0;

    for (const tree of modelData.tree_info) {
      const treeValue = this.traverseLGBTree(tree.tree_structure, features);
      sum += treeValue * tree.shrinkage;
    }

    if (modelData.average_output && modelData.tree_info.length > 0) {
      return sum / modelData.tree_info.length;
    }

    return sum;
  }

  /**
   * Traverse a single LightGBM tree
   */
  private traverseLGBTree(node: LightGBMNode, features: number[]): number {
    if (node.leaf_value !== undefined) {
      return node.leaf_value;
    }

    const featureIdx = node.split_index ?? 0;
    const featureValue = features[featureIdx];
    const threshold = node.threshold ?? 0;

    if (Number.isNaN(featureValue)) {
      if (node.default_left !== false && node.left_child) {
        return this.traverseLGBTree(node.left_child, features);
      } else if (node.right_child) {
        return this.traverseLGBTree(node.right_child, features);
      }
      return 0;
    }

    const goLeft = featureValue <= threshold;

    if (goLeft && node.left_child) {
      return this.traverseLGBTree(node.left_child, features);
    } else if (!goLeft && node.right_child) {
      return this.traverseLGBTree(node.right_child, features);
    }

    return 0;
  }

  /**
   * Get prediction from a single expert
   */
  private expertPredict(name: ExpertName, features: number[]): number {
    const xgbTrees = this.expertXGBTrees.get(name);
    const xgbBaseScore = this.expertXGBBaseScore.get(name);
    const lgbData = this.expertLGBTrees.get(name);
    const weights = this.expertWeights.get(name);

    if (!xgbTrees || xgbBaseScore === undefined || !weights) {
      throw new Error(`Expert ${name} not loaded`);
    }

    const xgbPred = this.predictXGBoost(xgbTrees, xgbBaseScore, features);

    if (lgbData && weights.lgb > 0) {
      const lgbPred = this.predictLightGBM(lgbData, features);
      return weights.xgb * xgbPred + weights.lgb * lgbPred;
    }

    return xgbPred;
  }

  /**
   * Main prediction method
   */
  predict(features: number[]): MoEPredictionResult {
    if (!this.model) {
      throw new Error('Model not loaded');
    }

    if (features.length !== this.nFeatures) {
      throw new Error(`Expected ${this.nFeatures} features, got ${features.length}`);
    }

    // Step 1: Get router weights
    const routerWeights = this.routerForward(features);

    // Step 2: Get expert predictions
    const massPred = this.expertPredict('mass', features);
    const premiumPred = this.expertPredict('premium', features);
    const elitePred = this.expertPredict('elite', features);

    // Step 3: Weighted combination
    const prediction =
      routerWeights[0] * massPred +
      routerWeights[1] * premiumPred +
      routerWeights[2] * elitePred;

    return {
      prediction,
      router_weights: {
        mass: routerWeights[0],
        premium: routerWeights[1],
        elite: routerWeights[2],
      },
      expert_predictions: {
        mass: massPred,
        premium: premiumPred,
        elite: elitePred,
      },
    };
  }

  /**
   * Predict multiple samples
   */
  predictBatch(samples: number[][]): MoEPredictionResult[] {
    return samples.map(s => this.predict(s));
  }

  /**
   * Get just the predicted value (for compatibility with unified model)
   */
  predictValue(features: number[]): number {
    return this.predict(features).prediction;
  }

  /**
   * Check if model is loaded
   */
  isLoaded(): boolean {
    return this.model !== null;
  }

  /**
   * Get model metadata
   */
  getMetadata(): MoEModel['metadata'] | null {
    return this.model?.metadata ?? null;
  }
}

// Export singleton for easy use
let _instance: MoEPredictor | null = null;

export function getMoEPredictor(): MoEPredictor {
  if (!_instance) {
    _instance = new MoEPredictor();
  }
  return _instance;
}
