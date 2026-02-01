/**
 * XGBoost inference engine for TypeScript
 *
 * Loads the exported XGBoost model and performs predictions
 * without needing Python or onnxruntime.
 */

interface XGBoostTree {
  left_children: number[];
  right_children: number[];
  split_indices: number[];
  split_conditions: number[];
  base_weights: number[];
  default_left: number[];
}

interface XGBoostModel {
  metadata: {
    model_type: string;
    n_trees: number;
    base_score: number;
    feature_names: string[];
    n_features: number;
  };
  xgboost_model: {
    learner: {
      gradient_booster: {
        model: {
          trees: XGBoostTree[];
          tree_info: number[];
        };
      };
      learner_model_param: {
        base_score: string;
      };
    };
  };
}

export class XGBoostPredictor {
  private trees: XGBoostTree[] = [];
  private baseScore: number = 0.5;
  private nFeatures: number = 0;

  /**
   * Load model weights from exported JSON
   */
  loadModel(modelData: XGBoostModel): void {
    // Parse base_score - XGBoost stores it as '[value]' string format
    const baseScoreStr = modelData.xgboost_model.learner.learner_model_param.base_score;
    // Remove brackets and parse: '[3.2567123E-1]' -> 0.32567123
    const cleanedStr = baseScoreStr.replace(/[\[\]]/g, '');
    this.baseScore = parseFloat(cleanedStr);

    this.trees = modelData.xgboost_model.learner.gradient_booster.model.trees;
    this.nFeatures = modelData.metadata.n_features;

    console.log(`Loaded XGBoost model: ${this.trees.length} trees, base_score=${this.baseScore.toFixed(4)}`);
  }

  /**
   * Predict a single sample
   */
  predict(features: number[]): number {
    if (features.length !== this.nFeatures) {
      throw new Error(`Expected ${this.nFeatures} features, got ${features.length}`);
    }

    // Sum predictions from all trees
    let sum = this.baseScore;

    for (const tree of this.trees) {
      sum += this.predictTree(tree, features);
    }

    return sum;
  }

  /**
   * Traverse a single tree and return the leaf value
   */
  private predictTree(tree: XGBoostTree, features: number[]): number {
    let nodeIdx = 0;

    // Traverse until we hit a leaf (left_children[nodeIdx] === -1)
    while (tree.left_children[nodeIdx] !== -1) {
      const featureIdx = tree.split_indices[nodeIdx];
      const threshold = tree.split_conditions[nodeIdx];
      const featureValue = features[featureIdx];

      // Check for missing value (NaN) - use default direction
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
   * Predict multiple samples
   */
  predictBatch(samples: number[][]): number[] {
    return samples.map(s => this.predict(s));
  }

  /**
   * Get number of trees
   */
  getNumTrees(): number {
    return this.trees.length;
  }
}

// Export singleton for easy use
let _instance: XGBoostPredictor | null = null;

export function getXGBoostPredictor(): XGBoostPredictor {
  if (!_instance) {
    _instance = new XGBoostPredictor();
  }
  return _instance;
}
