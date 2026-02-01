/**
 * LightGBM inference engine for TypeScript
 *
 * Loads the exported LightGBM model and performs predictions
 * without needing Python or the native LightGBM library.
 */

// Tree node structure in LightGBM dump_model format
interface LightGBMNode {
  // For internal nodes (split nodes)
  split_index?: number;
  split_feature?: string;
  threshold?: number;
  decision_type?: string;
  default_left?: boolean;
  left_child?: LightGBMNode;
  right_child?: LightGBMNode;
  // For leaf nodes
  leaf_index?: number;
  leaf_value?: number;
}

interface LightGBMTree {
  tree_index: number;
  num_leaves: number;
  shrinkage: number;
  tree_structure: LightGBMNode;
}

interface LightGBMModelDump {
  name: string;
  version: string;
  num_tree_per_iteration: number;
  average_output: boolean;
  feature_names: string[];
  tree_info: LightGBMTree[];
}

interface LightGBMModelFile {
  metadata: {
    model_type: string;
    test_year: number;
    train_years: string;
    r2_score: number;
    mae: number;
    mae_ktc: number;
    n_features: number;
    n_train_samples: number;
    n_test_samples: number;
    feature_names: string[];
  };
  lightgbm_model: LightGBMModelDump;
}

export class LightGBMPredictor {
  private trees: LightGBMTree[] = [];
  private featureNames: string[] = [];
  private nFeatures: number = 0;
  private averageOutput: boolean = true;

  /**
   * Load model weights from exported JSON
   */
  loadModel(modelData: LightGBMModelFile): void {
    this.trees = modelData.lightgbm_model.tree_info;
    this.featureNames = modelData.lightgbm_model.feature_names;
    this.nFeatures = modelData.metadata.n_features;
    this.averageOutput = modelData.lightgbm_model.average_output;

    console.log(`Loaded LightGBM model: ${this.trees.length} trees, ${this.nFeatures} features`);
  }

  /**
   * Predict a single sample
   */
  predict(features: number[]): number {
    if (features.length !== this.nFeatures) {
      throw new Error(`Expected ${this.nFeatures} features, got ${features.length}`);
    }

    // Sum predictions from all trees
    let sum = 0;

    for (const tree of this.trees) {
      const treeValue = this.predictTree(tree.tree_structure, features);
      sum += treeValue * tree.shrinkage;
    }

    // LightGBM may average output - for regression typically false
    if (this.averageOutput && this.trees.length > 0) {
      return sum / this.trees.length;
    }

    return sum;
  }

  /**
   * Traverse a single tree and return the leaf value
   */
  private predictTree(node: LightGBMNode, features: number[]): number {
    // Check if this is a leaf node
    if (node.leaf_value !== undefined) {
      return node.leaf_value;
    }

    // Internal node - make a decision
    const featureIdx = node.split_index ?? 0;
    const featureValue = features[featureIdx];
    const threshold = node.threshold ?? 0;

    // Handle missing values (NaN)
    if (Number.isNaN(featureValue)) {
      // Use default direction if available, otherwise go left
      if (node.default_left !== false && node.left_child) {
        return this.predictTree(node.left_child, features);
      } else if (node.right_child) {
        return this.predictTree(node.right_child, features);
      }
      return 0;
    }

    // LightGBM uses <= for splits by default
    const goLeft = featureValue <= threshold;

    if (goLeft && node.left_child) {
      return this.predictTree(node.left_child, features);
    } else if (!goLeft && node.right_child) {
      return this.predictTree(node.right_child, features);
    }

    // Fallback (shouldn't happen with valid trees)
    return 0;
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
let _instance: LightGBMPredictor | null = null;

export function getLightGBMPredictor(): LightGBMPredictor {
  if (!_instance) {
    _instance = new LightGBMPredictor();
  }
  return _instance;
}
