/**
 * Random Forest Regressor Implementation
 *
 * A TypeScript implementation of Random Forest for regression tasks.
 * Uses bagging (bootstrap aggregation) with decision trees.
 */

interface TreeNode {
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  value?: number; // Leaf node prediction
}

interface DecisionTreeOptions {
  maxDepth?: number;
  minSamplesLeaf?: number;
  minSamplesSplit?: number;
  maxFeatures?: number | 'sqrt' | 'log2';
}

interface RandomForestOptions extends DecisionTreeOptions {
  nEstimators?: number;
  bootstrapRatio?: number;
  randomState?: number;
}

interface RandomForestWeights {
  trees: SerializedTree[];
  nFeatures: number;
  featureImportances: number[];
  options: RandomForestOptions;
}

interface SerializedTree {
  root: TreeNode;
}

/**
 * Decision Tree Regressor
 */
export class DecisionTreeRegressor {
  private root: TreeNode | null = null;
  private maxDepth: number;
  private minSamplesLeaf: number;
  private minSamplesSplit: number;
  private maxFeatures: number | 'sqrt' | 'log2';
  private nFeatures: number = 0;
  private featureImportances: number[] = [];
  private randomSeed: number;

  constructor(options: DecisionTreeOptions = {}) {
    this.maxDepth = options.maxDepth ?? 10;
    this.minSamplesLeaf = options.minSamplesLeaf ?? 1;
    this.minSamplesSplit = options.minSamplesSplit ?? 2;
    this.maxFeatures = options.maxFeatures ?? 'sqrt';
    this.randomSeed = Math.floor(Math.random() * 1000000);
  }

  /**
   * Simple seeded random number generator
   */
  private seededRandom(): number {
    this.randomSeed = (this.randomSeed * 9301 + 49297) % 233280;
    return this.randomSeed / 233280;
  }

  /**
   * Get random subset of feature indices
   */
  private getRandomFeatures(): number[] {
    let numFeatures: number;

    if (this.maxFeatures === 'sqrt') {
      numFeatures = Math.max(1, Math.floor(Math.sqrt(this.nFeatures)));
    } else if (this.maxFeatures === 'log2') {
      numFeatures = Math.max(1, Math.floor(Math.log2(this.nFeatures)));
    } else {
      numFeatures = Math.min(this.maxFeatures, this.nFeatures);
    }

    const allFeatures = Array.from({ length: this.nFeatures }, (_, i) => i);
    const selected: number[] = [];

    for (let i = 0; i < numFeatures; i++) {
      const idx = Math.floor(this.seededRandom() * allFeatures.length);
      selected.push(allFeatures[idx]);
      allFeatures.splice(idx, 1);
    }

    return selected;
  }

  /**
   * Calculate variance of target values
   */
  private variance(y: number[]): number {
    if (y.length === 0) return 0;
    const mean = y.reduce((a, b) => a + b, 0) / y.length;
    return y.reduce((sum, val) => sum + Math.pow(val - mean, 2), 0) / y.length;
  }

  /**
   * Calculate mean of array
   */
  private mean(arr: number[]): number {
    return arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
  }

  /**
   * Find best split for a node
   */
  private findBestSplit(
    X: number[][],
    y: number[],
    featureIndices: number[]
  ): { featureIndex: number; threshold: number; gain: number } | null {
    const n = X.length;
    if (n < this.minSamplesSplit) return null;

    const parentVariance = this.variance(y);
    let bestGain = 0;
    let bestSplit: { featureIndex: number; threshold: number; gain: number } | null = null;

    for (const featureIndex of featureIndices) {
      // Get unique values for this feature
      const values = [...new Set(X.map(row => row[featureIndex]))].sort((a, b) => a - b);

      // Try midpoints between consecutive values as thresholds
      for (let i = 0; i < values.length - 1; i++) {
        const threshold = (values[i] + values[i + 1]) / 2;

        const leftY: number[] = [];
        const rightY: number[] = [];

        for (let j = 0; j < n; j++) {
          if (X[j][featureIndex] <= threshold) {
            leftY.push(y[j]);
          } else {
            rightY.push(y[j]);
          }
        }

        // Check minimum samples in leaves
        if (leftY.length < this.minSamplesLeaf || rightY.length < this.minSamplesLeaf) {
          continue;
        }

        // Calculate variance reduction (information gain)
        const leftWeight = leftY.length / n;
        const rightWeight = rightY.length / n;
        const childVariance = leftWeight * this.variance(leftY) + rightWeight * this.variance(rightY);
        const gain = parentVariance - childVariance;

        if (gain > bestGain) {
          bestGain = gain;
          bestSplit = { featureIndex, threshold, gain };
        }
      }
    }

    return bestSplit;
  }

  /**
   * Build tree recursively
   */
  private buildTree(X: number[][], y: number[], depth: number): TreeNode {
    // Base cases: create leaf node
    if (depth >= this.maxDepth || y.length < this.minSamplesSplit) {
      return { value: this.mean(y) };
    }

    // Find best split using random subset of features
    const featureIndices = this.getRandomFeatures();
    const split = this.findBestSplit(X, y, featureIndices);

    if (!split || split.gain <= 0) {
      return { value: this.mean(y) };
    }

    // Split data
    const leftX: number[][] = [];
    const leftY: number[] = [];
    const rightX: number[][] = [];
    const rightY: number[] = [];

    for (let i = 0; i < X.length; i++) {
      if (X[i][split.featureIndex] <= split.threshold) {
        leftX.push(X[i]);
        leftY.push(y[i]);
      } else {
        rightX.push(X[i]);
        rightY.push(y[i]);
      }
    }

    // Track feature importance
    this.featureImportances[split.featureIndex] += split.gain * y.length;

    // Recursively build subtrees
    return {
      featureIndex: split.featureIndex,
      threshold: split.threshold,
      left: this.buildTree(leftX, leftY, depth + 1),
      right: this.buildTree(rightX, rightY, depth + 1),
    };
  }

  /**
   * Train the decision tree
   */
  train(X: number[][], y: number[]): void {
    if (X.length === 0 || X.length !== y.length) {
      throw new Error('Invalid training data');
    }

    this.nFeatures = X[0].length;
    this.featureImportances = new Array(this.nFeatures).fill(0);

    this.root = this.buildTree(X, y, 0);

    // Normalize feature importances
    const totalImportance = this.featureImportances.reduce((a, b) => a + b, 0);
    if (totalImportance > 0) {
      this.featureImportances = this.featureImportances.map(v => v / totalImportance);
    }
  }

  /**
   * Predict for a single sample
   */
  predict(features: number[]): number {
    if (!this.root) {
      throw new Error('Tree not trained');
    }

    let node = this.root;

    while (node.value === undefined) {
      if (features[node.featureIndex!] <= node.threshold!) {
        node = node.left!;
      } else {
        node = node.right!;
      }
    }

    return node.value;
  }

  /**
   * Get feature importances
   */
  getFeatureImportances(): number[] {
    return this.featureImportances;
  }

  /**
   * Export tree structure
   */
  exportTree(): SerializedTree {
    if (!this.root) {
      throw new Error('Tree not trained');
    }
    return { root: this.root };
  }

  /**
   * Load tree structure
   */
  loadTree(tree: SerializedTree): void {
    this.root = tree.root;
  }
}

/**
 * Random Forest Regressor
 */
export class RandomForest {
  private trees: DecisionTreeRegressor[] = [];
  private nEstimators: number;
  private bootstrapRatio: number;
  private options: RandomForestOptions;
  private nFeatures: number = 0;
  private featureImportances: number[] = [];

  constructor(options: RandomForestOptions = {}) {
    this.nEstimators = options.nEstimators ?? 100;
    this.bootstrapRatio = options.bootstrapRatio ?? 1.0;
    this.options = options;
  }

  /**
   * Create bootstrap sample
   */
  private bootstrap(X: number[][], y: number[]): { X: number[][]; y: number[] } {
    const n = X.length;
    const sampleSize = Math.floor(n * this.bootstrapRatio);
    const sampledX: number[][] = [];
    const sampledY: number[] = [];

    for (let i = 0; i < sampleSize; i++) {
      const idx = Math.floor(Math.random() * n);
      sampledX.push(X[idx]);
      sampledY.push(y[idx]);
    }

    return { X: sampledX, y: sampledY };
  }

  /**
   * Train the random forest
   */
  train(X: number[][], y: number[], verbose: boolean = true): void {
    if (X.length === 0 || X.length !== y.length) {
      throw new Error('Invalid training data');
    }

    this.nFeatures = X[0].length;
    this.trees = [];
    this.featureImportances = new Array(this.nFeatures).fill(0);

    const startTime = Date.now();

    for (let i = 0; i < this.nEstimators; i++) {
      // Create bootstrap sample
      const { X: bsX, y: bsY } = this.bootstrap(X, y);

      // Train tree on bootstrap sample
      const tree = new DecisionTreeRegressor({
        maxDepth: this.options.maxDepth ?? 10,
        minSamplesLeaf: this.options.minSamplesLeaf ?? 1,
        minSamplesSplit: this.options.minSamplesSplit ?? 2,
        maxFeatures: this.options.maxFeatures ?? 'sqrt',
      });

      tree.train(bsX, bsY);
      this.trees.push(tree);

      // Accumulate feature importances
      const treeImportances = tree.getFeatureImportances();
      for (let j = 0; j < this.nFeatures; j++) {
        this.featureImportances[j] += treeImportances[j];
      }

      if (verbose && (i + 1) % 10 === 0) {
        const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
        process.stdout.write(`\r  Training tree ${i + 1}/${this.nEstimators} (${elapsed}s)`);
      }
    }

    if (verbose) {
      console.log(); // New line after progress
    }

    // Normalize feature importances across all trees
    const totalImportance = this.featureImportances.reduce((a, b) => a + b, 0);
    if (totalImportance > 0) {
      this.featureImportances = this.featureImportances.map(v => v / totalImportance);
    }
  }

  /**
   * Predict for a single sample (average of all trees)
   */
  predict(features: number[]): number {
    if (this.trees.length === 0) {
      throw new Error('Forest not trained');
    }

    const predictions = this.trees.map(tree => tree.predict(features));
    return predictions.reduce((a, b) => a + b, 0) / predictions.length;
  }

  /**
   * Predict for multiple samples
   */
  predictBatch(X: number[][]): number[] {
    return X.map(x => this.predict(x));
  }

  /**
   * Calculate R² score
   */
  score(X: number[][], y: number[]): number {
    const predictions = this.predictBatch(X);
    const mean = y.reduce((a, b) => a + b, 0) / y.length;

    let ssRes = 0;
    let ssTot = 0;

    for (let i = 0; i < y.length; i++) {
      ssRes += Math.pow(y[i] - predictions[i], 2);
      ssTot += Math.pow(y[i] - mean, 2);
    }

    return 1 - (ssRes / ssTot);
  }

  /**
   * Calculate Mean Absolute Error
   */
  mae(X: number[][], y: number[]): number {
    const predictions = this.predictBatch(X);
    let totalError = 0;

    for (let i = 0; i < y.length; i++) {
      totalError += Math.abs(y[i] - predictions[i]);
    }

    return totalError / y.length;
  }

  /**
   * Calculate Root Mean Squared Error
   */
  rmse(X: number[][], y: number[]): number {
    const predictions = this.predictBatch(X);
    let totalError = 0;

    for (let i = 0; i < y.length; i++) {
      totalError += Math.pow(y[i] - predictions[i], 2);
    }

    return Math.sqrt(totalError / y.length);
  }

  /**
   * Get feature importances
   */
  getFeatureImportances(): number[] {
    return this.featureImportances;
  }

  /**
   * Get feature importance rankings
   */
  getFeatureImportanceRanking(featureNames: string[]): { feature: string; importance: number }[] {
    return featureNames
      .map((name, i) => ({ feature: name, importance: this.featureImportances[i] }))
      .sort((a, b) => b.importance - a.importance);
  }

  /**
   * Export forest weights for serialization
   */
  exportWeights(): RandomForestWeights {
    return {
      trees: this.trees.map(tree => tree.exportTree()),
      nFeatures: this.nFeatures,
      featureImportances: this.featureImportances,
      options: this.options,
    };
  }

  /**
   * Load forest from weights
   */
  loadWeights(weights: RandomForestWeights): void {
    this.nFeatures = weights.nFeatures;
    this.featureImportances = weights.featureImportances;
    this.options = weights.options;
    this.nEstimators = weights.trees.length;

    this.trees = weights.trees.map(serializedTree => {
      const tree = new DecisionTreeRegressor(this.options);
      tree.loadTree(serializedTree);
      return tree;
    });
  }
}
