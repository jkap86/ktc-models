/**
 * MoE (Mixture of Experts) Model Type Definitions
 */

// ============================================
// Router Network Types
// ============================================

export interface RouterLayer {
  weights: number[][];  // [output_dim][input_dim] - transposed for row-major
  bias: number[];
  activation: 'relu' | 'softmax';
}

export interface RouterNetwork {
  type: 'mlp';
  layers: RouterLayer[];
}

// ============================================
// Expert Model Types
// ============================================

// XGBoost tree structure (from xgboost.ts)
export interface XGBoostTree {
  left_children: number[];
  right_children: number[];
  split_indices: number[];
  split_conditions: number[];
  base_weights: number[];
  default_left: number[];
}

export interface XGBoostModelData {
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
}

// LightGBM tree structure (from lightgbm.ts)
export interface LightGBMNode {
  split_index?: number;
  split_feature?: string;
  threshold?: number;
  decision_type?: string;
  default_left?: boolean;
  left_child?: LightGBMNode;
  right_child?: LightGBMNode;
  leaf_index?: number;
  leaf_value?: number;
}

export interface LightGBMTree {
  tree_index: number;
  num_leaves: number;
  shrinkage: number;
  tree_structure: LightGBMNode;
}

export interface LightGBMModelData {
  name: string;
  version: string;
  num_tree_per_iteration: number;
  average_output: boolean;
  feature_names: string[];
  tree_info: LightGBMTree[];
}

// Expert model can be ensemble (XGB + LGB) or XGBoost-only
export interface EnsembleExpert {
  type: 'ensemble';
  xgboost_weight: number;
  lightgbm_weight: number;
  xgboost_model: XGBoostModelData;
  lightgbm_model: LightGBMModelData;
}

export interface XGBoostOnlyExpert {
  type: 'xgboost_only';
  xgboost_model: XGBoostModelData;
}

export type ExpertModel = EnsembleExpert | XGBoostOnlyExpert;

// ============================================
// Full MoE Model
// ============================================

export interface MoEModelMetadata {
  model_type: 'mixture_of_experts';
  version: string;
  n_experts: number;
  n_features: number;
  validation_mae: number;
  r2_score: number;
  tier_boundaries: {
    mass_max: number;
    premium_max: number;
  };
  ensemble_weights: {
    xgboost: number;
    lightgbm: number;
  };
  feature_names: string[];
}

export interface MoEModel {
  metadata: MoEModelMetadata;
  router: RouterNetwork;
  experts: {
    mass: ExpertModel;
    premium: ExpertModel;
    elite: ExpertModel;
  };
}

// ============================================
// Prediction Result
// ============================================

export interface MoEPredictionResult {
  prediction: number;
  router_weights: {
    mass: number;
    premium: number;
    elite: number;
  };
  expert_predictions: {
    mass: number;
    premium: number;
    elite: number;
  };
}

export type ExpertName = 'mass' | 'premium' | 'elite';
