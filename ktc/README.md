# KTC Prediction Model

Predicts end-of-season KTC (Keep Trade Cut) values for fantasy football players based on their current KTC, historical trends, and projected fantasy points.

## Quick Start

```bash
# Navigate to model directory
cd models/ktc

# 1. Fetch training data (requires DATABASE_URL env var)
npx ts-node --esm data/fetch-training-data.ts

# 2. Train the model
npx ts-node --esm train.ts

# 3. Validate the model
npx ts-node --esm validate.ts

# 4. Make predictions (example)
npx ts-node --esm predictor.ts
```

## Files

| File | Description |
|------|-------------|
| `types.ts` | Type definitions for training data, features, and predictions |
| `features.ts` | Feature engineering and normalization functions |
| `linear-regression.ts` | Linear regression model implementation |
| `train.ts` | Training script - trains model and outputs coefficients |
| `predictor.ts` | Predictor class for making predictions |
| `validate.ts` | Validation script with cross-validation and metrics |
| `data/fetch-training-data.ts` | Script to fetch and prepare training data |
| `data/training-data.json` | Generated training data (after running fetch) |
| `coefficients.json` | Trained model weights (after running train) |

## Usage

### Making Predictions

```typescript
import { KtcPredictor } from './predictor.js';

const predictor = new KtcPredictor();

const result = predictor.predict({
  player_id: '4034',
  current_ktc: 7500,
  position: 'WR',
  age: 25,
  years_exp: 3,
  ktc_30d_trend: 0.02,    // 2% increase over last 30 days
  ktc_90d_trend: 0.05,    // 5% increase over last 90 days
  projected_fantasy_points: 250,
  projected_games_played: 17,
});

console.log(result);
// {
//   predicted_ktc: 8100,
//   predicted_change: 600,
//   predicted_change_percent: 8,
//   feature_contributions: [...]
// }
```

### Input Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `player_id` | string | Player identifier |
| `current_ktc` | number | Current KTC value (0-12000) |
| `position` | 'QB' \| 'RB' \| 'WR' \| 'TE' | Player position |
| `age` | number | Player's current age |
| `years_exp` | number | Years of NFL experience |
| `ktc_30d_trend` | number | KTC % change over last 30 days (-1 to 1) |
| `ktc_90d_trend` | number | KTC % change over last 90 days (-1 to 1) |
| `projected_fantasy_points` | number | Projected season fantasy points |
| `projected_games_played` | number | Projected games played (1-17) |

## Model Features

The model uses 12 features:

1. **start_ktc** - Normalized current KTC value
2. **ktc_30d_trend** - Recent KTC momentum
3. **ktc_90d_trend** - Medium-term KTC momentum
4. **age_factor** - Position-specific age curve (peak vs declining)
5. **years_exp_normalized** - Experience level
6. **is_qb, is_rb, is_wr, is_te** - Position encoding
7. **fp_normalized** - Fantasy points relative to position average
8. **games_played_factor** - Injury/availability factor
9. **fp_per_game** - Efficiency metric

## Target Metrics

- R² Score: >= 0.60
- Mean Absolute Error: <= 800 KTC points
- Predictions within 10%: >= 50%

## Environment Variables

The fetch-training-data script requires:

```
DATABASE_URL=postgresql://...
```

Set this in your `.env` file or export before running.
