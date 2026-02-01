"""
Generate Chart Data for KTC Predictor using LSTM model (TRUE FORECASTING).

This uses the trained LSTM model to generate predictions for chart data.
The model uses PRIOR season's weekly data to predict NEXT season's KTC change.

Example:
- Input: 2024 weekly data → Output: Predicted 2025 KTC change

Run with: python models/ktc/generate_chart_data_lstm.py
"""

import json
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from train_lstm import (
    LSTMModel, KTC_MAX_VALUE, SEQUENCE_LENGTH,
    FP_MAX_WEEKLY, FP_MAX_SEASON,
    POSITION_PEAK_AGES, POSITION_CLIFF_AGES,
    compute_rolling_features
)


def load_training_data():
    """Load training data from JSON file."""
    data_path = Path(__file__).parent / 'data' / 'training-data.json'
    with open(data_path, 'r') as f:
        return json.load(f)


def load_lstm_model(year: int):
    """Load LSTM model for a specific year.

    Models are trained on prior->target pairs, so lstm-2025.pt was trained
    to predict 2025 KTC changes using 2024 (and earlier) data.
    """
    model_path = Path(__file__).parent / 'models' / f'lstm-{year}.pt'
    if not model_path.exists():
        return None

    # Enhanced model architecture: 16 seq features, 24 static features
    model = LSTMModel(
        seq_features=16,
        static_features=24,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        bidirectional=True
    )
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


def predict_next_season(
    model: LSTMModel,
    player: dict,
    prior_season: dict,
    target_start_ktc: int = None
) -> int | None:
    """Generate LSTM prediction for NEXT season's KTC change.

    Uses prior_season's weekly data to predict next season's KTC change.
    Model outputs (change + 0.5) where change = (end - start) / KTC_MAX.

    Args:
        model: Trained LSTM model
        player: Player dict with position, player_id, etc.
        prior_season: The season to use for features (e.g., 2024 data)
        target_start_ktc: Start KTC for target season (if known), else use prior end_ktc

    Returns:
        Predicted end KTC for next season, or None if prediction fails
    """
    position = player.get('position', 'WR')

    # Check if we have weekly data from prior season
    weekly_ktc = prior_season.get('weekly_ktc', [])
    weekly_stats = prior_season.get('weekly_stats', [])

    if not weekly_ktc or len(weekly_ktc) < SEQUENCE_LENGTH:
        return None

    # Build week-to-stats mapping from prior season
    stats_by_week = {}
    for ws in weekly_stats:
        week_num = ws.get('week')
        if week_num:
            stats_by_week[week_num] = ws

    # ========================================
    # WEEKLY SEQUENCE FEATURES (16 features)
    # ========================================
    cumulative_fp = 0
    cumulative_games = 0
    prior_ktc = prior_season.get('start_ktc', 0) or 1
    fp_values = []

    # First pass: collect base features
    base_weekly = []
    for w in range(SEQUENCE_LENGTH):
        wk_ktc_data = weekly_ktc[w]
        week_num = w + 1

        wk_stats = stats_by_week.get(week_num, {})
        wk_ktc = wk_ktc_data.get('ktc', prior_ktc)
        wk_fp = wk_stats.get('fantasy_points', 0) or 0
        wk_games = wk_stats.get('games_played', 0) or 0
        wk_snap = wk_stats.get('snap_pct', 0) or 0

        cumulative_fp += wk_fp
        cumulative_games += wk_games
        ktc_change = (wk_ktc - prior_ktc) / KTC_MAX_VALUE
        fp_values.append(wk_fp)

        base_weekly.append([
            wk_ktc / KTC_MAX_VALUE,
            ktc_change,
            wk_fp / FP_MAX_WEEKLY,
            cumulative_fp / FP_MAX_SEASON,
            wk_games,
            wk_snap,
            cumulative_games / 17,
            (w + 1) / SEQUENCE_LENGTH,
        ])
        prior_ktc = wk_ktc

    # Compute rolling features
    rolling_feats = compute_rolling_features(base_weekly)

    # Calculate boom/bust thresholds
    played_fp = [fp for fp in fp_values if fp > 0]
    player_avg_fp = np.mean(played_fp) if played_fp else 0
    boom_threshold = player_avg_fp * 1.5
    bust_threshold = player_avg_fp * 0.5

    # Second pass: combine all features (16 per week)
    weekly_seq = []
    for w in range(SEQUENCE_LENGTH):
        wk_fp = fp_values[w]
        boom_flag = 1.0 if wk_fp > boom_threshold and wk_fp > 0 else 0.0
        bust_flag = 1.0 if 0 < wk_fp < bust_threshold else 0.0

        week_num = w + 1
        if week_num <= 4:
            season_phase = 0.0
        elif week_num <= 12:
            season_phase = 0.5
        else:
            season_phase = 1.0

        weekly_seq.append(
            base_weekly[w] +
            rolling_feats[w] +
            [boom_flag, bust_flag, season_phase, wk_fp / (player_avg_fp + 0.01)]
        )

    # ========================================
    # STATIC FEATURES (24 features)
    # ========================================
    pos_onehot = [
        1.0 if position == 'QB' else 0.0,
        1.0 if position == 'RB' else 0.0,
        1.0 if position == 'WR' else 0.0,
        1.0 if position == 'TE' else 0.0,
    ]

    # Demographics - adjust for target season
    prior_end_ktc = prior_season.get('end_ktc', 0) or 0
    prior_age = prior_season.get('age', 25) or 25
    target_age = prior_age + 1
    prior_years_exp = prior_season.get('years_exp', 1) or 1
    target_years_exp = prior_years_exp + 1
    draft_round = prior_season.get('draft_round')

    # Age-relative features for target season
    peak_age = POSITION_PEAK_AGES.get(position, 27)
    cliff_age = POSITION_CLIFF_AGES.get(position, 32)
    years_from_peak = (target_age - peak_age) / 10
    years_to_cliff = max(0, cliff_age - target_age) / 10

    # Features from prior season
    ktc_30d_trend = prior_season.get('ktc_30d_trend', 0) or 0
    ktc_90d_trend = prior_season.get('ktc_90d_trend', 0) or 0
    ktc_volatility = prior_season.get('ktc_volatility', 0) or 0
    prior_season_fp = prior_season.get('fantasy_points', 0) or 0
    fp_change_yoy = prior_season.get('fp_change_yoy', 0) or 0
    is_breakout = prior_season.get('is_breakout_candidate', 0) or 0
    boom_rate = prior_season.get('boom_rate', 0) or 0
    bust_rate = prior_season.get('bust_rate', 0) or 0

    # Opportunity features from prior season
    target_share = prior_season.get('target_share', 0) or 0
    rush_share = prior_season.get('rush_share', 0) or 0
    red_zone_opps = (prior_season.get('red_zone_targets', 0) or 0) + (prior_season.get('red_zone_touches', 0) or 0)

    # PFF grades from prior season
    pff_grade = (prior_season.get('pff_overall_grade', 0) or 0) / 100

    # Build static feature vector (24 features)
    static = (
        pos_onehot +
        [
            target_age / 40,
            target_years_exp / 20,
            prior_end_ktc / KTC_MAX_VALUE,
            (draft_round or 7) / 7,
            years_from_peak,
            years_to_cliff,
            0.0, 0.0, 0.0, 0.0,  # EPA features (placeholder - not available at inference)
            ktc_30d_trend * 10,
            ktc_90d_trend * 10,
            ktc_volatility * 10,
            prior_season_fp / FP_MAX_SEASON,
            fp_change_yoy,
            float(is_breakout),
            boom_rate,
            bust_rate,
            target_share + rush_share,
            pff_grade,
        ]
    )

    # Convert to tensors
    X_seq = torch.FloatTensor([weekly_seq])
    X_static = torch.FloatTensor([static])

    # Predict - model outputs (change + 0.5) in [0, 1] range
    with torch.no_grad():
        y_pred = model(X_seq, X_static).item()

    # Convert prediction back to KTC
    # Use target_start_ktc if provided, else use prior_end_ktc as baseline
    baseline_ktc = target_start_ktc if target_start_ktc else prior_end_ktc
    predicted_change = (y_pred - 0.5) * KTC_MAX_VALUE
    predicted_ktc = int(round(baseline_ktc + predicted_change))
    return max(0, min(predicted_ktc, KTC_MAX_VALUE))


def main():
    print("=" * 60)
    print("Generating Chart Data with LSTM Model (TRUE FORECASTING)")
    print("=" * 60)
    print("Note: Uses prior season data to predict next season's KTC change")

    # Load training data
    print("\nLoading training data...")
    data = load_training_data()

    # Load models - each model predicts for that target year
    models = {}
    for year in [2022, 2023, 2024, 2025]:
        model = load_lstm_model(year)
        if model:
            models[year] = model
            print(f"  Loaded LSTM model for {year} (uses {year-1} data)")

    # Fallback for years without dedicated models
    for year in [2026, 2027]:
        if 2025 in models:
            models[year] = models[2025]
            print(f"  Using 2025 model as fallback for {year}")

    # Process players
    chart_players = []
    errors_by_year = defaultdict(list)

    for player in data['players']:
        player_id = player.get('player_id', '')
        name = player.get('name', 'Unknown')
        position = player.get('position', 'WR')

        # Sort seasons chronologically
        chronological_seasons = sorted(
            player.get('seasons', []),
            key=lambda s: s.get('year', 0)
        )

        if not chronological_seasons:
            continue

        # Get latest season info
        latest = chronological_seasons[-1]
        current_age = latest.get('age', 25)
        years_exp = latest.get('years_exp', 1)
        latest_ktc = latest.get('end_ktc') or latest.get('start_ktc', 0)

        # Calculate historical snap pct
        seasons_with_snaps = [s for s in chronological_seasons if s.get('snap_pct', 0) > 0]
        historical_snap_pct = (
            np.mean([s['snap_pct'] for s in seasons_with_snaps])
            if seasons_with_snaps else 0.8
        )

        # Build season data with predictions
        seasons = []

        # For forecasting: we need prior season to make prediction for target season
        for i, season in enumerate(chronological_seasons):
            year = season['year']
            start_ktc = season.get('start_ktc', 0)
            end_ktc = season.get('end_ktc', 0)

            predicted_end_ktc = None

            # Can we predict this season? We need prior season data + model for this year
            if i > 0 and year in models:
                prior_season = chronological_seasons[i - 1]
                predicted_end_ktc = predict_next_season(
                    models[year], player, prior_season, target_start_ktc=start_ktc
                )

                # Track error if we have actual end value
                if predicted_end_ktc and end_ktc:
                    error = abs(predicted_end_ktc - end_ktc)
                    errors_by_year[year].append(error)

            seasons.append({
                'year': year,
                'fantasyPoints': season.get('fantasy_points', 0),
                'gamesPlayed': season.get('games_played', 0),
                'startKtc': start_ktc,
                'actualEndKtc': end_ktc,
                'predictedEndKtc': predicted_end_ktc or 0,
                'fpChangeYoy': season.get('fp_change_yoy'),
            })

        # Add future prediction for next season (e.g., 2026)
        latest_year = latest.get('year', 2025)
        next_year = latest_year + 1
        if next_year in models:
            future_prediction = predict_next_season(
                models[next_year], player, latest
            )
            if future_prediction:
                seasons.append({
                    'year': next_year,
                    'fantasyPoints': 0,  # Unknown
                    'gamesPlayed': 0,
                    'startKtc': latest_ktc,  # Assume starts where last season ended
                    'actualEndKtc': 0,  # Unknown
                    'predictedEndKtc': future_prediction,
                    'fpChangeYoy': None,
                })

        # Calculate confidence score
        data_factor = 1.0 if len(chronological_seasons) >= 2 else 0.85
        age_factor = 1.0 if current_age <= 30 else (0.9 if current_age <= 35 else 0.75)

        # Historical accuracy from player's prediction errors
        player_errors = [
            abs(s['predictedEndKtc'] - s['actualEndKtc'])
            for s in seasons
            if s['predictedEndKtc'] > 0 and s['actualEndKtc'] > 0
        ]
        if player_errors:
            avg_error = np.mean(player_errors)
            accuracy_factor = max(0.3, 1.0 - avg_error / 1000)
        else:
            accuracy_factor = 0.75  # Lower confidence for players with no historical validation

        # Performance stability
        fps = [s['fantasyPoints'] for s in seasons if s['fantasyPoints'] > 0]
        if len(fps) >= 2:
            fp_cv = np.std(fps) / np.mean(fps) if np.mean(fps) > 0 else 1.0
            stability_factor = max(0.5, 1.0 - fp_cv)
        else:
            stability_factor = 0.7

        # Weighted confidence (0-100 scale)
        confidence_score = int(round(
            70 * (data_factor * 0.25 + age_factor * 0.25 + accuracy_factor * 0.30 + stability_factor * 0.20)
            + 30
        ))
        confidence_score = max(30, min(95, confidence_score))

        chart_players.append({
            'playerId': player_id,
            'name': name,
            'position': position,
            'currentAge': current_age,
            'yearsExp': years_exp,
            'latestKtc': latest_ktc,
            'ktc30dTrend': latest.get('ktc_30d_trend', 0),
            'ktc90dTrend': latest.get('ktc_90d_trend', 0),
            'historicalSnapPct': historical_snap_pct,
            'confidenceScore': confidence_score,
            'confidenceFactors': {
                'dataAvailability': data_factor,
                'ageFactor': age_factor,
                'historicalAccuracy': accuracy_factor,
                'performanceStability': stability_factor,
            },
            'seasons': seasons,
        })

    # Print validation results
    print("\n" + "=" * 60)
    print("LSTM Validation Results by Year (True Forecasting)")
    print("=" * 60)

    for year in sorted(errors_by_year.keys()):
        errors = errors_by_year[year]
        if errors:
            mae = np.mean(errors)
            print(f"  {year}: MAE = {mae:.0f} pts (n={len(errors)})")

    # Build metadata
    metadata = {
        'generatedAt': datetime.now().isoformat(),
        'totalPlayers': len(chart_players),
        'totalSeasons': sum(len(p['seasons']) for p in chart_players),
        'modelType': 'LSTM (True Forecasting)',
        'modelsByYear': {}
    }

    # Add model info - note these are ESTIMATED since we haven't retrained yet
    for year in [2022, 2023, 2024, 2025]:
        year_errors = errors_by_year.get(year, [])
        actual_mae = int(np.mean(year_errors)) if year_errors else 0

        metadata['modelsByYear'][str(year)] = {
            'trainYears': f'2021-{year-1}',
            'mae': actual_mae,
            'features': 16,  # sequence features
            'staticFeatures': 24,
            'modelType': 'Bidirectional LSTM with Attention',
            'forecastingMode': 'true',
        }

    # Save chart data
    output = {
        'players': chart_players,
        'metadata': metadata,
    }

    output_path = Path(__file__).parent.parent.parent / 'thelab' / 'src' / 'app' / 'ktc-predictor' / 'chart-data.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\nChart data saved to: {output_path}")
    print(f"Total players: {len(chart_players)}")

    # Calculate overall stats
    all_seasons = [s for p in chart_players for s in p['seasons']]
    valid_seasons = [s for s in all_seasons if s['actualEndKtc'] and s['predictedEndKtc']]

    if valid_seasons:
        avg_actual = np.mean([s['actualEndKtc'] for s in valid_seasons])
        avg_predicted = np.mean([s['predictedEndKtc'] for s in valid_seasons])
        avg_error = np.mean([abs(s['predictedEndKtc'] - s['actualEndKtc']) for s in valid_seasons])

        print('\nOverall Stats:')
        print(f'  Valid seasons: {len(valid_seasons)}')
        print(f'  Avg actual KTC: {avg_actual:.0f}')
        print(f'  Avg predicted KTC: {avg_predicted:.0f}')
        print(f'  Avg absolute error: {avg_error:.0f} pts')


if __name__ == '__main__':
    main()
