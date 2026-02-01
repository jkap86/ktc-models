"""
LSTM Neural Network for KTC Prediction (PyTorch) - TRUE FORECASTING

This script trains an LSTM model to predict NEXT SEASON's KTC CHANGE
using PRIOR season's weekly time-series data (no data leakage).

Key Design:
- Input: Prior season's 18 weeks of data (KTC, fantasy points, snap %, games)
- Output: Next season's KTC change prediction
- This is TRUE FORECASTING - we only use historical data to predict the future

Example:
- Use 2024 weekly data → Predict 2025 KTC change
- Use 2023 weekly data → Predict 2024 KTC change

Predicting change instead of absolute value:
- Reduces start_ktc dominance in predictions
- Forces model to learn what causes value movement

Enhanced Features (v2):
- EPA integration from advanced-stats.json
- Rolling window features (momentum, volatility)
- Underutilized training data features
- Bidirectional LSTM with attention mechanism
- Position-specific features for better TE/young player prediction

Usage:
    python train_lstm.py
"""

import json
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# PyTorch imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Constants
KTC_MAX_VALUE = 9999
FP_MAX_WEEKLY = 40  # reasonable max for single week
FP_MAX_SEASON = 500  # reasonable max for full season
SEQUENCE_LENGTH = 18  # NFL regular season weeks
ROLLING_WINDOW = 4  # weeks for rolling features

# Position peak ages for age-relative features
POSITION_PEAK_AGES = {'QB': 30, 'RB': 25, 'WR': 27, 'TE': 28}
POSITION_CLIFF_AGES = {'QB': 38, 'RB': 29, 'WR': 32, 'TE': 32}

# Rolling validation configurations
# Format: (test_target_year, train_target_years)
# Each sample uses prior_year's weekly data to predict target_year's KTC change
# Example: target_year=2023 uses 2022 weekly data to predict 2023 KTC change
VALIDATIONS = [
    (2022, [2021]),                     # Train: 2020->2021 pairs, Test: 2021->2022
    (2023, [2021, 2022]),               # Train: 2020->2021, 2021->2022, Test: 2022->2023
    (2024, [2021, 2022, 2023]),         # etc.
    (2025, [2021, 2022, 2023, 2024]),
]


def load_training_data():
    """Load training data from JSON file."""
    data_path = Path(__file__).parent / 'data' / 'training-data.json'
    with open(data_path, 'r') as f:
        return json.load(f)


def load_advanced_stats():
    """Load EPA and advanced stats from advanced-stats.json if available."""
    stats_path = Path(__file__).parent / 'data' / 'advanced-stats.json'
    if stats_path.exists():
        with open(stats_path, 'r') as f:
            return json.load(f)
    return None


def get_player_epa_features(advanced_stats, player_id, season, position):
    """
    Get EPA-based features for a player-season.

    Returns 4 normalized features based on position:
    - WR/TE: epa_per_target, target_success_rate, avg_target_depth, cpoe
    - RB: rush_epa_per_carry, rush_success_rate, yards_per_carry, receiving_epa
    - QB: pass_epa_per_attempt, pass_success_rate, cpoe, protection_quality
    """
    if not advanced_stats or not player_id:
        return [0.0] * 4

    player_id = str(player_id)
    season = str(season)

    if position in ['WR', 'TE']:
        stats = advanced_stats.get('receiving', {}).get(player_id, {}).get(season, {})
        return [
            min(1.0, max(-1.0, (stats.get('epa_per_target', 0) or 0) / 0.5)),
            stats.get('target_success_rate', 0) or 0,
            min(1.0, (stats.get('avg_target_depth', 0) or 0) / 15),
            min(1.0, max(-1.0, (stats.get('cpoe', 0) or 0) / 10)),
        ]
    elif position == 'RB':
        rush_stats = advanced_stats.get('rushing', {}).get(player_id, {}).get(season, {})
        recv_stats = advanced_stats.get('receiving', {}).get(player_id, {}).get(season, {})
        return [
            min(1.0, max(-1.0, (rush_stats.get('rush_epa_per_carry', 0) or 0) / 0.3)),
            rush_stats.get('rush_success_rate', 0) or 0,
            min(1.0, (rush_stats.get('yards_per_carry', 0) or 0) / 6),
            min(1.0, max(-1.0, (recv_stats.get('epa_per_target', 0) or 0) / 0.5)),
        ]
    elif position == 'QB':
        stats = advanced_stats.get('passing', {}).get(player_id, {}).get(season, {})
        return [
            min(1.0, max(-1.0, (stats.get('pass_epa_per_attempt', 0) or 0) / 0.4)),
            stats.get('pass_success_rate', 0) or 0,
            min(1.0, max(-1.0, (stats.get('cpoe', 0) or 0) / 10)),
            1.0 - min(1.0, (stats.get('pressure_rate', 0) or 0)),
        ]
    return [0.0] * 4


def compute_rolling_features(weekly_data, window=ROLLING_WINDOW):
    """
    Compute rolling window features from weekly sequence.

    For each week, computes:
    - ktc_momentum: average KTC change over window
    - ktc_volatility: std dev of KTC over window
    - fp_rolling_avg: rolling average FP
    - trend_direction: 1 if trending up, 0 otherwise
    """
    rolling_features = []
    ktc_values = [w[0] for w in weekly_data]  # ktc_normalized
    fp_values = [w[2] for w in weekly_data]   # fp_normalized

    for w in range(len(weekly_data)):
        start = max(0, w - window + 1)
        ktc_window = ktc_values[start:w+1]
        fp_window = fp_values[start:w+1]

        # KTC momentum: difference from start to end of window
        ktc_momentum = (ktc_window[-1] - ktc_window[0]) if len(ktc_window) > 1 else 0

        # KTC volatility: standard deviation within window
        ktc_volatility = np.std(ktc_window) if len(ktc_window) > 1 else 0

        # FP rolling average
        fp_avg = np.mean(fp_window)

        # Trend direction: 1 if KTC is increasing
        trend_up = 1.0 if len(ktc_window) > 1 and ktc_window[-1] > ktc_window[0] else 0.0

        rolling_features.append([
            ktc_momentum * 10,  # Scale up for visibility
            ktc_volatility * 10,
            fp_avg,
            trend_up,
        ])

    return rolling_features


def prepare_lstm_data(training_data, advanced_stats=None, verbose=True):
    """
    Convert training data to LSTM-compatible format for TRUE FORECASTING.

    KEY CHANGE: Uses PRIOR season's weekly data to predict NEXT season's KTC change.
    This eliminates data leakage - we only use historical data for predictions.

    For each player with 2+ seasons, creates pairs:
    - Input: prior_season's weekly_ktc + weekly_stats (18 weeks)
    - Target: target_season's (end_ktc - start_ktc) / KTC_MAX (next season's change)

    Enhanced Features (v2):
    - Weekly: 16 features (8 base + 4 rolling + 4 performance) from PRIOR season
    - Static: 24 features adjusted for target season (age+1, exp+1, etc.)

    Returns:
        X_seq: (n_samples, 18, n_weekly_features) - weekly sequences from prior season
        X_static: (n_samples, n_static_features) - player-level features
        y: (n_samples,) - NEXT season's KTC change normalized and shifted to [0,1]
        years: (n_samples,) - TARGET year for each sample (the year being predicted)
        start_ktcs: (n_samples,) - start KTC of TARGET season for converting predictions
        player_info: list of dicts with player name/position for debugging
    """
    sequences = []
    static_features = []
    targets = []
    sample_years = []
    start_ktcs = []
    player_info = []

    skipped_no_weekly = 0
    skipped_incomplete = 0
    skipped_single_season = 0

    for player in training_data['players']:
        position = player.get('position', 'WR')
        player_id = player.get('player_id')

        # Sort seasons by year to ensure proper ordering
        seasons = sorted(player['seasons'], key=lambda s: s.get('year', 0))

        # Need at least 2 seasons to create a prior->target pair
        if len(seasons) < 2:
            skipped_single_season += 1
            continue

        # Create pairs of consecutive seasons
        for i in range(len(seasons) - 1):
            prior_season = seasons[i]
            target_season = seasons[i + 1]

            # Validate prior season has weekly data
            if not prior_season.get('weekly_ktc') or not prior_season.get('weekly_stats'):
                skipped_no_weekly += 1
                continue

            if len(prior_season['weekly_ktc']) < SEQUENCE_LENGTH:
                skipped_incomplete += 1
                continue

            # Validate target season has KTC data for target calculation
            if not target_season.get('end_ktc') or not target_season.get('start_ktc'):
                continue

            # Build a week-to-stats mapping from PRIOR season
            stats_by_week = {}
            for ws in prior_season.get('weekly_stats', []):
                week_num = ws.get('week')
                if week_num:
                    stats_by_week[week_num] = ws

            # ========================================
            # WEEKLY SEQUENCE FEATURES (16 features)
            # All from PRIOR season
            # ========================================
            weekly_seq = []
            cumulative_fp = 0
            cumulative_games = 0
            prior_ktc = prior_season.get('start_ktc', 0) or 1
            fp_values = []  # For boom/bust calculation

            # First pass: collect base features and FP values from PRIOR season
            base_weekly = []
            for w in range(SEQUENCE_LENGTH):
                wk_ktc_data = prior_season['weekly_ktc'][w]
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
                    wk_ktc / KTC_MAX_VALUE,                  # 0: ktc_normalized
                    ktc_change,                              # 1: ktc_change from prior week
                    wk_fp / FP_MAX_WEEKLY,                   # 2: fp_normalized (weekly)
                    cumulative_fp / FP_MAX_SEASON,           # 3: cumulative_fp
                    wk_games,                                # 4: games (0 or 1)
                    wk_snap,                                 # 5: snap_pct
                    cumulative_games / 17,                   # 6: games_normalized
                    (w + 1) / SEQUENCE_LENGTH,               # 7: week_normalized
                ])
                prior_ktc = wk_ktc

            # Compute rolling features from base weekly data
            rolling_feats = compute_rolling_features(base_weekly)

            # Calculate boom/bust thresholds from played weeks only
            played_fp = [fp for fp in fp_values if fp > 0]
            player_avg_fp = np.mean(played_fp) if played_fp else 0
            boom_threshold = player_avg_fp * 1.5
            bust_threshold = player_avg_fp * 0.5

            # Second pass: combine all features
            for w in range(SEQUENCE_LENGTH):
                wk_fp = fp_values[w]

                # Boom/bust flags
                boom_flag = 1.0 if wk_fp > boom_threshold and wk_fp > 0 else 0.0
                bust_flag = 1.0 if 0 < wk_fp < bust_threshold else 0.0

                # Season phase: early (1-4), mid (5-12), late (13+)
                week_num = w + 1
                if week_num <= 4:
                    season_phase = 0.0
                elif week_num <= 12:
                    season_phase = 0.5
                else:
                    season_phase = 1.0

                # Combine: 8 base + 4 rolling + 4 performance = 16 features
                weekly_seq.append(
                    base_weekly[w] +           # 8 base features
                    rolling_feats[w] +         # 4 rolling features
                    [boom_flag, bust_flag, season_phase, wk_fp / (player_avg_fp + 0.01)]  # 4 performance
                )

            # ========================================
            # STATIC FEATURES (24 features)
            # Use PRIOR season data, but adjust age/exp for TARGET season
            # ========================================
            # Position one-hot (4)
            pos_onehot = [
                1.0 if position == 'QB' else 0.0,
                1.0 if position == 'RB' else 0.0,
                1.0 if position == 'WR' else 0.0,
                1.0 if position == 'TE' else 0.0,
            ]

            # Demographics - use prior season end_ktc as baseline, age+1 for target season
            prior_end_ktc = prior_season.get('end_ktc', 0) or 0
            prior_age = prior_season.get('age', 25) or 25
            target_age = prior_age + 1  # Age in target season
            prior_years_exp = prior_season.get('years_exp', 1) or 1
            target_years_exp = prior_years_exp + 1
            draft_round = prior_season.get('draft_round')

            # Age-relative features for TARGET season
            peak_age = POSITION_PEAK_AGES.get(position, 27)
            cliff_age = POSITION_CLIFF_AGES.get(position, 32)
            years_from_peak = (target_age - peak_age) / 10  # Negative = before peak
            years_to_cliff = max(0, cliff_age - target_age) / 10

            # EPA features (4) - from PRIOR season (what we know)
            epa_features = get_player_epa_features(
                advanced_stats, player_id, prior_season['year'], position
            )

            # Features from PRIOR season (8)
            ktc_30d_trend = prior_season.get('ktc_30d_trend', 0) or 0
            ktc_90d_trend = prior_season.get('ktc_90d_trend', 0) or 0
            ktc_volatility = prior_season.get('ktc_volatility', 0) or 0
            # prior_year_fp is now the prior season's actual FP
            prior_season_fp = prior_season.get('fantasy_points', 0) or 0
            # YoY change based on prior season's data
            fp_change_yoy = prior_season.get('fp_change_yoy', 0) or 0
            is_breakout = prior_season.get('is_breakout_candidate', 0) or 0
            boom_rate = prior_season.get('boom_rate', 0) or 0
            bust_rate = prior_season.get('bust_rate', 0) or 0

            # Opportunity features from PRIOR season (4)
            target_share = prior_season.get('target_share', 0) or 0
            rush_share = prior_season.get('rush_share', 0) or 0
            snap_pct = prior_season.get('snap_pct', 0) or 0
            red_zone_opps = (prior_season.get('red_zone_targets', 0) or 0) + (prior_season.get('red_zone_touches', 0) or 0)
            red_zone_norm = min(1.0, red_zone_opps / 50)  # Normalize

            # PFF grades from PRIOR season (normalized 0-1)
            pff_grade = (prior_season.get('pff_overall_grade', 0) or 0) / 100

            # Build static feature vector (24 features)
            static = (
                pos_onehot +                                    # 4: position one-hot
                [
                    target_age / 40,                            # 5: age in TARGET season
                    target_years_exp / 20,                      # 6: experience in TARGET season
                    prior_end_ktc / KTC_MAX_VALUE,              # 7: prior season end KTC (baseline)
                    (draft_round or 7) / 7,                     # 8: draft capital
                    years_from_peak,                            # 9: years from peak (target season)
                    years_to_cliff,                             # 10: years to cliff (target season)
                ] +
                epa_features +                                  # 11-14: EPA features (prior season)
                [
                    ktc_30d_trend * 10,                         # 15: KTC momentum (prior season end)
                    ktc_90d_trend * 10,                         # 16: longer KTC trend
                    ktc_volatility * 10,                        # 17: KTC volatility
                    prior_season_fp / FP_MAX_SEASON,            # 18: prior season production
                    fp_change_yoy,                              # 19: year-over-year change
                    float(is_breakout),                         # 20: breakout candidate flag
                    boom_rate,                                  # 21: boom game rate
                    bust_rate,                                  # 22: bust game rate
                    target_share + rush_share,                  # 23: opportunity share
                    pff_grade,                                  # 24: PFF overall grade
                ]
            )

            # ========================================
            # TARGET: NEXT season's KTC change
            # ========================================
            target_start_ktc = target_season['start_ktc']
            target_end_ktc = target_season['end_ktc']
            ktc_change = (target_end_ktc - target_start_ktc) / KTC_MAX_VALUE
            target = ktc_change + 0.5  # Shift to [0, 1] range
            target = max(0.0, min(1.0, target))

            sequences.append(weekly_seq)
            static_features.append(static)
            targets.append(target)
            sample_years.append(target_season['year'])  # Year being PREDICTED
            start_ktcs.append(target_start_ktc)         # Target season's start KTC
            player_info.append({
                'name': player.get('name', 'Unknown'),
                'position': position,
                'year': target_season['year'],
                'prior_year': prior_season['year'],
                'start_ktc': target_start_ktc,
                'end_ktc': target_end_ktc,
                'age': target_age,
            })

    if verbose:
        print(f"\nData Preparation Summary (TRUE FORECASTING MODE):")
        print(f"  Valid samples: {len(sequences)}")
        print(f"  Skipped (single season players): {skipped_single_season}")
        print(f"  Skipped (no weekly data): {skipped_no_weekly}")
        print(f"  Skipped (incomplete weeks): {skipped_incomplete}")
        print(f"  Target years: {sorted(set(sample_years))}")
        print(f"  Weekly features: {len(sequences[0][0]) if sequences else 0}")
        print(f"  Static features: {len(static_features[0]) if static_features else 0}")
        print(f"  Target: NEXT SEASON KTC CHANGE (shifted to [0,1])")
        print(f"  EPA data: {'Available' if advanced_stats else 'Not available'}")

    return (
        np.array(sequences, dtype=np.float32),
        np.array(static_features, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(sample_years),
        np.array(start_ktcs, dtype=np.float32),
        player_info
    )


class KTCDataset(Dataset):
    """PyTorch Dataset for KTC prediction."""

    def __init__(self, X_seq, X_static, y):
        self.X_seq = torch.FloatTensor(X_seq)
        self.X_static = torch.FloatTensor(X_static)
        self.y = torch.FloatTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X_seq[idx], self.X_static[idx], self.y[idx]


class AttentionLayer(nn.Module):
    """Attention mechanism for LSTM outputs."""

    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, lstm_output):
        # lstm_output: (batch, seq_len, hidden_size)
        attn_weights = self.attention(lstm_output)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)  # Normalize across sequence
        # Weighted sum of LSTM outputs
        context = (lstm_output * attn_weights).sum(dim=1)  # (batch, hidden_size)
        return context, attn_weights.squeeze(-1)


class LSTMModel(nn.Module):
    """
    Enhanced LSTM model for KTC prediction with:
    - Bidirectional LSTM for capturing forward and backward patterns
    - Attention mechanism for focusing on important weeks
    - Larger hidden size for more complex patterns
    """

    def __init__(self, seq_features=16, static_features=24, hidden_size=128,
                 num_layers=2, dropout=0.2, bidirectional=True):
        super(LSTMModel, self).__init__()

        self.bidirectional = bidirectional
        self.hidden_multiplier = 2 if bidirectional else 1

        # Bidirectional LSTM for sequence processing
        self.lstm = nn.LSTM(
            input_size=seq_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Attention layer
        lstm_output_size = hidden_size * self.hidden_multiplier
        self.attention = AttentionLayer(lstm_output_size)

        # Dense layers after concatenation
        combined_size = lstm_output_size + static_features
        self.fc1 = nn.Linear(combined_size, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.fc3 = nn.Linear(32, 1)

        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, seq_input, static_input):
        # Process sequence through bidirectional LSTM
        lstm_out, _ = self.lstm(seq_input)  # (batch, seq_len, hidden*2)

        # Apply attention to get weighted context
        context, attn_weights = self.attention(lstm_out)  # (batch, hidden*2)

        # Concatenate with static features
        combined = torch.cat([context, static_input], dim=1)

        # Dense layers with batch normalization
        x = self.relu(self.bn1(self.fc1(combined)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.sigmoid(self.fc3(x))

        return x.squeeze()


class LSTMModelLegacy(nn.Module):
    """Original LSTM model for comparison (backward compatibility)."""

    def __init__(self, seq_features=8, static_features=8, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModelLegacy, self).__init__()

        self.lstm = nn.LSTM(
            input_size=seq_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        combined_size = hidden_size + static_features
        self.fc1 = nn.Linear(combined_size, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)

        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, seq_input, static_input):
        lstm_out, (h_n, c_n) = self.lstm(seq_input)
        lstm_last = h_n[-1]
        combined = torch.cat([lstm_last, static_input], dim=1)

        x = self.relu(self.fc1(combined))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))

        return x.squeeze()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for X_seq, X_static, y in dataloader:
        X_seq = X_seq.to(device)
        X_static = X_static.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        outputs = model(X_seq, X_static)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    predictions = []
    actuals = []

    with torch.no_grad():
        for X_seq, X_static, y in dataloader:
            X_seq = X_seq.to(device)
            X_static = X_static.to(device)
            y = y.to(device)

            outputs = model(X_seq, X_static)
            loss = criterion(outputs, y)
            total_loss += loss.item()

            # Handle both batch and single-item cases
            out_np = outputs.cpu().numpy()
            y_np = y.cpu().numpy()
            predictions.extend(out_np.flatten().tolist())
            actuals.extend(y_np.flatten().tolist())

    return total_loss / len(dataloader), np.array(predictions), np.array(actuals)


def train_and_validate():
    """Train LSTM with rolling validation and compare against XGBoost."""

    print("=" * 60)
    print("LSTM Training for KTC Prediction (PyTorch) - Enhanced v2")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Load training data and advanced stats
    print("\nLoading training data...")
    data = load_training_data()

    print("Loading advanced stats (EPA)...")
    advanced_stats = load_advanced_stats()

    X_seq, X_static, y, years, start_ktcs, player_info = prepare_lstm_data(
        data, advanced_stats=advanced_stats
    )

    print(f"\nData shapes:")
    print(f"  X_seq: {X_seq.shape} (samples × weeks × features)")
    print(f"  X_static: {X_static.shape} (samples × static features)")
    print(f"  y: {y.shape} (KTC change, shifted to [0,1])")
    print(f"  start_ktcs: {start_ktcs.shape} (for inference conversion)")

    results = {}
    all_predictions = []

    for test_year, train_years in VALIDATIONS:
        print(f"\n{'=' * 50}")
        print(f"Validation: Train on {train_years}, Test on {test_year}")
        print(f"{'=' * 50}")

        # Create masks
        train_mask = np.isin(years, train_years)
        test_mask = years == test_year

        if train_mask.sum() == 0 or test_mask.sum() == 0:
            print(f"  Skipping - insufficient data")
            continue

        # Split data
        X_seq_train, X_seq_test = X_seq[train_mask], X_seq[test_mask]
        X_static_train, X_static_test = X_static[train_mask], X_static[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        start_ktcs_test = start_ktcs[test_mask]

        # Further split training into train/val (80/20)
        n_train = len(y_train)
        indices = np.random.permutation(n_train)
        val_size = int(0.2 * n_train)
        train_idx, val_idx = indices[val_size:], indices[:val_size]

        X_seq_tr, X_seq_val = X_seq_train[train_idx], X_seq_train[val_idx]
        X_static_tr, X_static_val = X_static_train[train_idx], X_static_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        print(f"  Training samples: {len(y_tr)}")
        print(f"  Validation samples: {len(y_val)}")
        print(f"  Test samples: {len(y_test)}")

        # Create datasets and dataloaders
        train_dataset = KTCDataset(X_seq_tr, X_static_tr, y_tr)
        val_dataset = KTCDataset(X_seq_val, X_static_val, y_val)
        test_dataset = KTCDataset(X_seq_test, X_static_test, y_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        # Build enhanced model with attention
        model = LSTMModel(
            seq_features=X_seq.shape[2],
            static_features=X_static.shape[1],
            hidden_size=128,
            num_layers=2,
            dropout=0.2,
            bidirectional=True
        ).to(device)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        # Training loop with early stopping
        print(f"\n  Training LSTM...")
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        best_model_state = None

        for epoch in range(100):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, _, _ = evaluate(model, val_loader, criterion, device)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

            if (epoch + 1) % 10 == 0:
                print(f"    Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        # Load best model
        model.load_state_dict(best_model_state)

        # Evaluate on test set
        _, y_pred_norm, y_test_norm = evaluate(model, test_loader, criterion, device)

        # Convert predictions back to KTC scale
        # y_pred_norm is shifted change: [0, 1] -> unshift to get change -> add to start_ktc
        predicted_change = (y_pred_norm - 0.5) * KTC_MAX_VALUE
        y_pred_ktc = start_ktcs_test + predicted_change
        y_pred_ktc = np.clip(y_pred_ktc, 0, KTC_MAX_VALUE)

        # Convert actual targets back
        actual_change = (y_test - 0.5) * KTC_MAX_VALUE
        y_test_ktc = start_ktcs_test + actual_change

        # Calculate metrics
        errors = y_pred_ktc - y_test_ktc
        mae = np.mean(np.abs(errors))
        bias = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))

        results[test_year] = {
            'mae': float(mae),
            'bias': float(bias),
            'rmse': float(rmse),
            'n_train': int(train_mask.sum()),
            'n_test': int(test_mask.sum()),
        }

        print(f"\n  Results for {test_year}:")
        print(f"    MAE:  {mae:.0f} pts")
        print(f"    Bias: {bias:+.0f} pts")
        print(f"    RMSE: {rmse:.0f} pts")

        # Save predictions for analysis with age info
        test_indices = np.where(test_mask)[0]
        for i, idx in enumerate(test_indices):
            all_predictions.append({
                'name': player_info[idx]['name'],
                'position': player_info[idx]['position'],
                'year': test_year,
                'start_ktc': player_info[idx]['start_ktc'],
                'actual_end_ktc': int(y_test_ktc[i]),
                'predicted_end_ktc': int(y_pred_ktc[i]),
                'error': int(errors[i]),
                'age': player_info[idx].get('age', 25),
            })

        # Save model
        model_path = Path(__file__).parent / 'models' / f'lstm-{test_year}.pt'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path)
        print(f"  Model saved: {model_path}")

    # Print comparison with XGBoost
    print("\n" + "=" * 60)
    print("Comparison: LSTM vs XGBoost")
    print("=" * 60)

    xgboost_mae = {2022: 356, 2023: 350, 2024: 294, 2025: 221}

    print(f"\n{'Year':<8} {'XGBoost MAE':<15} {'LSTM MAE':<15} {'Difference':<12} {'Winner'}")
    print("-" * 60)

    for year in sorted(results.keys()):
        xgb = xgboost_mae.get(year, 0)
        lstm = results[year]['mae']
        diff = lstm - xgb
        winner = "LSTM" if lstm < xgb else "XGBoost"
        print(f"{year:<8} {xgb:<15.0f} {lstm:<15.0f} {diff:+12.0f} {winner}")

    # Save results
    output_path = Path(__file__).parent / 'lstm-validation-results.json'
    with open(output_path, 'w') as f:
        json.dump({
            'results': results,
            'xgboost_comparison': xgboost_mae,
            'predictions': all_predictions[:100],  # Sample of predictions
        }, f, indent=2)

    print(f"\nResults saved to: {output_path}")

    # Analyze worst predictions for 2025
    if 2025 in results:
        print("\n" + "=" * 60)
        print("Worst Predictions for 2025")
        print("=" * 60)

        preds_2025 = [p for p in all_predictions if p['year'] == 2025]
        preds_2025.sort(key=lambda x: abs(x['error']), reverse=True)

        print(f"\n{'Player':<25} {'Pos':<4} {'Start':<7} {'Actual':<7} {'Pred':<7} {'Error':>8}")
        print("-" * 70)
        for p in preds_2025[:15]:
            print(f"{p['name']:<25} {p['position']:<4} {p['start_ktc']:<7} {p['actual_end_ktc']:<7} {p['predicted_end_ktc']:<7} {p['error']:>+8}")

        # Error analysis by position
        print("\n" + "=" * 60)
        print("Error Analysis by Position (2025)")
        print("=" * 60)

        print(f"\n{'Position':<10} {'Count':<8} {'MAE':<10} {'Bias':<12}")
        print("-" * 45)
        for pos in ['QB', 'RB', 'WR', 'TE']:
            pos_preds = [p for p in preds_2025 if p['position'] == pos]
            if pos_preds:
                pos_mae = np.mean([abs(p['error']) for p in pos_preds])
                pos_bias = np.mean([p['error'] for p in pos_preds])
                print(f"{pos:<10} {len(pos_preds):<8} {pos_mae:<10.0f} {pos_bias:+.0f}")

        # Error analysis by age group
        print("\n" + "=" * 60)
        print("Error Analysis by Age Group (2025)")
        print("=" * 60)

        age_groups = [
            ('Young (<=24)', lambda p: p['age'] <= 24),
            ('Prime (25-28)', lambda p: 25 <= p['age'] <= 28),
            ('Veteran (29-31)', lambda p: 29 <= p['age'] <= 31),
            ('Old (32+)', lambda p: p['age'] >= 32),
        ]

        print(f"\n{'Age Group':<18} {'Count':<8} {'MAE':<10} {'Bias':<12}")
        print("-" * 50)
        for name, filter_fn in age_groups:
            group_preds = [p for p in preds_2025 if filter_fn(p)]
            if group_preds:
                group_mae = np.mean([abs(p['error']) for p in group_preds])
                group_bias = np.mean([p['error'] for p in group_preds])
                print(f"{name:<18} {len(group_preds):<8} {group_mae:<10.0f} {group_bias:+.0f}")

        # Error analysis by KTC tier
        print("\n" + "=" * 60)
        print("Error Analysis by KTC Tier (2025)")
        print("=" * 60)

        tiers = [
            ('Elite (>7000)', lambda p: p['start_ktc'] > 7000),
            ('High (4000-7000)', lambda p: 4000 <= p['start_ktc'] <= 7000),
            ('Mid (1500-4000)', lambda p: 1500 <= p['start_ktc'] < 4000),
            ('Low (<1500)', lambda p: p['start_ktc'] < 1500),
        ]

        print(f"\n{'Tier':<18} {'Count':<8} {'MAE':<10} {'Bias':<12}")
        print("-" * 50)
        for name, filter_fn in tiers:
            tier_preds = [p for p in preds_2025 if filter_fn(p)]
            if tier_preds:
                tier_mae = np.mean([abs(p['error']) for p in tier_preds])
                tier_bias = np.mean([p['error'] for p in tier_preds])
                print(f"{name:<18} {len(tier_preds):<8} {tier_mae:<10.0f} {tier_bias:+.0f}")

    return results


def main():
    """Main entry point."""
    # Set random seeds for reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    results = train_and_validate()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
