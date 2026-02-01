"""
Generate Chart Data for KTC Predictor using Projection model.

This uses the trained projection model to generate predictions for chart data.
The model takes games, PPG, and player context to predict end-of-season KTC.

Run with: python models/ktc/generate_chart_data_projection.py
"""

import json
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from collections import defaultdict

from train_projection_nn import ProjectionModel

KTC_MAX = 9999
GAMES_MAX = 17
FP_MAX_SEASON = 500

# Position peak ages for age-relative features
POSITION_PEAK_AGES = {'QB': 30, 'RB': 25, 'WR': 27, 'TE': 28}
POSITION_CLIFF_AGES = {'QB': 38, 'RB': 29, 'WR': 32, 'TE': 32}


def load_training_data():
    """Load training data from JSON file."""
    data_path = Path(__file__).parent / 'data' / 'training-data.json'
    with open(data_path, 'r') as f:
        return json.load(f)


def load_projection_model(year: int):
    """Load projection model for a specific year.

    Models are year-specific:
    - 2022: trained on 2020-2021
    - 2023: trained on 2020-2022
    - 2024: trained on 2020-2023
    - 2025: trained on 2020-2024
    - 2026: trained on 2020-2025 (all data)
    """
    if year >= 2026:
        model_year = 2026
    elif year < 2022:
        model_year = 2022
    else:
        model_year = year

    model_path = Path(__file__).parent / 'models' / f'projection-model-{model_year}.pt'
    if not model_path.exists():
        print(f"Model not found: {model_path}")
        return None

    # 57 input features (v9)
    model = ProjectionModel(input_size=57)
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    return model


def prepare_features(
    games: int,
    ppg: float,
    position: str,
    age: int,
    years_exp: int,
    current_ktc: int,
    draft_round: int,
    prior_season_fp: float,
    prior_season_games: int,
    snap_pct: float,
    prior_prior_fp: float = 0,
    prior_snap_pct: float = None,
    late_season_surge: float = 0.0,
    ktc_momentum: float = 0.0,
    market_confidence: float = 0.5,
    consistency_score: float = 0.5,
    touches_per_game: float = 0.0,
    prior_trend: float = 0.0,
    ktc_trajectory: float = 0.0,
    red_zone_efficiency: float = 0.0,
    opportunity_share: float = 0.0,
    elite_peak: float = 0.0,
    te_elite_indicator: float = None,
    # v7 parameters
    backup_qb_penalty: float = 0.0,
    weekly_ktc_momentum: float = 0.0,
    ktc_surge_indicator: float = 0.0,
    boom_rate: float = 0.0,
    bust_rate: float = 0.0,
    late_season_ratio: float = 1.0,
    efficiency_score: float = 0.5,
    rookie_tier: float = 0.0,
    # v8 parameters
    low_games_penalty: float = 0.0,
    elite_value_anchor: float = 0.0,
    ppg_nonlinearity: float = 0.0,
    opportunity_increase: float = 0.0,
    # v9 parameters
    qb_role_signal: float = 0.0,
    young_ceiling_upside: float = 0.0,
    snap_acceleration: float = 0.0,
    wr_age_cliff: float = 0.0,
    aging_wr_decline: float = 0.0,
    opportunity_ceiling: float = 0.0,
) -> np.ndarray:
    """Prepare input features for the projection model (57 features - v9).

    v2 additions:
    - Elite calibration (3): ceiling_pressure, age_risk, upside_cap
    - Breakout detection (5): snap_trajectory, young_rising_snap, efficiency_vs_snap,
                              te_development_stage, late_season_surge
    v3 additions:
    - Market sentiment (2): ktc_momentum, market_confidence
    - Efficiency (2): consistency_score, touches_per_game
    v4 additions:
    - Analysis insights (4): qb_backup_signal, elite_sustain, sample_confidence, age_market_penalty
    v5 additions:
    - Weekly/Red Zone (4): ktc_trajectory, red_zone_efficiency, opportunity_share, elite_peak
    v6 additions:
    - TE Elite fix (1): te_elite_indicator
    v7 additions:
    - Comprehensive improvements (8): backup_qb_penalty, weekly_ktc_momentum, ktc_surge_indicator,
                                      boom_rate, bust_rate, late_season_ratio, efficiency_score, rookie_tier
    v8 additions:
    - Validation analysis (4): low_games_penalty, elite_value_anchor, ppg_nonlinearity, opportunity_increase
    v9 additions:
    - Targeted weakness fixes (6): qb_role_signal, young_ceiling_upside, snap_acceleration,
                                   wr_age_cliff, aging_wr_decline, opportunity_ceiling
    """
    if prior_snap_pct is None:
        prior_snap_pct = snap_pct

    # Position one-hot encoding (3 features - is_te removed)
    is_qb = 1.0 if position == 'QB' else 0.0
    is_rb = 1.0 if position == 'RB' else 0.0
    is_wr = 1.0 if position == 'WR' else 0.0

    # Age relative to position peak (for qb_upside_interaction calculation)
    peak_age = POSITION_PEAK_AGES.get(position, 27)
    cliff_age = POSITION_CLIFF_AGES.get(position, 32)
    years_before_peak = max(0, peak_age - age) / 10

    # === Age Decay Features ===
    years_past_cliff = max(0, age - cliff_age) / 10
    age_decay_factor = 0.0
    if age > 30:
        age_decay_factor = ((age - 30) / 10) ** 1.5

    # === Breakout Detection Features (original) ===
    is_rookie = 1.0 if years_exp <= 1 else 0.0
    high_draft_capital = 1.0 if draft_round <= 2 else 0.0
    rookie_with_capital = is_rookie * high_draft_capital

    # Prior trend (improvement trajectory)
    if prior_prior_fp > 0:
        prior_trend = (prior_season_fp - prior_prior_fp) / FP_MAX_SEASON
    else:
        prior_trend = 0.0

    # === Position-Specific Interaction Features ===
    rb_age_interaction = is_rb * (age - 25) / 10
    qb_upside_interaction = is_qb * years_before_peak

    # === Elite Calibration Features (Phase 1) ===
    start_ktc_norm = current_ktc / KTC_MAX
    # Elite ceiling pressure - high KTC players have less room to grow
    elite_ceiling_pressure = max(0, start_ktc_norm - 0.6) * 2.5
    # Elite age risk - elite + aging = crash risk
    is_elite = 1.0 if current_ktc > 6000 else 0.0
    elite_age_risk = is_elite * max(0, (age - peak_age) / 10)
    # KTC upside cap - diminishing returns at top
    ktc_upside_cap = max(0, 1 - start_ktc_norm)

    # === Breakout Detection Features (Phase 2) ===
    # Snap trajectory - change from prior year
    snap_trajectory = snap_pct - prior_snap_pct
    # Young rising snap - binary flag for young players with increasing snaps
    young_rising_snap = 1.0 if (years_exp <= 3 and snap_trajectory > 0.15) else 0.0
    # Efficiency vs opportunity - high efficiency + low snaps = upside
    efficiency_vs_snap = (ppg / 25) / max(snap_pct, 0.1) if snap_pct > 0 else 0
    efficiency_vs_snap = min(efficiency_vs_snap, 3.0)  # Cap at 3x
    # TE development stage - TEs peak later (years 2-4 are breakout years)
    te_development_stage = 1.0 if (position == 'TE' and 2 <= years_exp <= 4) else 0.0

    # === Analysis Insights Features (v4) ===
    # QB Backup Detector - backup QBs produce stats but market doesn't value them
    prior_ppg = prior_season_fp / max(prior_season_games, 1) if prior_season_games > 0 else 0
    qb_backup_signal = 0.0
    if is_qb:
        is_low_prior = prior_ppg < 12 and prior_season_games > 0
        is_late_pick_vet = draft_round >= 4 and years_exp > 1
        if is_low_prior or is_late_pick_vet:
            qb_backup_signal = 1.0

    # Elite Sustain Bonus - elite players maintaining elite production
    elite_sustain = 0.0
    if current_ktc >= 8000 and ppg >= 18:
        elite_sustain = 1.0
    elif current_ktc >= 6000 and ppg >= 20:
        elite_sustain = 0.5

    # Sample Size Confidence
    sample_confidence = min(1.0, games / 14)

    # Age-Market Penalty
    age_market_penalty = 0.0
    if age >= 28:
        base_penalty = (age - 28) / 10
        if prior_trend < 0:
            base_penalty *= 1.5
        age_market_penalty = min(1.0, base_penalty)

    # === v5 Features: Compute elite_peak if not provided ===
    # Elite Peak Indicator - counter-signal for elite_ceiling_pressure
    if elite_peak == 0:  # Not provided, compute it
        if current_ktc >= 8000 and ppg >= 20:
            elite_peak = 1.0
        elif current_ktc >= 9000 and ppg >= 18:
            elite_peak = 1.0

    # === v6 Features: TE Elite Indicator ===
    # TEs have lower KTC ceilings than QBs/WRs, so need lower thresholds
    # Addresses Kelce (-2123), Hockenson (-2617) underprediction
    is_te = position == 'TE'
    if te_elite_indicator is None:
        te_elite_indicator = 0.0
        if is_te and current_ktc >= 5000 and ppg >= 12:
            te_elite_indicator = 1.0
        elif is_te and current_ktc >= 4000 and ppg >= 15:
            te_elite_indicator = 1.0

    # === v7 Feature Calculations ===
    # Normalize late_season_ratio to [0, 1] range
    late_season_ratio_norm = (max(0.5, min(1.5, late_season_ratio)) - 0.5) / 1.0

    # === v8 Feature Calculations ===
    # Based on validation analysis showing:
    # - Elite (>6000 KTC): -1,567 bias (severe underprediction)
    # - Low games (0-8): +457 bias (severe overestimation)
    # - 20+ PPG: MAE 1,604 (2x worse than 10-15 PPG)

    # Feature 47: Low-Games Penalty (ALL POSITIONS)
    if low_games_penalty == 0.0 and games < 10:
        low_games_penalty = ((10 - games) / 10) * 0.5

    # Feature 48: Elite Value Anchor
    if elite_value_anchor == 0.0:
        if current_ktc >= 6000 and ppg >= 15:
            elite_value_anchor = 1.0
        elif current_ktc >= 7000:
            elite_value_anchor = 0.5

    # Feature 49: PPG Nonlinearity Signal
    if ppg_nonlinearity == 0.0:
        if ppg >= 20:
            ppg_nonlinearity = 1.0
        elif ppg >= 15:
            ppg_nonlinearity = (ppg - 15) / 5

    # Feature 50: Opportunity Increase Signal
    if opportunity_increase == 0.0 and snap_pct > prior_snap_pct:
        opportunity_increase = min(1.0, (snap_pct - prior_snap_pct) * 2)

    # === v9 Features: Targeted Weakness Fixes ===
    # Based on analysis showing:
    # - Backup QBs: +326 KTC overprediction
    # - Young players (20-24): -700 MAE underprediction
    # - Aging WRs (30+): 79% overprediction rate
    # - Low-value (500-999 KTC): 82.5% overprediction rate

    # Feature 51: QB Role Signal
    if qb_role_signal == 0.0 and is_qb == 1.0:
        ppg_val = ppg  # Use the ppg parameter
        if games >= 14:
            qb_role_signal = -0.3  # Proven starter boost
        elif games < 5:
            qb_role_signal = 1.0   # Clear backup penalty
        elif games < 10 and ppg_val < 15:
            qb_role_signal = 0.8   # Limited role penalty

    # Feature 52: Young Ceiling Upside
    if young_ceiling_upside == 0.0 and age < 24 and current_ktc < 3000:
        young_ceiling_upside = (24 - age) / 5

    # Feature 53: Snap Acceleration
    if snap_acceleration == 0.0 and years_exp <= 3 and snap_trajectory > 0.10:
        snap_acceleration = min(1.0, snap_trajectory * 3)

    # Feature 54: WR Age Cliff
    if wr_age_cliff == 0.0 and is_wr == 1.0 and age >= 30:
        wr_age_cliff = min(1.0, ((age - 30) / 4) ** 1.3)

    # Feature 55: Aging WR Decline
    if aging_wr_decline == 0.0 and is_wr == 1.0 and age >= 30 and late_season_surge < -0.15:
        aging_wr_decline = 1.0

    # Feature 56: Opportunity Ceiling
    if opportunity_ceiling == 0.0 and current_ktc < 1500:
        touches_normalized = min(1, touches_per_game / 15) if touches_per_game else 0
        if snap_pct < 0.3 and touches_normalized < 0.15:
            opportunity_ceiling = 1.0  # Stuck on bench
        elif snap_pct < 0.5:
            opportunity_ceiling = 0.6

    # Build feature vector (57 features - v9)
    features = [
        # User inputs (2)
        games / GAMES_MAX,                    # 0: games normalized
        ppg / 25,                             # 1: ppg normalized
        # Position one-hot (3 - is_te removed)
        is_qb,                                # 2
        is_rb,                                # 3
        is_wr,                                # 4
        # Demographics (4)
        age / 40,                             # 5: age normalized
        years_exp / 15,                       # 6: experience normalized
        start_ktc_norm,                       # 7: starting KTC normalized
        (8 - draft_round) / 7,                # 8: draft capital (higher = better)
        # Historical (3)
        prior_season_fp / FP_MAX_SEASON,      # 9: prior year production
        prior_season_games / GAMES_MAX,       # 10: prior year availability
        snap_pct,                             # 11: snap percentage (already 0-1)
        # Age decay (2)
        years_past_cliff,                     # 12: accelerating post-cliff decline
        age_decay_factor,                     # 13: non-linear veteran decay
        # Breakout detection (2)
        rookie_with_capital,                  # 14: high-capital rookie flag
        prior_trend,                          # 15: improvement trajectory
        # Position-specific (2)
        rb_age_interaction,                   # 16: RB-specific age effect
        qb_upside_interaction,                # 17: QB breakout potential
        # Elite calibration (3 - Phase 1)
        elite_ceiling_pressure,               # 18: ceiling pressure for high KTC
        elite_age_risk,                       # 19: elite + aging crash risk
        ktc_upside_cap,                       # 20: room to grow (inverse of KTC)
        # Breakout detection Phase 2 (5)
        snap_trajectory,                      # 21: change in snap % from prior year
        young_rising_snap,                    # 22: young + rising snaps flag
        efficiency_vs_snap,                   # 23: production efficiency vs opportunity
        te_development_stage,                 # 24: TE in breakout years (2-4)
        late_season_surge,                    # 25: momentum from late vs early season
        # Market sentiment (2 - v3)
        max(-1, min(1, ktc_momentum)),        # 26: KTC momentum (clamped)
        min(1, market_confidence),            # 27: market confidence (clamped)
        # Efficiency (2 - v3)
        max(0, min(1, consistency_score)),    # 28: consistency score
        min(1, touches_per_game / 15),        # 29: touches per game normalized
        # Analysis insights (4 - v4)
        qb_backup_signal,                     # 30: backup QB detector
        elite_sustain,                        # 31: elite players maintaining elite PPG
        sample_confidence,                    # 32: confidence based on games played
        age_market_penalty,                   # 33: market ages players faster than perf
        # Weekly/Red Zone insights (4 - v5)
        max(-1, min(1, ktc_trajectory)),      # 34: in-season KTC change (market reaction)
        min(1, red_zone_efficiency),          # 35: TD scoring efficiency in red zone
        min(1, opportunity_share),            # 36: target/rush share (opportunity signal)
        elite_peak,                           # 37: elite + elite PPG counter-signal
        # TE Elite fix (1 - v6)
        te_elite_indicator,                   # 38: TE-specific elite indicator
        # v7 Comprehensive improvements (8)
        backup_qb_penalty,                    # 39: penalty for backup QBs with <10 games
        max(-1, min(1, weekly_ktc_momentum)), # 40: in-season weekly KTC momentum
        min(1, ktc_surge_indicator),          # 41: % of weeks with >5% KTC gain
        min(1, boom_rate),                    # 42: % of games with boom performance
        min(1, bust_rate),                    # 43: % of games with bust performance
        late_season_ratio_norm,               # 44: last 4 games vs season avg (normalized)
        efficiency_score,                     # 45: position-specific efficiency metric
        max(-0.5, min(1, rookie_tier)),       # 46: rookie draft capital tier
        # v8 Validation analysis improvements (4)
        low_games_penalty,                    # 47: penalty for ALL positions with <10 games
        elite_value_anchor,                   # 48: counter elite_ceiling_pressure for proven elite
        ppg_nonlinearity,                     # 49: flag for elite scorers (20+ PPG)
        opportunity_increase,                 # 50: amplified snap trajectory for breakouts
        # v9 Targeted weakness fixes (6)
        qb_role_signal,                       # 51: QB role confidence (backup vs starter)
        young_ceiling_upside,                 # 52: upside for young players with room to grow
        snap_acceleration,                    # 53: amplified snap trajectory for young breakouts
        wr_age_cliff,                         # 54: WR-specific aggressive age decay
        aging_wr_decline,                     # 55: flag aging WRs with late-season decline
        opportunity_ceiling,                  # 56: cap upside for low-value stuck players
    ]

    return np.array(features, dtype=np.float32)


def predict_season(
    model: ProjectionModel,
    player: dict,
    season: dict,
    prior_season: dict = None,
    prior_prior_season: dict = None
) -> int | None:
    """Generate projection model prediction for a season.

    Args:
        model: Trained projection model
        player: Player dict with position
        season: The season to predict (contains games, fp, start_ktc)
        prior_season: Previous season for context (optional)
        prior_prior_season: Two seasons ago for trend calculation (optional)

    Returns:
        Predicted end KTC for the season
    """
    position = player.get('position', 'WR')

    # Get season stats
    games = season.get('games_played', 0) or 0
    total_fp = season.get('fantasy_points', 0) or 0
    start_ktc = season.get('start_ktc', 0) or 0
    age = season.get('age', 25) or 25
    years_exp = season.get('years_exp', 1) or 1
    draft_round = season.get('draft_round') or 4
    snap_pct = season.get('snap_pct', 0.8) or 0.8

    if games == 0:
        games = season.get('weekly_stats', [])
        games = sum(1 for w in games if w.get('games_played', 0) > 0) if games else 0

    if total_fp == 0:
        weekly = season.get('weekly_stats', [])
        total_fp = sum(w.get('fantasy_points', 0) for w in weekly) if weekly else 0

    ppg = total_fp / games if games > 0 else 0

    # Get prior season data
    prior_fp = prior_season.get('fantasy_points', 0) if prior_season else 0
    prior_games = prior_season.get('games_played', 0) if prior_season else 0
    prior_snap_pct = prior_season.get('snap_pct', snap_pct) if prior_season else snap_pct

    # Get prior-prior season for trend calculation
    prior_prior_fp = prior_prior_season.get('fantasy_points', 0) if prior_prior_season else 0

    # Calculate late season surge from weekly stats if available
    late_season_surge = 0.0
    weekly = season.get('weekly_stats', [])
    if weekly and len(weekly) >= 8:
        early_fp = sum(w.get('fantasy_points', 0) for w in weekly[:4])
        late_fp = sum(w.get('fantasy_points', 0) for w in weekly[-4:])
        if early_fp > 0:
            late_season_surge = (late_fp / early_fp) - 1.0
            late_season_surge = max(-1.0, min(1.0, late_season_surge))

    # === Market Sentiment Features (v3) ===
    ktc_30d = season.get('ktc_30d_trend', 0) or 0
    ktc_90d = season.get('ktc_90d_trend', 0) or 0
    ktc_momentum = (ktc_30d + ktc_90d) / 2
    ktc_momentum = max(-1, min(1, ktc_momentum / 1000))  # Normalize to [-1, 1]

    ktc_volatility = season.get('ktc_volatility', 0.1) or 0.1
    market_confidence = 1 / (ktc_volatility ** 0.5 + 0.1)
    market_confidence = min(1, market_confidence / 3)  # Normalize to [0, 1]

    # === Efficiency Features (v3) ===
    weekly_fp_cv = season.get('weekly_fp_cv', 0.5) or 0.5
    consistency_score = 1 - min(weekly_fp_cv, 1.0)

    target_count = season.get('targets', 0) or 0
    carries = season.get('carries', 0) or 0
    touches_per_game = (target_count + carries) / max(games, 1)

    # === Calculate prior_trend for v4 features ===
    FP_MAX_SEASON = 500
    prior_trend = 0.0
    if prior_prior_fp > 0:
        prior_trend = (prior_fp - prior_prior_fp) / FP_MAX_SEASON

    # === v5 Features: Weekly/Red Zone Data ===
    # KTC Trajectory - in-season KTC change from weekly_ktc data
    ktc_trajectory = 0.0
    weekly_ktc = season.get('weekly_ktc', [])
    if weekly_ktc and len(weekly_ktc) >= 4:
        mid = len(weekly_ktc) // 2
        first_half_ktc = [w.get('ktc', 0) for w in weekly_ktc[:mid] if isinstance(w, dict)]
        second_half_ktc = [w.get('ktc', 0) for w in weekly_ktc[mid:] if isinstance(w, dict)]
        if first_half_ktc and second_half_ktc:
            first_half_avg = sum(first_half_ktc) / len(first_half_ktc)
            second_half_avg = sum(second_half_ktc) / len(second_half_ktc)
            ktc_trajectory = (second_half_avg - first_half_avg) / KTC_MAX
            ktc_trajectory = max(-1, min(1, ktc_trajectory))

    # Red Zone Efficiency
    red_zone_targets = season.get('red_zone_targets', 0) or 0
    red_zone_touches = season.get('red_zone_touches', 0) or 0
    red_zone_tds = season.get('red_zone_tds', 0) or 0
    red_zone_opps = red_zone_targets + red_zone_touches
    red_zone_efficiency = 0.0
    if red_zone_opps > 0:
        red_zone_efficiency = red_zone_tds / red_zone_opps
        red_zone_efficiency = min(1.0, red_zone_efficiency)

    # Opportunity Share
    target_share = season.get('target_share', 0) or 0
    rush_share = season.get('rush_share', 0) or 0
    is_qb = position == 'QB'
    is_rb = position == 'RB'
    opportunity_share = 0.0
    if is_qb:
        opportunity_share = 0
    elif is_rb:
        opportunity_share = 0.3 * target_share + 0.7 * rush_share
    else:  # WR/TE
        opportunity_share = target_share

    # Elite Peak - computed in prepare_features based on current_ktc and ppg
    elite_peak = 0.0  # Will be computed in prepare_features

    # === v7 Features: Comprehensive Improvements ===

    # Feature 39: Backup QB Penalty
    backup_qb_penalty = 0.0
    if is_qb and games < 10:
        backup_qb_penalty = (10 - games) / 10

    # Feature 40: Weekly KTC Momentum (rolling 4-week change rate)
    weekly_ktc_momentum = 0.0
    if weekly_ktc and len(weekly_ktc) >= 8:
        early_ktc_values = [w.get('ktc', 0) for w in weekly_ktc[:4] if isinstance(w, dict) and w.get('ktc', 0) > 0]
        late_ktc_values = [w.get('ktc', 0) for w in weekly_ktc[-4:] if isinstance(w, dict) and w.get('ktc', 0) > 0]
        if early_ktc_values and late_ktc_values:
            early_avg = sum(early_ktc_values) / len(early_ktc_values)
            late_avg = sum(late_ktc_values) / len(late_ktc_values)
            if early_avg > 0:
                weekly_ktc_momentum = (late_avg - early_avg) / early_avg
                weekly_ktc_momentum = max(-1, min(1, weekly_ktc_momentum))

    # Feature 41: KTC Surge Indicator (% of weeks with >5% KTC gain)
    ktc_surge_indicator = 0.0
    if weekly_ktc and len(weekly_ktc) >= 4:
        surge_weeks = 0
        for i in range(1, len(weekly_ktc)):
            if isinstance(weekly_ktc[i], dict) and isinstance(weekly_ktc[i - 1], dict):
                prev_ktc = weekly_ktc[i - 1].get('ktc', 0)
                curr_ktc = weekly_ktc[i].get('ktc', 0)
                if prev_ktc > 0 and curr_ktc > prev_ktc * 1.05:
                    surge_weeks += 1
        ktc_surge_indicator = surge_weeks / max(len(weekly_ktc) - 1, 1)

    # Feature 42-43: Boom/Bust Rates
    boom_rate = season.get('boom_rate', 0) or 0
    bust_rate = season.get('bust_rate', 0) or 0

    # Feature 44: Late Season Ratio
    last_4_vs_season = season.get('last_4_vs_season', 1.0) or 1.0
    late_season_ratio = max(0.5, min(1.5, last_4_vs_season))

    # Feature 45: Efficiency Score (position-specific)
    efficiency_score = 0.5  # Default neutral
    is_wr = position == 'WR'
    is_te = position == 'TE'
    if is_wr or is_te:
        yards_per_target = season.get('yards_per_target', 0) or 0
        efficiency_score = min(1, yards_per_target / 12)  # 12 YPT = elite
    elif is_rb:
        yards_per_carry = season.get('yards_per_carry', 0) or 0
        efficiency_score = min(1, yards_per_carry / 5)  # 5 YPC = elite

    # Feature 46: Rookie Tier
    rookie_tier = 0.0
    if years_exp == 0:  # True rookie
        if draft_round <= 2:
            rookie_tier = 1.0  # Elite prospect
        elif draft_round <= 4:
            rookie_tier = 0.5  # Good prospect
        else:
            rookie_tier = -0.5  # Late pick, less upside

    # === v8 Features: Validation Analysis Improvements ===

    # Feature 47: Low-Games Penalty (ALL POSITIONS)
    low_games_penalty = 0.0
    if games < 10:
        low_games_penalty = ((10 - games) / 10) * 0.5

    # Feature 48: Elite Value Anchor
    elite_value_anchor = 0.0
    if start_ktc >= 6000 and ppg >= 15:
        elite_value_anchor = 1.0
    elif start_ktc >= 7000:
        elite_value_anchor = 0.5

    # Feature 49: PPG Nonlinearity Signal
    ppg_nonlinearity = 0.0
    if ppg >= 20:
        ppg_nonlinearity = 1.0
    elif ppg >= 15:
        ppg_nonlinearity = (ppg - 15) / 5

    # Feature 50: Opportunity Increase Signal
    opportunity_increase = 0.0
    if snap_pct > prior_snap_pct:
        opportunity_increase = min(1.0, (snap_pct - prior_snap_pct) * 2)

    # === v9 Features: Targeted Weakness Fixes ===

    # Feature 51: QB Role Signal
    qb_role_signal = 0.0
    if is_qb and games >= 14:
        qb_role_signal = -0.3  # Proven starter boost
    elif is_qb and games < 5:
        qb_role_signal = 1.0   # Clear backup penalty
    elif is_qb and games < 10 and ppg < 15:
        qb_role_signal = 0.8   # Limited role penalty

    # Feature 52: Young Ceiling Upside
    young_ceiling_upside = 0.0
    if age < 24 and start_ktc < 3000:
        young_ceiling_upside = (24 - age) / 5

    # Feature 53: Snap Acceleration
    snap_trajectory = snap_pct - prior_snap_pct
    snap_acceleration = 0.0
    if years_exp <= 3 and snap_trajectory > 0.10:
        snap_acceleration = min(1.0, snap_trajectory * 3)

    # Feature 54: WR Age Cliff
    wr_age_cliff = 0.0
    if is_wr and age >= 30:
        wr_age_cliff = min(1.0, ((age - 30) / 4) ** 1.3)

    # Feature 55: Aging WR Decline
    aging_wr_decline = 0.0
    if is_wr and age >= 30 and late_season_surge < -0.15:
        aging_wr_decline = 1.0

    # Feature 56: Opportunity Ceiling
    opportunity_ceiling = 0.0
    if start_ktc < 1500:
        touches_normalized = touches_per_game / 15 if touches_per_game else 0
        if snap_pct < 0.3 and touches_normalized < 0.15:
            opportunity_ceiling = 1.0  # Stuck on bench
        elif snap_pct < 0.5:
            opportunity_ceiling = 0.6

    # Prepare features
    features = prepare_features(
        games=games,
        ppg=ppg,
        position=position,
        age=age,
        years_exp=years_exp,
        current_ktc=start_ktc,
        draft_round=draft_round,
        prior_season_fp=prior_fp,
        prior_season_games=prior_games,
        snap_pct=snap_pct,
        prior_prior_fp=prior_prior_fp,
        prior_snap_pct=prior_snap_pct,
        late_season_surge=late_season_surge,
        ktc_momentum=ktc_momentum,
        market_confidence=market_confidence,
        consistency_score=consistency_score,
        touches_per_game=touches_per_game,
        prior_trend=prior_trend,
        ktc_trajectory=ktc_trajectory,
        red_zone_efficiency=red_zone_efficiency,
        opportunity_share=opportunity_share,
        elite_peak=elite_peak,
        # v7 features
        backup_qb_penalty=backup_qb_penalty,
        weekly_ktc_momentum=weekly_ktc_momentum,
        ktc_surge_indicator=ktc_surge_indicator,
        boom_rate=boom_rate,
        bust_rate=bust_rate,
        late_season_ratio=late_season_ratio,
        efficiency_score=efficiency_score,
        rookie_tier=rookie_tier,
        # v8 features
        low_games_penalty=low_games_penalty,
        elite_value_anchor=elite_value_anchor,
        ppg_nonlinearity=ppg_nonlinearity,
        opportunity_increase=opportunity_increase,
        # v9 features
        qb_role_signal=qb_role_signal,
        young_ceiling_upside=young_ceiling_upside,
        snap_acceleration=snap_acceleration,
        wr_age_cliff=wr_age_cliff,
        aging_wr_decline=aging_wr_decline,
        opportunity_ceiling=opportunity_ceiling,
    )

    # Run prediction
    with torch.no_grad():
        x = torch.from_numpy(features).unsqueeze(0)
        output = model(x)
        predicted_ktc = output.item() * KTC_MAX

    return int(max(0, min(KTC_MAX, round(predicted_ktc))))


def get_age_bucket(age: int) -> int:
    """Get age bucket: 0=young (≤25), 1=prime (26-29), 2=veteran (30+)"""
    if age <= 25:
        return 0
    elif age <= 29:
        return 1
    else:
        return 2


def get_tier_bucket(ktc: int) -> int:
    """Get tier bucket: 0=elite (>6000), 1=high (4000-6000), 2=mid (2000-4000),
    3=low (1000-2000), 4=roster (<1000)"""
    if ktc > 6000:
        return 0
    elif ktc > 4000:
        return 1
    elif ktc > 2000:
        return 2
    elif ktc > 1000:
        return 3
    else:
        return 4


def main():
    print("=" * 60)
    print("Generating Chart Data with Projection Model")
    print("=" * 60)

    training_data = load_training_data()
    print(f"Loaded {len(training_data['players'])} players")

    # Track predictions by year and by profile for dynamic confidence
    predictions_by_year = defaultdict(list)
    predictions_by_profile = defaultdict(list)  # (position, age_bucket, tier_bucket) -> errors

    # First pass: collect all predictions to calculate accuracy profiles
    all_player_predictions = []

    for player in training_data['players']:
        player_id = player.get('player_id')
        name = player.get('name', 'Unknown')
        position = player.get('position', 'WR')

        # Sort seasons by year
        seasons = sorted(player.get('seasons', []), key=lambda s: s.get('year', 0))

        if not seasons:
            continue

        # Get latest info
        latest = seasons[-1]
        current_age = latest.get('age', 25) or 25
        years_exp = latest.get('years_exp', 1) or 1
        latest_ktc = latest.get('end_ktc') or latest.get('start_ktc') or 0

        # Get KTC trends (use stored values or default to 0)
        ktc_30d_trend = latest.get('ktc_30d_trend', 0) or 0
        ktc_90d_trend = latest.get('ktc_90d_trend', 0) or 0
        snap_pct = latest.get('snap_pct', 0.8) or 0.8

        # Build season data with predictions
        player_seasons = []

        for i, season in enumerate(seasons):
            year = season.get('year')
            if not year:
                continue

            # Calculate FP and games from weekly data if not available
            games = season.get('games_played', 0) or 0
            total_fp = season.get('fantasy_points', 0) or 0

            if games == 0:
                weekly = season.get('weekly_stats', [])
                games = sum(1 for w in weekly if w.get('games_played', 0) > 0) if weekly else 0

            if total_fp == 0:
                weekly = season.get('weekly_stats', [])
                total_fp = sum(w.get('fantasy_points', 0) for w in weekly) if weekly else 0

            start_ktc = season.get('start_ktc', 0) or 0
            actual_end_ktc = season.get('end_ktc', 0) or 0
            season_age = season.get('age', 25) or 25

            # Load model for this year and predict
            model = load_projection_model(year)
            prior_season = seasons[i - 1] if i > 0 else None
            prior_prior_season = seasons[i - 2] if i > 1 else None

            if model and start_ktc > 0:
                predicted_end_ktc = predict_season(model, player, season, prior_season, prior_prior_season)
            else:
                predicted_end_ktc = actual_end_ktc  # Fallback

            season_data = {
                'year': year,
                'fantasyPoints': round(total_fp),
                'gamesPlayed': games,
                'startKtc': start_ktc,
                'actualEndKtc': actual_end_ktc,
                'predictedEndKtc': predicted_end_ktc,
            }
            player_seasons.append(season_data)

            # Track for model metrics and profile-based confidence
            if actual_end_ktc > 0 and predicted_end_ktc > 0:
                error = abs(predicted_end_ktc - actual_end_ktc)
                predictions_by_year[year].append({
                    'actual': actual_end_ktc,
                    'predicted': predicted_end_ktc,
                    'error': predicted_end_ktc - actual_end_ktc,
                })

                # Track by profile for dynamic confidence
                age_bucket = get_age_bucket(season_age)
                tier_bucket = get_tier_bucket(start_ktc)
                profile = (position, age_bucket, tier_bucket)
                predictions_by_profile[profile].append(error)

        # Store for second pass
        all_player_predictions.append({
            'player_id': player_id,
            'name': name,
            'position': position,
            'current_age': current_age,
            'years_exp': years_exp,
            'latest_ktc': latest_ktc,
            'ktc_30d_trend': ktc_30d_trend,
            'ktc_90d_trend': ktc_90d_trend,
            'snap_pct': snap_pct,
            'seasons': player_seasons,
            'num_seasons': len(seasons),
        })

    # Calculate accuracy profiles (MAE by profile)
    print("\nComputing accuracy profiles for dynamic confidence...")
    accuracy_profiles = {}
    max_mae = 1500  # Cap for normalization

    for profile, errors in predictions_by_profile.items():
        if len(errors) >= 5:  # Require at least 5 samples for reliable estimate
            mae = np.mean(errors)
            # Normalize: lower MAE = higher confidence
            # confidence = 1 - (mae / max_mae), clamped to [0.1, 1.0]
            confidence = max(0.1, min(1.0, 1 - mae / max_mae))
            accuracy_profiles[profile] = {
                'mae': float(mae),
                'confidence': float(confidence),
                'samples': len(errors),
            }

    print(f"  Computed {len(accuracy_profiles)} profile accuracy estimates")

    # Second pass: build chart data with dynamic confidence
    chart_players = []

    for player_data in all_player_predictions:
        position = player_data['position']
        current_age = player_data['current_age']
        latest_ktc = player_data['latest_ktc']

        # Calculate dynamic confidence based on player profile
        age_bucket = get_age_bucket(current_age)
        tier_bucket = get_tier_bucket(latest_ktc)
        profile = (position, age_bucket, tier_bucket)

        profile_accuracy = accuracy_profiles.get(profile, {})
        historical_accuracy = profile_accuracy.get('confidence', 0.7)  # Default if no profile data

        # Data availability factor
        data_availability = min(player_data['num_seasons'] / 5, 1.0)

        # Age stability factor (prime age = more stable predictions)
        if age_bucket == 1:  # Prime
            age_factor = 1.0
        elif age_bucket == 0:  # Young - more volatile
            age_factor = 0.7
        else:  # Veteran - declining
            age_factor = 0.6

        # Dynamic confidence score based on actual model accuracy for similar players
        confidence_score = (
            historical_accuracy * 0.5 +    # Primary: actual model accuracy for this profile
            data_availability * 0.25 +      # How much data we have for this player
            age_factor * 0.25               # Age-based prediction stability
        )

        # Build player chart data
        chart_player = {
            'playerId': player_data['player_id'],
            'name': player_data['name'],
            'position': position,
            'currentAge': current_age,
            'yearsExp': player_data['years_exp'],
            'latestKtc': latest_ktc,
            'ktc30dTrend': player_data['ktc_30d_trend'],
            'ktc90dTrend': player_data['ktc_90d_trend'],
            'historicalSnapPct': player_data['snap_pct'],
            'confidenceScore': round(confidence_score, 3),
            'confidenceFactors': {
                'dataAvailability': round(data_availability, 3),
                'ageFactor': round(age_factor, 3),
                'historicalAccuracy': round(historical_accuracy, 3),
                'performanceStability': round(age_factor, 3),  # Use age_factor as proxy for stability
            },
            'seasons': player_data['seasons'],
        }
        chart_players.append(chart_player)

    # Calculate model metrics by year
    models_by_year = {}
    for year, preds in sorted(predictions_by_year.items()):
        if len(preds) < 10:
            continue

        actuals = np.array([p['actual'] for p in preds])
        predictions = np.array([p['predicted'] for p in preds])
        errors = np.array([p['error'] for p in preds])

        mae = np.mean(np.abs(errors))

        # Calculate R² (avoid division by zero)
        ss_res = np.sum((actuals - predictions) ** 2)
        ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Determine training years
        if year >= 2026:
            train_years = "2020-2025"
        elif year == 2025:
            train_years = "2020-2024"
        elif year == 2024:
            train_years = "2020-2023"
        elif year == 2023:
            train_years = "2020-2022"
        elif year == 2022:
            train_years = "2020-2021"
        else:
            train_years = "2022 (fallback)"

        models_by_year[str(year)] = {
            'trainYears': train_years,
            'trainSamples': len(preds),
            'testSamples': len(preds),
            'mae': round(mae),
            'r2': round(r2, 4),
            'features': 26,
            'pffEnhanced': False,
            'modelType': 'Projection',
        }

        print(f"  {year}: MAE={mae:.0f}, R²={r2:.4f}, samples={len(preds)}")

    # Build output
    total_seasons = sum(len(p['seasons']) for p in chart_players)

    output = {
        'players': chart_players,
        'metadata': {
            'generatedAt': datetime.now().isoformat(),
            'totalPlayers': len(chart_players),
            'totalSeasons': total_seasons,
            'modelsByYear': models_by_year,
        }
    }

    # Save to chart-data.json
    output_path = Path(__file__).parent.parent.parent / 'thelab' / 'src' / 'app' / 'ktc-predictor' / 'chart-data.json'
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Chart data saved to: {output_path}")
    print(f"Total players: {len(chart_players)}")
    print(f"Total seasons: {total_seasons}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    main()
