"""
Interactive KTC Projection Model (PyTorch)

A simple neural network that predicts KTC value based on:
- User-adjustable inputs: games played, points per game (PPG)
- Player context: position, age, experience, current KTC, draft capital, etc.

This model is designed for interactive "what-if" projections where users
can adjust sliders to see how different performance scenarios affect value.

Usage:
    python train_projection_nn.py
"""

import json
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Constants
KTC_MAX_VALUE = 9999
FP_MAX_SEASON = 500
GAMES_MAX = 17

# Position peak ages (for age-relative features)
POSITION_PEAK_AGES = {'QB': 30, 'RB': 25, 'WR': 27, 'TE': 28}
POSITION_CLIFF_AGES = {'QB': 38, 'RB': 29, 'WR': 32, 'TE': 32}

# Rolling validation configurations (2020 dropped - COVID outlier)
VALIDATIONS = [
    (2022, [2021]),
    (2023, [2021, 2022]),
    (2024, [2021, 2022, 2023]),
    (2025, [2021, 2022, 2023, 2024]),
]


def asymmetric_mse_loss(y_pred, y_true, start_ktc_norm=None, games_norm=None,
                        underpred_weight=3.5, elite_underpred_weight=4.5, low_games_overpred_weight=2.5):
    """
    Asymmetric loss with tier-aware weighting based on v8 validation analysis.

    v8 (Phase 10): Corrected based on deep analysis:
    - Elite (>6000 KTC): bias -1,567 (UNDERPREDICTED) → penalize elite UNDERPREDICTION
    - Low games (0-8): bias +457 (OVERPREDICTED) → penalize low-games OVERPREDICTION

    Previous versions incorrectly penalized elite OVER-prediction when the actual
    problem was UNDER-prediction. v8 fixes this.

    Args:
        y_pred: Predicted values (normalized KTC)
        y_true: True values (normalized KTC)
        start_ktc_norm: Starting KTC normalized (optional, for elite penalty)
        games_norm: Games played normalized (optional, for low-games penalty)
        underpred_weight: Weight for underprediction errors (default 3.5)
        elite_underpred_weight: Weight for elite UNDERPREDICTION errors (default 4.5)
        low_games_overpred_weight: Weight for low-games OVERPREDICTION errors (default 2.5)

    Returns:
        Weighted MSE loss
    """
    error = y_pred - y_true

    # Base weights: underprediction penalized more heavily
    weights = torch.where(error < 0, underpred_weight, 1.0)

    # Elite UNDERPREDICTION penalty (v8 fix): if start_ktc > 6000 (0.6 normalized) and underpredicting
    # Analysis showed elite players are systematically UNDERPREDICTED (-1,567 bias)
    if start_ktc_norm is not None:
        elite_mask = start_ktc_norm > 0.6  # KTC > 6000
        under_pred_mask = error < 0
        elite_under_pred = elite_mask & under_pred_mask
        weights = torch.where(elite_under_pred, elite_underpred_weight, weights)

    # Low-games OVERPREDICTION penalty (v8 fix): if games < 10 (0.59 normalized) and overpredicting
    # Analysis showed low-games players are systematically OVERPREDICTED (+457 bias)
    if games_norm is not None:
        low_games_mask = games_norm < 0.59  # games < 10
        over_pred_mask = error > 0
        low_games_over_pred = low_games_mask & over_pred_mask
        weights = torch.where(low_games_over_pred, low_games_overpred_weight, weights)

    return (weights * error ** 2).mean()


def load_training_data():
    """Load training data from JSON file."""
    data_path = Path(__file__).parent / 'data' / 'training-data.json'
    with open(data_path, 'r') as f:
        return json.load(f)


def compute_late_season_surge(weekly_stats):
    """
    Compute late season surge indicator from weekly stats.

    Returns ratio of last 4 weeks FP to first 4 weeks FP, normalized.
    A positive value indicates improvement through the season.
    """
    if not weekly_stats or len(weekly_stats) < 8:
        return 0.0

    # Get weeks with games played (non-zero FP or games)
    played_weeks = [w for w in weekly_stats if w.get('games_played', 0) > 0]
    if len(played_weeks) < 4:
        return 0.0

    # Sum first and last 4 weeks of production
    first_4_fp = sum(w.get('fantasy_points', 0) for w in played_weeks[:4])
    last_4_fp = sum(w.get('fantasy_points', 0) for w in played_weeks[-4:])

    if first_4_fp <= 0:
        return 0.5 if last_4_fp > 0 else 0.0

    # Ratio - 1 (so 0 = no change, positive = improvement)
    surge = (last_4_fp / first_4_fp) - 1
    # Cap to [-1, 1] range
    return max(-1.0, min(1.0, surge))


def prepare_projection_data(training_data, verbose=True):
    """
    Prepare data for the projection model.

    Features (63 total - v10 with PFF Grade Integration):
    - User inputs (2): games_normalized, ppg_normalized
    - Position one-hot (3): is_qb, is_rb, is_wr (is_te removed - derivable)
    - Demographics (4): age, years_exp, current_ktc, draft_round
    - Historical (3): prior_fp, prior_games, snap_pct
    - Age decay (2): years_past_cliff, age_decay_factor
    - Breakout (2): rookie_with_capital, prior_trend
    - Position-specific (2): rb_age_interaction, qb_upside_interaction
    - Elite calibration (3): elite_ceiling_pressure, elite_age_risk, ktc_upside_cap
    - Breakout detection (5): snap_trajectory, young_rising_snap, efficiency_vs_snap,
                              te_development_stage, late_season_surge
    - Market sentiment (2): ktc_momentum, market_confidence
    - Efficiency (2): consistency_score, touches_per_game
    - Analysis insights (4): qb_backup_signal, elite_sustain, sample_confidence, age_market_penalty
    - Weekly/Red Zone (4): ktc_trajectory, red_zone_efficiency, opportunity_share, elite_peak
    - TE Elite fix (1): te_elite_indicator [v6]
    - v7 improvements (8): backup_qb_penalty, weekly_ktc_momentum, ktc_surge_indicator,
                           boom_rate, bust_rate, late_season_ratio, efficiency_score, rookie_tier
    - v8 improvements (4): low_games_penalty, elite_value_anchor, ppg_nonlinearity, opportunity_increase
    - v9 improvements (6): qb_role_signal, young_ceiling_upside, snap_acceleration,
                           wr_age_cliff, aging_wr_decline, opportunity_ceiling
    - v10 PFF grades (6): pff_grade_normalized, pff_grade_trajectory, pff_grade_confidence,
                          pff_position_grade, pff_youth_premium, pff_elite_indicator

    Note: 2020 is excluded from training (COVID outlier).

    Target: end_ktc (normalized)

    Returns:
        X: feature matrix
        y: target values
        years: year for each sample
        player_info: debug info
        start_ktc_norms: normalized starting KTC for elite penalty in loss
    """
    features = []
    targets = []
    sample_years = []
    player_info = []
    start_ktc_norms = []  # Track starting KTC for elite penalty in loss

    skipped_no_data = 0

    # Build prior-prior season lookup for trend calculation
    player_prior_prior = {}  # (player_id, year) -> prior_prior_fp
    player_prior_snap = {}   # (player_id, year) -> prior_snap_pct
    for player in training_data['players']:
        player_id = player.get('player_id')
        sorted_seasons = sorted(player['seasons'], key=lambda s: s.get('year', 0))
        for i, season in enumerate(sorted_seasons):
            year = season.get('year')
            if year and i >= 1:
                prior_season = sorted_seasons[i - 1]
                prior_snap = prior_season.get('snap_pct', 0) or 0
                player_prior_snap[(player_id, year)] = prior_snap
            if year and i >= 2:
                prior_prior_season = sorted_seasons[i - 2]
                prior_prior_fp = prior_prior_season.get('fantasy_points', 0) or 0
                player_prior_prior[(player_id, year)] = prior_prior_fp

    for player in training_data['players']:
        position = player.get('position', 'WR')
        player_id = player.get('player_id')

        for season in player['seasons']:
            # Skip if missing essential data
            games = season.get('games_played', 0) or 0
            fp = season.get('fantasy_points', 0) or 0
            start_ktc = season.get('start_ktc', 0) or 0
            end_ktc = season.get('end_ktc', 0)
            year = season.get('year')

            if not end_ktc or games == 0:
                skipped_no_data += 1
                continue

            # Skip 2020 - COVID outlier with unreliable data
            if year == 2020:
                continue

            # Calculate PPG
            ppg = fp / games if games > 0 else 0

            # Position one-hot (3 features - is_te removed as derivable)
            is_qb = 1.0 if position == 'QB' else 0.0
            is_rb = 1.0 if position == 'RB' else 0.0
            is_wr = 1.0 if position == 'WR' else 0.0

            # Demographics
            age = season.get('age', 25) or 25
            years_exp = season.get('years_exp', 1) or 1
            draft_round = season.get('draft_round') or 7

            # Age-relative features
            peak_age = POSITION_PEAK_AGES.get(position, 27)
            cliff_age = POSITION_CLIFF_AGES.get(position, 32)
            years_from_peak = (age - peak_age) / 10

            # Historical features (from prior year if available, else current)
            prior_fp = season.get('prior_year_fp', 0) or 0
            prior_games = season.get('prior_year_games', 0) or games
            snap_pct = season.get('snap_pct', 0) or 0

            # === NEW: Age Decay Features ===
            # Years past cliff - accelerating decline after position-specific cliff
            years_past_cliff = max(0, age - cliff_age) / 10

            # Non-linear age decay factor for veterans
            age_decay_factor = 0.0
            if age > 30:
                age_decay_factor = ((age - 30) / 10) ** 1.5  # Accelerating decay

            # === NEW: Breakout Detection Features ===
            # Rookie with high draft capital interaction
            is_rookie = 1.0 if years_exp <= 1 else 0.0
            high_draft_capital = 1.0 if draft_round <= 2 else 0.0
            rookie_with_capital = is_rookie * high_draft_capital

            # Years before peak (positive = has upside remaining)
            years_before_peak = max(0, peak_age - age) / 10

            # Prior trend (improvement trajectory)
            prior_prior_fp = player_prior_prior.get((player_id, year), 0)
            if prior_prior_fp > 0:
                prior_trend = (prior_fp - prior_prior_fp) / FP_MAX_SEASON
            else:
                prior_trend = 0.0

            # === Position-Specific Interaction Features ===
            # RB × age interaction (RBs decline faster)
            rb_age_interaction = is_rb * (age - 25) / 10

            # QB upside interaction - captures QB breakout potential
            qb_upside_interaction = is_qb * years_before_peak

            # === Elite Calibration Features (Phase 1) ===
            # Elite ceiling pressure - high KTC players have less room to grow
            start_ktc_norm = start_ktc / KTC_MAX_VALUE
            elite_ceiling_pressure = max(0, (start_ktc_norm - 0.6)) * 2.5

            # Elite age risk - elite + aging = crash risk
            is_elite = 1.0 if start_ktc > 6000 else 0.0
            elite_age_risk = is_elite * max(0, (age - peak_age) / 10)

            # KTC upside cap - diminishing returns at top
            ktc_upside_cap = max(0, 1 - start_ktc_norm)

            # === Breakout Detection Features (Phase 2) ===
            # Snap trajectory - change from prior year
            prior_snap = player_prior_snap.get((player_id, year), snap_pct)
            snap_trajectory = (snap_pct - prior_snap) if prior_snap else 0.0

            # Young rising snap - binary flag for young players with increasing snaps
            young_rising_snap = 1.0 if (years_exp <= 3 and snap_trajectory > 0.15) else 0.0

            # Efficiency vs opportunity - high efficiency + low snaps = upside
            efficiency_vs_snap = (ppg / 25) / max(snap_pct, 0.1) if snap_pct > 0 else 0.0
            efficiency_vs_snap = min(efficiency_vs_snap, 3.0)  # Cap at 3x

            # TE development stage - TEs peak later (years 2-4 are breakout years)
            is_te = 1.0 if position == 'TE' else 0.0
            te_development_stage = 1.0 if (position == 'TE' and 2 <= years_exp <= 4) else 0.0

            # Late season surge - momentum from weekly stats
            weekly_stats = season.get('weekly_stats', [])
            late_season_surge = compute_late_season_surge(weekly_stats)

            # === Market Sentiment Features (v3) ===
            # KTC momentum - average of 30d and 90d trends
            ktc_30d = season.get('ktc_30d_trend', 0) or 0
            ktc_90d = season.get('ktc_90d_trend', 0) or 0
            ktc_momentum = (ktc_30d + ktc_90d) / 2
            # Normalize momentum to [-1, 1] range (trends are typically -1000 to +1000)
            ktc_momentum = max(-1, min(1, ktc_momentum / 1000))

            # Market confidence - inverse of volatility
            ktc_volatility = season.get('ktc_volatility', 0.1) or 0.1
            market_confidence = 1 / (ktc_volatility ** 0.5 + 0.1)
            # Normalize to [0, 1] range
            market_confidence = min(1, market_confidence / 3)

            # === Efficiency Features (v3) ===
            # Consistency score - inverse of weekly fantasy points coefficient of variation
            weekly_fp_cv = season.get('weekly_fp_cv', 0.5) or 0.5
            consistency_score = 1 - min(weekly_fp_cv, 1.0)

            # Touches per game - opportunity signal for skill positions
            target_count = season.get('targets', 0) or 0
            carries = season.get('carries', 0) or 0
            touches_per_game = (target_count + carries) / max(games, 1)
            # Normalize to [0, 1] (15 touches/game is ~elite)
            touches_per_game = min(1, touches_per_game / 15)

            # === v4 Features: Addressing Analysis Insights ===

            # Feature 30: QB Backup Detector
            # Backup QBs produce decent PPG but market doesn't value them
            # Indicators: QB + low prior production + high draft round (not a high pick)
            prior_ppg = prior_fp / max(prior_games, 1) if prior_games > 0 else 0
            qb_backup_signal = 0.0
            if is_qb:
                # Backup if: low prior PPG (<12) OR (late draft + not rookie)
                is_low_prior = prior_ppg < 12 and prior_games > 0
                is_late_pick_vet = draft_round >= 4 and years_exp > 1
                if is_low_prior or is_late_pick_vet:
                    qb_backup_signal = 1.0

            # Feature 31: Elite Sustain Bonus
            # Elite players (8000+ KTC) who maintain elite production (18+ PPG)
            # should GAIN value, not get penalized by elite ceiling pressure
            elite_sustain = 0.0
            if start_ktc >= 8000 and ppg >= 18:
                elite_sustain = 1.0
            elif start_ktc >= 6000 and ppg >= 20:
                elite_sustain = 0.5  # High performer below elite tier

            # Feature 32: Sample Size Confidence
            # Players with <8 games have 2.3x worse prediction accuracy
            # Low games = model should be more conservative (regress to mean)
            sample_confidence = min(1.0, games / 14)  # Full confidence at 14+ games

            # Feature 33: Age-Market Penalty
            # Market discounts age faster than performance alone suggests
            # Especially for players 28+ with declining trajectory
            age_market_penalty = 0.0
            if age >= 28:
                # Higher penalty for older players with negative prior trend
                base_penalty = (age - 28) / 10
                if prior_trend < 0:
                    base_penalty *= 1.5  # Amplify if declining
                age_market_penalty = min(1.0, base_penalty)

            # === v5 Features: Leverage Unused Weekly/Red Zone Data ===

            # Feature 34: In-Season KTC Trajectory
            # The market reacts in real-time. Rising KTC during season = breakout signal
            weekly_ktc = season.get('weekly_ktc', [])
            ktc_trajectory = 0.0
            if weekly_ktc and len(weekly_ktc) >= 4:
                mid = len(weekly_ktc) // 2
                first_half_ktc = [w.get('ktc', 0) for w in weekly_ktc[:mid] if isinstance(w, dict)]
                second_half_ktc = [w.get('ktc', 0) for w in weekly_ktc[mid:] if isinstance(w, dict)]
                if first_half_ktc and second_half_ktc:
                    first_half_avg = sum(first_half_ktc) / len(first_half_ktc)
                    second_half_avg = sum(second_half_ktc) / len(second_half_ktc)
                    ktc_trajectory = (second_half_avg - first_half_avg) / KTC_MAX_VALUE
                    ktc_trajectory = max(-1, min(1, ktc_trajectory))  # Clamp to [-1, 1]

            # Feature 35: Red Zone Efficiency
            # TD scorers gain more value than yardage accumulators
            red_zone_targets = season.get('red_zone_targets', 0) or 0
            red_zone_touches = season.get('red_zone_touches', 0) or 0
            red_zone_tds = season.get('red_zone_tds', 0) or 0
            red_zone_opps = red_zone_targets + red_zone_touches
            red_zone_efficiency = 0.0
            if red_zone_opps > 0:
                red_zone_efficiency = red_zone_tds / red_zone_opps
                red_zone_efficiency = min(1.0, red_zone_efficiency)

            # Feature 36: Opportunity Share
            # High target/rush share = more upside potential
            target_share = season.get('target_share', 0) or 0
            rush_share = season.get('rush_share', 0) or 0
            opportunity_share = 0.0
            if is_qb:
                opportunity_share = 0  # QBs don't have target share
            elif is_rb:
                opportunity_share = 0.3 * target_share + 0.7 * rush_share
            else:  # WR/TE
                opportunity_share = target_share

            # Feature 37: Elite Peak Indicator
            # Counter-signal for elite_ceiling_pressure - top performers should maintain/gain value
            # Addresses Mahomes (-2384), Josh Allen (-2125) underprediction
            elite_peak = 0.0
            if start_ktc >= 8000 and ppg >= 20:
                elite_peak = 1.0
            elif start_ktc >= 9000 and ppg >= 18:
                elite_peak = 1.0  # Top-tier QBs like Mahomes/Allen

            # Feature 38: TE Elite Indicator
            # TEs have lower KTC ceilings than QBs/WRs, so need lower thresholds
            # Addresses Kelce (-2123), Hockenson (-2617) underprediction
            te_elite_indicator = 0.0
            if is_te == 1.0 and start_ktc >= 5000 and ppg >= 12:
                te_elite_indicator = 1.0
            elif is_te == 1.0 and start_ktc >= 4000 and ppg >= 15:
                te_elite_indicator = 1.0  # High-performing mid-tier TEs

            # ============================================================
            # v7 Features: Comprehensive Improvements
            # ============================================================

            # Feature 39: Backup QB Penalty
            # Problem: Backup QBs with <10 games are overpredicted by +2000
            backup_qb_penalty = 0.0
            if is_qb == 1.0 and games < 10:
                backup_qb_penalty = (10 - games) / 10  # 0-1 scale, higher = more penalty

            # Feature 40: Weekly KTC Momentum
            # Problem: Missing in-season breakouts
            weekly_ktc = season.get('weekly_ktc', [])
            weekly_ktc_momentum = 0.0
            if len(weekly_ktc) >= 8:
                early_ktc_values = [w.get('ktc', 0) for w in weekly_ktc[:4] if w.get('ktc', 0) > 0]
                late_ktc_values = [w.get('ktc', 0) for w in weekly_ktc[-4:] if w.get('ktc', 0) > 0]
                if early_ktc_values and late_ktc_values:
                    early_avg = sum(early_ktc_values) / len(early_ktc_values)
                    late_avg = sum(late_ktc_values) / len(late_ktc_values)
                    if early_avg > 0:
                        weekly_ktc_momentum = (late_avg - early_avg) / max(early_avg, 1000)
                        weekly_ktc_momentum = max(-1, min(1, weekly_ktc_momentum))  # Clamp

            # Feature 41: KTC Surge Indicator
            # Problem: Missing explosive breakout signals
            ktc_surge_indicator = 0.0
            if len(weekly_ktc) >= 4:
                surge_weeks = 0
                for i in range(1, len(weekly_ktc)):
                    prev_ktc = weekly_ktc[i - 1].get('ktc', 0)
                    curr_ktc = weekly_ktc[i].get('ktc', 0)
                    if prev_ktc > 0 and curr_ktc > prev_ktc * 1.05:  # 5% gain
                        surge_weeks += 1
                ktc_surge_indicator = surge_weeks / max(len(weekly_ktc) - 1, 1)

            # Feature 42: Boom Rate
            # Problem: Missing upside capture for volatile players
            boom_rate = season.get('boom_rate', 0) or 0

            # Feature 43: Bust Rate
            # Problem: Missing downside risk quantification
            bust_rate = season.get('bust_rate', 0) or 0

            # Feature 44: Late Season Ratio
            # Problem: Missing late-season momentum signal
            last_4_vs_season = season.get('last_4_vs_season', 1.0) or 1.0
            late_season_ratio = max(0.5, min(1.5, last_4_vs_season))
            # Normalize to 0-1 range: 0.5->0, 1.0->0.5, 1.5->1.0
            late_season_ratio_norm = (late_season_ratio - 0.5) / 1.0

            # Feature 45: Efficiency Score (Position-Specific)
            # Problem: Volume conflated with quality
            efficiency_score = 0.5  # Default neutral
            if is_wr == 1.0 or is_te == 1.0:
                yards_per_target = season.get('yards_per_target', 0) or 0
                efficiency_score = min(1, yards_per_target / 12)  # 12 YPT = elite
            elif is_rb == 1.0:
                yards_per_carry = season.get('yards_per_carry', 0) or 0
                efficiency_score = min(1, yards_per_carry / 5)  # 5 YPC = elite

            # Feature 46: Rookie Tier
            # Problem: Single rookie adjustment inadequate
            rookie_tier = 0.0
            if years_exp == 0:  # True rookie
                if draft_round <= 2:
                    rookie_tier = 1.0  # Elite prospect, expect gains
                elif draft_round <= 4:
                    rookie_tier = 0.5  # Good prospect
                else:
                    rookie_tier = -0.5  # Late pick, less upside

            # ============================================================
            # v8 Features: Validation Analysis Improvements (Feb 2026)
            # Based on deep analysis of v7 validation results showing:
            # - Elite (>6000 KTC): -1,567 bias (severe underprediction)
            # - Low games (0-8): +457 bias (severe overestimation)
            # - 20+ PPG: MAE 1,604 (2x worse than 10-15 PPG)
            # ============================================================

            # Feature 47: Low-Games Penalty (ALL POSITIONS)
            # Problem: 0-8 games overpredicted by +457 bias (not just QBs)
            # Analysis showed backup_qb_penalty is not enough - all positions
            # with limited games are overestimated
            low_games_penalty = 0.0
            if games < 10:
                low_games_penalty = (10 - games) / 10 * 0.5  # 0-0.5 scale

            # Feature 48: Elite Value Anchor
            # Problem: Elite (>6000 KTC) underpredicted by -1,567 bias
            # elite_ceiling_pressure is too aggressive; need counter-signal
            # for proven elite performers who maintain value
            elite_value_anchor = 0.0
            if start_ktc >= 6000 and ppg >= 15:
                elite_value_anchor = 1.0  # Strong anchor to maintain value
            elif start_ktc >= 7000:
                elite_value_anchor = 0.5  # Even without high PPG, elite tier is sticky

            # Feature 49: PPG Nonlinearity Signal
            # Problem: 20+ PPG has 2x worse accuracy (MAE 1,604 vs 821 for 10-15 PPG)
            # Model assumes linear PPG→value but elite scorers break this pattern
            ppg_nonlinearity = 0.0
            if ppg >= 20:
                ppg_nonlinearity = 1.0  # Elite scorer flag
            elif ppg >= 15:
                ppg_nonlinearity = (ppg - 15) / 5  # Gradual ramp 0-1

            # Feature 50: Opportunity Increase Signal
            # Problem: Breakouts correlate with opportunity increase (+4.2 games, +20.8% snap)
            # Strengthen the existing snap_trajectory signal
            opportunity_increase = 0.0
            if prior_snap is not None and snap_pct > prior_snap:
                opportunity_increase = min(1.0, (snap_pct - prior_snap) * 2)  # Amplified signal

            # ============================================================
            # v9 Features: Targeted Weakness Fixes (Feb 2026)
            # Based on analysis showing:
            # - Backup QBs: +326 KTC overprediction
            # - Young players (20-24): -700 MAE underprediction
            # - Aging WRs (30+): 79% overprediction rate
            # - Low-value (500-999 KTC): 82.5% overprediction rate
            # ============================================================

            # Feature 51: QB Role Signal
            # Problem: Backup QBs getting starter opportunity massively overpredicted
            # Solution: Distinguish proven starters from unproven backups
            qb_role_signal = 0.0
            if is_qb == 1.0:
                if games >= 14:
                    qb_role_signal = -0.3  # Proven starter - slight boost
                elif games < 5:
                    qb_role_signal = 1.0   # Clear backup - strong penalty
                elif games < 10 and ppg < 15:
                    qb_role_signal = 0.8   # Limited role, low efficiency - penalty

            # Feature 52: Young Ceiling Upside
            # Problem: Young players (20-24) underpredicted by ~700 MAE
            # Solution: Add upside signal for young players with room to grow
            young_ceiling_upside = 0.0
            if age < 24 and start_ktc < 3000:
                young_ceiling_upside = (24 - age) / 5  # More upside for younger

            # Feature 53: Snap Acceleration
            # Problem: Missing breakout signal for young players gaining opportunity
            # Solution: Amplified snap trajectory for young players
            snap_acceleration = 0.0
            if years_exp <= 3 and snap_trajectory > 0.10:
                snap_acceleration = min(1.0, snap_trajectory * 3)  # Amplified for young

            # Feature 54: WR Age Cliff
            # Problem: Aging WRs (30+) overpredicted 79% of time
            # Solution: WR-specific aggressive age decay
            wr_age_cliff = 0.0
            if is_wr == 1.0 and age >= 30:
                wr_age_cliff = min(1.0, ((age - 30) / 4) ** 1.3)  # More aggressive than general

            # Feature 55: Aging WR Decline
            # Problem: WRs declining late in season not caught
            # Solution: Flag aging WRs with late-season performance drop
            aging_wr_decline = 0.0
            if is_wr == 1.0 and age >= 30 and late_season_surge < -0.15:
                aging_wr_decline = 1.0  # Strong decline signal

            # Feature 56: Opportunity Ceiling
            # Problem: Low-value players (500-999 KTC) overpredicted 82.5%
            # Solution: Cap upside for players with no path to growth
            opportunity_ceiling = 0.0
            if start_ktc < 1500:
                if snap_pct < 0.3 and touches_per_game < 0.15:  # <2 touches/game normalized
                    opportunity_ceiling = 1.0  # Stuck on bench - no path
                elif snap_pct < 0.5:
                    opportunity_ceiling = 0.6  # Limited path

            # Build feature vector (57 features - v9)
            feature = [
                # User inputs (2)
                games / GAMES_MAX,              # 0: games normalized
                ppg / 25,                       # 1: ppg normalized (25 is ~elite)
                # Position one-hot (3 - is_te removed as derivable)
                is_qb,                          # 2
                is_rb,                          # 3
                is_wr,                          # 4
                # Demographics (4)
                age / 40,                       # 5: age normalized
                years_exp / 15,                 # 6: experience normalized
                start_ktc_norm,                 # 7: starting KTC normalized
                (8 - draft_round) / 7,          # 8: draft capital (higher = better)
                # Historical (3 - years_from_peak removed as redundant with age)
                prior_fp / FP_MAX_SEASON,       # 9: prior year production
                prior_games / GAMES_MAX,        # 10: prior year availability
                snap_pct,                       # 11: snap percentage
                # Age decay (2)
                years_past_cliff,               # 12: accelerating post-cliff decline
                age_decay_factor,               # 13: non-linear veteran decay
                # Breakout detection (2 - years_before_peak removed as redundant)
                rookie_with_capital,            # 14: high-capital rookie flag
                prior_trend,                    # 15: improvement trajectory
                # Position-specific (2 - kept only essential interactions)
                rb_age_interaction,             # 16: RB-specific age effect
                qb_upside_interaction,          # 17: QB breakout potential
                # Elite calibration (3 - Phase 1)
                elite_ceiling_pressure,         # 18: ceiling pressure for high KTC
                elite_age_risk,                 # 19: elite + aging crash risk
                ktc_upside_cap,                 # 20: room to grow (inverse of KTC)
                # Breakout detection Phase 2 (5)
                snap_trajectory,                # 21: change in snap % from prior year
                young_rising_snap,              # 22: young + rising snaps flag
                efficiency_vs_snap,             # 23: production efficiency vs opportunity
                te_development_stage,           # 24: TE in breakout years (2-4)
                late_season_surge,              # 25: momentum from late vs early season
                # Market sentiment (2 - v3)
                ktc_momentum,                   # 26: KTC trend direction
                market_confidence,              # 27: inverse volatility (stability signal)
                # Efficiency (2 - v3)
                consistency_score,              # 28: inverse of weekly FP variance
                touches_per_game,               # 29: opportunity signal (targets + carries)
                # Analysis insights (4 - v4)
                qb_backup_signal,               # 30: backup QB detector (reduces overprediction)
                elite_sustain,                  # 31: elite players maintaining elite PPG
                sample_confidence,              # 32: confidence based on games played
                age_market_penalty,             # 33: market ages players faster than perf
                # Weekly/Red Zone insights (4 - v5)
                ktc_trajectory,                 # 34: in-season KTC change (market reaction)
                red_zone_efficiency,            # 35: TD scoring efficiency in red zone
                opportunity_share,              # 36: target/rush share (opportunity signal)
                elite_peak,                     # 37: elite + elite PPG counter-signal
                # TE Elite fix (1 - v6)
                te_elite_indicator,             # 38: TE-specific elite indicator
                # v7 Comprehensive Improvements (8)
                backup_qb_penalty,              # 39: penalize backup QBs with <10 games
                weekly_ktc_momentum,            # 40: in-season KTC momentum (late vs early)
                ktc_surge_indicator,            # 41: proportion of weeks with >5% KTC gain
                boom_rate,                      # 42: % of games with boom performance
                bust_rate,                      # 43: % of games with bust performance
                late_season_ratio_norm,         # 44: late season vs full season FP ratio
                efficiency_score,               # 45: position-specific yards/target or yards/carry
                rookie_tier,                    # 46: differentiate elite vs late-round rookies
                # v8 Validation Analysis Improvements (4)
                low_games_penalty,              # 47: penalize ALL positions with <10 games
                elite_value_anchor,             # 48: counter elite_ceiling_pressure for proven elite
                ppg_nonlinearity,               # 49: flag for elite scorers (20+ PPG)
                opportunity_increase,           # 50: amplified snap trajectory for breakouts
                # v9 Targeted Weakness Fixes (6)
                qb_role_signal,                 # 51: QB role confidence (backup vs starter)
                young_ceiling_upside,           # 52: upside for young players with room to grow
                snap_acceleration,              # 53: amplified snap trajectory for young breakouts
                wr_age_cliff,                   # 54: WR-specific aggressive age decay
                aging_wr_decline,               # 55: flag aging WRs with late-season decline
                opportunity_ceiling,            # 56: cap upside for low-value stuck players
            ]

            features.append(feature)
            targets.append(end_ktc / KTC_MAX_VALUE)  # Normalize target
            start_ktc_norms.append(start_ktc_norm)   # Track for elite penalty
            sample_years.append(year)
            player_info.append({
                'name': player.get('name', 'Unknown'),
                'position': position,
                'year': year,
                'games': games,
                'ppg': round(ppg, 1),
                'start_ktc': start_ktc,
                'end_ktc': end_ktc,
                'age': age,
            })

    if verbose:
        print(f"\nData Preparation Summary:")
        print(f"  Valid samples: {len(features)}")
        print(f"  Skipped (no data): {skipped_no_data}")
        print(f"  Years: {sorted(set(sample_years))}")
        print(f"  Features: {len(features[0]) if features else 0}")

    return (
        np.array(features, dtype=np.float32),
        np.array(targets, dtype=np.float32),
        np.array(sample_years),
        player_info,
        np.array(start_ktc_norms, dtype=np.float32),  # For elite penalty in loss
    )


class ProjectionDataset(Dataset):
    """PyTorch Dataset for projection model."""

    def __init__(self, X, y, start_ktc_norms=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
        self.start_ktc_norms = torch.FloatTensor(start_ktc_norms) if start_ktc_norms is not None else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.start_ktc_norms is not None:
            return self.X[idx], self.y[idx], self.start_ktc_norms[idx]
        return self.X[idx], self.y[idx], torch.tensor(0.0)  # Fallback


class ProjectionModel(nn.Module):
    """
    Neural network for KTC projection.

    v9 Architecture: Input(57) → 128 → 64 → 32 → 16 → Output(1)
    - Wider first layer (128 vs 64) for better feature interaction
    - Deeper network (4 hidden layers vs 2) for complex patterns
    - Higher dropout (0.35 vs 0.2) to reduce overfitting
    - 57 features capturing player performance, age, position, market signals
    """

    def __init__(self, input_size=57, hidden1=128, hidden2=64, hidden3=32, hidden4=16):
        super(ProjectionModel, self).__init__()

        self.fc1 = nn.Linear(input_size, hidden1)
        self.bn1 = nn.BatchNorm1d(hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.bn2 = nn.BatchNorm1d(hidden2)
        self.fc3 = nn.Linear(hidden2, hidden3)
        self.bn3 = nn.BatchNorm1d(hidden3)
        self.fc4 = nn.Linear(hidden3, hidden4)
        self.bn4 = nn.BatchNorm1d(hidden4)
        self.fc_out = nn.Linear(hidden4, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.35)

    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.relu(self.bn4(self.fc4(x)))
        x = self.fc_out(x)
        return x.squeeze()


def train_epoch(model, dataloader, optimizer, device, use_asymmetric_loss=True):
    """Train for one epoch using asymmetric loss to better capture breakouts."""
    model.train()
    total_loss = 0

    for X, y, start_ktc_norm in dataloader:
        X = X.to(device)
        y = y.to(device)
        start_ktc_norm = start_ktc_norm.to(device)

        optimizer.zero_grad()
        outputs = model(X)

        # Use asymmetric loss with tier-aware weighting
        # v8: Corrected based on validation analysis:
        # - Elite (>6000) underpredicted by -1,567 → penalize elite UNDERPREDICTION
        # - Low games (<10) overpredicted by +457 → penalize low-games OVERPREDICTION
        if use_asymmetric_loss:
            # games_norm is the first feature in X (index 0)
            games_norm = X[:, 0]
            loss = asymmetric_mse_loss(
                outputs, y,
                start_ktc_norm=start_ktc_norm,
                games_norm=games_norm,
                underpred_weight=3.5,
                elite_underpred_weight=4.5,
                low_games_overpred_weight=2.5
            )
        else:
            loss = nn.functional.mse_loss(outputs, y)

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
        for batch in dataloader:
            X, y = batch[0], batch[1]  # Ignore start_ktc_norm for evaluation
            X = X.to(device)
            y = y.to(device)

            outputs = model(X)
            loss = criterion(outputs, y)
            total_loss += loss.item()

            out_np = outputs.cpu().numpy()
            y_np = y.cpu().numpy()
            predictions.extend(out_np.flatten().tolist())
            actuals.extend(y_np.flatten().tolist())

    return total_loss / len(dataloader), np.array(predictions), np.array(actuals)


def export_model_weights(model, output_path):
    """Export model weights to JSON for TypeScript inference."""
    weights = {}

    for name, param in model.named_parameters():
        weights[name] = param.detach().cpu().numpy().tolist()

    # Also export batch norm running stats
    for name, buffer in model.named_buffers():
        weights[name] = buffer.detach().cpu().numpy().tolist()

    # Add model config
    weights['config'] = {
        'input_size': 57,
        'hidden1': 128,
        'hidden2': 64,
        'hidden3': 32,
        'hidden4': 16,
        'output_size': 1,
        'feature_names': [
            # User inputs (2)
            'games_norm', 'ppg_norm',
            # Position one-hot (3 - is_te removed)
            'is_qb', 'is_rb', 'is_wr',
            # Demographics (4)
            'age_norm', 'exp_norm', 'start_ktc_norm', 'draft_capital',
            # Historical (3)
            'prior_fp_norm', 'prior_games_norm', 'snap_pct',
            # Age decay (2)
            'years_past_cliff', 'age_decay_factor',
            # Breakout detection (2)
            'rookie_with_capital', 'prior_trend',
            # Position-specific (2)
            'rb_age_interaction', 'qb_upside_interaction',
            # Elite calibration (3 - Phase 1)
            'elite_ceiling_pressure', 'elite_age_risk', 'ktc_upside_cap',
            # Breakout detection Phase 2 (5)
            'snap_trajectory', 'young_rising_snap', 'efficiency_vs_snap',
            'te_development_stage', 'late_season_surge',
            # Market sentiment (2 - v3)
            'ktc_momentum', 'market_confidence',
            # Efficiency (2 - v3)
            'consistency_score', 'touches_per_game',
            # Analysis insights (4 - v4)
            'qb_backup_signal', 'elite_sustain', 'sample_confidence', 'age_market_penalty',
            # Weekly/Red Zone insights (4 - v5)
            'ktc_trajectory', 'red_zone_efficiency', 'opportunity_share', 'elite_peak',
            # TE Elite fix (1 - v6)
            'te_elite_indicator',
            # v7 Comprehensive Improvements (8)
            'backup_qb_penalty', 'weekly_ktc_momentum', 'ktc_surge_indicator',
            'boom_rate', 'bust_rate', 'late_season_ratio', 'efficiency_score', 'rookie_tier',
            # v8 Validation Analysis Improvements (4)
            'low_games_penalty', 'elite_value_anchor', 'ppg_nonlinearity', 'opportunity_increase',
            # v9 Targeted Weakness Fixes (6)
            'qb_role_signal', 'young_ceiling_upside', 'snap_acceleration',
            'wr_age_cliff', 'aging_wr_decline', 'opportunity_ceiling',
        ],
        'ktc_max': KTC_MAX_VALUE,
        'version': 'v9',
    }

    with open(output_path, 'w') as f:
        json.dump(weights, f, indent=2)

    print(f"Model weights exported to: {output_path}")


def train_and_validate():
    """Train projection model with rolling validation."""

    print("=" * 60)
    print("Interactive KTC Projection Model Training")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")

    # Load and prepare data
    print("\nLoading training data...")
    data = load_training_data()
    X, y, years, player_info, start_ktc_norms = prepare_projection_data(data)

    print(f"\nData shapes:")
    print(f"  X: {X.shape} (samples × features)")
    print(f"  y: {y.shape}")

    results = {}
    all_predictions = []
    best_model_state = None
    best_model_year = None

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
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        ktc_norms_train, ktc_norms_test = start_ktc_norms[train_mask], start_ktc_norms[test_mask]

        # Further split training into train/val (80/20)
        n_train = len(y_train)
        indices = np.random.permutation(n_train)
        val_size = int(0.2 * n_train)
        train_idx, val_idx = indices[val_size:], indices[:val_size]

        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        ktc_tr, ktc_val = ktc_norms_train[train_idx], ktc_norms_train[val_idx]

        print(f"  Training samples: {len(y_tr)}")
        print(f"  Validation samples: {len(y_val)}")
        print(f"  Test samples: {len(y_test)}")

        # Create datasets and dataloaders (with start_ktc_norms for elite penalty)
        train_dataset = ProjectionDataset(X_tr, y_tr, ktc_tr)
        val_dataset = ProjectionDataset(X_val, y_val, ktc_val)
        test_dataset = ProjectionDataset(X_test, y_test, ktc_norms_test)

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # v3: reduced from 32
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        # Build model
        model = ProjectionModel(input_size=X.shape[1]).to(device)

        criterion = nn.MSELoss()  # Used for evaluation only
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)  # v3: added L2
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )

        # Training loop with early stopping (using asymmetric loss)
        print(f"\n  Training with asymmetric loss (underpred=3.5, elite_overpred=3.0)...")
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        current_best_state = None

        for epoch in range(100):
            train_loss = train_epoch(model, train_loader, optimizer, device, use_asymmetric_loss=True)
            val_loss, _, _ = evaluate(model, val_loader, criterion, device)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                current_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

            if (epoch + 1) % 10 == 0:
                print(f"    Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

        # Load best model
        model.load_state_dict(current_best_state)

        # Evaluate on test set
        _, y_pred_norm, y_test_norm = evaluate(model, test_loader, criterion, device)

        # Convert to KTC scale
        y_pred_ktc = y_pred_norm * KTC_MAX_VALUE
        y_test_ktc = y_test_norm * KTC_MAX_VALUE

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

        # Save predictions for analysis
        test_indices = np.where(test_mask)[0]
        for i, idx in enumerate(test_indices):
            all_predictions.append({
                'name': player_info[idx]['name'],
                'position': player_info[idx]['position'],
                'year': test_year,
                'games': player_info[idx]['games'],
                'ppg': player_info[idx]['ppg'],
                'start_ktc': player_info[idx]['start_ktc'],
                'actual_end_ktc': int(y_test_ktc[i]),
                'predicted_end_ktc': int(y_pred_ktc[i]),
                'error': int(errors[i]),
            })

        # Save model for THIS year (year-specific model for historical predictions)
        model_path = Path(__file__).parent / 'models' / f'projection-model-{test_year}.pt'
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(current_best_state, model_path)
        print(f"  Model saved: {model_path}")

        # Export weights for this year
        model_for_export = ProjectionModel(input_size=X.shape[1])
        model_for_export.load_state_dict(current_best_state)
        model_for_export.eval()
        weights_path = Path(__file__).parent / 'models' / f'projection-model-{test_year}-weights.json'
        export_model_weights(model_for_export, weights_path)

        # Keep track of the latest model (2025)
        if test_year == 2025:
            best_model_state = current_best_state
            best_model_year = test_year

    # Train a 2026 model using ALL available data (for current/future projections)
    # Note: 2020 is excluded from training (COVID outlier)
    print(f"\n{'=' * 50}")
    print(f"Training 2026 Model (using all available data, excluding 2020)")
    print(f"{'=' * 50}")

    # Use all data for training (2020 already excluded in prepare_projection_data)
    all_train_years = [2021, 2022, 2023, 2024, 2025]
    train_mask = np.isin(years, all_train_years)
    X_train = X[train_mask]
    y_train = y[train_mask]
    ktc_norms_train = start_ktc_norms[train_mask]

    # Split into train/val
    n_train = len(y_train)
    indices = np.random.permutation(n_train)
    val_size = int(0.2 * n_train)
    train_idx, val_idx = indices[val_size:], indices[:val_size]

    X_tr, X_val = X_train[train_idx], X_train[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]
    ktc_tr, ktc_val = ktc_norms_train[train_idx], ktc_norms_train[val_idx]

    print(f"  Training samples: {len(y_tr)}")
    print(f"  Validation samples: {len(y_val)}")

    train_dataset = ProjectionDataset(X_tr, y_tr, ktc_tr)
    val_dataset = ProjectionDataset(X_val, y_val, ktc_val)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)  # v3: reduced from 32
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = ProjectionModel(input_size=X.shape[1]).to(device)
    criterion = nn.MSELoss()  # Used for evaluation only
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)  # v3: added L2
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    print(f"\n  Training with asymmetric loss (underpred=3.5, elite_overpred=3.0)...")
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    model_2026_state = None

    for epoch in range(100):
        train_loss = train_epoch(model, train_loader, optimizer, device, use_asymmetric_loss=True)
        val_loss, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_2026_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1}: train_loss={train_loss:.6f}, val_loss={val_loss:.6f}")

    # Save 2026 model
    model_path = Path(__file__).parent / 'models' / 'projection-model-2026.pt'
    torch.save(model_2026_state, model_path)
    print(f"  Model saved: {model_path}")

    model.load_state_dict(model_2026_state)
    model.eval()
    weights_path = Path(__file__).parent / 'models' / 'projection-model-2026-weights.json'
    export_model_weights(model, weights_path)

    # Also save as the "default" model for backwards compatibility
    default_model_path = Path(__file__).parent / 'models' / 'projection-model.pt'
    torch.save(model_2026_state, default_model_path)
    default_weights_path = Path(__file__).parent / 'models' / 'projection-model-weights.json'
    export_model_weights(model, default_weights_path)

    # Print summary
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)

    print(f"\n{'Year':<8} {'MAE':<10} {'Bias':<12} {'RMSE':<10}")
    print("-" * 45)
    for year in sorted(results.keys()):
        r = results[year]
        print(f"{year:<8} {r['mae']:<10.0f} {r['bias']:+12.0f} {r['rmse']:<10.0f}")

    # Error analysis for 2025
    if 2025 in results:
        print("\n" + "=" * 60)
        print("Error Analysis by Position (2025)")
        print("=" * 60)

        preds_2025 = [p for p in all_predictions if p['year'] == 2025]

        print(f"\n{'Position':<10} {'Count':<8} {'MAE':<10} {'Bias':<12}")
        print("-" * 45)
        for pos in ['QB', 'RB', 'WR', 'TE']:
            pos_preds = [p for p in preds_2025 if p['position'] == pos]
            if pos_preds:
                pos_mae = np.mean([abs(p['error']) for p in pos_preds])
                pos_bias = np.mean([p['error'] for p in pos_preds])
                print(f"{pos:<10} {len(pos_preds):<8} {pos_mae:<10.0f} {pos_bias:+12.0f}")

        print("\n" + "=" * 60)
        print("Error Analysis by PPG Tier (2025)")
        print("=" * 60)

        ppg_tiers = [
            ('Elite (>18)', lambda p: p['ppg'] > 18),
            ('Good (12-18)', lambda p: 12 <= p['ppg'] <= 18),
            ('Average (6-12)', lambda p: 6 <= p['ppg'] < 12),
            ('Low (<6)', lambda p: p['ppg'] < 6),
        ]

        print(f"\n{'Tier':<18} {'Count':<8} {'MAE':<10} {'Bias':<12}")
        print("-" * 50)
        for name, filter_fn in ppg_tiers:
            tier_preds = [p for p in preds_2025 if filter_fn(p)]
            if tier_preds:
                tier_mae = np.mean([abs(p['error']) for p in tier_preds])
                tier_bias = np.mean([p['error'] for p in tier_preds])
                print(f"{name:<18} {len(tier_preds):<8} {tier_mae:<10.0f} {tier_bias:+12.0f}")

    # Save results
    output_path = Path(__file__).parent / 'projection-validation-results.json'
    with open(output_path, 'w') as f:
        json.dump({
            'results': results,
            'predictions': all_predictions[:100],
        }, f, indent=2)

    print(f"\nResults saved to: {output_path}")

    return results


def main():
    """Main entry point."""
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
