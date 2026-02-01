# KTC Prediction Model Analysis & Improvement Opportunities

**Date**: 2026-01-24
**Model Type**: Change Prediction (predicts delta KTC instead of absolute end KTC)
**2025 Validation MAE**: 863 pts (with chart data capping issue)
**Training MAE**: 214 pts (without capping issue)

---

## 🔴 **CRITICAL BUG IDENTIFIED**: Prediction Capping

### Issue
The chart data analysis revealed that **23 predictions are capped at 9999**, causing massive errors:

- **Saquon Barkley**: Actual 4847, Predicted 9999 (error: +5152)
- **Brian Thomas**: Actual 5179, Predicted 9999 (error: +4820)
- **Marvin Harrison**: Actual 5285, Predicted 9999 (error: +4714)

### Root Cause
The model is predicting **positive changes that push start_ktc over 9999**, then getting capped. For example:
- Player with 7000 start KTC
- Model predicts +3500 change
- Raw prediction: 10,500
- Gets capped to 9999
- But actual value might be 5000 (player crashed)

### Impact on Performance by Tier

| Tier | Count | MAE | Bias | % Over-Pred |
|------|-------|-----|------|-------------|
| **Elite (8000+)** | 11 | **1507 pts** | +1507 | **100%** |
| **Tier 1 (6000-8000)** | 23 | **3141 pts** | +3141 | **100%** |
| Tier 2 (4000-6000) | 52 | 303 pts | -116 | 33% |
| Mid (2000-4000) | 144 | 209 pts | -77 | 40% |
| Low (<2000) | 223 | 1148 pts | +1145 | 99% |

**All elite and tier-1 players are being over-predicted due to capping!**

### Solution
The change prediction model needs better calibration for **high-value players** to prevent predicting unrealistic positive changes. Consider:

1. **Add elite ceiling dampener feature**: Reduce predicted positive changes for players starting > 6000 KTC
2. **Regression to mean for elite**: Elite players rarely gain significant value - should predict small changes
3. **Position-specific caps**: QBs at 9000+ rarely gain, RBs at 6000+ often decline

---

## 📊 **MODEL PERFORMANCE BREAKDOWN** (Excluding Capped Predictions)

### By Position

| Position | Count | MAE | Bias | % Under-Pred |
|----------|-------|-----|------|--------------|
| QB | 71 | 1011 pts | +885 | 18% (mostly over-pred) |
| RB | 126 | 816 pts | +658 | 30% |
| **WR** | 181 | 866 pts | +745 | 28% |
| **TE** | 75 | **793 pts** | +619 | 29% |

**Key Insight**: TEs have lower MAE than QBs despite the deep_error_analysis showing -1794 bias. This suggests the change model IS helping TEs but still under-predicts elite TEs.

### By Age Group

| Age Group | Count | MAE | Bias | % Under-Pred |
|-----------|-------|-----|------|--------------|
| **Young (<=24)** | 157 | **946 pts** | +793 | 28% |
| Prime (25-28) | 211 | 825 pts | +691 | 27% |
| Aging (29-31) | 55 | 729 pts | +573 | 31% |
| Veteran (32+) | 30 | 933 pts | +832 | 17% (mostly over-pred) |

**Key Insight**: Young players still under-predicted by ~800 pts despite change prediction model.

---

## 🎯 **TOP IMPROVEMENT OPPORTUNITIES**

### 1. **Fix Elite/Tier-1 Over-Prediction** (HIGHEST IMPACT)
**Current**: 100% of elite players over-predicted, MAE 1507-3141 pts
**Target**: Reduce MAE to <500 pts

**Approach**:
```python
# Add elite regression-to-mean feature
elite_mean_reversion = 0
if start_ktc_norm > 0.6:  # Above 6000
    # Elite players rarely gain significant value
    # Dampen positive change predictions
    elite_dampen_factor = (start_ktc_norm - 0.6) * 2.5  # 0 to 1
    if predicted_change > 0:
        elite_mean_reversion = -predicted_change * elite_dampen_factor * 0.5
```

### 2. **Improve Breakout Detection** (HIGH IMPACT)
**Current**: 46 breakouts (>1000 gain), 48% under-predicted
**Worst misses**:
- Sam Darnold: +1299 gain, error -1087
- Harold Fannin (TE): +2614 gain, error -1032
- Tucker Kraft (TE): +1558 gain, error -939

**Approach**:
```python
# Enhanced breakout potential feature
breakout_potential = 0
if age <= 26 and years_exp <= 3:
    # Young player with upside
    ktc_momentum_signal = max(0, ktc_momentum - 0.1) * 2.0
    fp_trajectory_signal = max(0, fp_trajectory - 0.6) * 1.5
    snap_increase = max(0, snap_pct - 0.6) * 1.0

    breakout_potential = min(
        ktc_momentum_signal + fp_trajectory_signal + snap_increase,
        0.8
    )
```

### 3. **Better Crash Detection** (MEDIUM-HIGH IMPACT)
**Current**: 31 crashes (<-1000 loss), 71% over-predicted
**Avg error**: +783 pts

**Worst misses** (excluding capped):
- Justin Jefferson: -1559 loss, error +2530 (but capped at 9999)
- Lamar Jackson: -2160 loss, error +2438 (but capped at 9999)

**Note**: Most crash over-predictions are caused by the capping bug. Real crash prediction may be better than it appears.

**Approach**:
```python
# Enhanced crash risk feature
crash_risk = 0
if age >= cliff_age:  # Past position cliff
    years_over = age - cliff_age
    base_risk = min(years_over / 3, 1.0)

    # Amplify if performance declining
    if fp_change_yoy < -0.1:
        perf_decline_amp = abs(fp_change_yoy) * 2.0
        crash_risk = min(base_risk * (1 + perf_decline_amp), 1.0)

    # Additional risk if games missed
    if games_played < 12:
        injury_risk = (17 - games_played) / 17 * 0.5
        crash_risk = min(crash_risk + injury_risk, 1.0)
```

### 4. **Young Player Upside Boost** (MEDIUM IMPACT)
**Current**: Young <=24 under-predicted by +793 pts
**Count**: 157 players

**Approach**:
```python
# Enhanced young elite ceiling
young_elite_premium = 0
if age <= 24 and start_ktc_norm > 0.5:
    youth_factor = (25 - age) / 5  # 0 to 1
    talent_factor = (start_ktc_norm - 0.5) * 2  # 0 to 1
    production_factor = min(fp_norm / 0.6, 1.0)  # Relative to elite

    young_elite_premium = min(
        youth_factor * talent_factor * production_factor * 0.3,
        0.3
    )
```

### 5. **TE Position Boost** (MEDIUM IMPACT)
**Current**: TE MAE 793 pts, bias +619 (under-pred by 619 pts)
**Deep analysis shows**: -1794 avg error for TEs

**Best TE performers** (accurate predictions):
- Cade Otton: error +13
- Pat Freiermuth: error +15
- Ben Sinnott: error +16

**Worst TE misses**:
- George Kittle: error -6120
- Tucker Kraft: error -5333 (breakout)
- Harold Fannin: error -4265 (breakout)

**Approach**:
```python
# TE-specific upside amplifier (enhanced from Phase 3)
te_upside_premium = 0
if is_te:
    base_premium = 0.20  # Increased from 0.15

    # Young TE breakout potential
    if age <= 26 and fp_trajectory > 0.5:
        breakout_amp = (27 - age) / 5 * 0.25
        te_upside_premium = base_premium + breakout_amp

    # Elite TE scarcity value
    elif start_ktc_norm > 0.5:
        scarcity_premium = (start_ktc_norm - 0.5) * 0.4
        te_upside_premium = base_premium + scarcity_premium
    else:
        te_upside_premium = base_premium
```

---

## 🎖️ **MODEL STRENGTHS** (What's Working Well)

### Most Accurate Predictions
1. **Drake Maye** (QB): 9998 actual, 9999 pred (err: +1)
2. **Isaac Guerendo** (RB): 1462 actual, 1461 pred (err: -1)
3. **Rashod Bateman** (WR): 2005 actual, 2003 pred (err: -2)
4. **Will Shipley** (RB): 1744 actual, 1738 pred (err: -6)
5. **Cade Otton** (TE): 2926 actual, 2939 pred (err: +13)

**Pattern**: Model excels at predicting **mid-tier stable players** (2000-4000 KTC range)

### By Tier (Excluding Capped)
- **Tier 2 (4000-6000)**: MAE 303 pts ✅
- **Mid (2000-4000)**: MAE 209 pts ✅ **BEST PERFORMANCE**

---

## 📈 **RECOMMENDED FEATURES TO ADD**

### Priority 1: Elite Regression Features
1. `elite_positive_change_dampener`: Reduce positive changes for 6000+ KTC
2. `ultra_elite_ceiling`: Hard ceiling on gains for 8000+ players
3. `elite_age_interaction`: Elite + aging = high crash risk

### Priority 2: Enhanced Breakout Detection
1. `young_momentum_ceiling`: Young + KTC rising + FP rising = breakout
2. `snap_breakout_indicator`: Snap % crossing 70% threshold
3. `rookie_second_year_boost`: Year 2 players with year 1 success

### Priority 3: Crash Risk Enhancement
1. `age_performance_cliff`: Past cliff age + declining FP = crash
2. `injury_crash_risk`: Games < 8 + age > 28 = crash risk
3. `position_specific_crash`: RB 28+, WR 32+, specific multipliers

### Priority 4: TE-Specific Improvements
1. `te_breakout_trajectory`: Young TE with rising usage
2. `te_elite_scarcity`: Top-5 TE positional value premium
3. `te_target_share_premium`: TEs with >20% target share

---

## 🔧 **SAMPLE WEIGHTING RECOMMENDATIONS**

Current weights are good but could be adjusted:

```python
# INCREASED WEIGHTS for change prediction model
# 1. Elite stability (prevent wild predictions)
elite_stable = elite_tier & (np.abs(y_train) < 0.05)  # Very small changes
sample_weights[elite_stable] = 7.0  # Up from 3.0

# 2. Breakout emphasis (currently missing)
large_young_breakout = (X_train[:, 3] < 0.3) & (y_train > 0.15)  # Age < 25, +1500 gain
sample_weights[large_young_breakout] = 7.0  # Up from 4.0

# 3. Crash detection (esp for elite)
elite_crash = elite_tier & (y_train < -0.1)  # Elite losing 1000+
sample_weights[elite_crash] = 8.0  # NEW - emphasize elite crashes

# 4. TE specific
te_large_change = (X_train[:, 18] == 1) & (np.abs(y_train) > 0.15)  # TE with large change
sample_weights[te_large_change] = 5.0  # NEW
```

---

## 📊 **BEFORE/AFTER METRICS TO TRACK**

When implementing improvements, track these metrics:

### Overall
- [ ] **2025 MAE**: 863 pts → Target: <600 pts
- [ ] **Elite MAE**: 1507 pts → Target: <500 pts
- [ ] **Tier 1 MAE**: 3141 pts → Target: <500 pts

### Specific Patterns
- [ ] **Breakout under-pred**: -163 pts → Target: <100 pts
- [ ] **Crash over-pred**: +783 pts → Target: <400 pts
- [ ] **TE bias**: +619 pts → Target: <300 pts
- [ ] **Young player bias**: +793 pts → Target: <400 pts

### Detection Rates
- [ ] **Breakout detection**: 48% → Target: >70%
- [ ] **Elite over-pred rate**: 100% → Target: <30%

---

## 🚀 **IMPLEMENTATION PRIORITY**

1. **IMMEDIATE** (This Week):
   - Fix elite/tier-1 over-prediction with regression-to-mean features
   - Add elite ceiling dampener
   - Retrain and validate

2. **SHORT TERM** (Next Sprint):
   - Enhanced breakout detection features
   - Improved crash risk features
   - TE-specific improvements

3. **MEDIUM TERM** (Next Month):
   - Adjust sample weighting for rare events
   - Add position-specific sub-models for edge cases
   - Implement quantile prediction for uncertainty estimates

---

## 📝 **NOTES**

- The **change prediction model** (predicting delta instead of absolute) is conceptually superior and showing good results in mid-tiers
- The **capping issue** is artificial and inflating errors - the real model performance may be better
- **Mid-tier predictions** (2000-4000 KTC) are excellent - use this as the foundation
- **Elite players** need special handling - they're fundamentally different (stable, rare crashes)
- **Breakouts vs Crashes** are asymmetric - need different feature emphasis

---

**Analysis Generated**: 2026-01-24
**Analyst**: Deep Error Analysis + 2025 Validation Data
**Next Steps**: Implement Priority 1 features and retrain
