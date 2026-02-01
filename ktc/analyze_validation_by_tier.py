"""
Analyze validation results by tier to understand MAE changes.
"""
import json
from pathlib import Path
from collections import defaultdict

# Tier thresholds (matching ensemble predictor)
TIER_THRESHOLDS = {
    'elite': 8000,   # 8000+ KTC
    'tier1': 6000,   # 6000-8000 KTC
    'tier2': 4000,   # 4000-6000 KTC
    'mid': 2000,     # 2000-4000 KTC
    'low': 0,        # 0-2000 KTC
}

def get_tier(ktc):
    if ktc >= TIER_THRESHOLDS['elite']:
        return 'elite'
    elif ktc >= TIER_THRESHOLDS['tier1']:
        return 'tier1'
    elif ktc >= TIER_THRESHOLDS['tier2']:
        return 'tier2'
    elif ktc >= TIER_THRESHOLDS['mid']:
        return 'mid'
    else:
        return 'low'

def analyze_by_tier(predictions, year=None):
    """Analyze predictions by tier."""
    tier_data = defaultdict(list)

    for pred in predictions:
        if year and pred['year'] != year:
            continue

        tier = get_tier(pred['start_ktc'])
        error = pred['error']
        tier_data[tier].append({
            'name': pred['name'],
            'position': pred['position'],
            'start_ktc': pred['start_ktc'],
            'actual': pred['actual_end_ktc'],
            'predicted': pred['predicted_end_ktc'],
            'error': error,
            'abs_error': abs(error),
        })

    return tier_data

def print_tier_summary(tier_data, tier_order=['elite', 'tier1', 'tier2', 'mid', 'low']):
    """Print summary statistics by tier."""
    print("\n" + "=" * 80)
    print(f"{'Tier':<8} {'Count':>6} {'MAE':>8} {'Bias':>8} {'Over%':>7} {'Under%':>7} {'Worst Error':<30}")
    print("=" * 80)

    all_errors = []
    for tier in tier_order:
        if tier not in tier_data or not tier_data[tier]:
            continue

        data = tier_data[tier]
        errors = [d['error'] for d in data]
        abs_errors = [d['abs_error'] for d in data]
        all_errors.extend(errors)

        mae = sum(abs_errors) / len(abs_errors)
        bias = sum(errors) / len(errors)
        over_count = sum(1 for e in errors if e > 0)
        under_count = sum(1 for e in errors if e < 0)
        over_pct = 100 * over_count / len(errors)
        under_pct = 100 * under_count / len(errors)

        # Find worst error
        worst = max(data, key=lambda x: x['abs_error'])
        worst_str = f"{worst['name']}: {worst['error']:+d}"

        print(f"{tier:<8} {len(data):>6} {mae:>8.0f} {bias:>+8.0f} {over_pct:>6.1f}% {under_pct:>6.1f}% {worst_str:<30}")

    # Overall
    print("-" * 80)
    overall_mae = sum(abs(e) for e in all_errors) / len(all_errors)
    overall_bias = sum(all_errors) / len(all_errors)
    print(f"{'TOTAL':<8} {len(all_errors):>6} {overall_mae:>8.0f} {overall_bias:>+8.0f}")

def analyze_error_patterns(tier_data):
    """Analyze error patterns - breakouts vs declines."""
    print("\n" + "=" * 80)
    print("ERROR PATTERN ANALYSIS")
    print("=" * 80)

    for tier in ['elite', 'tier1', 'tier2', 'mid', 'low']:
        if tier not in tier_data or not tier_data[tier]:
            continue

        data = tier_data[tier]

        # Split into gainers and decliners
        gainers = [d for d in data if d['actual'] > d['start_ktc']]
        decliners = [d for d in data if d['actual'] < d['start_ktc']]
        stable = [d for d in data if d['actual'] == d['start_ktc']]

        print(f"\n{tier.upper()} Tier ({len(data)} players)")
        print("-" * 40)

        if gainers:
            gainer_errors = [g['error'] for g in gainers]
            gainer_mae = sum(abs(e) for e in gainer_errors) / len(gainer_errors)
            gainer_bias = sum(gainer_errors) / len(gainer_errors)
            print(f"  Gainers ({len(gainers)}): MAE={gainer_mae:.0f}, Bias={gainer_bias:+.0f}")

            # Show biggest misses on breakouts
            big_misses = sorted(gainers, key=lambda x: -abs(x['error']))[:3]
            for m in big_misses:
                gain = m['actual'] - m['start_ktc']
                print(f"    {m['name']}: +{gain} actual, error {m['error']:+d}")

        if decliners:
            decliner_errors = [d['error'] for d in decliners]
            decliner_mae = sum(abs(e) for e in decliner_errors) / len(decliner_errors)
            decliner_bias = sum(decliner_errors) / len(decliner_errors)
            print(f"  Decliners ({len(decliners)}): MAE={decliner_mae:.0f}, Bias={decliner_bias:+.0f}")

            # Show biggest misses on declines
            big_misses = sorted(decliners, key=lambda x: -abs(x['error']))[:3]
            for m in big_misses:
                decline = m['actual'] - m['start_ktc']
                print(f"    {m['name']}: {decline} actual, error {m['error']:+d}")

def show_position_breakdown(predictions):
    """Analyze by position."""
    print("\n" + "=" * 80)
    print("POSITION BREAKDOWN")
    print("=" * 80)

    pos_data = defaultdict(list)
    for pred in predictions:
        pos_data[pred['position']].append(pred['error'])

    print(f"{'Position':<6} {'Count':>6} {'MAE':>8} {'Bias':>8}")
    print("-" * 40)

    for pos in ['QB', 'RB', 'WR', 'TE']:
        if pos not in pos_data:
            continue
        errors = pos_data[pos]
        mae = sum(abs(e) for e in errors) / len(errors)
        bias = sum(errors) / len(errors)
        print(f"{pos:<6} {len(errors):>6} {mae:>8.0f} {bias:>+8.0f}")

def main():
    # Load validation results
    results_path = Path(__file__).parent / 'projection-validation-results.json'
    with open(results_path, 'r') as f:
        data = json.load(f)

    predictions = data['predictions']

    print("=" * 80)
    print("KTC PROJECTION MODEL - TIER-BY-TIER VALIDATION ANALYSIS")
    print("=" * 80)

    # Analyze by year
    years = sorted(set(p['year'] for p in predictions))

    for year in years:
        year_preds = [p for p in predictions if p['year'] == year]
        print(f"\n\n{'='*80}")
        print(f"YEAR: {year} ({len(year_preds)} predictions)")
        print(f"{'='*80}")

        tier_data = analyze_by_tier(predictions, year=year)
        print_tier_summary(tier_data)
        analyze_error_patterns(tier_data)

    # Overall analysis
    print(f"\n\n{'='*80}")
    print(f"OVERALL (All Years)")
    print(f"{'='*80}")

    tier_data = analyze_by_tier(predictions)
    print_tier_summary(tier_data)
    show_position_breakdown(predictions)

    # Show elite tier deep-dive
    print("\n" + "=" * 80)
    print("ELITE TIER DEEP DIVE (8000+ KTC)")
    print("=" * 80)

    elite_players = [p for p in predictions if p['start_ktc'] >= 8000]
    elite_players.sort(key=lambda x: -abs(x['error']))

    print(f"{'Name':<20} {'Year':>6} {'Start':>6} {'Actual':>6} {'Pred':>6} {'Error':>8}")
    print("-" * 60)
    for p in elite_players:
        print(f"{p['name']:<20} {p['year']:>6} {p['start_ktc']:>6} {p['actual_end_ktc']:>6} {p['predicted_end_ktc']:>6} {p['error']:>+8}")

    if elite_players:
        elite_mae = sum(abs(p['error']) for p in elite_players) / len(elite_players)
        elite_bias = sum(p['error'] for p in elite_players) / len(elite_players)
        print(f"\nElite Tier: MAE={elite_mae:.0f}, Bias={elite_bias:+.0f}")

if __name__ == '__main__':
    main()
