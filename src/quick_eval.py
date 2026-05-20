#!/usr/bin/env python3
"""
Quick evaluation script for the improved smart-turnover strategy.
Uses the existing trained model (no retraining needed).
Tests portfolio sizes [10, 15, 20, 25, 30] and prints a full comparison.
"""
import pandas as pd
import numpy as np
import pickle
import sys
import os
import logging

logging.basicConfig(level=logging.WARNING, format='%(asctime)s - %(levelname)s - %(message)s')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from features import build_daily_features, load_or_build_lob_features, merge_and_cross_sectional_normalize
from backtest import run_backtest
from train import generate_signals_and_backtest


def compute_metrics(perf_df, initial_cash=50_000_000.0):
    V0 = initial_cash
    VT = perf_df['portfolio_value'].iloc[-1]
    T  = len(perf_df) / 242.0
    cagr   = (VT / V0) ** (1.0 / T) - 1 if T > 0 else 0.0
    ret    = perf_df['portfolio_value'].pct_change().dropna()
    sharpe = (ret.mean() / ret.std()) * np.sqrt(242) if ret.std() > 0 else 0.0
    cum    = perf_df['portfolio_value'] / V0
    mdd    = ((cum - cum.cummax()) / cum.cummax()).min()
    comp   = 0.45 * cagr + 0.30 * sharpe + 0.25 * (-mdd)
    return cagr, sharpe, mdd, comp


def main():
    SEP  = "=" * 68
    SEP2 = "-" * 68

    print(SEP)
    print("  IMPROVED STRATEGY EVALUATION (Smart Turnover + Composite Score)")
    print(SEP)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n[1/4] Loading data & cached LOB features...")
    daily_in = pd.read_parquet('data/daily_data_in_sample.parquet')
    in_days  = sorted(daily_in['trade_day_id'].unique())
    lob_feat = load_or_build_lob_features(
        'data/lob_data_in_sample.parquet', in_days,
        'data/lob_features_in_sample.parquet'
    )

    # ── 2. Build features ─────────────────────────────────────────────────────
    print("[2/4] Building daily features & cross-sectional normalisation...")
    daily_feat   = build_daily_features(daily_in)
    features_df, feature_cols = merge_and_cross_sectional_normalize(daily_feat, lob_feat)

    # ── 3. Load trained model ─────────────────────────────────────────────────
    print("[3/4] Loading trained model & config...")
    with open('models/lgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/best_config.pkl', 'rb') as f:
        config = pickle.load(f)

    sell_mode  = config['sell_mode']
    orig_n     = config['portfolio_size']
    target_col = f'target_{sell_mode}'
    print(f"         Trained config -> sell_mode={sell_mode.upper()}, portfolio_size={orig_n}")

    # Validation window: feature rows D350-D483 → trades D351-D484
    all_days   = sorted(daily_in['trade_day_id'].unique())
    start_feat = all_days[all_days.index('D351') - 1]   # D350
    end_feat   = all_days[-2]                            # D483
    df_val = features_df[
        (features_df['trade_day_id'] >= start_feat) &
        (features_df['trade_day_id'] <= end_feat)
    ].copy()

    # ── BASELINE ──────────────────────────────────────────────────────────────
    print("\n[4/4] Running baseline backtest (original full-liquidation)...")
    baseline_sub  = pd.read_csv('T000_sell_close.csv')
    oos_days_base = baseline_sub['trade_day_id'].unique()
    daily_oos_b   = daily_in[daily_in['trade_day_id'].isin(oos_days_base)].copy()
    perf_b, _, viol_b = run_backtest(daily_oos_b, baseline_sub, sell_mode='close', verbose=False)
    cagr_b, sr_b, mdd_b, comp_b = compute_metrics(perf_b)

    print(f"\n{'BASELINE':30s}  CAGR={cagr_b*100:6.2f}%  SR={sr_b:.4f}  MDD={mdd_b*100:6.2f}%  "
          f"Composite~{comp_b:.4f}  Violations={len(viol_b)}")

    # ── GRID SEARCH with Smart Turnover ───────────────────────────────────────
    print("\n" + SEP)
    print("  SMART TURNOVER - Grid Search over Portfolio Sizes")
    print(SEP)
    print(f"  {'N':>4}  {'CAGR%':>8}  {'Sharpe':>8}  {'MDD%':>8}  {'Composite':>10}  {'Viol':>5}")
    print(SEP2)

    portfolio_sizes = [10, 15, 20, 25, 30]
    results     = []
    best_score  = -999.0
    best_config = None
    best_sub_df = None

    for n in portfolio_sizes:
        sub_df, total_ret, sharpe, max_dd, violations, cagr = generate_signals_and_backtest(
            df_val, model, feature_cols, target_col, sell_mode, n, daily_in
        )
        composite = 0.45 * cagr + 0.30 * sharpe + 0.25 * (-max_dd)
        marker = "  <-- BEST" if violations == 0 and composite > best_score else ""

        print(f"  {n:>4}  {cagr*100:>8.2f}  {sharpe:>8.4f}  {max_dd*100:>8.2f}  "
              f"{composite:>10.4f}  {violations:>5}{marker}")

        results.append({'n': n, 'cagr': cagr, 'sharpe': sharpe,
                        'mdd': max_dd, 'composite': composite, 'violations': violations})

        if violations == 0 and composite > best_score:
            best_score  = composite
            best_config = {'sell_mode': sell_mode, 'portfolio_size': n}
            best_sub_df = sub_df

    print(SEP2)

    if best_config is None:
        print("\nERROR: No valid configuration found!")
        return

    best_n = best_config['portfolio_size']
    print(f"\n  Best -> sell_mode={best_config['sell_mode'].upper()}, n_holdings={best_n}, "
          f"Composite~{best_score:.4f}")

    # ── Save best submission ───────────────────────────────────────────────────
    best_sub_df['buy_percentage']  = best_sub_df['buy_percentage'].round(6)
    best_sub_df['sell_percentage'] = best_sub_df['sell_percentage'].round(6)
    best_sub_df = best_sub_df[
        (best_sub_df['buy_percentage'] > 0) | (best_sub_df['sell_percentage'] > 0)
    ].reset_index(drop=True)

    out_csv = f"T000_sell_{sell_mode}_smart_N{best_n}.csv"
    best_sub_df.to_csv(out_csv, index=False)
    print(f"\n  Saved -> {out_csv}  ({len(best_sub_df)} rows)")

    # ── Backtest best improved submission ─────────────────────────────────────
    print("\n" + SEP)
    print("  IMPROVED STRATEGY - Full Backtest")
    print(SEP)
    oos_days_n = best_sub_df['trade_day_id'].unique()
    daily_oos_n = daily_in[daily_in['trade_day_id'].isin(oos_days_n)].copy()
    perf_n, _, viol_n = run_backtest(daily_oos_n, best_sub_df,
                                     sell_mode=sell_mode, verbose=True)
    cagr_n, sr_n, mdd_n, comp_n = compute_metrics(perf_n)

    # ── Side-by-side Comparison ───────────────────────────────────────────────
    print("\n" + SEP)
    print("  COMPARISON: Baseline (Full-Liquidation) vs Improved (Smart Turnover)")
    print(SEP)
    print(f"  {'Metric':<22} {'Baseline':>14} {'Improved':>14} {'Delta':>10}")
    print(SEP2)
    print(f"  {'CAGR':<22} {cagr_b*100:>13.2f}% {cagr_n*100:>13.2f}% {(cagr_n-cagr_b)*100:>+9.2f}%")
    print(f"  {'Sharpe Ratio':<22} {sr_b:>14.4f} {sr_n:>14.4f} {sr_n-sr_b:>+10.4f}")
    print(f"  {'Max Drawdown':<22} {mdd_b*100:>13.2f}% {mdd_n*100:>13.2f}% {(mdd_n-mdd_b)*100:>+9.2f}%")
    print(f"  {'Composite Proxy':<22} {comp_b:>14.4f} {comp_n:>14.4f} {comp_n-comp_b:>+10.4f}")
    print(f"  {'Violations':<22} {len(viol_b):>14} {len(viol_n):>14}")
    print(SEP)
    print(f"\n  New submission saved -> {out_csv}")
    print()


if __name__ == '__main__':
    main()
