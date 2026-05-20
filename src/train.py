import pandas as pd
import numpy as np
import lightgbm as lgb
import os
import sys
import logging

# Ensure src/ directory is on path for intra-package imports
sys.path.insert(0, os.path.dirname(__file__))

from backtest import run_backtest

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def compute_targets(df):
    """
    Computes target returns for both Sell-at-Open and Sell-at-Close.
    Target for row t (representing end of day t) is the return of a trade
    entered on day t+1 (at VWAP) and exited on day t+2 (at Open or Close).
    """
    logging.info("Computing target variables...")
    
    # Sort chronologically to align shifts
    df = df.sort_values(['asset_id', 'trade_day_id']).reset_index(drop=True)
    
    # Adjusted price series
    df['adj_vwap'] = df['vwap_0930_0935'] * df['adj_factor']
    df['adj_open'] = df['open'] * df['adj_factor']
    df['adj_close'] = df['close'] * df['adj_factor']
    
    # Shifts for day t+1 (buy) and day t+2 (sell)
    df['adj_vwap_next'] = df.groupby('asset_id')['adj_vwap'].shift(-1)
    df['adj_open_next2'] = df.groupby('asset_id')['adj_open'].shift(-2)
    df['adj_close_next2'] = df.groupby('asset_id')['adj_close'].shift(-2)
    
    # Target returns
    df['target_open'] = df['adj_open_next2'] / (df['adj_vwap_next'] + 1e-8) - 1.0
    df['target_close'] = df['adj_close_next2'] / (df['adj_vwap_next'] + 1e-8) - 1.0
    
    # Drop temp columns
    df = df.drop(columns=['adj_vwap_next', 'adj_open_next2', 'adj_close_next2'])
    
    return df

def generate_signals_and_backtest(df_val, model, feature_cols, target_col, sell_mode, n_holdings, daily_raw):
    """
    Generates trading instructions on the validation set using SMART TURNOVER:
    - Only sells stocks that drop out of the top-N selection.
    - Only buys stocks newly entering the top-N selection.
    - Stocks remaining in the selection are held with no action (zero friction cost).
    Returns: sub_df, total_ret, sharpe, max_dd, violations_count, cagr
    """
    # 1. Generate predictions
    df_val = df_val.copy()
    df_val['pred'] = model.predict(df_val[feature_cols])
    
    # 2. For each day, rank predictions and determine trades for next day
    trade_days_sorted = sorted(df_val['trade_day_id'].unique())
    all_days = sorted(daily_raw['trade_day_id'].unique())
    
    sub_rows = []
    current_portfolio = set()
    
    for day in trade_days_sorted:
        day_preds = df_val[df_val['trade_day_id'] == day]
        if day_preds.empty:
            continue
            
        # Determine the trade day (t+1)
        try:
            day_idx = all_days.index(day)
            if day_idx + 1 >= len(all_days):
                continue
            next_day = all_days[day_idx + 1]
        except ValueError:
            continue
            
        # Rank stocks on predictions (highest predicted return first)
        top_stocks = day_preds.sort_values(by='pred', ascending=False).head(n_holdings)
        selected_assets = top_stocks['asset_id'].tolist()
        
        if len(selected_assets) < n_holdings:
            continue
        
        selected_set = set(selected_assets)
        
        # ---- Smart Turnover: Only trade the portfolio diff ----
        # Stocks dropping out of the top-N -> sell entirely
        dropped     = sorted([a for a in current_portfolio if a not in selected_set])
        # Stocks newly entering the top-N -> buy
        new_entries = sorted([a for a in selected_assets   if a not in current_portfolio])
        
        for asset in dropped:
            sub_rows.append({
                'trade_day_id': next_day,
                'asset_id': asset,
                'buy_percentage': 0.0,
                'sell_percentage': 1.0
            })
        
        # Sequential equal-cash formula: bp_i = 1/(k-i) distributes
        # available cash (proceeds from sells) equally across k new stocks.
        k = len(new_entries)
        for i, asset in enumerate(new_entries):
            bp = 1.0 / (k - i)
            sub_rows.append({
                'trade_day_id': next_day,
                'asset_id': asset,
                'buy_percentage': bp,
                'sell_percentage': 0.0
            })
            
        current_portfolio = selected_set
        
    sub_df = pd.DataFrame(sub_rows)
    if sub_df.empty:
        return None, 0.0, 0.0, 0.0, 999, 0.0
        
    # Aggregate duplicate (trade_day_id, asset_id) rows
    sub_df = sub_df.groupby(['trade_day_id', 'asset_id']).agg({
        'buy_percentage': 'max',
        'sell_percentage': 'max'
    }).reset_index()
    
    sub_df = sub_df.sort_values(['trade_day_id', 'asset_id']).reset_index(drop=True)
    sub_df = sub_df[(sub_df['buy_percentage'] > 0) | (sub_df['sell_percentage'] > 0)].reset_index(drop=True)
    
    # Run backtester on validation set (D351 to D484)
    val_daily = daily_raw[daily_raw['trade_day_id'] >= 'D351'].copy()
    perf, _, violations = run_backtest(val_daily, sub_df, sell_mode=sell_mode, verbose=False)
    
    # Compute performance metrics
    V0 = perf['portfolio_value'].iloc[0]
    VT = perf['portfolio_value'].iloc[-1]
    total_ret = VT / V0 - 1
    T = len(perf) / 242.0
    cagr = (VT / V0) ** (1.0 / T) - 1 if T > 0 else 0.0
    
    excess = perf['portfolio_value'].pct_change().dropna()
    sharpe = (excess.mean() / excess.std()) * np.sqrt(242.0) if excess.std() > 0 else 0.0
    
    cum = perf['portfolio_value'] / V0
    running_max = cum.cummax()
    drawdown = (cum - running_max) / running_max
    max_dd = drawdown.min()
    
    return sub_df, total_ret, sharpe, max_dd, len(violations), cagr

def run_training_pipeline(features_df, feature_cols, daily_raw):
    """
    Main training and validation search.
    """
    logging.info("Starting model training pipeline...")
    
    # Compute targets
    df_with_targets = compute_targets(features_df)
    
    # Train-Validation Split (chronological)
    # Train on days <= D350
    # Validate predictions: we need D350 features to generate D351 trades,
    # so val prediction window is D350-D483 (maps to trades on D351-D484).
    train_mask = df_with_targets['trade_day_id'] <= 'D350'
    # Include D350 so the first trade day (D351) gets buy instructions
    val_pred_mask = (df_with_targets['trade_day_id'] >= 'D350') & (df_with_targets['trade_day_id'] <= 'D483')

    df_train = df_with_targets[train_mask]
    df_val = df_with_targets[val_pred_mask]
    
    results = []
    best_score = -999.0
    best_config = {}
    best_model = None
    best_sub = None
    
    # Grid search configs
    sell_modes = ['open', 'close']
    portfolio_sizes = [10, 15, 20, 25, 30]
    
    for sell_mode in sell_modes:
        target_col = f'target_{sell_mode}'
        logging.info(f"Training LightGBM Regressor for Sell Mode: {sell_mode.upper()}")
        
        # Prepare training datasets (dropping rows with missing target)
        train_data = df_train.dropna(subset=[target_col])
        X_train = train_data[feature_cols]
        y_train = train_data[target_col]
        
        val_data = df_val.dropna(subset=[target_col])
        X_val = val_data[feature_cols]
        y_val = val_data[target_col]
        
        # Define LightGBM datasets
        train_dataset = lgb.Dataset(X_train, label=y_train)
        val_dataset = lgb.Dataset(X_val, label=y_val, reference=train_dataset)
        
        # Hyperparameters
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'learning_rate': 0.03,
            'num_leaves': 31,
            'max_depth': -1,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'seed': 42,
            'verbose': -1
        }
        
        # Train model (num_boost_round is the native API equivalent of n_estimators)
        model = lgb.train(
            params,
            train_dataset,
            num_boost_round=300,
            valid_sets=[train_dataset, val_dataset],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        # Run validation for each portfolio size
        for n_holdings in portfolio_sizes:
            sub_df, total_ret, sharpe, max_dd, violations, cagr = generate_signals_and_backtest(
                df_val, model, feature_cols, target_col, sell_mode, n_holdings, daily_raw
            )
            # Composite proxy score using same weights as competition (raw values, not percentiles)
            composite = 0.45 * cagr + 0.30 * sharpe + 0.25 * (-max_dd)
            
            logging.info(f"Config: Mode={sell_mode.upper()}, N={n_holdings} | CAGR={cagr*100:.2f}%, SR={sharpe:.4f}, MDD={max_dd*100:.2f}%, Composite\u2248{composite:.4f}, Violations={violations}")
            results.append({
                'sell_mode': sell_mode,
                'portfolio_size': n_holdings,
                'total_return': total_ret,
                'cagr': cagr,
                'sharpe': sharpe,
                'max_drawdown': max_dd,
                'composite_proxy': composite,
                'violations': violations
            })
            
            # Select best based on composite proxy score (mimics competition objective)
            if violations == 0 and composite > best_score:
                best_score = composite
                best_config = {'sell_mode': sell_mode, 'portfolio_size': n_holdings}
                best_model = model
                best_sub = sub_df
                
    # Display results as DataFrame
    res_df = pd.DataFrame(results)
    print("\n--- GRID SEARCH VALIDATION RESULTS ---")
    print(res_df.to_string(index=False))
    
    if best_model is not None:
        logging.info(f"Best Configuration Found: Mode={best_config['sell_mode'].upper()}, N={best_config['portfolio_size']} (Composite: {best_score:.4f})")
        # Save model and best configuration
        os.makedirs('models', exist_ok=True)
        import pickle
        with open('models/lgb_model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        with open('models/best_config.pkl', 'wb') as f:
            pickle.dump(best_config, f)
        logging.info("Saved best model to models/lgb_model.pkl")
    else:
        logging.error("No valid configuration found without rule violations!")
        
    return best_config, res_df
