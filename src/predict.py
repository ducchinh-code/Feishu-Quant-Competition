import pandas as pd
import numpy as np
import pickle
import os
import sys
import logging

# Ensure src/ directory is on path for intra-package imports
sys.path.insert(0, os.path.dirname(__file__))

from features import build_daily_features, load_or_build_lob_features, merge_and_cross_sectional_normalize

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def generate_submission_file(df_preds, n_holdings, sell_mode, team_id, output_dir='.'):
    """
    Ranks the predictions, converts them to sequential buy/sell percentages,
    applies formatting constraints, and saves to CSV.
    """
    logging.info(f"Generating submission file for sell mode: {sell_mode.upper()}...")
    
    trade_days_sorted = sorted(df_preds['trade_day_id'].unique())
    sub_rows = []
    current_portfolio = set()
    
    for day in trade_days_sorted:
        day_preds = df_preds[df_preds['trade_day_id'] == day]
        
        # Rank stocks (highest predicted return first)
        top_stocks = day_preds.sort_values(by='pred', ascending=False).head(n_holdings)
        selected_assets = top_stocks['asset_id'].tolist()
        
        if len(selected_assets) < n_holdings:
            logging.warning(f"Only {len(selected_assets)} assets available on day {day}. Expected {n_holdings}.")
            
        # ---- Smart Turnover: Only trade the portfolio diff ----
        selected_set  = set(selected_assets)
        dropped       = sorted([a for a in current_portfolio if a not in selected_set])
        new_entries   = sorted([a for a in selected_assets   if a not in current_portfolio])

        # Sells: only stocks dropping out of the top-N
        for asset in dropped:
            sub_rows.append({
                'trade_day_id': day,
                'asset_id': asset,
                'buy_percentage': 0.0,
                'sell_percentage': 1.0
            })

        # Buys: only newly entering stocks.
        # Sequential equal-cash formula bp_i = 1/(k-i) distributes available
        # cash (from sells) equally across k new stocks in alphabetical order.
        k = len(new_entries)
        for i, asset in enumerate(new_entries):
            bp = 1.0 / (k - i)
            sub_rows.append({
                'trade_day_id': day,
                'asset_id': asset,
                'buy_percentage': bp,
                'sell_percentage': 0.0
            })

        current_portfolio = selected_set
        
    sub_df = pd.DataFrame(sub_rows)
    if sub_df.empty:
        logging.error("No trading instructions generated!")
        return None
        
    # Aggregate duplicate (trade_day_id, asset_id) rows by taking max of percentages
    sub_df = sub_df.groupby(['trade_day_id', 'asset_id']).agg({
        'buy_percentage': 'max',
        'sell_percentage': 'max'
    }).reset_index()
    
    # Sort chronologically by trade_day_id, then by asset_id (to maintain clean CSV layout)
    sub_df = sub_df.sort_values(['trade_day_id', 'asset_id']).reset_index(drop=True)
    
    # Format percentages: limit to 6 decimal places (truncation)
    sub_df['buy_percentage'] = sub_df['buy_percentage'].round(6)
    sub_df['sell_percentage'] = sub_df['sell_percentage'].round(6)
    
    # Remove rows where both buy and sell are 0
    sub_df = sub_df[(sub_df['buy_percentage'] > 0) | (sub_df['sell_percentage'] > 0)].reset_index(drop=True)
    
    # File naming convention: TEAMID_sell_open.csv or TEAMID_sell_close.csv
    filename = f"{team_id}_sell_{sell_mode}.csv"
    filepath = os.path.join(output_dir, filename)
    
    sub_df.to_csv(filepath, index=False)
    logging.info(f"Submission saved successfully to {filepath} ({len(sub_df)} rows).")
    return filepath

def run_inference(daily_in_sample_path, lob_in_sample_path,
                  daily_oos_path=None, lob_oos_path=None,
                  model_path='models/lgb_model.pkl', config_path='models/best_config.pkl',
                  team_id='TEAMID', output_dir='.'):
    """
    Main inference pipeline that processes the out-of-sample data and generates submission.
    If daily_oos_path is None, it runs a mock inference on the in-sample validation set.
    """
    logging.info("Starting inference pipeline...")
    
    # 1. Load trained model and config
    if not os.path.exists(model_path) or not os.path.exists(config_path):
        raise FileNotFoundError(f"Trained model or configuration not found in {os.path.dirname(model_path)}! Run training first.")
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(config_path, 'rb') as f:
        config = pickle.load(f)
        
    sell_mode = config['sell_mode']
    n_holdings = config['portfolio_size']
    logging.info(f"Model config: Sell Mode = {sell_mode.upper()}, Portfolio Size = {n_holdings}")
    
    # 2. Process Datasets
    daily_in = pd.read_parquet(daily_in_sample_path)
    
    # Load or compute in-sample LOB features
    in_days = sorted(daily_in['trade_day_id'].unique())
    lob_features_in = load_or_build_lob_features(lob_in_sample_path, in_days, 'data/lob_features_in_sample.parquet')
    
    if daily_oos_path is not None and lob_oos_path is not None:
        logging.info("Running on Out-of-Sample (OOS) data...")
        daily_oos = pd.read_parquet(daily_oos_path)
        
        # Combine daily
        daily_combined = pd.concat([daily_in, daily_oos], ignore_index=True)
        
        # Process OOS LOB features
        oos_days = sorted(daily_oos['trade_day_id'].unique())
        lob_features_oos = load_or_build_lob_features(lob_oos_path, oos_days, 'data/lob_features_oos.parquet')
        
        # Combine LOB
        lob_features_combined = pd.concat([lob_features_in, lob_features_oos], ignore_index=True)
        
        # Generate all features and normalize
        features_df, feature_cols = merge_and_cross_sectional_normalize(
            build_daily_features(daily_combined),
            lob_features_combined
        )
        
        # Slice back to the OOS trading day features
        # Note: to trade on day t (e.g. D485), we use the features of day t-1 (e.g. D484)
        # So we want feature rows for days from D484 up to D725
        min_oos_day = oos_days[0] # e.g. D485
        max_oos_day = oos_days[-1] # e.g. D726
        
        # Find index positions of trade days to slice safely
        all_days = sorted(daily_combined['trade_day_id'].unique())
        try:
            min_idx = all_days.index(min_oos_day)
            start_feat_day = all_days[min_idx - 1] # Day before OOS starts
            end_feat_day = all_days[all_days.index(max_oos_day) - 1] # Day before OOS ends
        except ValueError:
            raise ValueError("OOS days are not contiguous with in-sample days!")
            
        logging.info(f"Slicing features for day range {start_feat_day} to {end_feat_day}...")
        inference_df = features_df[(features_df['trade_day_id'] >= start_feat_day) & (features_df['trade_day_id'] <= end_feat_day)].copy()
        
    else:
        logging.info("No OOS paths provided. Running mock inference on validation set (D351-D484)...")
        # Run feature pipeline on in-sample data
        features_df, feature_cols = merge_and_cross_sectional_normalize(
            build_daily_features(daily_in),
            lob_features_in
        )
        # Slice for validation day features (D350 to D483) to predict D351 to D484
        all_days = sorted(daily_in['trade_day_id'].unique())
        min_idx = all_days.index('D351')
        start_feat_day = all_days[min_idx - 1] # D350
        end_feat_day = all_days[-2] # D483
        
        logging.info(f"Slicing features for day range {start_feat_day} to {end_feat_day}...")
        inference_df = features_df[(features_df['trade_day_id'] >= start_feat_day) & (features_df['trade_day_id'] <= end_feat_day)].copy()
        
    # 3. Generate predictions
    logging.info("Predicting returns...")
    inference_df['pred'] = model.predict(inference_df[feature_cols])
    
    # 4. Generate the final CSV submission file
    # We map feature day -> trade day (day + 1)
    all_days = sorted(daily_in['trade_day_id'].unique() if daily_oos_path is None else daily_combined['trade_day_id'].unique())
    
    # Add trade day mapping
    day_to_trade_day = {day: all_days[all_days.index(day) + 1] for day in inference_df['trade_day_id'].unique() if all_days.index(day) + 1 < len(all_days)}
    inference_df['trade_day_id'] = inference_df['trade_day_id'].map(day_to_trade_day)
    inference_df = inference_df.dropna(subset=['trade_day_id'])
    
    sub_filepath = generate_submission_file(inference_df, n_holdings, sell_mode, team_id, output_dir)
    return sub_filepath
