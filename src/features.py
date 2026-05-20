import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def build_daily_features(daily_df):
    """
    Computes daily technical and momentum indicators from the OHLCV data.
    """
    logging.info("Computing daily OHLCV features...")
    df = daily_df.copy()
    df = df.sort_values(['asset_id', 'trade_day_id']).reset_index(drop=True)
    
    # 1. Adjusted Prices
    df['adj_close'] = df['close'] * df['adj_factor']
    df['adj_open'] = df['open'] * df['adj_factor']
    df['adj_high'] = df['high'] * df['adj_factor']
    df['adj_low'] = df['low'] * df['adj_factor']
    df['adj_vwap'] = df['vwap_0930_0935'] * df['adj_factor']
    
    # 2. Historical Returns (momentum)
    df['ret_1'] = df.groupby('asset_id')['adj_close'].pct_change(1)
    df['ret_2'] = df.groupby('asset_id')['adj_close'].pct_change(2)
    df['ret_5'] = df.groupby('asset_id')['adj_close'].pct_change(5)
    df['ret_10'] = df.groupby('asset_id')['adj_close'].pct_change(10)
    df['ret_20'] = df.groupby('asset_id')['adj_close'].pct_change(20)
    
    # 3. Rolling Volatility
    df['vol_5'] = df.groupby('asset_id')['ret_1'].transform(lambda x: x.rolling(5).std())
    df['vol_10'] = df.groupby('asset_id')['ret_1'].transform(lambda x: x.rolling(10).std())
    df['vol_20'] = df.groupby('asset_id')['ret_1'].transform(lambda x: x.rolling(20).std())
    
    # 4. Moving Average Price Ratios
    df['ma_ratio_5'] = df['adj_close'] / df.groupby('asset_id')['adj_close'].transform(lambda x: x.rolling(5).mean()) - 1
    df['ma_ratio_10'] = df['adj_close'] / df.groupby('asset_id')['adj_close'].transform(lambda x: x.rolling(10).mean()) - 1
    df['ma_ratio_20'] = df['adj_close'] / df.groupby('asset_id')['adj_close'].transform(lambda x: x.rolling(20).mean()) - 1
    
    # 5. Volume and Amount Momentum
    df['vol_ratio_5'] = df['volume'] / df.groupby('asset_id')['volume'].transform(lambda x: x.rolling(5).mean() + 1e-8) - 1
    df['vol_ratio_10'] = df['volume'] / df.groupby('asset_id')['volume'].transform(lambda x: x.rolling(10).mean() + 1e-8) - 1
    df['amt_ratio_5'] = df['amount'] / df.groupby('asset_id')['amount'].transform(lambda x: x.rolling(5).mean() + 1e-8) - 1
    
    # 6. Intraday price action
    df['morning_ret'] = df['vwap_0930_0935'] / (df['open'] + 1e-8) - 1
    df['intraday_ret'] = df['close'] / (df['open'] + 1e-8) - 1
    
    df['adj_close_prev'] = df.groupby('asset_id')['adj_close'].shift(1)
    df['gap_ret'] = df['adj_open'] / (df['adj_close_prev'] + 1e-8) - 1
    
    # Clean up temporary columns
    df = df.drop(columns=['adj_close_prev'])
    
    logging.info(f"Daily features computed. Shape: {df.shape}")
    return df

def build_lob_features_for_day(lob_df):
    """
    Computes aggregated high-frequency order book features for a single day.
    """
    df = lob_df.copy()
    df = df.sort_values(['asset_id', 'time'])
    
    # 1. Spread Features
    df['spread'] = df['ask_price_1'] - df['bid_price_1']
    df['rel_spread'] = 2 * df['spread'] / (df['ask_price_1'] + df['bid_price_1'] + 1e-8)
    
    # 2. Level 1 Imbalance
    df['imb_1'] = df['bid_volume_1'] / (df['bid_volume_1'] + df['ask_volume_1'] + 1e-8)
    
    # 3. Level 10 Imbalance
    bid_cols = [f'bid_volume_{i}' for i in range(1, 11)]
    ask_cols = [f'ask_volume_{i}' for i in range(1, 11)]
    df['bid_vol_sum'] = df[bid_cols].sum(axis=1)
    df['ask_vol_sum'] = df[ask_cols].sum(axis=1)
    df['imb_sum'] = df['bid_vol_sum'] / (df['bid_vol_sum'] + df['ask_vol_sum'] + 1e-8)
    
    # 4. Micro-price
    df['micro_1'] = (df['bid_price_1'] * df['ask_volume_1'] + df['ask_price_1'] * df['bid_volume_1']) / (df['bid_volume_1'] + df['ask_volume_1'] + 1e-8)
    
    # 5. Order Flow Imbalance (OFI)
    df['prev_bid_price'] = df.groupby('asset_id')['bid_price_1'].shift(1)
    df['prev_bid_vol'] = df.groupby('asset_id')['bid_volume_1'].shift(1)
    df['prev_ask_price'] = df.groupby('asset_id')['ask_price_1'].shift(1)
    df['prev_ask_vol'] = df.groupby('asset_id')['ask_volume_1'].shift(1)
    
    db = df['bid_volume_1'].copy()
    db = db.where(df['bid_price_1'] >= df['prev_bid_price'], 0.0)
    db = db.where(df['bid_price_1'] > df['prev_bid_price'], df['bid_volume_1'] - df['prev_bid_vol'])
    
    da = df['ask_volume_1'].copy()
    da = da.where(df['ask_price_1'] <= df['prev_ask_price'], 0.0)
    da = da.where(df['ask_price_1'] < df['prev_ask_price'], df['ask_volume_1'] - df['prev_ask_vol'])
    
    df['ofi'] = db - da
    
    # Group and aggregate
    agg = df.groupby('asset_id').agg(
        lob_spread_mean=('spread', 'mean'),
        lob_spread_std=('spread', 'std'),
        lob_rel_spread_mean=('rel_spread', 'mean'),
        lob_imb_mean_1=('imb_1', 'mean'),
        lob_imb_std_1=('imb_1', 'std'),
        lob_imb_mean_sum=('imb_sum', 'mean'),
        lob_imb_std_sum=('imb_sum', 'std'),
        lob_micro_std=('micro_1', 'std'),
        lob_ofi_mean=('ofi', 'mean'),
        lob_ofi_std=('ofi', 'std'),
        lob_bid_depth_1_mean=('bid_volume_1', 'mean'),
        lob_ask_depth_1_mean=('ask_volume_1', 'mean'),
        lob_bid_depth_10_mean=('bid_vol_sum', 'mean'),
        lob_ask_depth_10_mean=('ask_vol_sum', 'mean'),
        lob_first_micro=('micro_1', 'first'),
        lob_last_micro=('micro_1', 'last'),
    ).reset_index()
    
    # Calculate high-frequency return
    agg['lob_intraday_return'] = agg['lob_last_micro'] / (agg['lob_first_micro'] + 1e-8) - 1.0
    agg = agg.drop(columns=['lob_first_micro', 'lob_last_micro'])
    
    return agg

def load_or_build_lob_features(lob_path, trade_days, cache_path=None):
    """
    Computes daily LOB aggregates day-by-day. Caches the result if cache_path is provided.
    """
    if cache_path and os.path.exists(cache_path):
        logging.info(f"Loading cached LOB daily features from {cache_path}...")
        return pd.read_parquet(cache_path)
        
    logging.info("Generating LOB daily aggregated features...")
    all_day_features = []
    
    import time
    start_total = time.time()
    
    for idx, day in enumerate(trade_days):
        t0 = time.time()
        try:
            # Read single day using pyarrow filter
            day_df = pd.read_parquet(lob_path, filters=[('trade_day_id', '==', day)], engine='pyarrow')
            if day_df.empty:
                continue
            day_agg = build_lob_features_for_day(day_df)
            day_agg['trade_day_id'] = day
            all_day_features.append(day_agg)
            if (idx + 1) % 50 == 0 or idx == len(trade_days) - 1:
                logging.info(f"Aggregated {idx + 1}/{len(trade_days)} days (last day {day} in {time.time() - t0:.2f}s)")
        except Exception as e:
            logging.error(f"Error processing LOB for day {day}: {e}")
            
    logging.info(f"LOB daily aggregation complete in {time.time() - start_total:.2f} seconds.")
    
    lob_features_df = pd.concat(all_day_features, ignore_index=True)
    
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        lob_features_df.to_parquet(cache_path, index=False)
        logging.info(f"Saved LOB daily features to {cache_path}")
        
    return lob_features_df

def merge_and_cross_sectional_normalize(daily_features_df, lob_features_df):
    """
    Merges daily OHLCV and LOB daily features, then cross-sectionally normalizes the features.
    """
    logging.info("Merging daily and LOB features...")
    # Merge on [trade_day_id, asset_id]
    merged = pd.merge(daily_features_df, lob_features_df, on=['trade_day_id', 'asset_id'], how='left')
    
    # Sort chronologically
    merged = merged.sort_values(['trade_day_id', 'asset_id']).reset_index(drop=True)
    
    # Identify feature columns to normalize (exclude identifiers and raw targets)
    non_feature_cols = {
        'asset_id', 'trade_day_id', 'open', 'high', 'low', 'close', 'volume', 'amount', 
        'adj_factor', 'vwap_0930_0935', 'adj_close', 'adj_open', 'adj_high', 'adj_low', 'adj_vwap',
        'target_open', 'target_close' # We will define targets later
    }
    feature_cols = [col for col in merged.columns if col not in non_feature_cols]
    
    logging.info(f"Cross-sectionally normalizing {len(feature_cols)} features...")
    
    # Fill missing values within each asset using forward-fill first, then fillna(0)
    # This prevents forward-leaking of cross-sectional averages
    for col in feature_cols:
        merged[col] = merged.groupby('asset_id')[col].ffill().fillna(0.0)
        
    # Cross-sectional standardization: (X - mean) / std for each trade day
    # To handle zero-std cases (e.g. days with single stock or all same value), we add epsilon
    for col in feature_cols:
        day_mean = merged.groupby('trade_day_id')[col].transform('mean')
        day_std = merged.groupby('trade_day_id')[col].transform('std') + 1e-8
        merged[col] = (merged[col] - day_mean) / day_std
        
    logging.info("Feature engineering and normalization pipeline completed.")
    return merged, feature_cols
