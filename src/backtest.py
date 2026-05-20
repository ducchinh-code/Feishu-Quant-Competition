import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def run_backtest(daily_df, sub_df, sell_mode='open', initial_cash=50000000.0, verbose=True):
    """
    Runs the backtest according to the Feishu Quant Competition rules.
    
    Parameters:
    -----------
    daily_df : pd.DataFrame
        Daily OHLCV data containing asset_id, trade_day_id, open, close, vwap_0930_0935, adj_factor
    sub_df : pd.DataFrame
        Submission file dataframe containing trade_day_id, asset_id, buy_percentage, sell_percentage
    sell_mode : str
        'open' or 'close' (defines the sell execution price point)
    initial_cash : float
        Starting capital (default: 50,000,000 RMB)
    verbose : bool
        Whether to print performance summaries
        
    Returns:
    --------
    perf_df : pd.DataFrame
        Daily portfolio metrics (NAV, cash, holdings count, returns)
    trades_df : pd.DataFrame
        Detailed execution logs for all buy and sell trades
    violation_days : list
        List of trade days where the portfolio violated the 10-stock minimum constraint
    """
    # Prepare daily data and sort chronologically
    daily = daily_df.copy()
    daily = daily.sort_values(['trade_day_id', 'asset_id'])
    daily_idx = daily.set_index(['trade_day_id', 'asset_id'])
    
    trade_days = sorted(daily['trade_day_id'].unique())
    
    # Portfolio State
    cash = initial_cash
    holdings = {}           # asset_id -> shares count
    last_adj_factor = {}    # asset_id -> last known adj_factor
    last_close_price = {}   # asset_id -> last known close price (for valuation of suspended assets)
    
    # Results containers
    portfolio_values = []
    holding_counts = []
    all_trades = []
    violation_days = []
    
    sub_grouped = sub_df.groupby('trade_day_id')
    
    for day in trade_days:
        # --- 1. Split & Dividend Adjustment ---
        for asset in list(holdings.keys()):
            if holdings[asset] > 0:
                try:
                    current_adj = daily_idx.loc[(day, asset), 'adj_factor']
                    prev_adj = last_adj_factor[asset]
                    if current_adj != prev_adj:
                        old_shares = holdings[asset]
                        holdings[asset] = old_shares * (current_adj / prev_adj)
                        last_adj_factor[asset] = current_adj
                except KeyError:
                    # Asset daily data missing on this day, skip adjustment for today
                    pass

        # Get today's trading instructions
        sub_today = pd.DataFrame()
        if day in sub_grouped.groups:
            sub_today = sub_grouped.get_group(day)
            
        # --- 2. Process Sell Orders ---
        if not sub_today.empty:
            sell_orders = sub_today[sub_today['sell_percentage'] > 0]
            for _, row in sell_orders.iterrows():
                asset = row['asset_id']
                sp = row['sell_percentage']
                
                sellable_shares = holdings.get(asset, 0.0)
                if sellable_shares <= 0:
                    continue
                    
                # Determine sell price
                try:
                    if sell_mode == 'open':
                        sell_price = daily_idx.loc[(day, asset), 'open']
                    else:
                        sell_price = daily_idx.loc[(day, asset), 'close']
                except KeyError:
                    sell_price = np.nan
                    
                if pd.isna(sell_price) or sell_price <= 0:
                    # Asset is suspended/untradable today
                    continue
                    
                # Calculate quantity to sell
                if sp >= 1.0:
                    qty_to_sell = sellable_shares
                else:
                    qty_to_sell = 100.0 * np.floor((sellable_shares * sp) / 100.0)
                    
                if qty_to_sell <= 0:
                    continue
                    
                # Liquidation rule: if remaining shares < 100, sell all
                remaining = sellable_shares - qty_to_sell
                if sp >= 1.0 or remaining < 100.0:
                    qty_to_sell = sellable_shares
                    remaining = 0.0
                    
                holdings[asset] = remaining
                
                # Financial updates
                turnover = qty_to_sell * sell_price
                commission = max(turnover * 0.0001, 5.0)
                stamp_duty = turnover * 0.0005
                sell_cost = commission + stamp_duty
                
                cash += (turnover - sell_cost)
                
                all_trades.append({
                    'trade_day_id': day,
                    'asset_id': asset,
                    'type': 'sell',
                    'shares': qty_to_sell,
                    'price': sell_price,
                    'turnover': turnover,
                    'cost': sell_cost
                })
                
        # --- 3. Process Buy Orders ---
        if not sub_today.empty:
            buy_orders = sub_today[sub_today['buy_percentage'] > 0]
            # Sequential execution in row order
            for _, row in buy_orders.iterrows():
                asset = row['asset_id']
                bp = row['buy_percentage']
                
                try:
                    buy_price = daily_idx.loc[(day, asset), 'vwap_0930_0935']
                    adj_factor = daily_idx.loc[(day, asset), 'adj_factor']
                except KeyError:
                    buy_price = np.nan
                    adj_factor = np.nan
                    
                if pd.isna(buy_price) or buy_price <= 0:
                    # Price missing or asset suspended
                    continue
                    
                allocated_cash = cash * bp
                qty_theoretical = np.floor(allocated_cash / buy_price)
                qty_to_buy = 100.0 * np.floor(qty_theoretical / 100.0)
                
                # Check feasibility under cash limits and adjust lot count downward
                while qty_to_buy >= 100.0:
                    turnover = qty_to_buy * buy_price
                    commission = max(turnover * 0.0001, 5.0)
                    total_cost = turnover + commission
                    if total_cost <= cash:
                        break
                    qty_to_buy -= 100.0
                    
                if qty_to_buy < 100.0:
                    # Infeasible/insufficient cash
                    continue
                    
                # Execute buy order
                turnover = qty_to_buy * buy_price
                commission = max(turnover * 0.0001, 5.0)
                total_cost = turnover + commission
                
                cash -= total_cost
                holdings[asset] = holdings.get(asset, 0.0) + qty_to_buy
                last_adj_factor[asset] = adj_factor
                
                all_trades.append({
                    'trade_day_id': day,
                    'asset_id': asset,
                    'type': 'buy',
                    'shares': qty_to_buy,
                    'price': buy_price,
                    'turnover': turnover,
                    'cost': commission
                })
                
        # --- 4. Portfolio Valuation & Check ---
        pos_val = 0.0
        active_assets = []
        for asset, shares in holdings.items():
            if shares > 0:
                active_assets.append(asset)
                # Find current close price
                try:
                    close_price = daily_idx.loc[(day, asset), 'close']
                    if not pd.isna(close_price) and close_price > 0:
                        last_close_price[asset] = close_price
                except KeyError:
                    pass
                
                # Fallback to last known close price
                val_price = last_close_price.get(asset, np.nan)
                if pd.isna(val_price) or val_price <= 0:
                    # If still missing, try Open price
                    try:
                        val_price = daily_idx.loc[(day, asset), 'open']
                    except KeyError:
                        val_price = 0.0
                
                pos_val += shares * val_price
                
        portfolio_value = cash + pos_val
        num_held = len(active_assets)
        
        portfolio_values.append(portfolio_value)
        holding_counts.append(num_held)
        
        # Check rule: portfolio must hold at least 10 stocks at end of day
        # In out-of-sample period (starts D485), this is strictly enforced
        if num_held < 10:
            violation_days.append(day)
            
    # --- 5. Compile Performance DataFrame ---
    perf_df = pd.DataFrame({
        'trade_day_id': trade_days,
        'portfolio_value': portfolio_values,
        'holding_count': holding_counts
    })
    
    perf_df['return'] = perf_df['portfolio_value'].pct_change()
    total_return = perf_df['portfolio_value'].iloc[-1] / initial_cash - 1
    
    # Annualized Return (assuming 242 trading days per year)
    num_days = len(trade_days)
    ann_return = ((perf_df['portfolio_value'].iloc[-1] / initial_cash) ** (242.0 / num_days) - 1)
    
    # Sharpe Ratio
    excess_ret = perf_df['return'].dropna()
    if excess_ret.std() > 0:
        sharpe = (excess_ret.mean() / excess_ret.std()) * np.sqrt(242.0)
    else:
        sharpe = 0.0
        
    # Max Drawdown
    cum_ret = perf_df['portfolio_value'] / initial_cash
    running_max = cum_ret.cummax()
    drawdown = (cum_ret - running_max) / running_max
    max_dd = drawdown.min()
    
    if verbose:
        logging.info("=========================================")
        logging.info(f"BACKTEST SUMMARY ({sell_mode.upper()} mode)")
        logging.info("=========================================")
        logging.info(f"Initial Capital   : {initial_cash:,.2f} RMB")
        logging.info(f"Final Value       : {perf_df['portfolio_value'].iloc[-1]:,.2f} RMB")
        logging.info(f"Total Return      : {total_return * 100:.2f}%")
        logging.info(f"Annualized Return : {ann_return * 100:.2f}%")
        logging.info(f"Sharpe Ratio      : {sharpe:.4f}")
        logging.info(f"Max Drawdown      : {max_dd * 100:.2f}%")
        logging.info(f"Violation Days    : {len(violation_days)}")
        if len(violation_days) > 0:
            logging.warning(f"Portfolio violated the 10-stock constraint on {len(violation_days)} days!")
            
    trades_df = pd.DataFrame(all_trades) if all_trades else pd.DataFrame(columns=['trade_day_id', 'asset_id', 'type', 'shares', 'price', 'turnover', 'cost'])
    
    return perf_df, trades_df, violation_days
