"""
======================================================================
  Seshat 批次多標的當沖策略優化與回測引擎
  支援標的: 3017, 3324, 3450, 3081, 3376, 3037
  功能:
    1. 自動分段下載各標的 28 天 1分K 資料
    2. 自動為各標的進行暴力網格優化 (Grid Search)，尋找各自的最佳參數
    3. 輸出各標的之優化報告與回測表現，並產出對比表格
======================================================================
"""
import numpy as np
import pandas as pd
import datetime
import warnings
import itertools
import yfinance as yf
warnings.filterwarnings('ignore')

tickers = {
    "3017.TW": "奇鋐",
    "3324.TWO": "雙鴻",
    "3450.TW": "聯鈞",
    "3081.TWO": "聯亞",
    "3376.TW": "新日興",
    "3037.TW": "欣興"
}

def download_data(ticker, name):
    print(f"正在下載 {name} ({ticker}) 1分K 資料 (分段下載近 28 天)...")
    today = datetime.datetime.today()
    dfs = []
    for i in range(4):
        start_date = today - datetime.timedelta(days=(i+1)*7)
        end_date = today - datetime.timedelta(days=i*7)
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        try:
            chunk = yf.download(ticker, start=start_str, end=end_str, interval="1m", progress=False)
            if not chunk.empty:
                dfs.append(chunk)
        except Exception as e:
            print(f"  下載 {start_str} 至 {end_str} 失敗: {e}")
            
    if not dfs:
        print(f"  [X] {name} ({ticker}) 下載失敗。")
        return pd.DataFrame()
        
    df = pd.concat(dfs)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.reset_index(inplace=True)
    df.rename(columns=lambda x: str(x).lower(), inplace=True)
    if 'datetime' not in df.columns:
        for col in df.columns:
            if 'date' in col or 'time' in col:
                df.rename(columns={col: 'datetime'}, inplace=True)
                break
    if hasattr(df['datetime'].dt, 'tz') and df['datetime'].dt.tz is not None:
        try:
            df['datetime'] = df['datetime'].dt.tz_convert('Asia/Taipei').dt.tz_localize(None)
        except Exception:
            df['datetime'] = df['datetime'].dt.tz_localize(None)
    df.dropna(inplace=True)
    df.drop_duplicates(subset=['datetime'], inplace=True)
    df.sort_values(by='datetime', inplace=True)
    print(f"  {name} 下載完成，共 {len(df)} 筆資料。\n")
    return df

def prepare_data(raw):
    df = raw.copy()
    if 'datetime' in df.columns:
        df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)
    df['date'] = df.index.date
    df['time'] = df.index.time

    # VWAP
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['vol_price'] = df['volume'] * df['typical_price']
    df['cum_vol_price'] = df.groupby('date')['vol_price'].cumsum()
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    df['vwap'] = df['cum_vol_price'] / df['cum_vol']

    # Volume MA
    for w in [2, 3, 5]:
        df[f'vol_ma_{w}'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(window=w).mean())

    return df

def run_backtest(df, params, initial_capital=1000000, shares_per_trade=1000,
                  slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
    """回測核心，統一用固定股數進行優化搜尋，後續再以比例調整部位。"""
    vol_window = params.get('vol_window', 3)
    vol_mult = params.get('vol_mult', 1.8)
    trailing_stop = params.get('trailing_stop', 0.008)
    take_profit = params.get('take_profit', 0.02)
    stop_loss = params.get('stop_loss', 0.007)
    allow_reentry = params.get('allow_reentry', True)
    vwap_tolerance = params.get('vwap_tolerance', 0.0)

    vol_ma_col = f'vol_ma_{vol_window}'
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    vwap = df['vwap'].values
    volume = df['volume'].values
    vol_ma = df[vol_ma_col].values
    times = df['time'].values
    dates = df['date'].values

    entry_cutoff = datetime.time(13, 15)
    exit_time = datetime.time(13, 25)

    position = 0
    entry_price = 0.0
    highest_since = 0.0
    trades = []
    entry_idx = 0
    last_trade_date = None

    for i in range(1, len(df)):
        if position == 0:
            if times[i] >= entry_cutoff:
                continue
            if not allow_reentry and dates[i] == last_trade_date:
                continue

            vwap_touch_level = vwap[i] * (1 + vwap_tolerance)
            if (close[i] > vwap[i] and
                low[i] <= vwap_touch_level and
                not np.isnan(vol_ma[i]) and vol_ma[i] > 0 and
                volume[i] > vol_mult * vol_ma[i]):

                position = 1
                entry_price = close[i] + slippage
                highest_since = entry_price
                entry_idx = i
        else:
            c = close[i]
            h = high[i]

            if h > highest_since:
                highest_since = h

            hit_trailing = c <= highest_since * (1 - trailing_stop)
            hit_tp = h >= entry_price * (1 + take_profit)
            hit_sl = c <= entry_price * (1 - stop_loss)
            hit_time = times[i] >= exit_time

            if hit_trailing or hit_tp or hit_sl or hit_time:
                exit_price = c - slippage

                entry_val = entry_price * shares_per_trade
                exit_val = exit_price * shares_per_trade
                entry_fee = entry_val * fee_rate
                exit_fee = exit_val * fee_rate
                exit_tax = exit_val * tax_rate
                total_cost = entry_fee + exit_fee + exit_tax

                gross_pnl = (exit_price - entry_price) * shares_per_trade
                net_pnl = gross_pnl - total_cost

                trades.append({
                    'net_pnl': net_pnl,
                })

                last_trade_date = dates[i]
                position = 0

    if not trades:
        return {'total_return_pct': 0.0, 'total_trades': 0, 'win_rate_pct': 0.0, 'avg_rr': 0.0, 'params': params}

    trades_df = pd.DataFrame(trades)
    total_pnl = trades_df['net_pnl'].sum()
    total_return = total_pnl / initial_capital

    total_trades = len(trades_df)
    wins = trades_df[trades_df['net_pnl'] > 0]
    losses = trades_df[trades_df['net_pnl'] <= 0]
    win_rate = len(wins) / total_trades

    avg_win = wins['net_pnl'].mean() if not wins.empty else 0
    avg_loss = abs(losses['net_pnl'].mean()) if not losses.empty else 0
    rr = avg_win / avg_loss if avg_loss > 0 else float('inf')

    return {
        'total_return_pct': total_return * 100,
        'total_trades': total_trades,
        'win_rate_pct': win_rate * 100,
        'avg_rr': rr,
        'params': params,
    }

def optimize_ticker(ticker, name):
    raw = download_data(ticker, name)
    if raw.empty:
        return None
    df = prepare_data(raw)

    param_grid = {
        'vol_window': [2, 3],
        'vol_mult': [1.5, 1.8, 2.0],
        'trailing_stop': [0.008, 0.012, 0.015],
        'take_profit': [0.02, 0.03, 0.04, 0.05],
        'stop_loss': [0.007, 0.01],
        'vwap_tolerance': [0.0, 0.001, 0.002],
    }

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))

    # 根據股票價格動態決定優化時的合理回測張數 (100萬資金約買幾張)
    avg_price = df['close'].mean()
    # 概估部位：我們希望每筆交易部位大小約為 50 萬台幣 (做融資當沖約需要25萬保證金，非常適中)
    shares = int(500000 // avg_price)
    if shares < 1000:
        shares = 1000  # 最少買 1 張 (1000股)
    # 捨入到千位數
    shares = (shares // 1000) * 1000
    if shares == 0:
        shares = 1000

    print(f"[{name}] 平均股價約: {avg_price:.1f} 元 | 統一使用 {shares} 股 ({shares//1000}張) 進行優化搜尋...")

    best_return = -999.0
    best_result = None

    for combo in combos:
        params = dict(zip(keys, combo))
        res = run_backtest(df, params, shares_per_trade=shares)
        if res['total_return_pct'] > best_return:
            best_return = res['total_return_pct']
            best_result = res
            best_result['shares'] = shares
            best_result['avg_price'] = avg_price

    return best_result

def main():
    results = []
    for ticker, name in tickers.items():
        print("="*80)
        print(f" 開始優化標的: {name} ({ticker})")
        print("="*80)
        try:
            res = optimize_ticker(ticker, name)
            if res:
                results.append({
                    "Ticker": ticker,
                    "Name": name,
                    "AvgPrice": res['avg_price'],
                    "OptimalShares": res['shares'],
                    "ReturnPct": res['total_return_pct'],
                    "Trades": res['total_trades'],
                    "WinRate": res['win_rate_pct'],
                    "RR": res['avg_rr'],
                    "Params": res['params']
                })
        except Exception as e:
            print(f"標的 {name} 優化過程中出錯: {e}")

    # 輸出總結報表
    print("\n\n" + "="*90)
    print("  === 最終多標的優化回測總結表 (近 28 天 1分K) ===")
    print("="*90)
    print(f"{'Ticker':<12} {'Name':<8} {'AvgPrice':>10} {'OptimalShares':>12} {'ReturnPct':>10} {'Trades':>8} {'WinRate':>8} {'Avg R/R':>8}")
    print("-" * 90)
    for r in results:
        rr_str = f"{r['RR']:.2f}" if not np.isinf(r['RR']) else "inf"
        # 移除可能導致 cp950 報錯的特殊字元與中文對齊干擾，改用英文/拼音或標準格式
        print(f"{r['Ticker']:<12} {r['Name']:<8} {r['AvgPrice']:>10.1f} {r['OptimalShares']:>12d} {r['ReturnPct']:>+9.2f}% {r['Trades']:>8d} {r['WinRate']:>7.1f}% {rr_str:>8}")
    
    print("\n" + "="*90)
    print("  各標的最優參數組合詳細資訊：")
    print("="*90)
    for r in results:
        p = r['Params']
        print(f"Ticker: {r['Ticker']} ({r['Name']}):")
        print(f"   vol_window: {p['vol_window']}MA | vol_mult: {p['vol_mult']}x | vwap_tolerance: {p['vwap_tolerance']*100:.2f}%")
        print(f"   take_profit: {p['take_profit']*100:.1f}% | trailing_stop: {p['trailing_stop']*100:.1f}% | stop_loss: {p['stop_loss']*100:.1f}%")
        print("-" * 50)

if __name__ == "__main__":
    main()
