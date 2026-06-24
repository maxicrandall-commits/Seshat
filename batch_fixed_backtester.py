"""
======================================================================
  Seshat 批次多標的回測引擎 (使用固定 Golden 策略參數)
  策略參數固定為:
    vol_window = 6MA (5m K 對應 1m 3MA 的 30 分鐘均量精神)
    vol_mult = 2.0x
    vwap_tolerance = 0.0 (精確觸碰)
    trailing_stop = 1.5%
    take_profit = 4.0%
    stop_loss = 0.7%
  
  時間設定: 進場截止 13:00，強制出場 13:20 (5m K 適用)
  數據距: 近 60 天 5分K
  資金: 每筆 1,000,000 TWD 固定交易金額 (動態股數)
======================================================================
"""
import numpy as np
import pandas as pd
import datetime
import warnings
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
    print(f"正在下載 {name} ({ticker}) 5分K 資料 (近 60 天)...")
    today = datetime.datetime.today()
    start_date = (today - datetime.timedelta(days=59)).strftime('%Y-%m-%d')
    end_date = today.strftime('%Y-%m-%d')
    try:
        df = yf.download(ticker, start=start_date, end=end_date, interval="5m", progress=False)
    except Exception as e:
        print(f"  [X] {name} ({ticker}) 下載失敗: {e}")
        return pd.DataFrame()
    
    if df is None or df.empty:
        print(f"  [X] {name} ({ticker}) 下載失敗，無資料。")
        return pd.DataFrame()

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
    print(f"  {name} 下載完成，共 {len(df)} 筆資料 ({start_date} ~ {end_date})。")
    return df

def run_fixed_backtest(df, initial_capital=1000000, trade_amount=500000,
                       slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
    # 預處理技術指標 (固定使用 3MA)
    df = df.copy()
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

    # 固定量能 6MA (5m K 使用)
    df['vol_ma_6'] = df.groupby('date')['volume'].transform(lambda x: x.rolling(window=6).mean())

    # 固定參數
    vol_mult = 2.0
    vwap_tolerance = 0.0
    trailing_stop = 0.015
    take_profit = 0.040
    stop_loss = 0.007

    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    vwap = df['vwap'].values
    volume = df['volume'].values
    vol_ma = df['vol_ma_6'].values
    times = df['time'].values
    dates = df['date'].values

    # 5m K：進場截止 13:00，強制出場 13:20
    entry_cutoff = datetime.time(13, 0)
    exit_time = datetime.time(13, 20)

    position = 0
    entry_price = 0.0
    highest_since = 0.0
    trades = []
    entry_idx = 0

    for i in range(1, len(df)):
        if position == 0:
            if times[i] >= entry_cutoff:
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

                # 動態計算股數：根據進場價格計算 50 萬台幣可以買多少股
                shares = int(trade_amount // entry_price)
                if shares == 0:
                    shares = 1

                entry_val = entry_price * shares
                exit_val = exit_price * shares
                entry_fee = entry_val * fee_rate
                exit_fee = exit_val * fee_rate
                exit_tax = exit_val * tax_rate
                total_cost = entry_fee + exit_fee + exit_tax

                gross_pnl = (exit_price - entry_price) * shares
                net_pnl = gross_pnl - total_cost

                trades.append({
                    'net_pnl': net_pnl,
                })

                position = 0

    if not trades:
        return {'total_return_pct': 0.0, 'total_trades': 0, 'win_rate_pct': 0.0, 'avg_rr': 0.0}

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
        'avg_rr': rr
    }

def main():
    results = []
    # 統一用固定交易金額進行回測：改為 100 萬
    trade_amount = 1000000
    
    print("="*80)
    print(f" 執行固定策略回測中 (統一每筆交易金額: {trade_amount/10000:.0f} 萬 TWD)")
    print(" 策略參數: vol_window=6MA(5m), vol_mult=2.0, trailing=1.5%, TP=4.0%, SL=0.7%")
    print(" 時間設定: 進場截止 13:00 / 強制出場 13:20 (5分K適用)")
    print("="*80)
    
    for ticker, name in tickers.items():
        raw = download_data(ticker, name)
        if raw.empty:
            continue
        res = run_fixed_backtest(raw, trade_amount=trade_amount)
        results.append({
            "Ticker": ticker,
            "Name": name,
            "ReturnPct": res['total_return_pct'],
            "Trades": res['total_trades'],
            "WinRate": res['win_rate_pct'],
            "RR": res['avg_rr']
        })

    # 輸出總結報表
    print("\n\n" + "="*90)
    print(f"  === 批次固定策略回測總結表 (近 60 天 5分K, 每筆 {trade_amount/10000:.0f}萬) ===")
    print("="*90)
    print(f"{'Ticker':<12} {'Name':<8} {'Trade Amount':>12} {'ReturnPct':>10} {'Trades':>8} {'WinRate':>8} {'Avg R/R':>8}")
    print("-" * 90)
    for r in results:
        rr_str = f"{r['RR']:.2f}" if not np.isinf(r['RR']) else "inf"
        print(f"{r['Ticker']:<12} {r['Name']:<8} {trade_amount:>12d} {r['ReturnPct']:>+9.2f}% {r['Trades']:>8d} {r['WinRate']:>7.1f}% {rr_str:>8}")
    print("="*90)

if __name__ == "__main__":
    main()
