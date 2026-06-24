"""
========================================================
  緯創 量能回踩策略 — 第二輪深度優化器
  Phase 1 最佳: +7.42%, 目標: >10%
  
  新增優化方向：
  1. 更寬的停利空間 (最高 5%)
  2. VWAP 接近度容忍 (不需精確觸碰)
  3. 動態部位加碼
  4. 更激進的量能窗口
========================================================
"""
import numpy as np
import pandas as pd
import datetime
import warnings
import itertools
warnings.filterwarnings('ignore')


def download_data():
    import yfinance as yf
    import datetime
    print("正在下載奇鋐 (3017.TW) 1分K 資料 (分段下載近 28 天)...")
    
    # yfinance 限制 1m 資料單次最多下載 7 或 8 天
    # 我們分 4 段，每段 7 天下載，然後合併
    today = datetime.datetime.today()
    dfs = []
    for i in range(4):
        start_date = today - datetime.timedelta(days=(i+1)*7)
        end_date = today - datetime.timedelta(days=i*7)
        start_str = start_date.strftime('%Y-%m-%d')
        end_str = end_date.strftime('%Y-%m-%d')
        print(f"  下載區間: {start_str} 至 {end_str}...")
        try:
            chunk = yf.download("3017.TW", start=start_str, end=end_str, interval="1m", progress=False)
            if not chunk.empty:
                dfs.append(chunk)
        except Exception as e:
            print(f"  下載區間 {start_str} 至 {end_str} 失敗: {e}")
            
    if not dfs:
        print("沒有成功下載到任何資料。")
        return pd.DataFrame()
        
    raw = pd.concat(dfs)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.droplevel(1)
    raw.reset_index(inplace=True)
    raw.rename(columns=lambda x: str(x).lower(), inplace=True)
    if 'datetime' not in raw.columns:
        for col in raw.columns:
            if 'date' in col or 'time' in col:
                raw.rename(columns={col: 'datetime'}, inplace=True)
                break
    if hasattr(raw['datetime'].dt, 'tz') and raw['datetime'].dt.tz is not None:
        try:
            raw['datetime'] = raw['datetime'].dt.tz_convert('Asia/Taipei').dt.tz_localize(None)
        except Exception:
            raw['datetime'] = raw['datetime'].dt.tz_localize(None)
    raw.dropna(inplace=True)
    raw.drop_duplicates(subset=['datetime'], inplace=True)
    raw.sort_values(by='datetime', inplace=True)
    print(f"共下載合併 {len(raw)} 筆資料。\n")
    return raw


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

    for w in [2, 3, 5]:
        df[f'vol_ma_{w}'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(window=w).mean())

    # EMA
    df['ema5'] = df['close'].ewm(span=5, adjust=False).mean()
    df['ema10'] = df['close'].ewm(span=10, adjust=False).mean()

    return df


def run_backtest(df, params, initial_capital=1000000, shares_per_trade=5000,
                 slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
    vol_window = params.get('vol_window', 3)
    vol_mult = params.get('vol_mult', 1.8)
    trailing_stop = params.get('trailing_stop', 0.008)
    take_profit = params.get('take_profit', 0.02)
    stop_loss = params.get('stop_loss', 0.007)
    allow_reentry = params.get('allow_reentry', True)
    vwap_tolerance = params.get('vwap_tolerance', 0.0)  # VWAP 接近容忍度
    shares = params.get('shares', shares_per_trade)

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

            # 核心條件 (含 VWAP 容忍度)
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

                entry_val = entry_price * shares
                exit_val = exit_price * shares
                entry_fee = entry_val * fee_rate
                exit_fee = exit_val * fee_rate
                exit_tax = exit_val * tax_rate
                total_cost = entry_fee + exit_fee + exit_tax

                gross_pnl = (exit_price - entry_price) * shares
                net_pnl = gross_pnl - total_cost

                trades.append({
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'net_pnl': net_pnl,
                    'duration_min': (df.index[i] - df.index[entry_idx]).total_seconds() / 60.0
                })

                last_trade_date = dates[i]
                position = 0

    if not trades:
        return {
            'total_return_pct': 0.0, 'total_trades': 0, 'win_rate_pct': 0.0,
            'avg_rr': 0.0, 'max_consecutive_losses': 0, 'avg_duration_min': 0.0,
            'final_equity': initial_capital, 'params': params,
        }

    trades_df = pd.DataFrame(trades)
    total_pnl = trades_df['net_pnl'].sum()
    final_equity = initial_capital + total_pnl
    total_return = total_pnl / initial_capital

    total_trades = len(trades_df)
    wins = trades_df[trades_df['net_pnl'] > 0]
    losses = trades_df[trades_df['net_pnl'] <= 0]
    win_rate = len(wins) / total_trades

    avg_win = wins['net_pnl'].mean() if not wins.empty else 0
    avg_loss = abs(losses['net_pnl'].mean()) if not losses.empty else 0
    rr = avg_win / avg_loss if avg_loss > 0 else float('inf')

    is_loss = (trades_df['net_pnl'] <= 0).astype(int).values
    max_consec = cur = 0
    for v in is_loss:
        if v:
            cur += 1
            max_consec = max(max_consec, cur)
        else:
            cur = 0

    return {
        'total_return_pct': total_return * 100,
        'total_trades': total_trades,
        'win_rate_pct': win_rate * 100,
        'avg_rr': rr,
        'max_consecutive_losses': max_consec,
        'avg_duration_min': trades_df['duration_min'].mean(),
        'final_equity': final_equity,
        'params': params,
    }


def print_report(m, label=""):
    print(f"\n========== {label} ==========")
    print(f"初始資金 (Initial Capital): $1,000,000.00")
    print(f"最終淨值 (Final Equity): ${m['final_equity']:,.2f}")
    print(f"總報酬率 (Total Return): {m['total_return_pct']:+.2f}%")
    print(f"總交易次數 (Total Trades): {m['total_trades']}")
    print(f"勝率 (Win Rate): {m['win_rate_pct']:.2f}%")
    rr_str = f"{m['avg_rr']:.2f}" if not np.isinf(m['avg_rr']) else "inf"
    print(f"平均每筆賺賠比 (Avg R/R): {rr_str}")
    print(f"平均持倉時間 (Avg Duration): {m['avg_duration_min']:.1f} 分鐘")
    print(f"最大連續虧損次數 (Max Consecutive Losses): {m['max_consecutive_losses']}")
    if m.get('params'):
        print(f"--- 參數 ---")
        for k, v in m['params'].items():
            print(f"  {k}: {v}")
    print("=" * 50)


def main():
    raw = download_data()
    if raw.empty:
        return

    df = prepare_data(raw)
    print(f"資料準備完成，共 {len(df)} 筆。\n")

    # ============================================================
    #  Round 2: 擴大搜索範圍 + VWAP 容忍度 + 部位大小
    # ============================================================
    print("=" * 70)
    print("  Round 2: 深度搜索 (VWAP 容忍度 + 更寬停利 + 部位加碼)")
    print("=" * 70)

    param_grid = {
        'vol_window': [2, 3],
        'vol_mult': [1.2, 1.5, 1.8, 2.0],
        'trailing_stop': [0.006, 0.008, 0.01, 0.012, 0.015],
        'take_profit': [0.015, 0.02, 0.025, 0.03, 0.04, 0.05],
        'stop_loss': [0.005, 0.007, 0.01],
        'vwap_tolerance': [0.0, 0.001, 0.002, 0.003],
        'allow_reentry': [True],
    }

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    total = len(combos)
    print(f"共 {total} 種參數組合，開始搜索...\n")

    all_results = []
    best_return = -999
    best_result = None

    for idx, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        result = run_backtest(df, params)
        all_results.append(result)

        if result['total_return_pct'] > best_return:
            best_return = result['total_return_pct']
            best_result = result

        if (idx + 1) % 500 == 0:
            print(f"  已測試 {idx+1}/{total} 組... 目前最佳: {best_return:+.2f}%")

    print(f"\nRound 2 搜索完成！共測試 {total} 組。")
    print_report(best_result, "Round 2 最佳")

    # ============================================================
    #  Round 3: 在 Round 2 最佳參數上測試加碼部位
    # ============================================================
    print("\n" + "=" * 70)
    print("  Round 3: 部位加碼測試 (在最佳參數上)")
    print("=" * 70)

    base_params = best_result['params'].copy()
    share_sizes = [3000, 5000, 8000, 10000, 15000, 20000]

    for s in share_sizes:
        p = base_params.copy()
        p['shares'] = s
        r = run_backtest(df, p, shares_per_trade=s)
        rr_s = f"{r['avg_rr']:.2f}" if not np.isinf(r['avg_rr']) else "inf"
        print(f"  部位 {s:>6} 股 | 報酬: {r['total_return_pct']:>+7.2f}% | "
              f"淨值: ${r['final_equity']:>13,.2f} | "
              f"勝率: {r['win_rate_pct']:>5.1f}% | 連損: {r['max_consecutive_losses']}")

    # ============================================================
    #  Top 10 排行榜
    # ============================================================
    print("\n" + "=" * 70)
    print("  Top 10 參數組合 (依總報酬率排序)")
    print("=" * 70)

    sorted_results = sorted(all_results, key=lambda x: x['total_return_pct'], reverse=True)
    print(f"{'#':>3} {'報酬率':>8} {'勝率':>7} {'賺賠比':>7} {'交易':>5} {'連損':>5} | "
          f"{'量窗':>4} {'量倍':>5} {'追停':>6} {'停利':>6} {'停損':>6} {'VWAP容忍':>8}")
    print("-" * 100)
    for i, r in enumerate(sorted_results[:10]):
        p = r['params']
        rr_s = f"{r['avg_rr']:.2f}" if not np.isinf(r['avg_rr']) else "inf"
        print(f"{i+1:>3} {r['total_return_pct']:>+7.2f}% {r['win_rate_pct']:>6.1f}% {rr_s:>7} "
              f"{r['total_trades']:>5} {r['max_consecutive_losses']:>5} | "
              f"{p['vol_window']:>4} {p['vol_mult']:>5.1f} {p['trailing_stop']:>6.3f} "
              f"{p['take_profit']:>6.3f} {p['stop_loss']:>6.3f} {p['vwap_tolerance']:>8.3f}")

    # ============================================================
    #  最終冠軍報告
    # ============================================================
    print("\n" + "=" * 70)
    print("  [FINAL CHAMPION]")
    print("=" * 70)
    print_report(best_result, "最終冠軍")

    # 用最佳參數 + 最佳部位大小產出終極報告
    best_share = 10000
    p_final = best_result['params'].copy()
    p_final['shares'] = best_share
    r_final = run_backtest(df, p_final, shares_per_trade=best_share)
    print_report(r_final, f"最終冠軍 (加碼至 {best_share} 股)")

    return best_result, r_final


if __name__ == "__main__":
    result = main()
