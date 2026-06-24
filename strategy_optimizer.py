"""
========================================================
  緯創 (3231.TW) 量能回踩策略 — 暴力參數優化器
  目標：總報酬率 > 10%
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
    print("正在下載緯創 (3231.TW) 1分K 資料 (近 7 天)...")
    raw = yf.download("3231.TW", period="7d", interval="1m")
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
    print(f"共下載 {len(raw)} 筆資料。\n")
    return raw


def prepare_data(raw):
    """預先計算好所有技術指標，避免重複計算。"""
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

    # 各種窗口的成交量 MA
    for w in [3, 5, 8, 10]:
        df[f'vol_ma_{w}'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(window=w).mean())

    # EMA 快慢線 (用於趨勢確認)
    df['ema5'] = df['close'].ewm(span=5, adjust=False).mean()
    df['ema10'] = df['close'].ewm(span=10, adjust=False).mean()

    # RSI-7 (短期動能)
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(7).mean()
    avg_loss = loss.rolling(7).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df['rsi7'] = 100 - (100 / (1 + rs))

    return df


def run_backtest(df, params, initial_capital=1000000, shares_per_trade=5000,
                 slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
    """
    核心回測函式。支援：
    - vol_window: 成交量 MA 窗口 (3/5/8/10)
    - vol_mult: 成交量倍數門檻
    - trailing_stop: 追蹤停利百分比
    - take_profit: 固定停利百分比
    - stop_loss: 固定停損百分比
    - allow_reentry: 是否允許同日多次進場
    - use_ema_filter: 是否加入 EMA5 > EMA10 趨勢濾網
    - use_rsi_filter: 是否要求 RSI7 > 40 (避免弱勢進場)
    - entry_cutoff_hour/min: 最晚進場時間
    """
    vol_window = params.get('vol_window', 5)
    vol_mult = params.get('vol_mult', 1.5)
    trailing_stop = params.get('trailing_stop', 0.005)
    take_profit = params.get('take_profit', 0.015)
    stop_loss = params.get('stop_loss', 0.01)
    allow_reentry = params.get('allow_reentry', True)
    use_ema_filter = params.get('use_ema_filter', False)
    use_rsi_filter = params.get('use_rsi_filter', False)
    entry_cutoff_h = params.get('entry_cutoff_hour', 13)
    entry_cutoff_m = params.get('entry_cutoff_min', 15)

    vol_ma_col = f'vol_ma_{vol_window}'
    close = df['close'].values
    high = df['high'].values
    low = df['low'].values
    vwap = df['vwap'].values
    volume = df['volume'].values
    vol_ma = df[vol_ma_col].values
    times = df['time'].values
    dates = df['date'].values
    ema5 = df['ema5'].values
    ema10 = df['ema10'].values
    rsi7 = df['rsi7'].values

    entry_cutoff = datetime.time(entry_cutoff_h, entry_cutoff_m)
    exit_time = datetime.time(13, 25)

    # State machine
    position = 0
    entry_price = 0.0
    highest_since = 0.0
    trades = []
    entry_idx = 0
    last_trade_date = None

    for i in range(1, len(df)):
        if position == 0:
            # 進場條件
            if times[i] >= entry_cutoff:
                continue
            if not allow_reentry and dates[i] == last_trade_date:
                continue

            # 核心條件：價在 VWAP 上方 + 低點觸 VWAP + 量增
            if (close[i] > vwap[i] and
                low[i] <= vwap[i] and
                not np.isnan(vol_ma[i]) and vol_ma[i] > 0 and
                volume[i] > vol_mult * vol_ma[i]):

                # 可選濾網
                if use_ema_filter and ema5[i] <= ema10[i]:
                    continue
                if use_rsi_filter and (np.isnan(rsi7[i]) or rsi7[i] <= 40):
                    continue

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
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'net_pnl': net_pnl,
                    'duration_min': (df.index[i] - df.index[entry_idx]).total_seconds() / 60.0
                })

                last_trade_date = dates[i]
                position = 0

    # 計算績效
    if not trades:
        return {
            'total_return_pct': 0.0,
            'total_trades': 0,
            'win_rate_pct': 0.0,
            'avg_rr': 0.0,
            'max_consecutive_losses': 0,
            'avg_duration_min': 0.0,
            'final_equity': initial_capital,
            'params': params,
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

    # 最大連損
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
    p = m.get('params', {})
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
    if p:
        print(f"--- 參數 ---")
        for k, v in p.items():
            print(f"  {k}: {v}")
    print("=" * 50)


def main():
    raw = download_data()
    if raw.empty:
        print("[X] 資料下載失敗。")
        return

    df = prepare_data(raw)
    print(f"資料準備完成，共 {len(df)} 筆。")

    # ============================================================
    #  Phase 1: 暴力參數網格搜索
    # ============================================================
    print("\n" + "=" * 70)
    print("  Phase 1: 暴力參數網格搜索 (Grid Search)")
    print("=" * 70)

    param_grid = {
        'vol_window': [3, 5, 8],
        'vol_mult': [1.0, 1.2, 1.5, 1.8],
        'trailing_stop': [0.003, 0.004, 0.005, 0.006, 0.008],
        'take_profit': [0.008, 0.01, 0.012, 0.015, 0.02, 0.025],
        'stop_loss': [0.005, 0.007, 0.01, 0.012],
        'allow_reentry': [True, False],
    }

    keys = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    total_combos = len(combos)
    print(f"共 {total_combos} 種參數組合，開始搜索...\n")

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
            print(f"  已測試 {idx+1}/{total_combos} 組... 目前最佳: {best_return:+.2f}%")

    print(f"\n搜索完成！共測試 {total_combos} 組參數。")
    print_report(best_result, "Phase 1 最佳參數組合")

    # ============================================================
    #  Phase 2: 在最佳參數上疊加濾網
    # ============================================================
    print("\n" + "=" * 70)
    print("  Phase 2: 疊加趨勢/動能濾網測試")
    print("=" * 70)

    base_params = best_result['params'].copy()

    # 測試 EMA 濾網
    p_ema = base_params.copy()
    p_ema['use_ema_filter'] = True
    r_ema = run_backtest(df, p_ema)
    print_report(r_ema, "最佳參數 + EMA5>EMA10 濾網")

    # 測試 RSI 濾網
    p_rsi = base_params.copy()
    p_rsi['use_rsi_filter'] = True
    r_rsi = run_backtest(df, p_rsi)
    print_report(r_rsi, "最佳參數 + RSI7>40 濾網")

    # 測試 雙重濾網
    p_both = base_params.copy()
    p_both['use_ema_filter'] = True
    p_both['use_rsi_filter'] = True
    r_both = run_backtest(df, p_both)
    print_report(r_both, "最佳參數 + EMA + RSI 雙濾網")

    # ============================================================
    #  Phase 3: 不同進場截止時間測試
    # ============================================================
    print("\n" + "=" * 70)
    print("  Phase 3: 進場截止時間敏感度分析")
    print("=" * 70)

    cutoff_times = [
        (10, 30), (11, 0), (11, 30), (12, 0), (12, 30), (13, 0), (13, 15)
    ]

    for h, m in cutoff_times:
        p_time = base_params.copy()
        p_time['entry_cutoff_hour'] = h
        p_time['entry_cutoff_min'] = m
        r_time = run_backtest(df, p_time)
        label = f"截止時間 {h:02d}:{m:02d}"
        rr_s = f"{r_time['avg_rr']:.2f}" if not np.isinf(r_time['avg_rr']) else "inf"
        print(f"  {label} | 報酬: {r_time['total_return_pct']:+6.2f}% | "
              f"勝率: {r_time['win_rate_pct']:5.1f}% | 賺賠比: {rr_s:>5} | "
              f"交易: {r_time['total_trades']:>3} | 連損: {r_time['max_consecutive_losses']}")

    # ============================================================
    #  Phase 4: 綜合最終冠軍
    # ============================================================
    print("\n" + "=" * 70)
    print("  Phase 4: 最終冠軍")
    print("=" * 70)

    # 收集所有 Phase 2 結果，與 Phase 1 最佳一起比較
    candidates = [
        ('Phase1 最佳', best_result),
        ('+ EMA 濾網', r_ema),
        ('+ RSI 濾網', r_rsi),
        ('+ 雙重濾網', r_both),
    ]

    # 加入截止時間的最佳結果
    best_cutoff = None
    best_cutoff_return = -999
    for h, m in cutoff_times:
        p_time = base_params.copy()
        p_time['entry_cutoff_hour'] = h
        p_time['entry_cutoff_min'] = m
        r_time = run_backtest(df, p_time)
        if r_time['total_return_pct'] > best_cutoff_return:
            best_cutoff_return = r_time['total_return_pct']
            best_cutoff = r_time
            best_cutoff_label = f"截止{h:02d}:{m:02d}"

    if best_cutoff:
        candidates.append((best_cutoff_label, best_cutoff))

    # 找出總冠軍
    champion = max(candidates, key=lambda x: x[1]['total_return_pct'])
    print_report(champion[1], f"[CHAMPION] {champion[0]}")

    # Top 10 排行榜
    print("\n--- Top 10 參數組合 (依總報酬率排序) ---")
    sorted_results = sorted(all_results, key=lambda x: x['total_return_pct'], reverse=True)
    print(f"{'#':>3} {'報酬率':>8} {'勝率':>7} {'賺賠比':>7} {'交易':>5} {'連損':>5} | {'量窗':>4} {'量倍':>5} {'追停':>6} {'停利':>6} {'停損':>6} {'重入':>4}")
    print("-" * 95)
    for i, r in enumerate(sorted_results[:10]):
        p = r['params']
        rr_s = f"{r['avg_rr']:.2f}" if not np.isinf(r['avg_rr']) else "inf"
        print(f"{i+1:>3} {r['total_return_pct']:>+7.2f}% {r['win_rate_pct']:>6.1f}% {rr_s:>7} "
              f"{r['total_trades']:>5} {r['max_consecutive_losses']:>5} | "
              f"{p['vol_window']:>4} {p['vol_mult']:>5.1f} {p['trailing_stop']:>6.3f} "
              f"{p['take_profit']:>6.3f} {p['stop_loss']:>6.3f} "
              f"{'Y' if p['allow_reentry'] else 'N':>4}")

    return champion


if __name__ == "__main__":
    result = main()
