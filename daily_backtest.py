"""
======================================================================
  Seshat 日K 中長線回測引擎 - Trend Pullback Strategy
  ======================================================================
  策略：趨勢回踩 + MA60 斜率過濾 (Trend Pullback with Slope Filter)

  進場條件 (同時滿足)：
    1. 趨勢確認   : Close > MA60 (長線多頭格局)
    2. 斜率過濾   : MA60 斜率 > 0 (均線向上，過濾橫盤震盪期)
    3. 回踩確認   : Low <= MA20 * 1.02 且 Close > MA20 (拉回接觸均線後守住)
    4. 量能確認   : Volume > 1.5 * Vol_MA20 (當日成交量放大)

  出場條件 (擇一觸發)：
    - 移動停損   : Close < 最高收盤 * (1 - 8%)
    - 固定停損   : Close < Entry * (1 - 7%)
    - 固定停利   : Close >= Entry * (1 + 15%)
    - 趨勢反轉   : MA60 斜率轉負 (可選，預設關閉)

  資金設定：每筆交易固定 1,000,000 TWD (動態換算股數)
  稅費設定：手續費 0.1425% * 2 (買賣各一次), 證交稅 0.3% (非當沖)
  資料來源：本地 SQLite 資料庫 (data_manager.py)
  標的    ：3017/3324/3450/3081/3376/3037
======================================================================
"""
import numpy as np
import pandas as pd
import datetime
import warnings
import data_manager as dm
warnings.filterwarnings('ignore')

# ── 標的設定 ────────────────────────────────────────────────────────
TICKERS = {
    "3017.TW":  "奇鋐",
    "3324.TWO": "雙鴻",
    "3450.TW":  "聯鈞",
    "3081.TWO": "聯亞",
    "3376.TW":  "新日興",
    "3037.TW":  "欣興",
}

# ── 策略固定參數 ─────────────────────────────────────────────────────
MA_SHORT        = 20        # 短期均線
MA_LONG         = 60        # 長期均線（趨勢過濾）
VOL_MA          = 20        # 量能均線
VOL_MULT        = 1.5       # 量能倍數門檻
PULLBACK_MARGIN = 0.02      # 允許回踩超過 MA20 上方 2% 以內都算觸碰
TRAILING_STOP   = 0.08      # 移動停損 8%
FIXED_SL        = 0.07      # 固定停損 7%
FIXED_TP        = 0.15      # 固定停利 15%

# ── MA60 斜率過濾參數 ────────────────────────────────────────────────
SLOPE_WINDOW    = 10        # 用幾天計算斜率（MA60[i] vs MA60[i-N]）
SLOPE_THRESHOLD = 0.0       # 斜率門檻（元/天），> 0 表示向上即可

# ── 費用設定 ─────────────────────────────────────────────────────────
TRADE_AMOUNT    = 1_000_000 # 每筆固定 100 萬
INITIAL_CAPITAL = 1_000_000
FEE_RATE        = 0.0007125 # 手續費（含折扣）買賣各一次
TAX_RATE        = 0.003     # 證交稅 0.3%（非當沖）
SLIPPAGE        = 0.5       # 滑價（元）

# ── 資料讀取（優先使用本地資料庫）──────────────────────────────────
def load_data(ticker: str, name: str, start: str = None, end: str = None) -> pd.DataFrame:
    """
    從本地 SQLite 資料庫讀取日K資料。
    若資料庫無此標的，自動觸發下載（需先執行 data_manager.py 或 update_ticker）。
    """
    latest = dm.get_latest_date(ticker)
    if latest is None:
        print(f"  [{name}] 本地無資料，觸發首次下載...")
        dm.update_ticker(ticker, name, years=10)

    df = dm.get_data(ticker, start=start, end=end)
    if df.empty:
        print(f"  [{name}] 讀取失敗，無資料。")
        return df

    df.sort_values(by='date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  [{name}] 讀取 {len(df)} 根日K  ({df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()})")
    return df

# ── 技術指標計算 ─────────────────────────────────────────────────────
def add_indicators(df):
    df = df.copy()
    df['ma20']     = df['close'].rolling(MA_SHORT).mean()
    df['ma60']     = df['close'].rolling(MA_LONG).mean()
    df['vol_ma20'] = df['volume'].rolling(VOL_MA).mean()
    # MA60 斜率：(MA60[i] - MA60[i-SLOPE_WINDOW]) / SLOPE_WINDOW，單位 元/天
    df['ma60_slope'] = (df['ma60'] - df['ma60'].shift(SLOPE_WINDOW)) / SLOPE_WINDOW
    return df

# ── 核心回測引擎 ─────────────────────────────────────────────────────
def run_backtest(df, trade_amount=TRADE_AMOUNT, initial_capital=INITIAL_CAPITAL):
    df = add_indicators(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    close      = df['close'].values
    high       = df['high'].values
    low        = df['low'].values
    ma20       = df['ma20'].values
    ma60       = df['ma60'].values
    ma60_slope = df['ma60_slope'].values
    volume     = df['volume'].values
    vol_ma20   = df['vol_ma20'].values
    dates      = df['date'].values

    position      = 0
    entry_price   = 0.0
    entry_date    = None
    highest_close = 0.0
    shares        = 0
    trades        = []

    for i in range(1, len(df)):
        c = close[i]
        h = high[i]
        l = low[i]

        if position == 0:
            # ── 進場條件 ──────────────────────────────────────────
            cond_trend    = c > ma60[i]                              # 在長線均線之上
            cond_slope    = (not np.isnan(ma60_slope[i])             # MA60 斜率向上
                             and ma60_slope[i] > SLOPE_THRESHOLD)    #（過濾橫盤震盪）
            cond_pullback = (l <= ma20[i] * (1 + PULLBACK_MARGIN)    # 低點觸碰 MA20 附近
                             and c > ma20[i])                         # 收盤守住 MA20
            cond_vol      = (not np.isnan(vol_ma20[i])
                             and vol_ma20[i] > 0
                             and volume[i] > VOL_MULT * vol_ma20[i]) # 量能放大

            if cond_trend and cond_slope and cond_pullback and cond_vol:
                entry_price   = c + SLIPPAGE
                shares        = int(trade_amount // entry_price)
                if shares == 0:
                    continue
                highest_close = c
                entry_date    = dates[i]
                position      = 1

        else:
            # ── 更新最高收盤 ────────────────────────────────────
            if c > highest_close:
                highest_close = c

            # ── 出場條件 ──────────────────────────────────────────
            hit_trailing = c <= highest_close * (1 - TRAILING_STOP)
            hit_sl       = c <= entry_price  * (1 - FIXED_SL)
            hit_tp       = c >= entry_price  * (1 + FIXED_TP)

            if hit_trailing or hit_sl or hit_tp:
                exit_price = c - SLIPPAGE

                entry_val  = entry_price * shares
                exit_val   = exit_price  * shares
                entry_fee  = entry_val   * FEE_RATE
                exit_fee   = exit_val    * FEE_RATE
                exit_tax   = exit_val    * TAX_RATE
                total_cost = entry_fee + exit_fee + exit_tax

                gross_pnl = (exit_price - entry_price) * shares
                net_pnl   = gross_pnl - total_cost

                # 持倉天數
                entry_dt = pd.Timestamp(entry_date)
                exit_dt  = pd.Timestamp(dates[i])
                hold_days = (exit_dt - entry_dt).days

                exit_reason = ("TP" if hit_tp
                               else "TrailingStop" if hit_trailing
                               else "SL")

                trades.append({
                    'entry_date':  entry_date,
                    'exit_date':   dates[i],
                    'hold_days':   hold_days,
                    'entry_price': entry_price,
                    'exit_price':  exit_price,
                    'shares':      shares,
                    'gross_pnl':   gross_pnl,
                    'cost':        total_cost,
                    'net_pnl':     net_pnl,
                    'return_pct':  net_pnl / entry_val * 100,
                    'reason':      exit_reason,
                })
                position = 0

    return pd.DataFrame(trades)

# ── 績效計算與顯示 ────────────────────────────────────────────────────
def calc_metrics(trades_df, initial_capital=INITIAL_CAPITAL):
    if trades_df.empty:
        return {
            'total_return_pct': 0.0, 'total_trades': 0,
            'win_rate_pct': 0.0, 'avg_rr': 0.0,
            'avg_hold_days': 0.0, 'max_drawdown_pct': 0.0,
        }

    total_pnl = trades_df['net_pnl'].sum()
    total_return = total_pnl / initial_capital * 100

    wins   = trades_df[trades_df['net_pnl'] > 0]
    losses = trades_df[trades_df['net_pnl'] <= 0]

    win_rate  = len(wins) / len(trades_df) * 100
    avg_win   = wins['net_pnl'].mean()   if not wins.empty   else 0
    avg_loss  = abs(losses['net_pnl'].mean()) if not losses.empty else 0
    avg_rr    = avg_win / avg_loss if avg_loss > 0 else float('inf')

    avg_hold  = trades_df['hold_days'].mean()

    # 最大回撤（累計淨值曲線）
    equity = initial_capital + trades_df['net_pnl'].cumsum()
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max * 100
    max_dd   = drawdown.min()

    return {
        'total_return_pct': total_return,
        'total_trades':     len(trades_df),
        'win_rate_pct':     win_rate,
        'avg_rr':           avg_rr,
        'avg_hold_days':    avg_hold,
        'max_drawdown_pct': max_dd,
    }

# ── 主程式 ─────────────────────────────────────────────────────────────
def main(start: str = None, end: str = None):
    print("=" * 90)
    print("  Seshat 日K 中長線回測 - Trend Pullback + MA60 斜率過濾")
    print(f"  策略: MA{MA_SHORT}/MA{MA_LONG} 趨勢回踩 + 斜率過濾(窗口={SLOPE_WINDOW}天) + {VOL_MULT}x 量能確認")
    print(f"  停利/停損: TP={FIXED_TP*100:.0f}% / SL={FIXED_SL*100:.0f}% / Trailing={TRAILING_STOP*100:.0f}%")
    print(f"  每筆交易金額: {TRADE_AMOUNT:,} TWD  |  稅費: 手續費x2 {FEE_RATE*100:.4f}% + 證交稅 {TAX_RATE*100:.1f}%")
    if start or end:
        print(f"  資料範圍: {start or '最早'} ~ {end or '最新'}")
    print("=" * 90)

    results = []
    all_trades = {}

    for ticker, name in TICKERS.items():
        df = load_data(ticker, name, start=start, end=end)
        if df.empty:
            continue

        trades_df = run_backtest(df)
        m = calc_metrics(trades_df)
        results.append({
            'Ticker':      ticker,
            'Name':        name,
            'ReturnPct':   m['total_return_pct'],
            'Trades':      m['total_trades'],
            'WinRate':     m['win_rate_pct'],
            'RR':          m['avg_rr'],
            'AvgHoldDays': m['avg_hold_days'],
            'MaxDD':       m['max_drawdown_pct'],
        })
        all_trades[ticker] = trades_df

    # ── 總結報表 ─────────────────────────────────────────────────────
    print("\n\n" + "=" * 100)
    print(f"  === 日K Trend Pullback 回測總結 (近3年, 每筆 {TRADE_AMOUNT//10000}萬 TWD) ===")
    print("=" * 100)
    header = (f"{'Ticker':<12} {'Name':<8} {'Return%':>9} {'Trades':>7} "
              f"{'WinRate':>8} {'Avg R/R':>8} {'AvgHold':>9} {'MaxDD':>9}")
    print(header)
    print("-" * 100)
    for r in results:
        rr_str = f"{r['RR']:.2f}" if not np.isinf(r['RR']) else "  inf"
        hold   = f"{r['AvgHoldDays']:.1f}d" if r['Trades'] > 0 else "   -"
        print(
            f"{r['Ticker']:<12} {r['Name']:<8} {r['ReturnPct']:>+8.2f}% "
            f"{r['Trades']:>7d} {r['WinRate']:>7.1f}% {rr_str:>8} "
            f"{hold:>9} {r['MaxDD']:>+8.2f}%"
        )
    print("=" * 100)

    # ── 各標的詳細交易紀錄 ───────────────────────────────────────────
    print("\n\n--- 各標的詳細交易紀錄 ---")
    for ticker, name in TICKERS.items():
        if ticker not in all_trades or all_trades[ticker].empty:
            print(f"\n{name} ({ticker}): 無交易紀錄")
            continue
        tdf = all_trades[ticker]
        print(f"\n{name} ({ticker}) - {len(tdf)} 筆交易:")
        print(f"  {'進場日':<12} {'出場日':<12} {'持倉天':>6} {'進場價':>8} {'出場價':>8} "
              f"{'股數':>6} {'淨損益':>10} {'報酬%':>8} {'原因':<12}")
        print("  " + "-" * 84)
        for _, row in tdf.iterrows():
            ed = str(row['entry_date'])[:10]
            xd = str(row['exit_date'])[:10]
            print(f"  {ed:<12} {xd:<12} {int(row['hold_days']):>6} "
                  f"{row['entry_price']:>8.1f} {row['exit_price']:>8.1f} "
                  f"{int(row['shares']):>6} {row['net_pnl']:>+10,.0f} "
                  f"{row['return_pct']:>+7.2f}% {row['reason']:<12}")

if __name__ == "__main__":
    main()
