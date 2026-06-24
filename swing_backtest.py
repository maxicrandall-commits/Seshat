"""
======================================================================
  Seshat 波段回測引擎 - N-Day Breakout Swing Strategy
  ======================================================================
  策略：N日突破波段 (Short-Term Momentum Breakout)

  核心邏輯：
    在量能放大的情況下，股價突破近 20 日最高點視為起漲訊號。
    進場後以快速停損保護資金，以移動停損鎖住波段獲利。

  進場條件 (同時滿足)：
    1. 突破確認   : Close > MAX(High, 近 20 日)    - 突破壓力
    2. 量能確認   : Volume > 1.5x Vol_MA20         - 量能爆發
    3. RSI 過濾   : RSI(14) < 75                   - 非過度超買區
    4. 趨勢向上   : Close > MA60                   - 大趨勢配合

  出場條件 (擇一觸發)：
    - 固定停損   : Close <= Entry * (1 - 5%)       - 快速停損
    - 移動停損   : Close <= 最高收盤 * (1 - 6%)    - 保護獲利
    - 固定停利   : Close >= Entry * (1 + 12%)      - 波段目標
    - 強制出場   : 持倉達 15 個交易日後強制出場     - 避免套牢

  資金設定：每筆交易固定 1,000,000 TWD (動態換算股數)
  稅費設定：手續費 0.1425% * 2 (買賣各一次), 證交稅 0.3% (非當沖)
  資料來源：本地 SQLite 資料庫 (data_manager.py)
  標的    ：3017/3324/3450/3081/3376/3037
======================================================================
"""
import numpy as np
import pandas as pd
import warnings
import data_manager as dm
warnings.filterwarnings('ignore')

# ── 標的設定 ──────────────────────────────────────────────────────────
TICKERS = {
    "3017.TW":  "奇鋐",
    "3324.TWO": "雙鴻",
    "3450.TW":  "聯鈞",
    "3081.TWO": "聯亞",
    "3376.TW":  "新日興",
    "3037.TW":  "欣興",
}

# ── 策略參數 ───────────────────────────────────────────────────────────
BREAKOUT_WINDOW = 20    # 突破近幾日最高點
VOL_MA_WINDOW   = 20    # 量能均線窗口
VOL_MULT        = 1.5   # 量能倍數門檻
RSI_WINDOW      = 14    # RSI 計算窗口
RSI_MAX         = 75    # RSI 上限（避免追高）
MA_TREND        = 60    # 大趨勢均線

# ── 出場參數 ───────────────────────────────────────────────────────────
FIXED_SL        = 0.05  # 固定停損 5%
TRAILING_STOP   = 0.06  # 移動停損 6%（從最高收盤回落）
FIXED_TP        = 0.12  # 固定停利 12%
MAX_HOLD_DAYS   = 15    # 最長持倉交易日數

# ── 費用設定 ───────────────────────────────────────────────────────────
TRADE_AMOUNT    = 1_000_000
INITIAL_CAPITAL = 1_000_000
FEE_RATE        = 0.0007125
TAX_RATE        = 0.003
SLIPPAGE        = 0.5

# ── 資料讀取 ──────────────────────────────────────────────────────────
def load_data(ticker: str, name: str, start: str = None, end: str = None) -> pd.DataFrame:
    latest = dm.get_latest_date(ticker)
    if latest is None:
        print(f"  [{name}] 本地無資料，觸發首次下載...")
        dm.update_ticker(ticker, name, years=10)
    df = dm.get_data(ticker, start=start, end=end)
    if df.empty:
        print(f"  [{name}] 無資料。")
        return df
    df.sort_values(by='date', inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"  [{name}] 讀取 {len(df)} 根日K  ({df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()})")
    return df

# ── RSI 計算 ──────────────────────────────────────────────────────────
def calc_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

# ── 技術指標計算 ──────────────────────────────────────────────────────
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 突破參考：前 N 日最高（不含當日，用 shift 避免 lookahead）
    df['prev_high_max'] = df['high'].shift(1).rolling(BREAKOUT_WINDOW).max()
    # 量能均線
    df['vol_ma']        = df['volume'].rolling(VOL_MA_WINDOW).mean()
    # RSI
    df['rsi']           = calc_rsi(df['close'], RSI_WINDOW)
    # 大趨勢均線
    df['ma60']          = df['close'].rolling(MA_TREND).mean()
    return df

# ── 核心回測引擎 ──────────────────────────────────────────────────────
def run_backtest(df: pd.DataFrame,
                 trade_amount: float = TRADE_AMOUNT,
                 initial_capital: float = INITIAL_CAPITAL) -> pd.DataFrame:
    df = add_indicators(df)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    close        = df['close'].values
    high         = df['high'].values
    prev_hmax    = df['prev_high_max'].values
    volume       = df['volume'].values
    vol_ma       = df['vol_ma'].values
    rsi          = df['rsi'].values
    ma60         = df['ma60'].values
    dates        = df['date'].values

    position      = 0
    entry_price   = 0.0
    entry_date    = None
    hold_bars     = 0
    highest_close = 0.0
    shares        = 0
    trades        = []

    for i in range(1, len(df)):
        c = close[i]
        h = high[i]

        if position == 0:
            # ── 進場條件 ─────────────────────────────────────────────
            cond_breakout = c > prev_hmax[i]                              # 突破近 N 日最高
            cond_vol      = (not np.isnan(vol_ma[i]) and vol_ma[i] > 0
                             and volume[i] > VOL_MULT * vol_ma[i])        # 量能爆發
            cond_rsi      = (not np.isnan(rsi[i])
                             and rsi[i] < RSI_MAX)                        # 非過度超買
            cond_trend    = c > ma60[i]                                   # 大趨勢向上

            if cond_breakout and cond_vol and cond_rsi and cond_trend:
                entry_price   = c + SLIPPAGE
                shares        = int(trade_amount // entry_price)
                if shares == 0:
                    continue
                highest_close = c
                entry_date    = dates[i]
                hold_bars     = 0
                position      = 1

        else:
            hold_bars += 1

            # 更新最高收盤
            if c > highest_close:
                highest_close = c

            # ── 出場條件 ─────────────────────────────────────────────
            hit_sl       = c <= entry_price   * (1 - FIXED_SL)
            hit_trailing = c <= highest_close * (1 - TRAILING_STOP)
            hit_tp       = c >= entry_price   * (1 + FIXED_TP)
            hit_maxhold  = hold_bars >= MAX_HOLD_DAYS

            if hit_sl or hit_trailing or hit_tp or hit_maxhold:
                exit_price = c - SLIPPAGE

                entry_val  = entry_price * shares
                exit_val   = exit_price  * shares
                entry_fee  = entry_val   * FEE_RATE
                exit_fee   = exit_val    * FEE_RATE
                exit_tax   = exit_val    * TAX_RATE
                total_cost = entry_fee + exit_fee + exit_tax

                gross_pnl = (exit_price - entry_price) * shares
                net_pnl   = gross_pnl - total_cost

                entry_dt  = pd.Timestamp(entry_date)
                exit_dt   = pd.Timestamp(dates[i])
                hold_days = (exit_dt - entry_dt).days

                reason = ("TP"           if hit_tp
                          else "SL"      if hit_sl
                          else "Trailing" if hit_trailing
                          else "MaxHold")

                trades.append({
                    'entry_date':  entry_date,
                    'exit_date':   dates[i],
                    'hold_bars':   hold_bars,
                    'hold_days':   hold_days,
                    'entry_price': entry_price,
                    'exit_price':  exit_price,
                    'shares':      shares,
                    'gross_pnl':   gross_pnl,
                    'cost':        total_cost,
                    'net_pnl':     net_pnl,
                    'return_pct':  net_pnl / entry_val * 100,
                    'reason':      reason,
                })
                position = 0

    return pd.DataFrame(trades)

# ── 績效計算 ──────────────────────────────────────────────────────────
def calc_metrics(trades_df: pd.DataFrame,
                 initial_capital: float = INITIAL_CAPITAL) -> dict:
    if trades_df.empty:
        return {
            'total_return_pct': 0.0, 'total_trades': 0,
            'win_rate_pct': 0.0, 'avg_rr': 0.0,
            'avg_hold_bars': 0.0, 'max_drawdown_pct': 0.0,
            'profit_factor': 0.0,
        }

    total_pnl    = trades_df['net_pnl'].sum()
    total_return = total_pnl / initial_capital * 100

    wins   = trades_df[trades_df['net_pnl'] > 0]
    losses = trades_df[trades_df['net_pnl'] <= 0]

    win_rate  = len(wins) / len(trades_df) * 100
    avg_win   = wins['net_pnl'].mean()        if not wins.empty   else 0
    avg_loss  = abs(losses['net_pnl'].mean()) if not losses.empty else 0
    avg_rr    = avg_win / avg_loss            if avg_loss > 0     else float('inf')

    gross_win  = wins['net_pnl'].sum()          if not wins.empty   else 0
    gross_loss = abs(losses['net_pnl'].sum())   if not losses.empty else 0
    pf         = gross_win / gross_loss         if gross_loss > 0   else float('inf')

    avg_hold = trades_df['hold_bars'].mean()

    equity   = initial_capital + trades_df['net_pnl'].cumsum()
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max * 100
    max_dd   = drawdown.min()

    # 出場原因統計
    reason_counts = trades_df['reason'].value_counts().to_dict()

    return {
        'total_return_pct': total_return,
        'total_trades':     len(trades_df),
        'win_rate_pct':     win_rate,
        'avg_rr':           avg_rr,
        'avg_hold_bars':    avg_hold,
        'max_drawdown_pct': max_dd,
        'profit_factor':    pf,
        'reason_counts':    reason_counts,
    }

# ── 主程式 ────────────────────────────────────────────────────────────
def main(start: str = None, end: str = None, verbose: bool = False):
    print("=" * 100)
    print("  Seshat 波段回測 - N-Day Breakout Swing Strategy")
    print(f"  進場: 突破近{BREAKOUT_WINDOW}日高點 + {VOL_MULT}x量能 + RSI<{RSI_MAX} + Close>MA{MA_TREND}")
    print(f"  出場: SL={FIXED_SL*100:.0f}% / Trailing={TRAILING_STOP*100:.0f}% / TP={FIXED_TP*100:.0f}% / MaxHold={MAX_HOLD_DAYS}天")
    print(f"  每筆: {TRADE_AMOUNT:,} TWD  |  稅費: 手續費x2 {FEE_RATE*100:.4f}% + 證交稅 {TAX_RATE*100:.1f}%")
    if start or end:
        print(f"  資料: {start or '最早'} ~ {end or '最新'}")
    print("=" * 100)

    results    = []
    all_trades = {}

    for ticker, name in TICKERS.items():
        df = load_data(ticker, name, start=start, end=end)
        if df.empty:
            continue

        trades_df = run_backtest(df)
        m         = calc_metrics(trades_df)

        results.append({
            'Ticker':  ticker,
            'Name':    name,
            'Return':  m['total_return_pct'],
            'Trades':  m['total_trades'],
            'Win':     m['win_rate_pct'],
            'RR':      m['avg_rr'],
            'Hold':    m['avg_hold_bars'],
            'MaxDD':   m['max_drawdown_pct'],
            'PF':      m['profit_factor'],
            'Reasons': m.get('reason_counts', {}),
        })
        all_trades[ticker] = trades_df

    # ── 總結報表 ───────────────────────────────────────────────────────
    print("\n\n" + "=" * 105)
    print(f"  === 波段回測總結 (每筆 {TRADE_AMOUNT//10000}萬 TWD) ===")
    print("=" * 105)
    print(f"{'Ticker':<12} {'Name':<8} {'Return%':>9} {'Trades':>7} {'WinRate':>8} "
          f"{'Avg R/R':>8} {'AvgHold':>8} {'MaxDD':>9} {'ProfitF':>8}")
    print("-" * 105)
    for r in results:
        rr  = f"{r['RR']:.2f}"  if not np.isinf(r['RR'])  else "   inf"
        pf  = f"{r['PF']:.2f}"  if not np.isinf(r['PF'])  else "   inf"
        hold = f"{r['Hold']:.1f}d"
        print(
            f"{r['Ticker']:<12} {r['Name']:<8} {r['Return']:>+8.2f}%"
            f" {r['Trades']:>7d} {r['Win']:>7.1f}% {rr:>8}"
            f" {hold:>8} {r['MaxDD']:>+8.2f}% {pf:>8}"
        )
    print("=" * 105)

    # 出場原因統計
    print("\n  出場原因統計（各標的）：")
    print(f"  {'Ticker':<12} {'Name':<8} {'TP':>6} {'SL':>6} {'Trailing':>9} {'MaxHold':>8}")
    print("  " + "-" * 60)
    for r in results:
        rc = r['Reasons']
        print(f"  {r['Ticker']:<12} {r['Name']:<8}"
              f" {rc.get('TP',0):>6} {rc.get('SL',0):>6}"
              f" {rc.get('Trailing',0):>9} {rc.get('MaxHold',0):>8}")

    # ── 詳細交易紀錄 ───────────────────────────────────────────────────
    if verbose:
        print("\n\n--- 各標的詳細交易紀錄 ---")
        for ticker, name in TICKERS.items():
            if ticker not in all_trades or all_trades[ticker].empty:
                print(f"\n{name} ({ticker}): 無交易紀錄")
                continue
            tdf = all_trades[ticker]
            print(f"\n{name} ({ticker}) - {len(tdf)} 筆交易:")
            print(f"  {'進場日':<12} {'出場日':<12} {'持倉':>5} {'進場價':>8} {'出場價':>8} "
                  f"{'股數':>6} {'淨損益':>10} {'報酬%':>8} {'原因'}")
            print("  " + "-" * 80)
            for _, row in tdf.iterrows():
                ed = str(row['entry_date'])[:10]
                xd = str(row['exit_date'])[:10]
                print(
                    f"  {ed:<12} {xd:<12} {int(row['hold_bars']):>4}d"
                    f" {row['entry_price']:>8.1f} {row['exit_price']:>8.1f}"
                    f" {int(row['shares']):>6} {row['net_pnl']:>+10,.0f}"
                    f" {row['return_pct']:>+7.2f}% {row['reason']}"
                )


if __name__ == "__main__":
    # 跑近 10 年完整回測
    print("\n" + "="*50 + " 執行近 10 年回測 " + "="*50)
    main()
    print("\n" + "="*50 + " 執行近 3 年 (2023-01-01起，AI爆發期) 回測 " + "="*50)
    main(start="2023-01-01")

