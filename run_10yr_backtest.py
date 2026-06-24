"""近 10 年日K 回測執行腳本"""
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import daily_backtest as db

YEARS = 10

results = []
all_trades = {}

print("=" * 100)
print(f"  Seshat 日K Trend Pullback + MA60 斜率過濾 - 近 {YEARS} 年回測")
print(f"  策略: MA{db.MA_SHORT}/MA{db.MA_LONG} + 斜率過濾(窗口={db.SLOPE_WINDOW}天) + {db.VOL_MULT}x 量能確認")
print(f"  TP={db.FIXED_TP*100:.0f}% / SL={db.FIXED_SL*100:.0f}% / Trailing={db.TRAILING_STOP*100:.0f}%  |  每筆 {db.TRADE_AMOUNT:,} TWD")
print("=" * 100)

for ticker, name in db.TICKERS.items():
    df = db.load_data(ticker, name)
    if df.empty:
        continue
    trades_df = db.run_backtest(df)
    m = db.calc_metrics(trades_df)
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

# ── 總結報表 ────────────────────────────────────────────────────────
print("\n\n" + "=" * 100)
print(f"  === 日K Trend Pullback 回測總結 (近{YEARS}年, 每筆 {db.TRADE_AMOUNT//10000}萬 TWD) ===")
print("=" * 100)
print(f"{'Ticker':<12} {'Name':<8} {'Return%':>9} {'Trades':>7} {'WinRate':>8} {'Avg R/R':>8} {'AvgHold':>9} {'MaxDD':>9}")
print("-" * 100)
for r in results:
    rr_str = f"{r['RR']:.2f}" if not np.isinf(r['RR']) else "  inf"
    hold   = f"{r['AvgHoldDays']:.1f}d" if r['Trades'] > 0 else "   -"
    print(
        f"{r['Ticker']:<12} {r['Name']:<8} {r['ReturnPct']:>+8.2f}%"
        f" {r['Trades']:>7d} {r['WinRate']:>7.1f}% {rr_str:>8}"
        f" {hold:>9} {r['MaxDD']:>+8.2f}%"
    )
print("=" * 100)

# ── 詳細交易紀錄 ────────────────────────────────────────────────────
print("\n\n--- 各標的詳細交易紀錄 ---")
for ticker, name in db.TICKERS.items():
    if ticker not in all_trades or all_trades[ticker].empty:
        print(f"\n{name} ({ticker}): 無交易紀錄")
        continue
    tdf = all_trades[ticker]
    print(f"\n{name} ({ticker}) - {len(tdf)} 筆交易:")
    print(f"  {'進場日':<12} {'出場日':<12} {'持倉天':>6} {'進場價':>8} {'出場價':>8} {'股數':>6} {'淨損益':>10} {'報酬%':>8} {'原因':<14}")
    print("  " + "-" * 86)
    for _, row in tdf.iterrows():
        ed = str(row['entry_date'])[:10]
        xd = str(row['exit_date'])[:10]
        print(
            f"  {ed:<12} {xd:<12} {int(row['hold_days']):>6}"
            f" {row['entry_price']:>8.1f} {row['exit_price']:>8.1f}"
            f" {int(row['shares']):>6} {row['net_pnl']:>+10,.0f}"
            f" {row['return_pct']:>+7.2f}% {row['reason']:<14}"
        )
