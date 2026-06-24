"""快速印出斜率過濾後的總結表"""
import daily_backtest as db
import numpy as np

# 無斜率過濾的舊結果（10年，供對比）
OLD = {
    "3017.TW":  -63.16,
    "3324.TWO": -77.73,
    "3450.TW":  -29.03,
    "3081.TWO": -14.49,
    "3376.TW":  -90.53,
    "3037.TW":  +52.15,
}

results = []
for ticker, name in db.TICKERS.items():
    df = db.load_data(ticker, name)
    if df.empty:
        continue
    trades_df = db.run_backtest(df)
    m = db.calc_metrics(trades_df)
    results.append({
        'Ticker': ticker, 'Name': name,
        'ReturnPct':   m['total_return_pct'],
        'Trades':      m['total_trades'],
        'WinRate':     m['win_rate_pct'],
        'RR':          m['avg_rr'],
        'Hold':        m['avg_hold_days'],
        'MaxDD':       m['max_drawdown_pct'],
    })

print()
print('=' * 110)
print(f'  === 10年日K Trend Pullback:  【無斜率過濾】 vs 【加入MA60斜率>0過濾】 ===')
print('=' * 110)
print(f"{'Ticker':<12} {'Name':<8} {'Return%(前)':>11} {'Return%(後)':>11} {'變化':>8} "
      f"{'Trades':>7} {'WinRate':>8} {'Avg R/R':>8} {'AvgHold':>9} {'MaxDD':>9}")
print('-' * 110)
for r in results:
    old_ret = OLD.get(r['Ticker'], 0)
    diff = r['ReturnPct'] - old_ret
    rr   = f"{r['RR']:.2f}" if not np.isinf(r['RR']) else '  inf'
    hold = f"{r['Hold']:.1f}d" if r['Trades'] > 0 else '   -'
    arrow = '+' if diff > 0 else ''
    print(
        f"{r['Ticker']:<12} {r['Name']:<8} {old_ret:>+10.2f}% {r['ReturnPct']:>+10.2f}%"
        f" {arrow}{diff:>+7.2f}%"
        f" {r['Trades']:>7d} {r['WinRate']:>7.1f}% {rr:>8} {hold:>9} {r['MaxDD']:>+8.2f}%"
    )
print('=' * 110)
