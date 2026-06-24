"""
========================================================
  緯創 (3231.TW) 1分K 當沖策略競技場
  5 大策略極限測試與自動化評比
========================================================
"""
import numpy as np
import pandas as pd
import datetime
import warnings
warnings.filterwarnings('ignore')


# ============================================================
#  Base Engine: 統一回測引擎 + 標準化報表
# ============================================================
class BaseBacktester:
    """所有策略共用的回測基底引擎。"""

    STRATEGY_NAME = "Base"

    def __init__(self, data, initial_capital=1000000, shares_per_trade=5000,
                 slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
        self.data = data.copy()
        if 'datetime' in self.data.columns:
            self.data.set_index('datetime', inplace=True)
        self.data.sort_index(inplace=True)
        self.initial_capital = initial_capital
        self.shares_per_trade = shares_per_trade
        self.slippage = slippage
        self.fee_rate = fee_rate
        self.tax_rate = tax_rate
        self.trades = pd.DataFrame()

    # -- 子類必須覆寫 --
    def generate_signals(self):
        raise NotImplementedError

    # -- 統一執行流程 --
    def run(self):
        self.generate_signals()
        df = self.data
        if 'position' not in df.columns:
            df['position'] = df.get('signal', pd.Series(0, index=df.index)).ffill().fillna(0)

        df['pos_change'] = df['position'].diff().fillna(df['position'].iloc[0])
        df['exec_price'] = df['close'].copy()
        df.loc[df['pos_change'] == 1, 'exec_price'] += self.slippage
        df.loc[df['pos_change'] == -1, 'exec_price'] -= self.slippage

        trade_value = np.abs(df['pos_change']) * df['exec_price'] * self.shares_per_trade
        df['fee_cost'] = trade_value * self.fee_rate
        df['tax_cost'] = np.where(df['pos_change'] == -1, trade_value * self.tax_rate, 0)
        df['total_friction'] = df['fee_cost'] + df['tax_cost']
        df['cash_flow'] = -df['pos_change'] * df['exec_price'] * self.shares_per_trade
        df['net_cash_flow'] = df['cash_flow'] - df['total_friction']
        df['cum_cash'] = df['net_cash_flow'].cumsum() + self.initial_capital
        df['holding_value'] = df['position'] * df['close'] * self.shares_per_trade
        df['equity'] = df['cum_cash'] + df['holding_value']

        self.data = df
        self._evaluate_trades()
        return self._calculate_metrics()

    def _evaluate_trades(self):
        df = self.data
        entry_indices = df[df['pos_change'] == 1].index
        exit_indices = df[df['pos_change'] == -1].index

        if len(entry_indices) > len(exit_indices):
            entry_indices = entry_indices[:len(exit_indices)]

        trades = []
        for entry, exit_t in zip(entry_indices, exit_indices):
            entry_price = df.loc[entry, 'exec_price']
            exit_price = df.loc[exit_t, 'exec_price']

            entry_fee = entry_price * self.shares_per_trade * self.fee_rate
            exit_fee = exit_price * self.shares_per_trade * self.fee_rate
            exit_tax = exit_price * self.shares_per_trade * self.tax_rate
            total_cost = entry_fee + exit_fee + exit_tax

            gross_pnl = (exit_price - entry_price) * self.shares_per_trade
            net_pnl = gross_pnl - total_cost

            # 計算持倉時間 (分鐘)
            duration_minutes = (exit_t - entry).total_seconds() / 60.0

            trades.append({
                'entry_time': entry,
                'exit_time': exit_t,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'friction_cost': total_cost,
                'gross_pnl': gross_pnl,
                'net_pnl': net_pnl,
                'return_pct': net_pnl / (entry_price * self.shares_per_trade),
                'duration_minutes': duration_minutes,
            })

        self.trades = pd.DataFrame(trades)

    def _calculate_metrics(self):
        df = self.data
        trades = self.trades

        final_equity = df['equity'].iloc[-1]
        total_return = (final_equity / self.initial_capital) - 1

        if trades.empty:
            metrics = {
                'strategy_name': self.STRATEGY_NAME,
                'initial_capital': self.initial_capital,
                'final_equity': final_equity,
                'total_return_pct': total_return * 100,
                'total_trades': 0,
                'win_rate_pct': 0.0,
                'avg_rr': 0.0,
                'avg_duration_min': 0.0,
                'max_consecutive_losses': 0,
            }
            self._print_report(metrics)
            return metrics

        total_trades = len(trades)
        winning = trades[trades['net_pnl'] > 0]
        losing = trades[trades['net_pnl'] <= 0]
        win_rate = len(winning) / total_trades if total_trades > 0 else 0

        avg_win = winning['net_pnl'].mean() if not winning.empty else 0
        avg_loss = abs(losing['net_pnl'].mean()) if not losing.empty else 0
        risk_reward = avg_win / avg_loss if avg_loss != 0 else float('inf')

        avg_duration_min = trades['duration_minutes'].mean() if not trades.empty else 0

        # 最大連續虧損次數
        is_loss = (trades['net_pnl'] <= 0).astype(int).values
        max_consec = 0
        current_consec = 0
        for val in is_loss:
            if val == 1:
                current_consec += 1
                max_consec = max(max_consec, current_consec)
            else:
                current_consec = 0

        metrics = {
            'strategy_name': self.STRATEGY_NAME,
            'initial_capital': self.initial_capital,
            'final_equity': final_equity,
            'total_return_pct': total_return * 100,
            'total_trades': total_trades,
            'win_rate_pct': win_rate * 100,
            'avg_rr': risk_reward,
            'avg_duration_min': avg_duration_min,
            'max_consecutive_losses': max_consec,
        }
        self._print_report(metrics)
        return metrics

    @staticmethod
    def _print_report(m):
        print(f"\n========== 策略回測報告 [{m['strategy_name']}] ==========")
        print(f"初始資金 (Initial Capital): ${m['initial_capital']:,.2f}")
        print(f"最終淨值 (Final Equity): ${m['final_equity']:,.2f}")
        print(f"總報酬率 (Total Return): {m['total_return_pct']:.2f}%")
        print(f"總交易次數 (Total Trades): {m['total_trades']}")
        print(f"勝率 (Win Rate): {m['win_rate_pct']:.2f}%")
        print(f"平均每筆賺賠比 (Avg R/R): {m['avg_rr']:.2f}")
        print(f"平均持倉時間 (Avg Duration): {m['avg_duration_min']:.1f} 分鐘")
        print(f"最大連續虧損次數 (Max Consecutive Losses): {m['max_consecutive_losses']}")
        print("=" * 50)


# ============================================================
#  共用工具函式
# ============================================================
def _prepare_intraday(df):
    """為 df 加上 date / time 欄位與 VWAP。"""
    df['date'] = df.index.date
    df['time'] = df.index.time
    df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
    df['vol_price'] = df['volume'] * df['typical_price']
    df['cum_vol_price'] = df.groupby('date')['vol_price'].cumsum()
    df['cum_vol'] = df.groupby('date')['volume'].cumsum()
    df['vwap'] = df['cum_vol_price'] / df['cum_vol']
    return df


def _state_machine(df, buy_signal, sell_time, slippage,
                   trailing_stop_pct=0.005, take_profit_pct=0.015,
                   stop_loss_pct=0.01):
    """通用狀態機：處理進場、追蹤停利/停損、收盤強平。"""
    buy_arr = buy_signal.values if hasattr(buy_signal, 'values') else buy_signal
    sell_time_arr = sell_time.values if hasattr(sell_time, 'values') else sell_time
    close_prices = df['close'].values
    high_prices = df['high'].values
    low_prices = df['low'].values

    position_arr = np.zeros(len(df))
    position = 0
    entry_price = 0.0
    highest_since = 0.0

    for i in range(1, len(df)):
        if position == 0:
            if buy_arr[i]:
                position = 1
                entry_price = close_prices[i] + slippage
                highest_since = entry_price
                position_arr[i] = 1
        else:
            c = close_prices[i]
            h = high_prices[i]

            if h > highest_since:
                highest_since = h

            hit_trailing = c <= highest_since * (1 - trailing_stop_pct)
            hit_tp = h >= entry_price * (1 + take_profit_pct)
            hit_sl = c <= entry_price * (1 - stop_loss_pct)
            hit_time = sell_time_arr[i]

            if hit_trailing or hit_tp or hit_sl or hit_time:
                position = 0
                position_arr[i] = 0
            else:
                position_arr[i] = 1

    df['position'] = position_arr
    return df


# ============================================================
#  策略 1：量能回踩動態停利 (Momentum Pullback)  — 衛冕者
# ============================================================
class MomentumPullbackStrategy(BaseBacktester):
    STRATEGY_NAME = "量能回踩動態停利"

    def generate_signals(self):
        df = _prepare_intraday(self.data)
        df['vol_ma_5'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(window=5).mean())

        cond_above = df['close'] > df['vwap']
        cond_touch = df['low'] <= df['vwap']
        cond_vol = df['volume'] > 1.5 * df['vol_ma_5'].shift(1)
        time_ok = df['time'] < datetime.time(13, 15)

        buy = cond_above & cond_touch & cond_vol & time_ok
        sell_time = df['time'] >= datetime.time(13, 25)

        df = _state_machine(df, buy, sell_time, self.slippage,
                            trailing_stop_pct=0.005, take_profit_pct=0.015)
        self.data = df


# ============================================================
#  策略 2：RSI 極端超賣反轉 (RSI Extreme Reversal)
# ============================================================
class RSIReversalStrategy(BaseBacktester):
    STRATEGY_NAME = "RSI 超賣反轉"

    def generate_signals(self):
        df = _prepare_intraday(self.data)

        # RSI-14
        delta = df['close'].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))

        # 下影線比例 = (close - low) / (high - low)
        body_range = (df['high'] - df['low']).replace(0, np.nan)
        df['lower_shadow_ratio'] = (df['close'] - df['low']) / body_range

        # 成交量突增
        df['vol_ma_10'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(10).mean())

        # 進場：RSI < 25 + 強下影線 + 量增
        cond_rsi = df['rsi'] < 25
        cond_shadow = df['lower_shadow_ratio'] > 0.6
        cond_vol = df['volume'] > 1.3 * df['vol_ma_10'].shift(1)
        time_ok = df['time'] < datetime.time(13, 0)

        buy = cond_rsi & cond_shadow & cond_vol & time_ok
        sell_time = df['time'] >= datetime.time(13, 25)

        # RSI 反轉策略用較寬鬆的停損、較保守的停利
        df = _state_machine(df, buy, sell_time, self.slippage,
                            trailing_stop_pct=0.004, take_profit_pct=0.01,
                            stop_loss_pct=0.008)
        self.data = df


# ============================================================
#  策略 3：布林通道擠壓突破 (Bollinger Bands Squeeze Breakout)
# ============================================================
class BollingerSqueezeStrategy(BaseBacktester):
    STRATEGY_NAME = "布林通道擠壓突破"

    def generate_signals(self):
        df = _prepare_intraday(self.data)

        # 布林通道 (20 期, 2 倍標準差)
        df['bb_mid'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mid'] + 2 * df['bb_std']
        df['bb_lower'] = df['bb_mid'] - 2 * df['bb_std']
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid'].replace(0, np.nan)

        # 擠壓判斷：帶寬低於近 50 根最窄的 30%
        df['bb_width_rank'] = df['bb_width'].rolling(50).rank(pct=True)

        # 進場：帶寬曾經極窄 (rank < 0.3)，且收盤突破上軌，且量增
        df['was_squeezed'] = (df['bb_width_rank'] < 0.3).rolling(10).max()

        df['vol_ma_10'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(10).mean())

        cond_breakout = df['close'] > df['bb_upper']
        cond_squeeze = df['was_squeezed'] == 1
        cond_vol = df['volume'] > 1.5 * df['vol_ma_10'].shift(1)
        time_ok = df['time'] < datetime.time(13, 0)

        buy = cond_breakout & cond_squeeze & cond_vol & time_ok
        sell_time = df['time'] >= datetime.time(13, 25)

        # 布林突破適合較大的停利空間
        df = _state_machine(df, buy, sell_time, self.slippage,
                            trailing_stop_pct=0.006, take_profit_pct=0.02,
                            stop_loss_pct=0.008)
        self.data = df


# ============================================================
#  策略 4：MACD 零軸趨勢爆發 (MACD Zero-Cross Trend)
# ============================================================
class MACDZeroCrossStrategy(BaseBacktester):
    STRATEGY_NAME = "MACD 零軸趨勢"

    def generate_signals(self):
        df = _prepare_intraday(self.data)

        # MACD (12, 26, 9)
        df['ema12'] = df['close'].ewm(span=12, adjust=False).mean()
        df['ema26'] = df['close'].ewm(span=26, adjust=False).mean()
        df['macd_dif'] = df['ema12'] - df['ema26']
        df['macd_signal'] = df['macd_dif'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd_dif'] - df['macd_signal']

        # 進場：DIF 由下穿越零軸 + 柱狀圖由負轉正 + 價格在 VWAP 上方
        cond_dif_cross = (df['macd_dif'] > 0) & (df['macd_dif'].shift(1) <= 0)
        cond_hist_pos = df['macd_hist'] > 0
        cond_above_vwap = df['close'] > df['vwap']
        time_ok = df['time'] < datetime.time(12, 30)

        buy = cond_dif_cross & cond_hist_pos & cond_above_vwap & time_ok
        sell_time = df['time'] >= datetime.time(13, 25)

        # MACD 趨勢策略，用較寬鬆的參數讓趨勢跑
        df = _state_machine(df, buy, sell_time, self.slippage,
                            trailing_stop_pct=0.005, take_profit_pct=0.018,
                            stop_loss_pct=0.01)
        self.data = df


# ============================================================
#  策略 5：VWAP 乖離動能追價 (VWAP Deviation Expansion)
# ============================================================
class VWAPDeviationStrategy(BaseBacktester):
    STRATEGY_NAME = "VWAP 乖離追價"

    def generate_signals(self):
        df = _prepare_intraday(self.data)

        # VWAP 乖離率
        df['vwap_dev'] = (df['close'] - df['vwap']) / df['vwap'].replace(0, np.nan)

        # 動能確認：連續 3 根陽線
        df['is_green'] = (df['close'] > df['open']).astype(int)
        df['green_streak'] = df['is_green'].rolling(3).sum()

        # 成交量爆增
        df['vol_ma_10'] = df.groupby('date')['volume'].transform(
            lambda x: x.rolling(10).mean())

        # 進場：乖離 > 1% + 連漲 3 根 + 量增
        cond_dev = df['vwap_dev'] > 0.01
        cond_streak = df['green_streak'] >= 3
        cond_vol = df['volume'] > 1.8 * df['vol_ma_10'].shift(1)
        time_ok = df['time'] < datetime.time(12, 0)

        buy = cond_dev & cond_streak & cond_vol & time_ok
        sell_time = df['time'] >= datetime.time(13, 25)

        # 追價策略：極激進的停利、嚴格停損
        df = _state_machine(df, buy, sell_time, self.slippage,
                            trailing_stop_pct=0.004, take_profit_pct=0.025,
                            stop_loss_pct=0.007)
        self.data = df


# ============================================================
#  主程式：下載資料 → 依序跑 5 策略 → 自動化評比
# ============================================================
def download_data():
    """下載緯創 (3231.TW) 近 7 天 1 分鐘 K 線資料。"""
    import yfinance as yf
    print("=" * 60)
    print("  正在下載緯創 (3231.TW) 1分K 資料 (近 7 天)...")
    print("=" * 60)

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
    print(f"  共下載 {len(raw)} 筆 1 分鐘 K 線資料。\n")
    return raw


def run_arena():
    """執行五大策略競技場。"""
    df = download_data()
    if df.empty:
        print("[X] 下載資料失敗，無法進行回測。")
        return

    strategies = [
        MomentumPullbackStrategy,
        RSIReversalStrategy,
        BollingerSqueezeStrategy,
        MACDZeroCrossStrategy,
        VWAPDeviationStrategy,
    ]

    all_metrics = []
    for StrategyClass in strategies:
        bt = StrategyClass(
            data=df,
            initial_capital=1000000,
            shares_per_trade=5000,
            slippage=0.5,
            fee_rate=0.0007125,
            tax_rate=0.0015,
        )
        m = bt.run()
        if m:
            all_metrics.append(m)

    # ============ 最終評比排行榜 ============
    if not all_metrics:
        print("\n[X] 沒有任何策略產生交易，無法評比。")
        return

    print("\n")
    print("=" * 70)
    print("  [CHAMPION]  五大策略最終評比排行榜  [CHAMPION]")
    print("=" * 70)

    # 建立 DataFrame 方便排序
    results = pd.DataFrame(all_metrics)

    # 綜合評分：報酬率 × 0.4 + 勝率 × 0.3 + 賺賠比標準化 × 0.2 - 連損懲罰 × 0.1
    rr_max = results['avg_rr'].replace([np.inf, -np.inf], np.nan).max()
    if pd.isna(rr_max) or rr_max == 0:
        rr_max = 1

    results['rr_norm'] = results['avg_rr'].replace([np.inf, -np.inf], np.nan).fillna(0) / rr_max * 100
    results['score'] = (
        results['total_return_pct'] * 0.4
        + results['win_rate_pct'] * 0.3
        + results['rr_norm'] * 0.2
        - results['max_consecutive_losses'] * 2
    )

    results.sort_values('score', ascending=False, inplace=True)
    results.reset_index(drop=True, inplace=True)

    # 排行榜表頭
    header = f"{'排名':<4} {'策略名稱':<20} {'總報酬率':>10} {'勝率':>8} {'賺賠比':>8} {'交易次數':>8} {'平均持倉':>10} {'連損':>6} {'綜合評分':>10}"
    print(header)
    print("-" * 96)

    medals = ['[1st]', '[2nd]', '[3rd]', '[4th]', '[5th]']
    for i, row in results.iterrows():
        rr_display = f"{row['avg_rr']:.2f}" if not np.isinf(row['avg_rr']) else "inf"
        print(
            f" {medals[i]}  "
            f"{row['strategy_name']:<18} "
            f"{row['total_return_pct']:>+8.2f}% "
            f"{row['win_rate_pct']:>7.1f}% "
            f"{rr_display:>8} "
            f"{int(row['total_trades']):>8} "
            f"{row['avg_duration_min']:>8.1f}分鐘 "
            f"{int(row['max_consecutive_losses']):>5} "
            f"{row['score']:>+9.2f}"
        )

    # 冠軍分析
    champion = results.iloc[0]
    print("\n" + "=" * 70)
    print(f"  >>> 冠軍策略：{champion['strategy_name']} <<<")
    print(f"      總報酬率: {champion['total_return_pct']:+.2f}%")
    print(f"      勝率: {champion['win_rate_pct']:.1f}%")
    rr_ch = f"{champion['avg_rr']:.2f}" if not np.isinf(champion['avg_rr']) else "inf"
    print(f"      賺賠比: {rr_ch}")
    print(f"      綜合評分: {champion['score']:+.2f}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = run_arena()
