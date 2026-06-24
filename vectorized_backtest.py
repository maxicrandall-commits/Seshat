import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime
import mplfinance as mpf
import os

class VectorizedBacktester:
    def __init__(self, data, initial_capital=1000000, trade_amount=1000000, slippage=0.5, fee_rate=0.0007125, tax_rate=0.0015):
        self.data = data.copy()
        if 'datetime' in self.data.columns:
            self.data.set_index('datetime', inplace=True)
            
        self.data.sort_index(inplace=True)
            
        self.initial_capital = initial_capital
        self.trade_amount = trade_amount  # 每筆交易金額固定 100 萬
        self.slippage = slippage
        self.fee_rate = fee_rate
        self.tax_rate = tax_rate
        self.trades = pd.DataFrame()
        
    def generate_signals(self):
        raise NotImplementedError("Strategy must implement generate_signals method")

    def run(self):
        self.generate_signals()
        
        df = self.data
        if 'position' not in df.columns:
            df['position'] = df['signal'].ffill().fillna(0)
            
        df['pos_change'] = df['position'].diff().fillna(df['position'].iloc[0])
        df['exec_price'] = df['close'].copy()
        
        df.loc[df['pos_change'] == 1, 'exec_price'] += self.slippage
        df.loc[df['pos_change'] == -1, 'exec_price'] -= self.slippage
        
        # 為了支援動態股數的向量化回測：
        # 1. 偵測進場點 (pos_change == 1)
        # 2. 當下進場價格 exec_price，計算出應下單的股數 = trade_amount // exec_price
        # 3. 透過 ffill 把這個股數傳遞到持有期間，直到出場點
        
        df['raw_shares'] = np.where(df['pos_change'] == 1, self.trade_amount // df['exec_price'], 0)
        # 將進場計算的股數向前填充 (持有期間股數不變)
        df['shares'] = df['raw_shares'].replace(0, np.nan)
        # 如果一開始是平倉，設為 0
        df['shares'] = df['shares'].ffill().fillna(0)
        # 出場後 (position == 0)，持有股數必須清零
        df['shares'] = np.where(df['position'] == 0, 0, df['shares'])
        # 再次利用 shift / diff 鎖定每一次交易行為所動用的精確股數
        # 在進場與出場的點上，實際異動的股數
        df['prev_shares'] = df['shares'].shift(1).fillna(0)
        df['trade_shares'] = np.where(df['pos_change'] == 1, df['shares'], 
                                      np.where(df['pos_change'] == -1, df['prev_shares'], 0))
        
        trade_value = df['trade_shares'] * df['exec_price']
        
        df['fee_cost'] = trade_value * self.fee_rate
        df['tax_cost'] = np.where(df['pos_change'] == -1, trade_value * self.tax_rate, 0)
        df['total_friction'] = df['fee_cost'] + df['tax_cost']
        
        # 現金流計算：進場付錢，出場收錢
        df['cash_flow'] = -df['pos_change'] * df['exec_price'] * df['trade_shares']
        df['net_cash_flow'] = df['cash_flow'] - df['total_friction']
        
        df['cum_cash'] = df['net_cash_flow'].cumsum() + self.initial_capital
        df['holding_value'] = df['position'] * df['close'] * df['shares']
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
        for entry, exit in zip(entry_indices, exit_indices):
            entry_price = df.loc[entry, 'exec_price']
            exit_price = df.loc[exit, 'exec_price']
            shares = df.loc[entry, 'trade_shares']
            
            entry_fee = entry_price * shares * self.fee_rate
            exit_fee = exit_price * shares * self.fee_rate
            exit_tax = exit_price * shares * self.tax_rate
            total_cost = entry_fee + exit_fee + exit_tax
            
            gross_pnl = (exit_price - entry_price) * shares
            net_pnl = gross_pnl - total_cost
            
            trades.append({
                'entry_time': entry,
                'exit_time': exit,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'shares': shares,
                'friction_cost': total_cost,
                'gross_pnl': gross_pnl,
                'net_pnl': net_pnl,
                'return_pct': net_pnl / (entry_price * shares)
            })
            
        self.trades = pd.DataFrame(trades)

    def _calculate_metrics(self):
        df = self.data
        trades = self.trades
        
        print("========== Golden Version Metrics ==========")
        if trades.empty:
            print("No trades generated.")
            return None
            
        total_trades = len(trades)
        winning_trades = trades[trades['net_pnl'] > 0]
        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
        
        avg_win = winning_trades['net_pnl'].mean() if not winning_trades.empty else 0
        losing_trades = trades[trades['net_pnl'] <= 0]
        avg_loss = abs(losing_trades['net_pnl'].mean()) if not losing_trades.empty else 0
        
        risk_reward_ratio = avg_win / avg_loss if avg_loss != 0 else float('inf')
        final_equity = df['equity'].iloc[-1]
        total_return = (final_equity / self.initial_capital) - 1
        
        metrics = {
            'Total Trades': total_trades,
            'Win Rate (%)': win_rate * 100,
            'Total Return (%)': total_return * 100,
            'Avg R/R': risk_reward_ratio
        }
        
        print(f"Total Trades: {total_trades}")
        print(f"Win Rate: {win_rate*100:.2f}%")
        print(f"Total Return: {total_return*100:.2f}%")
        print(f"Avg R/R: {risk_reward_ratio:.2f}")
        print("============================================")
        return metrics

    def plot_results(self, save_path="backtest_result.png"):
        df = self.data.copy()
        buy_marker = np.where(df['pos_change'] == 1, df['low'] - 1.5, np.nan)
        sell_marker = np.where(df['pos_change'] == -1, df['high'] + 1.5, np.nan)
        
        addplots = [
            mpf.make_addplot(df['vwap'], color='orange', width=1.5, label='VWAP'),
            mpf.make_addplot(df['equity'], panel=1, color='teal', ylabel='Equity (TWD)')
        ]
        
        if not np.isnan(buy_marker).all():
            addplots.append(mpf.make_addplot(buy_marker, type='scatter', markersize=100, marker='^', color='green'))
        if not np.isnan(sell_marker).all():
            addplots.append(mpf.make_addplot(sell_marker, type='scatter', markersize=100, marker='v', color='red'))
            
        print(f"Saving backtest plot to {save_path}...")
        mpf.plot(
            df,
            type='candle',
            addplot=addplots,
            volume=False,
            panel_ratios=(3, 1),
            figscale=1.5,
            title="Golden Version: Momentum Pullback Day Trading",
            style='charles',
            ylabel='Price',
            savefig=save_path,
            warn_too_much_data=100000
        )
        print("Plot saved successfully.")

class MomentumPullbackStrategy(VectorizedBacktester):
    def generate_signals(self):
        df = self.data
        df['date'] = df.index.date
        df['time'] = df.index.time
        
        # 1. VWAP
        df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
        df['vol_price'] = df['volume'] * df['typical_price']
        df['cum_vol_price'] = df.groupby('date')['vol_price'].cumsum()
        df['cum_vol'] = df.groupby('date')['volume'].cumsum()
        df['vwap'] = df['cum_vol_price'] / df['cum_vol']
        
        # 2. Volume Surge Filter (5m K 使用 6MA，對應 1m 的 3MA 精神，約 30 分鐘均量)
        df['vol_ma_6'] = df.groupby('date')['volume'].transform(lambda x: x.rolling(window=6).mean())
        
        # 3. Buy Condition:
        # 使用奇鋐最佳參數 vol_mult=2.0, vwap_tolerance=0.0
        vwap_tolerance = 0.0
        vwap_touch_level = df['vwap'] * (1 + vwap_tolerance)
        
        cond_above = df['close'] > df['vwap']
        cond_touch = df['low'] <= vwap_touch_level
        cond_vol = df['volume'] > 2.0 * df['vol_ma_6']
        
        # 5m K：進場截止 13:00，強制出場 13:20
        time_before_close = df['time'] < datetime.time(13, 0)
        
        buy_signal_arr = (cond_above & cond_touch & cond_vol & time_before_close).values
        sell_time_arr = (df['time'] >= datetime.time(13, 20)).values
        close_prices = df['close'].values
        high_prices = df['high'].values
        
        # 4. State Machine with Trailing Stop
        position_arr = np.zeros(len(df))
        position = 0
        entry_price = 0.0
        highest_price_since_entry = 0.0
        
        # 使用奇鋐最佳參數
        trailing_stop_pct = 0.015 # 1.5% trailing stop
        take_profit_pct = 0.040   # 4.0% fixed TP
        stop_loss_pct = 0.007     # 0.7% fixed SL
        
        for i in range(1, len(df)):
            if position == 0:
                if buy_signal_arr[i]:
                    position = 1
                    entry_price = close_prices[i] + self.slippage
                    highest_price_since_entry = entry_price
                    position_arr[i] = 1
            else:
                current_close = close_prices[i]
                current_high = high_prices[i]
                
                if current_high > highest_price_since_entry:
                    highest_price_since_entry = current_high
                    
                is_trailing_stop = current_close <= highest_price_since_entry * (1 - trailing_stop_pct)
                is_take_profit = current_high >= entry_price * (1 + take_profit_pct)
                is_stop_loss = current_close <= entry_price * (1 - stop_loss_pct)
                is_time_up = sell_time_arr[i]
                
                if is_trailing_stop or is_take_profit or is_stop_loss or is_time_up:
                    position = 0
                    position_arr[i] = 0
                else:
                    position_arr[i] = 1
                    
        df['position'] = position_arr
        self.data = df

if __name__ == "__main__":
    import yfinance as yf
    import warnings
    warnings.filterwarnings('ignore')
    
    TICKER = "3017.TW"
    INTERVAL = "5m"  # 5m 可回溯 60 天
    
    print(f"下載奇鋐 ({TICKER}) 5分K 資料 (近 60 天)...")
    today = datetime.datetime.today()
    start_date = (today - datetime.timedelta(days=59)).strftime('%Y-%m-%d')
    end_date = today.strftime('%Y-%m-%d')
    
    try:
        df = yf.download(TICKER, start=start_date, end=end_date, interval=INTERVAL, progress=False)
    except Exception as e:
        print(f"[X] 下載失敗: {e}")
        df = pd.DataFrame()
    
    if df is None or df.empty:
        print("[X] 下載資料失敗。")
    else:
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
        
        print(f"共載入 {len(df)} 筆 5分K 資料 ({start_date} ~ {end_date})，開始進行回測...")
        
        # 統一設定：以 100 萬初始資金為基礎，每筆交易金額固定下滿 100 萬台幣 (動態換算股數)
        backtester = MomentumPullbackStrategy(
            data=df, 
            initial_capital=1000000, 
            trade_amount=1000000, 
            slippage=0.5, 
            fee_rate=0.0007125, 
            tax_rate=0.0015
        )
        
        metrics = backtester.run()
        if metrics:
            backtester.plot_results("backtest_result.png")
