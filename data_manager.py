"""
======================================================================
  Seshat 本地資料庫管理器 (SQLite)
  ======================================================================
  功能：
    - 從 yfinance 下載日K資料並存入本地 SQLite 資料庫
    - 增量更新：只補缺少的日期，不重複下載
    - 提供統一的資料存取介面給其他回測腳本使用
  
  資料庫位置：./data/seshat_prices.db
  表格結構  ：daily_prices (ticker, date, open, high, low, close, volume)
======================================================================
"""
import sqlite3
import os
import datetime
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

# ── 設定 ──────────────────────────────────────────────────────────────
DB_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DB_PATH = os.path.join(DB_DIR, "seshat_prices.db")

DEFAULT_TICKERS = {
    "3017.TW":  "奇鋐",
    "3324.TWO": "雙鴻",
    "3450.TW":  "聯鈞",
    "3081.TWO": "聯亞",
    "3376.TW":  "新日興",
    "3037.TW":  "欣興",
}

# ── 資料庫初始化 ────────────────────────────────────────────────────────
def get_connection():
    """取得 SQLite 連線，若資料夾不存在則建立。"""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")   # 提升寫入效能
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn

def init_db():
    """建立資料表（若尚未存在）。"""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_prices (
                ticker  TEXT    NOT NULL,
                date    TEXT    NOT NULL,
                open    REAL,
                high    REAL,
                low     REAL,
                close   REAL,
                volume  INTEGER,
                PRIMARY KEY (ticker, date)
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_ticker_date
            ON daily_prices (ticker, date)
        """)
        conn.commit()

# ── 下載與更新 ─────────────────────────────────────────────────────────
def _fetch_from_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    """從 yfinance 下載並整理成標準格式。"""
    try:
        df = yf.download(ticker, start=start, end=end,
                         interval="1d", progress=False, auto_adjust=True)
    except Exception as e:
        print(f"    [yfinance 錯誤] {ticker}: {e}")
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)

    df.reset_index(inplace=True)
    df.rename(columns=lambda x: str(x).lower(), inplace=True)

    # 統一日期欄位
    if 'date' not in df.columns:
        for col in df.columns:
            if 'date' in col:
                df.rename(columns={col: 'date'}, inplace=True)
                break

    # 移除時區
    if hasattr(df['date'], 'dt') and hasattr(df['date'].dt, 'tz') and df['date'].dt.tz is not None:
        df['date'] = df['date'].dt.tz_localize(None)

    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
    df['ticker'] = ticker

    cols = ['ticker', 'date', 'open', 'high', 'low', 'close', 'volume']
    df = df[[c for c in cols if c in df.columns]].dropna(subset=['close'])
    return df

def get_latest_date(ticker: str) -> str | None:
    """取得資料庫中某標的最新一筆的日期。"""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT MAX(date) FROM daily_prices WHERE ticker = ?", (ticker,)
        ).fetchone()
    return row[0] if row and row[0] else None

def update_ticker(ticker: str, name: str = "", years: int = 10) -> int:
    """
    增量更新單一標的。
    - 若 DB 中無資料：下載完整歷史
    - 若 DB 已有資料：只補最新日期之後的資料
    回傳：本次新增的列數
    """
    init_db()
    today     = datetime.datetime.today()
    end_str   = (today + datetime.timedelta(days=1)).strftime('%Y-%m-%d')

    latest = get_latest_date(ticker)

    if latest is None:
        # 全新下載
        start_str = (today - datetime.timedelta(days=years * 365)).strftime('%Y-%m-%d')
        print(f"  [{name or ticker}] 首次下載 {start_str} ~ {end_str}...")
    else:
        # 增量：從最新日期的隔天開始
        last_dt   = datetime.datetime.strptime(latest, '%Y-%m-%d')
        start_dt  = last_dt + datetime.timedelta(days=1)
        if start_dt.date() >= today.date():
            print(f"  [{name or ticker}] 已是最新（{latest}），略過。")
            return 0
        start_str = start_dt.strftime('%Y-%m-%d')
        print(f"  [{name or ticker}] 增量更新 {start_str} ~ {end_str}...")

    df = _fetch_from_yfinance(ticker, start_str, end_str)
    if df.empty:
        print(f"  [{name or ticker}] 無新資料。")
        return 0

    with get_connection() as conn:
        # INSERT OR REPLACE 確保不重複
        conn.executemany(
            """INSERT OR REPLACE INTO daily_prices
               (ticker, date, open, high, low, close, volume)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            df[['ticker', 'date', 'open', 'high', 'low', 'close', 'volume']].values.tolist()
        )
        conn.commit()

    n = len(df)
    print(f"  [{name or ticker}] 新增/更新 {n} 筆，最新日期：{df['date'].max()}")
    return n

def update_all(tickers: dict = None, years: int = 10):
    """更新所有標的。"""
    tickers = tickers or DEFAULT_TICKERS
    print("=" * 60)
    print(f"  Seshat 資料庫更新 ({len(tickers)} 支標的)")
    print("=" * 60)
    total = 0
    for ticker, name in tickers.items():
        total += update_ticker(ticker, name, years=years)
    print(f"\n  完成！本次共新增/更新 {total} 筆資料。")
    print(f"  資料庫位置：{DB_PATH}")

# ── 資料讀取 ─────────────────────────────────────────────────────────
def get_data(ticker: str, start: str = None, end: str = None) -> pd.DataFrame:
    """
    從本地資料庫讀取日K資料。
    start / end: 'YYYY-MM-DD'，若為 None 則讀取全部。
    回傳標準格式 DataFrame：date(datetime), open, high, low, close, volume
    """
    init_db()
    query  = "SELECT date, open, high, low, close, volume FROM daily_prices WHERE ticker = ?"
    params = [ticker]

    if start:
        query  += " AND date >= ?"
        params.append(start)
    if end:
        query  += " AND date <= ?"
        params.append(end)

    query += " ORDER BY date ASC"

    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if df.empty:
        return df

    df['date'] = pd.to_datetime(df['date'])
    return df

def db_summary():
    """印出資料庫各標的的資料摘要。"""
    init_db()
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT ticker,
                   COUNT(*)   AS rows,
                   MIN(date)  AS oldest,
                   MAX(date)  AS newest
            FROM daily_prices
            GROUP BY ticker
            ORDER BY ticker
        """).fetchall()

    if not rows:
        print("資料庫目前無資料。")
        return

    print("\n" + "=" * 65)
    print("  Seshat 本地資料庫摘要")
    print("=" * 65)
    print(f"  {'Ticker':<14} {'筆數':>6} {'最早日期':<14} {'最新日期':<14}")
    print("  " + "-" * 55)
    for ticker, n, oldest, newest in rows:
        name = DEFAULT_TICKERS.get(ticker, "")
        print(f"  {ticker:<10} {name:<4} {n:>6} 筆   {oldest}  ~  {newest}")
    print("=" * 65)
    print(f"  DB 路徑：{DB_PATH}\n")

# ── 主程式（直接執行時更新所有標的）──────────────────────────────────
if __name__ == "__main__":
    update_all(years=10)
    db_summary()
