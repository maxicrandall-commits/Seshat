# Seshat - 台股量化回測與策略研發系統

Seshat 是一個專為台股設計的輕量化、高效能策略回溯測試與研發系統。支援 **分K當沖策略（Intraday）** 與 **日K中短線波段策略（Swing & Position）**。系統內建本地 SQLite 資料庫管理，可防止頻繁呼叫 `yfinance` 造成的 API 限制，並提供向量化與事件驅動的雙重回測架構。

---

## 📂 檔案清單與功能說明

### 1. 本地數據管理 (Data Manager)
*   **[data_manager.py](file:///d:/Ted/SideProjects/Seshat/data_manager.py)**
    *   **功能**：本地 SQLite 資料庫管理器。負責下載並儲存近 10 年台股日K歷史 OHLCV 數據，提供靈活的本地查詢介面。
    *   **開發指引 (Guideline)**：具備「增量更新（Incremental Update）」機制。每次讀取時，若本地無資料或資料落後，會自動透過 yfinance 補齊最新交易日數據，避免重複下載，防範 API Timeout 限制。

### 2. 日K 波段與中長線回測 (Swing & Position Backtest)
*   **[swing_backtest.py](file:///d:/Ted/SideProjects/Seshat/swing_backtest.py)**
    *   **功能**：**N日突破短線波段策略回測引擎**（黃金版本）。
    *   **策略邏輯**：突破近 20 日高點 + 1.5倍爆量 + RSI < 75 限制（不追高） + 站上 MA60 大趨勢。使用固定停損 5%、自最高點回落 6% 移動停損、固定停利 12% 與持倉 15 天強制平倉。每筆固定 100 萬 TWD 本金。
    *   **使用方式**：`python swing_backtest.py`
    *   **開發指引 (Guideline)**：支援輸入開始日期（如 `2023-01-01` 篩選 AI 主升段），以便進行不同市場週期（Regime）的交叉比對。

*   **[daily_backtest.py](file:///d:/Ted/SideProjects/Seshat/daily_backtest.py)**
    *   **功能**：中長線日K均線回踩策略回測引擎。
    *   **策略邏輯**：大趨勢均線（MA20/MA60）回踩進場。具備 **MA60 斜率過濾器**（斜率 > 0 才進場），藉此過濾橫盤震盪的假突破。
    *   **開發指引 (Guideline)**：利用 SQLite 本地資料庫讀取數據，提升回測速度並保證資料一致性。

*   **[run_10yr_backtest.py](file:///d:/Ted/SideProjects/Seshat/run_10yr_backtest.py)**
    *   **功能**：日K中長線策略（`daily_backtest.py`）的 10 年回測執行入口腳本。

*   **[compare_slope.py](file:///d:/Ted/SideProjects/Seshat/compare_slope.py)**
    *   **功能**：效能分析輔助腳本。用於快速計算與印出「加入 MA60 斜率過濾前」與「加入過濾後」的 10 年績效對比表。

### 3. 分K 當沖回測 (Intraday Daytrading)
*   **[vectorized_backtest.py](file:///d:/Ted/SideProjects/Seshat/vectorized_backtest.py)**
    *   **功能**：單一標的（預設為緯創 3231.TW）的 1分K 當沖量能回踩黃金回測引擎。
    *   **策略邏輯**：股價位於 VWAP 之上，且該分鐘最低價觸碰 VWAP（回踩），配合當分鐘成交量突破 5MA 均量的 2.0 倍做多。使用 0.7% 固定停損、4.0% 固定停利、與 1.5% 動態追蹤停利（Trailing Stop）。

*   **[strategy_arena.py](file:///d:/Ted/SideProjects/Seshat/strategy_arena.py)**
    *   **功能**：當沖 5 大策略競技場比較平台。
    *   **策略對照**：量能回踩、VWAP 乖離追價、MACD 零軸趨勢、RSI 超賣反轉、布林通道擠壓突破。
    *   **開發指引 (Guideline)**：繼承自 `BaseBacktester`，實作公平的評分公式（對勝率、賺賠比、最大連損進行加權懲罰），快速篩選最適合某檔個股盤性的當沖邏輯。

*   **[batch_fixed_backtester.py](file:///d:/Ted/SideProjects/Seshat/batch_fixed_backtester.py)**
    *   **功能**：多標的當沖策略固定本金（每筆 100 萬 TWD）批次回測引擎，用於比對策略在不同當沖標的上的泛化能力。

*   **[run_minK_get.py](file:///d:/Ted/SideProjects/Seshat/run_minK_get.py)**
    *   **功能**：1分K 資料抓取工具。支援分段下載近 30 天 1分K 數據（yfinance 限制上限）並進行去重儲存。

---

## 📈 開發日誌 (Development Log)
策略的每一次優化、重大 Insight、與實驗結果，皆詳實記錄在：
📖 **[strategy_development_log.md](file:///d:/Ted/SideProjects/Seshat/strategy_development_log.md)**

---

## 🛠️ 開發與維護指南 (System Guidelines)

1.  **資料調配原則**：
    *   若需測試**日K策略**，請一律透過 `data_manager.py` 的 `load_data()` API 讀取，它會自動維護 SQLite 本地庫。
    *   請勿直接在策略程式碼內重複寫 `yf.download(...)`，以防 API Timeout 與資料不同步。
2.  **停損停利設定**：
    *   當沖策略停損應控制在 `0.7% ~ 1.0%` 以內，因 1分K 級別洗盤劇烈。
    *   短線波段策略的固定停損以 `5.0%` 配合移動停損 `6.0%` 為主，持倉不宜超過 15 個交易日以防套牢。
3.  **市場環境適配度（Regime Filter）**：
    *   在開發任何突破或動能策略時，務必建立 2023 年前（震盪市）與 2023 年後（強趨勢市）的對比，防範過度擬合於單一多頭市場。
