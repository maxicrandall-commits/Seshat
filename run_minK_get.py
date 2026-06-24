import datetime
import time
import pandas as pd
import shioaji as sj

api = sj.Shioaji()
api.login(api_key="你的_API_KEY", secret_key="你的_SECRET_KEY")

contract = api.Contracts.Stocks["2330"]  # 以台積電為例

# 設定想下載的長線區間 (例如拉 2025 年一整年)
start_date = datetime.date(2025, 1, 1)
end_date = datetime.date(2025, 12, 31)

current_date = start_date
all_df = []

print("開始分批下載 1 分 K 資料...")

# 採用「逐週」或「逐日」撈取，避免一次 Request 封包過大
while current_date <= end_date:
    # 這裡我們一天一天撈，最穩當
    date_str = current_date.strftime("%Y-%m-%d")

    try:
        kbars = api.kbars(
            contract=contract, start_date=date_str, end_date=date_str
        )

        if kbars.ts:  # 確保當天有開盤、有資料
            df = pd.DataFrame({**kbars})
            df.ts = pd.to_datetime(df.ts)
            all_df.append(df)
            print(f"成功下載 {date_str} 的 1 分 K，共 {len(df)} 筆。")
        else:
            print(f"{date_str} 可能為週末或例假日，無資料。")

    except Exception as e:
        print(f"下載 {date_str} 失敗，原因: {e}")

    # 關鍵：每查一天就讓程式休息 0.5 秒，避免被永豐金判定為惡意攻擊
    time.sleep(0.5)

    current_date += datetime.timedelta(days=1)

# 成果合併並存檔
if all_df:
    final_df = pd.concat(all_df, ignore_index=True)
    final_df.to_csv("2330_historical_1min.csv", index=False)
    print(f"🎉 全部下載完成！資料已儲存。總計 {len(final_df)} 筆資料。")
else:
    print("❌ 沒有下載到任何資料，請確認日期範圍或 API 流量是否超限。")