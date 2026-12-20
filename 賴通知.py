from streamlit import subheader, pyplot, title, sidebar, header, text_input, slider, subheader, dataframe, cache_data, warning, button, success, error
#DataFrame, 
from matplotlib.pyplot import subplots
from stUtil import rndrCode
from requests import post as rqstPOST
import numpy as np

# LINE Notify設定
LINE_NOTIFY_URL = "https://notify-api.line.me/api/notify"

def 賴通知(token, message):
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"message": message}
    response = rqstPOST(LINE_NOTIFY_URL, headers=headers, data=payload)
    return response.status_code == 200

title("📈 資料監控儀表板 + LINE通知")
rndrCode("本應用展示即時資料視覺化並整合LINE通知功能")

# 側邊欄設定
with sidebar:
  header("LINE通知設定")
  line_token = text_input("LINE Notify權杖", type="password")
  threshold = slider("通知閾值", 0, 100, 80)
  rndrCode("當隨機資料超過此閾值時將自動發送通知")

# 生成隨機資料
#@cache_data(ttl=10)
#def generate_data():
#    return DataFrame({ 'x': range(1, 31), 'y': random.randint(0, 100, 30) })
#df = generate_data()

# 資料視覺化
def 視覺化():
  subheader("即時資料趨勢圖")
  fig, ax = subplots()
  ax.plot(df['x'], df['y'], marker='o')
  ax.axhline(y=threshold, color='r', linestyle='--')
  ax.set_title("Random Data Monitoring")
  ax.set_xlabel("Time")
  ax.set_ylabel("Value")
  pyplot(fig)

# 檢查觸發條件
def 觸發():
  latest_value = df['y'].iloc[-1]
  if latest_value > threshold:
      warning(f"⚠️ 當前值 {latest_value} 超過閾值 {threshold}！")
      if line_token:
          if send_line_notify(line_token, f"警告：數值已超過閾值！當前值：{latest_value}"):
              success("已發送LINE通知！")
          else:
              error("LINE通知發送失敗，請檢查權杖是否有效")
      else:
          error("請先輸入LINE Notify權杖以啟用通知功能")

  # 手動測試通知按鈕
  if button("發送測試通知"):
      if line_token:
          if 賴通知(line_token, "✅ 這是一條測試通知，您的Streamlit應用已成功整合LINE Notify！"):
              success("測試通知已發送！")
          else:
              error("發送失敗，請檢查權杖有效性")
      else:
          error("請先輸入LINE Notify權杖")

  # 顯示原始資料
  subheader("原始資料")
  #dataframe(df.style.highlight_max(axis=0), use_container_width=True)
