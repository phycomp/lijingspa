from streamlit import sidebar, session_state, radio as stRadio, columns as stCLMN, text_area, text_input, multiselect, title as stTitle
from streamlit import toggle as stToggle, markdown as stMarkdown #slider, dataframe, code as stCode, cache as stCache, 
stTitle("藍新金流介接範例")

with sidebar:
  amount = number_input("輸入金額", min_value=1, value=100) # 輸入金額

# 藍新 API 設定
def getNeweb():
  secrets['NewebPay']
  MERCHANT_ID = "your_merchant_id"
  HASH_KEY = "your_hash_key"
  HASH_IV = "your_hash_iv"
  NEWEBPAY_API_URL = "https://ccore.newebpay.com/MPG/mpg_gateway"  # 藍新 API 網址

def 藍新界面(params): # 生成藍新檢查碼
    params = sorted(params.items()) # 將參數按字母順序排序
    query_string = '&'.join([f"{key}={value}" for key, value in params]) # 生成 URL 參數字串
    query_string = f"HashKey={HASH_KEY}&{query_string}&HashIV={HASH_IV}" # 加上 HashKey 和 HashIV
    return sha256(query_string.encode('utf-8')).hexdigest().upper() # 進行 SHA256 加密

def 創建藍新(amount): # 創建藍新訂單
    order_params = {
        "MerchantID": MERCHANT_ID,
        "RespondType": "JSON",
        "TimeStamp": str(int(time.time())),
        "Version": "2.0",
        "MerchantOrderNo": f"newebpay{int(time.time())}",  # 訂單編號
        "Amt": amount,  # 金額
        "ItemDesc": "Streamlit 測試商品",  # 商品描述
        "ReturnURL": "https://your-return-url.com",  # 回調 URL
        "NotifyURL": "https://your-notify-url.com",  # 通知 URL
        "TradeLimit": 600,  # 交易限制時間（秒）
        "ExpireDate": "2030-12-31",  # 訂單過期日期
    } # 訂單資料

    order_params["CheckValue"] = 藍新界面(order_params) # 生成檢查碼

    response = requests.post(NEWEBPAY_API_URL, data=order_params) # 發送請求
    return response.json()

with sidebar:
  amount = number_input("輸入金額", min_value=1, value=100)
  if amount:#stButton("提交藍新支付"): # 提交按鈕
      response = 創建藍新(amount)
      rndrCode("藍新支付回應:", response)
      if response.get("Status") == "SUCCESS":
          rndrCode("支付成功！")
      else:
          rndrCode("支付失敗，請重試。")

