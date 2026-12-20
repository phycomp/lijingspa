from streamlit import sidebar, session_state, radio as stRadio, columns as stCLMN, text_area, text_input, multiselect, title as stTitle, number_input
from streamlit import toggle as stToggle, markdown as stMarkdown #slider, dataframe, code as stCode, cache as stCache, 
from time import time
from hashlib import sha256
from requests import post as rqstPOST
from stUtil import rndrCode
from 金流.cashUtil import rtrvAPI

stTitle("藍新金流介接範例")
#with sidebar:
#  amount = number_input("輸入金額", min_value=1, value=100, key='藍新') # 輸入金額

# 藍新 API 設定
def getNeweb():
  #secrets['NewebPay']
  MERCHANT_ID = "your_merchant_id"
  HASH_KEY = "your_hash_key"
  HASH_IV = "your_hash_iv"
  NEWEBPAY_API_URL = "https://ccore.newebpay.com/MPG/mpg_gateway"  # 藍新 API 網址
  #from os.path import expanduser
  #scrtFile=expanduser('~/.streamlit/secrets.toml')
  #with open(scrtFile, 'rb') as fin:
  #  secrets=tmlLoad(fin)
  return MERCHANT_ID, HASH_KEY, HASH_IV, NEWEBPAY_API_URL

def 藍新界面(params, db='NewebPay'): # 生成藍新檢查碼
  #MERCHANT_ID, HASH_KEY, HASH_IV, IBON_API_URL=getNeweb()
  newebPay=rtrvAPI(db=db)
  #=scrt['NewebPay']#['MERCHANT_ID']
  MERCHANT_ID, HASH_KEY, HASH_IV, NEWEBPAY_API_URL=newebPay['MERCHANT_ID'], newebPay['HASH_KEY'], newebPay['HASH_IV'], newebPay['NEWEBPAY_API_URL']
  params = sorted(params.items()) # 將參數按字母順序排序
  query_string = '&'.join([f"{key}={value}" for key, value in params]) # 生成 URL 參數字串
  query_string = f"HashKey={HASH_KEY}&{query_string}&HashIV={HASH_IV}" # 加上 HashKey 和 HashIV
  return sha256(query_string.encode('utf-8')).hexdigest().upper() # 進行 SHA256 加密

def 創建藍新(amount, db='NewebPay'): # 創建藍新訂單
  MERCHANT_ID, HASH_KEY, HASH_IV, NEWEBPAY_API_URL=getNeweb()
  order_params = {
      "MerchantID": MERCHANT_ID,
      "RespondType": "JSON",
      "TimeStamp": str(int(time())),
      "Version": "2.0",
      "MerchantOrderNo": f"newebpay{int(time())}",  # 訂單編號
      "Amt": amount,  # 金額
      "ItemDesc": "Streamlit 測試商品",  # 商品描述
      "ReturnURL": "https://your-return-url.com",  # 回調 URL
      "NotifyURL": "https://your-notify-url.com",  # 通知 URL
      "TradeLimit": 600,  # 交易限制時間（秒）
      "ExpireDate": "2030-12-31",  # 訂單過期日期
  } # 訂單資料

  order_params["CheckValue"] = 藍新界面(order_params) # 生成檢查碼

  response = rqstPOST(NEWEBPAY_API_URL, data=order_params) # 發送請求
  rndrCode([response])
  return response.json()
