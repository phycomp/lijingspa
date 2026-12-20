from streamlit import sidebar, session_state, radio as stRadio, columns as stCLMN, text_area, text_input, multiselect, title as stTitle, number_input
from streamlit import toggle as stToggle, markdown as stMarkdown #slider, dataframe, code as stCode, cache as stCache, 
from time import time, strftime
from requests import post as rqstPOST
from hashlib import sha256
from stUtil import rndrCode
from 金流.cashUtil import rtrvAPI

stTitle("iBon 繳費介接範例")

# iBon API 設定
def getIbon():
  MERCHANT_ID = "your_merchant_id"
  HASH_KEY = "your_hash_key"
  HASH_IV = "your_hash_iv"
  IBON_API_URL = "https://payment.ecpay.com.tw/Cashier/AioCheckOut/V5"  # iBon API 網址
  return MERCHANT_ID, HASH_KEY, HASH_IV, IBON_API_URL

def ibon界面(params, db='iBon'):
  #MERCHANT_ID, HASH_KEY, HASH_IV, IBON_API_URL=getIbon()
  iBon=rtrvAPI(db=db)
  #=scrt['iBon']#['MERCHANT_ID']
  MERCHANT_ID, HASH_KEY, HASH_IV, IBON_API_URL=iBon['MERCHANT_ID'], iBon['HASH_KEY'], iBon['HASH_IV'], iBon['IBON_API_URL']
  params = sorted(params.items()) # 將參數按字母順序排序
  query_string = '&'.join([f"{key}={value}" for key, value in params]) # 生成 URL 參數字串
  query_string = f"HashKey={HASH_KEY}&{query_string}&HashIV={HASH_IV}" # 加上 HashKey 和 HashIV
  return sha256(query_string.encode('utf-8')).hexdigest().upper() # 進行 SHA256 加密

def 創建ibon(amount): # 創建 iBon 繳費代碼
  MERCHANT_ID, HASH_KEY, HASH_IV, IBON_API_URL=getIbon()
  order_params = {
      "MerchantID": MERCHANT_ID,
      "MerchantTradeNo": f"ibon{int(time())}",  # 訂單編號
      "MerchantTradeDate": strftime("%Y/%m/%d %H:%M:%S"),  # 訂單日期
      "PaymentType": "aio",
      "TotalAmount": amount,  # 金額
      "TradeDesc": "Streamlit iBon 繳費範例",  # 交易描述
      "ItemName": "測試商品",  # 商品名稱
      "ReturnURL": "https://your-return-url.com",  # 回調 URL
      "ChoosePayment": "CVS",  # 選擇支付方式為超商代碼
      "StoreExpireDate": 7,  # 繳費代碼有效天數
  } # 訂單資料

  # 生成檢查碼
  order_params["CheckMacValue"] = ibon界面(order_params)

  # 發送請求
  response = rqstPOST(IBON_API_URL, data=order_params)
  rndrCode([response])
  return response.json()
