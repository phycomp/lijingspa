from streamlit import sidebar, number_input
from stUtil import rndrCode
from 金流.cashUtil import rtrvAPI
from time import time, strftime
from hashlib import sha256
from requests import post as rqstPOST

def 綠界面(params, hash_key, hash_iv):
    # 生成綠界的檢查碼
    params = sorted(params.items())
    query_string = '&'.join([f"{key}={value}" for key, value in params])
    query_string = f"HashKey={hash_key}&{query_string}&HashIV={hash_iv}"
    query_string = query_string.encode('utf-8')
    return sha256(query_string).hexdigest().upper()

def 創建綠界(amount, db='ecpay'):
    ec祕=rtrvAPI(db=db)
    MERCHANT_ID, HASH_KEY, HASH_IV, ECPAY_API_URL=ec祕['MERCHANT_ID'], ec祕['HASH_KEY'], ec祕['HASH_IV'], ec祕['ECPAY_API_URL']
    # 訂單資料
    order_params = {
        "MerchantID": MERCHANT_ID,
        "MerchantTradeNo": f"ecpay{int(time())}",
        "MerchantTradeDate": strftime("%Y/%m/%d %H:%M:%S"),
        "PaymentType": "aio",
        "TotalAmount": amount,
        "TradeDesc": "Streamlit 支付範例",
        "ItemName": "測試商品",
        "ReturnURL": "https://your-return-url.com",
        "ChoosePayment": "ALL",
        "EncryptType": 1,
    }

    # 生成檢查碼
    order_params["CheckMacValue"] = 綠界面(order_params, HASH_KEY, HASH_IV)
    rndrCode(['訂單參數', order_params])
    #'訂單參數'--> {'MerchantID': '3002607', 'MerchantTradeNo': 'ecpay1741079936', 'MerchantTradeDate': '2025/03/04 09:18:56', 'PaymentType': 'aio', 'TotalAmount': 100, 'TradeDesc': 'Streamlit 支付範例', 'ItemName': '測試商品', 'ReturnURL': 'https://your-return-url.com', 'ChoosePayment': 'ALL', 'EncryptType': 1, 'CheckMacValue': 'B40AA6B4C173F30747166C6020253E01DC99634AEC6E5CC94109A65920713420'}

    # 發送請求
    response = rqstPOST(ECPAY_API_URL, data=order_params)
    rndrCode([MERCHANT_ID, HASH_KEY, HASH_IV, ECPAY_API_URL, response])
    #'apparent_encoding', 'close', 'connection', 'content', 'cookies', 'elapsed', 'encoding', 'headers', 'history', 'is_permanent_redirect', 'is_redirect', 'iter_content', 'iter_lines', 'json', 'links', 'next', 'ok', 'raise_for_status', 'raw', 'reason', 'request', 'status_code', 'text', 'url'
    rndrCode([response.text])   #dir()
    return response.json()
