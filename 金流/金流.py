from streamlit import title as stTitle, number_input, button as stButton, selectbox
from stUtil import rndrCode
import requests
from hashlib import sha256
from time import time
import json


MENU, 表單=[], ['ibon', '藍新', '綠界']	#, '錯綜複雜', '二十四節氣'
for ndx, Menu in enumerate(表單): MENU.append(f'{ndx}{Menu}')
with sidebar:
  menu=stRadio('表單', MENU, horizontal=True, index=0)
  srch=text_input('搜尋', '')
  支付方式=selectbox("選擇支付方式", ["藍新", "iBon"])  # (NewebPay)
if menu==len(表單):
  pass
  #ibon
elif menu==MENU[1]:
  from 藍新 import 創建藍新
  if 支付方式 == "藍新":    # (NewebPay)
    response = 創建藍新(amount)
    rndrCode("藍新支付回應:", response)
elif menu==MENU[0]: #ibon
  from ibon import 創建ibon
  #創建ibon(amount)
  if 支付方式 == "iBon":
    response = 創建ibon(amount)
    rndrCode("iBon 繳費代碼回應:", response)
    #if stButton("提交藍新支付"): # 藍新支付邏輯
    #if stButton("生成 iBon 繳費代碼"): # iBon 繳費邏輯
