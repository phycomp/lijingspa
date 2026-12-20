# -*- coding: utf-8 -*-
"""本益比.ipynb """
台灣前50={'2330':'台積電', '2454':'聯發科', '2317':'鴻海', '2308':'台達電', '2881':'富邦金', '2891':'中信金', '2382':'廣達', '2882':'國泰金', '2303':'聯電', '2412':'中華電', '2886':'兆豐金', '3711':'日月光投控', '2884':'玉山金', '2357':'華碩', '1216':'統一', '2885':'元大金', '3034':'聯詠', '2345':'智邦', '2892':'第一金', '2883':'凱基金', '2890':'永豐金', '3231':'緯創', '2002':'中鋼', '2880':'華南金', '2379':'瑞昱', '5880':'合庫金', '2603':'長榮', '2327':'國巨', '3008':'大立光', '1101':'台泥', '3661':'世芯-KY', '2887':'台新金', '2207':'和泰車', '2301':'光寶科', '4938':'和碩', '5871':'中租-KY', '3045':'台灣大', '2395':'研華', '6669':'緯穎', '5876':'上海商銀', '4904':'遠傳', '1303':'南亞', '3017':'奇鋐', '1301':'台塑', '2609':'陽明', '2912':'統一超', '6446':'藥華藥', '3037':'欣興', '2615':'萬海', '6505':'台塑化'}

from requests import get as rqstGET
from pandas import read_csv, to_numeric
from io import StringIO
from stUtil import rndrCode
from datetime import datetime, timedelta
from streamlit import sidebar, multiselect, radio as stRadio, text_input

股欄=['證券代號', '證券名稱', '收盤價', '殖利率(%)', '股利年度', '本益比', '股價淨值比', '財報年/季']
MENU, 表單=[], ['本益比', '殖利率', '股欄', ]	#, '錯綜複雜', '二十四節氣'
for ndx, Menu in enumerate(表單): MENU.append(f'{ndx}{Menu}')
with sidebar:
  menu=stRadio('表單', MENU, horizontal=True, index=0)
  欄股=multiselect('股市欄位', 股欄, default=股欄[1])
  srch=text_input('搜尋', '')
if menu==len(表單): #
  pass
elif menu==MENU[1]: #
  pass
  #回應=rqstGET('https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU_d?response=csv')
  資框=read_csv('殖利率.csv')
  #資框=read_csv(StringIO(回應.text), header=1)
  #rndrCode(資框.columns)
  資框['證券代號'].astype('str')[股欄]
  #資框.to_csv('殖利率.csv')
elif menu==MENU[0]: #分析
  pass
#rndrCode(StringIO(回應.text))
  #本益殖利率
  今日=datetime.today().date()
  前週=今日-timedelta(days=10)
  #日期=前週.date#()
  datestr=str(前週).replace('-', '')
  URL=f'https://www.twse.com.tw/exchangeReport/BWIBBU_d?response=csv&date={datestr}&selectType=ALL'
  回應=rqstGET(URL)

  資框=read_csv('資框.csv') #StringIO(回應.text), header=1)
  #資框=資框.iloc[1:]
  #rndrCode(資框.columns)
  #資框.to_csv('資框.csv')
  #rndrCode(資框.columns)
  資框['本益比'] = to_numeric(資框['本益比'], errors='coerce')
  資框.nlargest(10, ['本益比'])[['證券代號', '證券名稱', '本益比']]
  #import pandas_profiling
  #資框.profile_report()

  #from google.colab import drive
  #drive.mount('/content/drive')

  #!pip install --upgrade pandas_profiling