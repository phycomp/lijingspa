#INSERT INTO 客戶 (姓名, 手機, 生日, 性別, 住址, 備註)
#服務項目 芳香spa全身按摩 背部按摩 腿部按摩 運動肌肉放鬆按摩 臉部保養 孕產婦按摩 複合式洗頭 足浴 芳香手作diy 健康講座分享
from stUtil import rndrCode
from streamlit import file_uploader as flUpldr, multiselect, sidebar, columns as stCLMN, radio as stRadio, text_input, tabs as stTAB, data_editor, session_state, slider, number_input, set_page_config as pageConfig, logo as stLogo, write as stWrite, image as stImage, dataframe, login, logout, experimental_user, stop, button, markdown
from streamlit_folium import st_folium
from dbUtil import asyncExtractData, runQuery, dbCLMN
from pandas import DataFrame, read_csv, concat as pndsConcat
from asyncio import run as asyncRun
from ljUtil import rtrv正則, rtrvFull

rndrCode(['experimental_user', experimental_user.__dict__])
if not experimental_user.is_logged_in:
  button("Log in with Google", on_click=login, args=["google"])
  #stop()

  #if button("Log in with Google"):
  #  login('google')
  #stop()
if button("Log out"):
    logout()
markdown(f"Welcome! {experimental_user.name}")


#df[(df['date_rank'] == next_home_fixture) & (df['localteam_id'] == df.at[index,'localteam_id'])]
pageConfig(page_title='麗京美學', page_icon="🔐", layout='wide', initial_sidebar_state='expanded')    #page_icon=None, menu_items=None, layout='centered', initial_sidebar_state="expanded"
#from streamlit_extras.app_logo import add_logo

login()
logoURL='https://upload.cc/i1/2025/02/10/FxGPhY.jpg'  #[img][/img]#'logo/logo.png'
#LOGO=stImage(logoURL)
imgCSS='<style>img[data-testid="stLogo"]{height:7rem; margin:auto; }</style>'
stWrite(imgCSS, unsafe_allow_html=True)
stLogo(logoURL, size='large')
#with sidebar:
#add_logo(logoURL)   #, width='400'

MENU, 表單=[], ['客戶', '服務', '整合', '成本', '正則', '項目', '客戶', '美療師', '訂單', '地圖', '預約', '表格欄位', '蘆洲', '輪播', 'oauth', '登入', '行事曆', '賴通知', '金流', 'cart購物車']	#
for ndx, Menu in enumerate(表單): MENU.append(f'{ndx}{Menu}')

with sidebar:
  #stImage(logoURL, width=100)
  menu=stRadio('表單', MENU, horizontal=True, index=0)
  srch=text_input('搜尋', '')
  支付方式=stRadio("選擇支付方式", ["藍新", "iBon", '綠界'], horizontal=True, index=0)  # (NewebPay)

if menu==len(表單):
  pass
elif menu==MENU[19]: #賴通知
  pass
elif menu==MENU[18]: #賴通知
  with sidebar:
    amount = number_input("輸入金額", min_value=1, value=100)
  if 支付方式 == 'iBon':    # (NewebPay)
    from 金流.ibon import 創建ibon
    #response = 創建ibon(amount)
    #rndrCode(["iBon支付回應:", response])
    if amount:#stButton("生成 iBon 繳費代碼"):
        response = 創建ibon(amount)
        rndrCode(["iBon 繳費代碼回應:", response])
        if response.get("RtnCode") == "1":
          rndrCode(f"繳費代碼: {response.get('PaymentCode')}")
          rndrCode("請至 7-ELEVEN 使用 iBon 繳費。")
        else:
          rndrCode("生成失敗，請重試。")
  elif 支付方式 == '藍新':
    from 金流.藍新 import 創建藍新
    #with sidebar:
    #  amount = number_input("輸入金額", min_value=1, value=100)
    if amount:#stButton("提交藍新支付"): # 提交按鈕
        response = 創建藍新(amount)
        rndrCode(["藍新支付回應:", response])
        if response.get("Status") == "SUCCESS":
            rndrCode("支付成功！")
        else:
            rndrCode("支付失敗，請重試。")
    #if 支付方式 == "藍新":    # (NewebPay)

    #response = 創建藍新(amount)
    #rndrCode(["藍新支付回應:", response])
  elif 支付方式 == '綠界':   # (ECPay)"
    from 金流.綠界 import 創建綠界
    #response = 創建綠界(amount)
    #rndrCode(["綠界支付回應:", response])
    if amount:#stButton("提交藍新支付"): # 提交按鈕
        response = 創建綠界(amount)
        rndrCode(["綠界支付回應:", response])
        if response.get("Status") == "SUCCESS":
            rndrCode("支付成功！")
        else:
            rndrCode("支付失敗，請重試。")
elif menu==MENU[17]: #賴通知
  from 賴通知 import 賴通知
  賴通知(None, None)
elif menu==MENU[16]: #'登入'
  from 行事曆 import 行事曆
  行事曆()
elif menu==MENU[15]: #'登入'
  from st_login_form import login_form
  login_form()
elif menu==MENU[14]: #'oauth'
  from oaUtil import mkOA
  #oaDB = secrets['oauth']
  mkOA(db='oauth')
elif menu==MENU[13]: #'輪播'
  from imgUtil import 輪播MNPL
  LJ目錄=['服務', '教學', '活動', '產品', '環境']
  from glob import glob
  from imgLJ import mk輪播
  with sidebar:
    圖目錄=stRadio('麗京美學', LJ目錄, horizontal=True, index=0)
  if 圖目錄:
    IMG=glob(f'IMG/{圖目錄}/*')
    #rndrCode(['IMG目錄', IMG])
    imgDct=mk輪播(IMG)
    #rndrCode(['imgDct', imgDct])
    輪播MNPL(items=imgDct)
elif menu==MENU[12]: #'蘆洲'
  from 蘆洲 import 蘆洲地圖
  蘆洲地圖()
elif menu==MENU[11]: #麗京表格
  麗京表格=['總服務', '客戶', '服務分類', '服務時間', '服務項目', '服務價格']
  tblLJ=stRadio('麗京美學', 麗京表格, horizontal=True, index=0)
  if tblLJ:
    欄位=dbCLMN(tblName=tblLJ, db='LJbty')
    CLMN=asyncRun(欄位)
    rndrCode(CLMN)
elif menu==MENU[10]: #'預約''', '', '', ''
    if 上傳:=flUpldr('上傳', '檔案'):
      rndrCode([上傳])
elif menu==MENU[9]: #'地圖'
  from 地圖 import mapUtil
  ljMap=mapUtil()
  st_folium(ljMap)
elif menu==MENU[8]: #訂單
  from 訂單 import 訂單
  訂單()
elif menu==MENU[7]: #美療師
  from 美療師 import 美療師
  mssrDF=美療師()
  dataframe(mssrDF)
elif menu==MENU[6]: #'客戶'
  tblName='客戶'
  cstmrLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
  cstmrCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
  #rndrCode([cstmrLJ, cstmrCLMN])
  leftPane, rightPane=stCLMN([1, 1])
  客戶欄位=['姓名', '手機', '生日', '性別', '地址', '備註']
  try:
    cstmrDF=session_state['客戶']
    x
  except:
    cstmrDF=session_state['客戶']=DataFrame(cstmrLJ, columns=cstmrCLMN, dtype='str')
  with leftPane:
    clmnCSTMR=multiselect('客戶欄位', 客戶欄位, default=客戶欄位[0])
    cstmrDF[clmnCSTMR]
  with rightPane:
    if srch:
      srchDF=cstmrDF[cstmrDF['姓名'].str.contains(srch)]
      srchDF[clmnCSTMR]
elif menu==MENU[5]: #'服務費用'
  itemDF=session_state['itemDF']
  catDF=session_state['catDF']
  durDF=session_state['durDF']
  priceDF=session_state['priceDF']
  leftPane, rightPane=stCLMN([1, 1])
  with sidebar:
    itemDF
    catDF
    durDF
  with leftPane:
    項目=multiselect('項目', itemDF['項目'])
    分類=multiselect('分類', catDF['分類名稱'])
    時間=stRadio('時間', durDF['時間'], horizontal=True, index=0)
    #價格=multiselect('價格', priceDF['價格'])
  分類, 項目=map(lambda x:x[0], [分類, 項目]) #, 價格, 價格
  with rightPane:
    rndrCode(['費用', 分類, 項目, 時間])
elif menu==MENU[4]: #'正則'
  srvcDF=session_state['srvcDF']
  catDF=session_state['catDF']
  itemDF=session_state['itemDF']
  durDF=session_state['durDF']
  priceDF=session_state['priceDF']
  leftPane, rightPane=stCLMN([1, 1])
  with leftPane:
    catDF
    itemDF
  with rightPane:
    durDF
    priceDF
  srvcDF
  正則ID=srvcDF.apply(rtrv正則, args=(catDF, itemDF, durDF, priceDF), axis=1)
  rndrCode(['正則ID', 正則ID])
elif menu==MENU[3]:
  from 成本 import 成本
  成本()
elif menu==MENU[2]:
  tblName='全服務'
  from base64 import b64encode, b64decode
  from streamlit import markdown
  fname='lijingspa.zip'
  with open(fname, 'rb')as fin:
    byteStrm = b64encode(fin.read()).decode() #  # some strings <-> bytes conversions necessary here
    #fname, ext=splitext(csv)
    href = f'<a href="data:file/zip;base64,{byteStrm}" download="{fname}">{fname}</a>'
    markdown(href, unsafe_allow_html=True)

  with sidebar:
    fullLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
    fullCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
    fullDF=DataFrame(fullLJ, columns=fullCLMN)
    #分類 項目 時間 幸福價 服務價 備註
    catDF=session_state['catDF']
    durDF=session_state['durDF']
    priceDF=session_state['priceDF']
    itemDF=session_state['itemDF']
  #fullDF.columns  #apply()
  #catDF[['id', '分類名稱']]
  #fullDF[fullDF['分類_id']==catDF['id']]
  #try:
  rvsdFull=fullDF.apply(rtrvFull, args=(catDF, itemDF, durDF, priceDF), axis=1)
  #rndrCode(['rvsdFull', rvsdFull[:]])
  dset=rvsdFull.values
  #rndrCode(['to_dict', dset])
  dsetDF=DataFrame(rvsdFull.to_list(), columns=['分類', '項目', '時間', '幸福價', '服務價'])
  #rndrCode(['dsetDF', dsetDF])
  leftPane, rightPane=stCLMN([1, 1])
  with leftPane:
    dsetDF
  with rightPane:
    srvcDF=session_state['srvcDF']#=DataFrame(srvcLJ, columns=srvcCLMN)
    srvcDF
  #dset=rvsdFull.to_list()
  #rndrCode(['dset', dset])
  #rvsdDF=DataFrame(dset.values(), columns=['分類', '項目', '時間', '幸福價', '服務價'])
  #rvsdDF
  #except: pass
  #DFrvsd=DataFrame(rvsdFull, columns=['分類', '項目', '時間', '幸福價', '服務價'])
  #DFrvsd
  #rndrCode(rvsdFull)
    #fullDF.T
elif menu==MENU[1]:
  with sidebar:
    tblName='總服務'
    #runQuery
    srvcLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
    srvcCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
    #rndrCode([srvcLJ, srvcCLMN])
    srvcDF=session_state['srvcDF']=DataFrame(srvcLJ, columns=srvcCLMN)
    srvcDF
  #srvTAB, 新增TAB=stTAB(['srvTAB', '新增TAB'])
  #with srvTAB:
  leftPane, midPane, rightPane=stCLMN([2, 2, 6])    #leftRight, rightLeft, 
  tblName='服務價格'
  priceLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
  priceCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
  priceDF=session_state['priceDF']=DataFrame(priceLJ, columns=priceCLMN)
  tblName='服務時間'
  durLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
  durCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
  durDF=session_state['durDF']=DataFrame(durLJ, columns=durCLMN)
  tblName='服務分類'
  catLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
  catCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
  catDF=session_state['catDF']=DataFrame(catLJ, columns=catCLMN)   #, index=None
  tblName='服務項目'
  itemLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
  itemCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
  itemDF=session_state['itemDF']=DataFrame(itemLJ, columns=itemCLMN)
  from 取出資訊 import rtrvFull

  with leftPane:
    rndrCode(['服務分類', catDF.columns])    #catDF.style.set_caption ==> id, 分類名稱
    #catDF=catDF.reset_index(drop=True)
    #catDF['分類服務']=catDF.apply(取出分類)#, args=.style.hide()
    catDF
    durDF
  with midPane:
    itemDF
    priceDF
  #with leftRight:
  #with rightLeft:
  #  pass
  with rightPane:
    tblName='全服務'
    fullLJ=asyncRun(asyncExtractData(f'select * from {tblName};', db='LJbty'))
    fullCLMN=asyncRun(dbCLMN(tblName=tblName, db='LJbty'))
    fullDF=DataFrame(fullLJ, columns=fullCLMN)
    #分類=fullDF['分類_id'].apply(取出分類)  #, index=
    #分類
    rvsdFull=fullDF.apply(rtrvFull, args=(catDF, itemDF, durDF, priceDF), axis=1)

    #rvsdDF=data_editor(fullDF, num_rows="dynamic")
    rvsdFull
elif menu==MENU[0]:
  #df=read_csv('/home/josh/LJbeautyII.csv', sep='\t')
  df=read_csv('文件/LJbeauty.csv', sep='\t', dtype='str')
  CLMN=multiselect('欄位', df.columns)
  rndrCode(['columns', df.columns])
  #名稱	手機	生日	性別	服務價	服務項目	服務時間	服務日期	地址	備註
  leftPane, rightPane=stCLMN([1, 1])
  if CLMN:
    with leftPane:
      df[CLMN]#] ['名稱', '手機', '生日', '性別', '地址', '備註']
    with rightPane:
      輸出=df[['名稱', '手機', '生日', '性別', '地址', '備註']]
      #輸出.apply(lambda x:)
      #rndrCode(('徐瑞婷', '935622556', '1975-12-23', '女', '民權路38巷24號8樓', 'NULL'));
      out=''
      for row in df.iterrows():
        newCOL=row[1]
        newINFO=list(newCOL[0:4])
        newINFO.extend(newCOL[-2:])
        newINFO=str(newINFO).replace('[', '(').replace(']', ')')
        out+=newINFO+',\n'
      rndrCode(out)

