from stUtil import rndrCode
from pandas import concat as pndsConcat

def 取出分類(row, x):
  rndrCode(row)
def rtrvFull(row, catDF, itemDF, durDF, priceDF):
  #rndrCode(['row=', row])
  ID, 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id, 備註=row
  #rndrCode(['row', ID, 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id, 備註])
  分類=catDF[catDF['id']==分類Id]['分類名稱']
  項目=itemDF[itemDF['id']==項目Id]['項目']
  時間=durDF[durDF['id']==時間Id]['時間']
  幸福價=priceDF[priceDF['id']==幸福價Id]['價格']
  服務價=priceDF[priceDF['id']==服務價Id]['價格']
  #rndrCode([分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['整合前', 分類, 項目, 時間, 幸福價, 服務價])
  mergeDF=pndsConcat([分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['to_list', mergeDF.to_list(), 分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['幸福價, 服務價', 幸福價, 服務價, len(mergeDF.to_list())])
  #rndrCode(['整合', mergeDF.to_list()])
  try: rslt=分類, 項目, 時間, 幸福價, 服務價=mergeDF.to_list()
  except: rslt=分類, 項目, 時間, 幸福價=mergeDF.to_list()
  return rslt#=mergeDF.to_list()
