def rtrvItem(itm):
  #if hasattr(itm, 'item'): #rndrCode(['itm=', itm])
  try:
    return itm.tolist()[0]
  except: return None
def rtrv正則(row, catDF, itemDF, durDF, priceDF):
  分類, 項目, 時間, 幸福價, 服務價, 備註=row
  分類Id=catDF[catDF['分類名稱']==分類]['id']
  項目Id=itemDF[itemDF['項目']==項目]['id']
  時間Id=durDF[durDF['時間']==時間]['id']
  幸福價Id=priceDF[priceDF['價格']==幸福價]['id']
  服務價Id=priceDF[priceDF['價格']==服務價]['id']
  #備註Id=priceDF[priceDF['備註']==備註]['備註']
  分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id=map(lambda x:x.to_numpy(), [分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id])
  #rndrCode(['ID=', 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id])    #, 分類Id
  分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id=map(lambda x:x.tolist(), [分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id])
  return 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id

def rtrvFull(row, catDF, itemDF, durDF, priceDF):
  ID, 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id, 備註=row
  #rndrCode(['row', ID, 分類Id, 項目Id, 時間Id, 幸福價Id, 服務價Id, 備註])
  分類=catDF[catDF['id']==分類Id]['分類名稱']
  項目=itemDF[itemDF['id']==項目Id]['項目']
  時間=durDF[durDF['id']==時間Id]['時間']
  幸福價=priceDF[priceDF['id']==幸福價Id]['價格']
  服務價=priceDF[priceDF['id']==服務價Id]['價格']
  #rndrCode([分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['服務價', 分類, 項目, 時間, 幸福價, 服務價])
  #mergeDF=pndsConcat([分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['to_list', mergeDF.to_list(), 分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['幸福價, 服務價', 幸福價, 服務價, len(mergeDF.to_list())])
  #分類, 項目, 時間, 幸福價, 服務價=mergeDF.to_list()
  分類, 項目, 時間, 幸福價, 服務價=map(lambda x:x.to_numpy(), [分類, 項目, 時間, 幸福價, 服務價])
  #rndrCode(['分類', 分類.item()])
  分類, 項目, 時間, 幸福價, 服務價=map(rtrvItem, [分類, 項目, 時間, 幸福價, 服務價])    #rtrvItem lambda x:x.tolist()[0]
  #rndrCode(['分類', 分類[0]])
  return 分類, 項目, 時間, 幸福價, 服務價   #=mergeDF.to_list()
  #return mergeDF.to_list()
  #return 分類.values[0], 項目.values[0], 時間.values[0], 幸福價.values[0], 服務價.values[0]
