import folium
from stUtil import rndrCode
from streamlit_folium import st_folium
from streamlit import session_state
#from streamlit import set_page_config as pageConfig
from folium import Map, Marker, Icon, TileLayer, LayerControl, Circle #('OpenStreetMap').add_to(mymap)
from folium.plugins import MarkerCluster, Search

#pageConfig(page_title="進階 Folium 地圖功能", layout="wide") # 設置 Streamlit 頁面配置

def baseMap():
  try:
    ljMap=session_state['ljMap']
  except:
    mapCenter = [25.0330, 121.5654]  # 台北市中心 創建 Folium 地圖
    ljMap=session_state['ljMap']=Map(location=mapCenter, zoom_start=12, position='center', width=700, height=400)
  POI=[{"name":"台北 101", "location":[25.0339639, 121.5644722]}, {"name":"中正紀念堂", "location":[25.0347222, 121.5219444]}, {"name":"國立故宮博物院", "location":[25.1024, 121.5485]}] # 添加 POI 標記 (如咖啡館、地標等)
  return ljMap, POI

def clusterMap(ljMap, POI): # 使用 MarkerCluster 進行標記群組化
  簇=MarkerCluster().add_to(ljMap)
  for poi in POI:
    Marker(location=poi["location"], popup=f"<strong>{poi['name']}</strong>", tooltip=poi['name']).add_to(簇)
  return ljMap

def layerLJ(ljMap):  # 添加多圖層切換功能
  TileLayer('OpenStreetMap').add_to(ljMap)
  TileLayer('Stamen Terrain').add_to(ljMap)
  TileLayer('Stamen Toner').add_to(ljMap)
  LayerControl().add_to(ljMap)
  return ljMap
  #st_folium(ljMap)

def srchMap(ljMap): # 添加搜索功能
  Search(layer=marker_cluster, search_label='name', placeholder='搜尋地點...').add_to(ljMap)

def mkGeodata(ljMap):
  geoData = st_folium(ljMap, width=800, height=600) #在 Streamlit 中展示 Folium 地圖
  if geoData["last_clicked"]: # 顯示用戶點擊的位置（如果有）
    rndrCode(f"您點擊的位置：{st_data['last_clicked']['lat']}, {st_data['last_clicked']['lng']}")
#MarkerCluster：將多個標記群組化，當地圖縮小時，標記會聚集成一個群組，提升可視化的整潔性。
#多圖層切換：利用 TileLayer 添加不同的地圖樣式（如 OpenStreetMap、Stamen Terrain 等），並使用 LayerControl 來切換地圖圖層。
#POI 標記：在地圖上設置興趣點，並通過 popup 和 tooltip 顯示 POI 的名稱和詳細信息。
#Search 搜索功能：使用 Search 插件，可以讓用戶通過名稱來搜尋地圖上的 POI 標記。
#4. 進階功能選項 自訂圖標：可以使用自定義圖標來取代 Folium 的默認標記。

def ljMarker(ljMap):
  Marker(location=[25.0339639, 121.5644722], popup="台北 101", icon=folium.Icon(icon='cloud', color='blue')  # 自訂圖標
  ).add_to(ljMap) #圓形標記與距離範圍：你可以使用 CircleMarker 或 Circle 來表示範圍，例如某個 POI 的影響區域。
  Circle( location=[25.0347222, 121.5219444], radius=500, color='red', fill=True, fill_opacity=0.3).add_to(ljMap)# 半徑為 500 米
#GeoJSON 資料層：可以添加 GeoJSON 資料，例如繪製某個城市的行政區域。

def mkGeo(ljMap):
  from folium import GeoJson
  GeoJson(geojson_data, name="行政區").add_to(ljMap)# geojson_data 是你的 GeoJSON 資料
#5. 將互動地圖數據與 Streamlit 整合 Streamlit 與 Folium 的整合允許你讀取用戶與地圖的互動數據，並使用這些數據來進行進一步的分析或展示。你可以從 st_folium 返回的結果中提取用戶的點擊位置、標記選擇等。

#6. 將數據導入 Streamlit 與 Folium 地圖 你可以結合 Streamlit 的 file_uploader 功能來上傳資料，如 CSV 或 GeoJSON 檔，並動態顯示在地圖上。

def 上傳():
  from pandas import read_csv
  from streamlit import file_uploader as flUpldr
  from folium import Marker
  upldFile = flUpldr("上傳 CSV 檔案來顯示 POI", type=["csv"])
  if upldFile:
    poiDATA = read_csv(upldFile)
    for _, row in poiDATA.iterrows(): # 將 CSV 中的 POI 資料顯示在地圖上
      Marker(location=[row['latitude'], row['longitude']], popup=row['name'], tooltip=row['name']).add_to(mymap)
#Streamlit 結合 Folium 是一個強大且靈活的解決方案，能夠在網頁應用中快速構建地圖功能。透過進階的功能如 MarkerCluster 群組化、多圖層支持和搜尋等，你可以創建更為互動和直觀的地圖視覺化應用。
