from mapLJ import baseMap, srchMap, clusterMap, layerLJ
from streamlit_folium import st_folium
from streamlit import session_state, sidebar, radio as stRadio

def mapUtil():
  地圖應用=['base', 'cluster', 'Layer', 'Marker', 'geoData']
  with sidebar:
    ftMap=stRadio('地圖', 地圖應用, horizontal=True, index=0)
  if ftMap==地圖應用[0]:
    ljMap, POI=baseMap()
    session_state['ljMap']=ljMap
    session_state['POI']=POI
  elif ftMap==地圖應用[1]:
    ljMap=session_state['ljMap']
    POI=session_state['POI']
    ljMap=clusterMap(ljMap, POI) # 使用 MarkerCluster 進行標記群組化
    #st_folium(ljMap)
  elif ftMap==地圖應用[2]:
    ljMap=session_state['ljMap']
    ljMap=layerLJ(ljMap)
  return ljMap

