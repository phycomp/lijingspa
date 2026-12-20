from streamlit import title as stTitle
from streamlit_folium import st_folium
from folium import Map, Marker
from pandas import DataFrame

def 蘆洲地圖():
  data = DataFrame({'name':['Massage A', 'Gym B', 'LGBT Friendly Cafe', 'Massage C'],
      'lat':[25.0911, 25.0865, 25.0802, 25.0953],
      'lon':[121.5029, 121.5057, 121.5074, 121.5012],
      'category':['Massage', 'Gym', 'Cafe', 'Massage']
  }) # 假設已有蘆洲區的按摩店及健身房的經緯度數據

  地圖 = Map(location=[25.0911, 121.5029], zoom_start=15, position='centered') # 建立Folium地圖

  for i, row in data.iterrows(): # 將店鋪位置標註在地圖上
      Marker([row['lat'], row['lon']], popup=row['name'], tooltip=row['category']).add_to(地圖)

  stTitle('蘆洲區按摩/重訓') # 在 Streamlit 中顯示地圖
  st_folium(地圖, width=700, height=400)
