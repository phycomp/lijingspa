from 美療師 import 美療師
from streamlit import radio as stRadio, sidebar #multiselect

def 訂單():
  mssrDF=美療師()
  with sidebar:
    mssr=stRadio('美療師', mssrDF['姓名'], horizontal=True, index=0) 
