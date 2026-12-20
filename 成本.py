  #成本=slider('成本(精油耗材)', min_value=1000, max_value=5000, step=1000)   #, value=None, format=None, key=None, help=None, on_change=None, args=None, kwargs=None, *, disabled=False, label_visibility="visible"
  #leftPane, midPane, paneMid, rightPane=stCLMN([1, 1, 1, 1])
  leftPane, rightPane=stCLMN([1, 1])
  with leftPane:
    收入=number_input('單人收入', 2000, step=100)
    人次=number_input('人次', 25)
  #with midPane:
  #with paneMid:
  with rightPane:
    比例=number_input('比例', .5, step=.1)
    營運成本=number_input('營運成本', 100, step=100)  #耗材
  淨盈=(收入-營運成本)*人次*比例
  rndrCode(['淨盈', 淨盈])
