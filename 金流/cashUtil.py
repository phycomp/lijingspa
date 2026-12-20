from tomllib import load as tmlLoad
from streamlit import cache_resource

#@cache_resource
def rtrvAPI(db='ecpay'):
  with open('.streamlit/secrets.toml', 'rb') as fin:
    scrt=tmlLoad(fin)
    #rndrCode(scrt['NewebPay'])
  return scrt[db]
