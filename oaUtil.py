from streamlit import session_state, rerun, json as stJson, secrets, button
from stUtil import rndrCode
from streamlit_oauth import OAuth2Component
#**secrets[db]
# Set environment variables
#oaDB=secrets['oauth']
authATTR=['AUTHORIZE_URL', 'TOKEN_URL', 'REFRESH_TOKEN_URL', 'REVOKE_TOKEN_URL', 'CLIENT_ID', 'CLIENT_SECRET', 'REDIRECT_URI', 'SCOPE']
# Create OAuth2Component instance
#CLIENT_ID, CLIENT_SECRET, AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL
def mkOA(db=None):
  oaDB=secrets[db]
  AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL, CLIENT_ID, CLIENT_SECRET, REDIRECT_URI, SCOPE =map(lambda x:getattr(oaDB, x), oaDB)
  rndrCode([AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL, CLIENT_ID, CLIENT_SECRET, REDIRECT_URI, SCOPE])
  #oauth2 = OAuth2Component(AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL, CLIENT_ID, CLIENT_SECRET, REDIRECT_URI, SCOPE )
  oauth2 = OAuth2Component(CLIENT_ID, CLIENT_SECRET, AUTHORIZE_URL, TOKEN_URL, REFRESH_TOKEN_URL, REVOKE_TOKEN_URL)
# Check if token exists in session state

  if 'token' not in session_state:
    # If not, show authorize button
    rsltOA = oauth2.authorize_button("Authorize", REDIRECT_URI, SCOPE)
    if rsltOA and 'token' in rsltOA:
      # If authorization successful, save token in session state
      session_state.token = rsltOA.get('token')
      rerun()
  else:
    # If token exists in session state, show the token
    token = session_state['token']
    stJson(token)
    if button("Refresh Token"):
      # If refresh token button is clicked, refresh the token
      token = oauth2.refresh_token(token)
      session_state.token = token
      rerun()
