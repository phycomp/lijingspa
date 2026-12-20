from streamlit import sidebar, text_input, radio as stRadio, session_state, button
from streamlit_calendar import calendar
from stUtil import rndrCode
from uuid import uuid4

def 行事曆():
  with sidebar:
    顏色=["blue", "red", "green"]
    color=stRadio('顏色', 顏色, horizontal=True, index=0)
    人= ['Jeff', 'John', 'Both' ] #
    #people=[{"id": "a", "title": "Jeff"}, {"id": "b", "title": "John"}, {"id": "c", "title": "Both"} ]
    people=stRadio('人', 人, horizontal=True, index=0)
  #日曆=calendar()
  if color:
    事件=[{"title":"Event 1", "color":color, "location":"LA", "start":"2024-08-30", "end":"2024-09-02", "resourceId":"b"} ]
    with sidebar:
      #rndrCode(['Calendar', session_state['Calendar']])
      if not session_state.get("Calendar", False):
        session_state["Calendar"] = str(uuid4())
  else:
    people=[{'id':人, 'title':人}]
    #rndrCode(['事件', 事件, '日曆選項', 日曆選項])
    if not session_state.get("Calendar", False):
      session_state["Calendar"] = str(uuid4())

  日曆設定={"editable":"true", "navLinks":"true", "resources":people, "selectable":"true"}
  日曆選項 = {**日曆設定, "headerToolbar":{"left":"today prev,next", "center":"title", "right":"dayGridDay,dayGridWeek,dayGridMonth"},
    "initialDate":"2024-08-01", "initialView":"dayGridMonth"
  }
  state = calendar(events=事件, options=日曆選項, custom_css="""
      .fc-event-past { opacity: 0.8; }
      .fc-event-time { font-style: italic; }
      .fc-event-title { font-weight: 700; }
      .fc-toolbar-title { font-size: 2rem; }""",
      key=session_state["Calendar"],
  )
  event_to_add={"title":"Event 7", "color":"#FF4B4B", "location":"SF", "start":"2024-09-01", "end":"2024-09-07", "resourceId":"a" }
  if button("add event"):
    事件.append(event_to_add)
    rndrCode(事件)
    session_state["Calendar"] = str(uuid4())
    #rerun()
    rndrCode(['事件', 事件, 'eventSet', state.get('eventsSet'), 'Calendar', session_state['Calendar']])
    if state.get("eventsSet") is not None:
      session_state["events"] = state["eventsSet"]
      rndrCode([session_state['events'] ])
