from stripe import PaymentIntent, 
from streamlit import button, title, download_button
from datetime import datetime
from sqlalchemy.orm import sessionmaker
import os.path
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

stripe.api_key = "your_stripe_secret_key"

def create_payment_intent(amount, currency="usd"):
    payment_intent = PaymentIntent.create(
        amount=int(amount * 100),  # 轉換為美分
        currency=currency,
        payment_method_types=["card"],
    )
    return payment_intent
SCOPES = ['https://www.googleapis.com/auth/calendar']

def get_calendar_service():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                'credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('calendar', 'v3', credentials=creds)

def create_calendar_event(appointment_time, client_name, course_name, therapist_name):
    service = get_calendar_service()
    event = {
        'summary': f"預約: {course_name} - {client_name}",
        'description': f"客戶: {client_name}\n課程: {course_name}\n按摩師: {therapist_name}",
        'start': {'dateTime': appointment_time.isoformat(), 'timeZone': 'Asia/Taipei'},
        'end': {'dateTime': (appointment_time + timedelta(hours=1)).isoformat(), 'timeZone': 'Asia/Taipei'},
    }
    service.events().insert(calendarId='primary', body=event).execute()
import requests

def 賴通知(token, message):
    url = "https://notify-api.line.me/api/notify"
    headers = {"Authorization": f"Bearer {token}"}
    data = {"message": message}
    response = requests.post(url, headers=headers, data=data)
    return response.status_code
title("按摩課程預約系統")

def get_courses():
    with Session() as session:
        return session.query(課程).all()

def get_therapists():
    with Session() as session:
        return session.query(美療師).all()

courses = get_courses()
therapists = get_therapists()

course_id = st.selectbox("選擇課程", [c.id for c in courses], format_func=lambda id: next(c.course_name for c in courses if c.id == id))
therapist_id = st.selectbox("選擇按摩師", [t.id for t in therapists], format_func=lambda id: next(t.name for t in therapists if t.id == id))
appointment_time = st.datetime_input("選擇預約時間")
client_name = st.text_input("姓名")
client_phone = st.text_input("電話")
client_email = st.text_input("電子郵件")
course_price = next(c.price for c in courses if c.id == course_id)

if button("預約并支付"):
    payment_intent = create_payment_intent(course_price)
    if payment_intent:
        with Session() as session:
            new_client = Client(name=client_name, phone=client_phone, email=client_email)
            session.add(new_client)
            session.commit()
            new_appointment = 預約(
                client_id=new_client.id,
                course_id=course_id,
                therapist_id=therapist_id,
                appointment_time=appointment_time,
                payment_status="已支付",
                payment_id=payment_intent.id
            )
            session.add(new_appointment)
            session.commit()
            
            new_payment = Payment(
                appointment_id=new_appointment.id,
                amount=course_price,
                status="已支付"
            )
            session.add(new_payment)
            session.commit()

            create_calendar_event(appointment_time, client_name, courses[course_id-1].course_name, therapists[therapist_id-1].name)
            賴通知("YOUR_LINE_NOTIFY_TOKEN", f"新預約成功！\n客戶: {client_name}\n課程: {courses[course_id-1].course_name}\n時間: {appointment_time}")

            success("預約成功！支付已完成，預約信息已發送到您的 Google 日曆和 LINE。")
    else:
        error("支付失敗，請稍后再試。")
import pandas as pd
from io import BytesIO

def generate_report():
    with Session() as session:
        appointments = session.query(預約).all()
        report_data = [{
            "預約ID": a.id,
            "客戶姓名": a.client.name,
            "客戶電話": a.client.phone,
            "課程": a.course.course_name,
            "按摩師": a.therapist.name,
            "預約時間": a.appointment_time.strftime("%Y-%m-%d %H:%M"),
            "支付狀態": a.payment_status,
            "支付金額": a.payment.amount if a.payment else 0,
        } for a in appointments]
        return pd.DataFrame(report_data)

if button("生成預約報表"):
  report_df = generate_report()
  output = BytesIO()
  with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
      report_df.to_excel(writer, index=False, sheet_name="預約報表")
  download_button("下載預約報表", data=output.getvalue(), file_name="預約報表.xlsx")
