Base = declarative_base()
engine = create_engine(DATABASE_URL)
Session = sessionmaker(bind=engine)

class 課程(Base):
    __tablename__ = "massage_courses"
    id = Column(Integer, primary_key=True)
    course_name = Column(String)
    description = Column(String)
    duration = Column(Integer)
    price = Column(DECIMAL)

class 美療師(Base):
    __tablename__ = "massage_therapists"
    id = Column(Integer, primary_key=True)
    name = Column(String)
    expertise = Column(String)

class Client(Base):
    __tablename__ = "clients"
    id = Column(Integer, primary_key=True)
    name = Column(String)
    phone = Column(String)
    email = Column(String)

class 預約(Base): #Appointment
    __tablename__ = "appointments"
    id = Column(Integer, primary_key=True)
    client_id = Column(Integer, ForeignKey("clients.id"))
    therapist_id = Column(Integer, ForeignKey("massage_therapists.id"))
    course_id = Column(Integer, ForeignKey("massage_courses.id"))
    appointment_time = Column(DateTime)
    payment_status = Column(String, default="待支付")
    payment_id = Column(String)

class Payment(Base):
    __tablename__ = "payments"
    id = Column(Integer, primary_key=True)
    appointment_id = Column(Integer, ForeignKey("appointments.id"))
    amount = Column(DECIMAL)
    status = Column(String)
    payment_date = Column(DateTime, default=datetime.now)

Base.metadata.create_all(engine)
3. Stripe 支付集成 配置 Stripe 支付邏輯，使用 Stripe 的支付意圖 API。

