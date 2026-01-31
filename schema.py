"""
Relational schema for marketing attribution and conversion modeling.

Entities: users, sessions, events, conversions, channels
"""
from datetime import datetime
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    DateTime,
    ForeignKey,
    Text,
)
from sqlalchemy.orm import declarative_base, relationship
from config import DATABASE_URL, DATA_DIR

Base = declarative_base()


class Channel(Base):
    """Marketing channels (paid_search, email, organic, etc.)."""
    __tablename__ = "channels"

    id = Column(Integer, primary_key=True, autoincrement=True)
    channel_name = Column(String(50), unique=True, nullable=False)
    channel_type = Column(String(30), nullable=True)  # paid, organic, direct

    sessions = relationship("Session", back_populates="channel")


class User(Base):
    """User/customer records."""
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), unique=True, nullable=False)
    first_seen = Column(DateTime, nullable=True)
    total_sessions = Column(Integer, default=0)

    sessions = relationship("Session", back_populates="user", order_by="Session.started_at")
    conversions = relationship("Conversion", back_populates="user")


class Session(Base):
    """User sessions - each touchpoint/journey step."""
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String(100), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    channel_id = Column(Integer, ForeignKey("channels.id"), nullable=False)
    started_at = Column(DateTime, nullable=False)
    ended_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    pages_viewed = Column(Integer, default=1)

    user = relationship("User", back_populates="sessions")
    channel = relationship("Channel", back_populates="sessions")
    events = relationship("Event", back_populates="session")


class Event(Base):
    """Granular events within sessions (page_view, click, form_submit, etc.)."""
    __tablename__ = "events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    event_type = Column(String(50), nullable=False)
    occurred_at = Column(DateTime, nullable=False)
    properties = Column(Text, nullable=True)  # JSON string for flexible metadata

    session = relationship("Session", back_populates="events")


class Conversion(Base):
    """Conversion outcomes (purchase, signup, lead)."""
    __tablename__ = "conversions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    conversion_type = Column(String(50), default="purchase")
    value = Column(Float, default=0.0)
    occurred_at = Column(DateTime, nullable=False)

    user = relationship("User", back_populates="conversions")


def get_engine():
    """Create SQLAlchemy engine with path adjusted for SQLite."""
    url = DATABASE_URL
    if url.startswith("sqlite"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        db_path = DATA_DIR / "marketing_attribution.db"
        url = "sqlite:///" + str(db_path.resolve()).replace("\\", "/")
    return create_engine(url, echo=False)


def init_db():
    """Initialize database and create all tables."""
    engine = get_engine()
    Base.metadata.create_all(engine)
    return engine
