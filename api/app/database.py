from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, JSON, String, Text, UniqueConstraint, create_engine, event, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str] = mapped_column(String(512))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class Study(Base):
    __tablename__ = "studies"

    study_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    label: Mapped[str] = mapped_column(String(80))
    patient_id: Mapped[str] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(16))
    description: Mapped[str] = mapped_column(String(200))
    slice_count: Mapped[int] = mapped_column(Integer)
    priority: Mapped[str] = mapped_column(String(24))
    age_minutes: Mapped[int] = mapped_column(Integer)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class StudyReview(Base):
    __tablename__ = "study_reviews"
    __table_args__ = (UniqueConstraint("user_id", "study_id", name="uq_review_user_study"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id", ondelete="CASCADE"), index=True)
    reviewed: Mapped[bool] = mapped_column(Boolean, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    study_id: Mapped[str] = mapped_column(ForeignKey("studies.study_id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(24), default="running")
    summary_mode: Mapped[str] = mapped_column(String(24), default="demo")
    summary_provider: Mapped[str] = mapped_column(String(80), default="deterministic demo")
    summary_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    summary_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    events: Mapped[list[AgentEvent]] = relationship(back_populates="run", cascade="all, delete-orphan", order_by="AgentEvent.step_order")


class AgentEvent(Base):
    __tablename__ = "agent_events"
    __table_args__ = (UniqueConstraint("run_id", "step_order", name="uq_agent_event_order"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True)
    step_order: Mapped[int] = mapped_column(Integer)
    step_id: Mapped[str] = mapped_column(String(32))
    agent: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(24))
    summary: Mapped[str] = mapped_column(Text)
    provenance: Mapped[str] = mapped_column(Text)
    duration_ms: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    run: Mapped[AgentRun] = relationship(back_populates="events")


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    version: Mapped[str] = mapped_column(String(80), primary_key=True)
    task: Mapped[str] = mapped_column(String(80))
    algorithm: Mapped[str] = mapped_column(String(120))
    dataset_label: Mapped[str] = mapped_column(String(120))
    sample_count: Mapped[int] = mapped_column(Integer)
    train_count: Mapped[int] = mapped_column(Integer)
    test_count: Mapped[int] = mapped_column(Integer)
    metrics: Mapped[dict] = mapped_column(JSON)
    feature_importance: Mapped[list] = mapped_column(JSON)
    confusion_matrix: Mapped[list] = mapped_column(JSON)
    artifact_available: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def get_data_dir() -> Path:
    directory = Path(os.getenv("APP_DATA_DIR", Path(__file__).resolve().parents[1] / "data")).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _database_url() -> str:
    if configured := os.getenv("DATABASE_URL", "").strip():
        return configured
    return f"sqlite:///{(get_data_dir() / 'workbench.sqlite3').as_posix()}"


engine = None
SessionLocal: sessionmaker[Session]


def configure_database(url: str | None = None) -> None:
    global engine, SessionLocal
    if engine is not None:
        engine.dispose()
    database_url = url or _database_url()
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    if database_url.startswith("sqlite:///") and ":memory:" not in database_url:
        sqlite_path = database_url[len("sqlite:///") :].split("?", 1)[0]
        Path(sqlite_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection, _record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


configure_database()


def get_db() -> Generator[Session, None, None]:
    with SessionLocal() as session:
        yield session


def create_schema() -> None:
    Base.metadata.create_all(bind=engine)


def seed_studies(session: Session, records: list[dict]) -> None:
    existing = set(session.scalars(select(Study.study_id)).all())
    for record in records:
        if record["study_id"] not in existing:
            session.add(Study(**record))
    session.commit()
