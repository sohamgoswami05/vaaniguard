import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from dotenv import load_dotenv
from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BACKEND_DIR / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./vaaniguard.db")

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


class ModerationRecord(Base):
    __tablename__ = "moderation_records"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True,
    )
    source_platform: Mapped[str] = mapped_column(String(64), nullable=False)
    language_hint: Mapped[str] = mapped_column(String(32), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    prior_turns_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    response_json: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    review_status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="auto_resolved",
        index=True,
    )
    reviewer_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    processing_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    media_type: Mapped[str] = mapped_column(String(16), nullable=False, default="text")


def _apply_additive_sqlite_migrations() -> None:
    if not DATABASE_URL.startswith("sqlite"):
        return

    with engine.begin() as conn:
        rows = conn.execute(text("PRAGMA table_info(moderation_records)")).fetchall()
        existing_cols = {row[1] for row in rows}
        if "processing_ms" not in existing_cols:
            conn.execute(
                text(
                    "ALTER TABLE moderation_records "
                    "ADD COLUMN processing_ms INTEGER NOT NULL DEFAULT 0"
                )
            )
        if "media_type" not in existing_cols:
            conn.execute(
                text(
                    "ALTER TABLE moderation_records "
                    "ADD COLUMN media_type VARCHAR(16) NOT NULL DEFAULT 'text'"
                )
            )


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    _apply_additive_sqlite_migrations()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
