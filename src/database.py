"""SQLAlchemy assessment-history persistence."""

from datetime import datetime, timedelta, timezone
from typing import Optional
import json

from sqlalchemy import create_engine, delete, func, select, Column, Integer, Float, String, DateTime, Text
from sqlalchemy.orm import DeclarativeBase, Session

from .config import DATABASE_URL


class Base(DeclarativeBase):
    pass


class Assessment(Base):
    __tablename__ = "assessments"
    id = Column(Integer, primary_key=True)
    created_at = Column(DateTime, nullable=False, default=lambda: datetime.now(timezone.utc))
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(50), nullable=False)
    probability = Column(Float, nullable=False)
    prediction = Column(Integer, nullable=False)
    patient_input_json = Column(Text, nullable=True)


def init_database(database_url: Optional[str] = None):
    engine = create_engine(database_url or DATABASE_URL)
    Base.metadata.create_all(engine)
    return engine


def save_assessment(values: dict, probability: float, prediction: int, model_name: str,
                    model_version: str, store_patient_input: bool = False, database_url: Optional[str] = None):
    engine = init_database(database_url)
    with Session(engine) as session:
        assessment = Assessment(
            model_name=model_name,
            model_version=model_version,
            probability=probability,
            prediction=prediction,
            patient_input_json=json.dumps(values) if store_patient_input else None,
        )
        session.add(assessment)
        session.commit()
        session.refresh(assessment)
        return assessment.id


def fetch_assessments(limit: int = 100, database_url: Optional[str] = None) -> list[dict]:
    engine = init_database(database_url)
    with Session(engine) as session:
        rows = session.scalars(select(Assessment).order_by(Assessment.created_at.desc()).limit(limit)).all()
        return [{
            "id": row.id,
            "created_at": row.created_at,
            "model_name": row.model_name,
            "model_version": row.model_version,
            "probability": row.probability,
            "prediction": row.prediction,
            "patient_input": json.loads(row.patient_input_json) if row.patient_input_json else None,
        } for row in rows]


def count_assessments(database_url: Optional[str] = None) -> int:
    engine = init_database(database_url)
    with Session(engine) as session:
        return int(session.scalar(select(func.count()).select_from(Assessment)) or 0)


def purge_expired_assessments(
    retention_days: int, database_url: Optional[str] = None
) -> int:
    """Delete records older than the configured retention window; zero disables purge."""
    if retention_days < 0:
        raise ValueError("retention_days cannot be negative")
    if retention_days == 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    engine = init_database(database_url)
    with Session(engine) as session:
        result = session.execute(delete(Assessment).where(Assessment.created_at < cutoff))
        session.commit()
        return int(result.rowcount or 0)


def delete_assessment(assessment_id: int, database_url: Optional[str] = None) -> bool:
    engine = init_database(database_url)
    with Session(engine) as session:
        result = session.execute(delete(Assessment).where(Assessment.id == assessment_id))
        session.commit()
        return result.rowcount > 0
