"""Normalized source, post and prediction records."""
import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class DataSource(Base):
    __tablename__ = "data_sources"
    __table_args__ = (UniqueConstraint("name", "dataset_version", name="uq_source_name_version"),)
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    dataset_version: Mapped[str] = mapped_column(String(128), nullable=False)
    source_metadata: Mapped[dict[str, Any]] = mapped_column("metadata", JSON().with_variant(JSONB, "postgresql"), nullable=False, default=dict)
    posts: Mapped[list["Post"]] = relationship(back_populates="source", passive_deletes=True)


class Post(Base):
    __tablename__ = "posts"
    __table_args__ = (
        UniqueConstraint("source_id", "source_record_key", name="uq_post_source_record"),
        CheckConstraint("length(trim(text)) > 0", name="ck_post_nonblank_text"),
        CheckConstraint("ground_truth_label IS NULL OR ground_truth_label IN (0,1,2)", name="ck_post_ground_truth"),
        CheckConstraint("dataset_split IS NULL OR dataset_split IN ('train','validation','test')", name="ck_post_split"),
        Index("ix_posts_source_split", "source_id", "dataset_split"),
        Index("ix_posts_original_timestamp", "original_timestamp"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    source_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("data_sources.id", ondelete="RESTRICT"), nullable=False)
    source_record_key: Mapped[str] = mapped_column(String(256), nullable=False)
    original_source_id: Mapped[str | None] = mapped_column(String(256))
    dataset_split: Mapped[str | None] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text, nullable=False)
    original_timestamp: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    ingested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    ground_truth_label: Mapped[int | None] = mapped_column(Integer)
    source: Mapped[DataSource] = relationship(back_populates="posts")
    predictions: Mapped[list["SentimentPrediction"]] = relationship(back_populates="post", passive_deletes=True)


class SentimentPrediction(Base):
    __tablename__ = "sentiment_predictions"
    __table_args__ = (
        CheckConstraint("sentiment IN ('negative','neutral','positive')", name="ck_prediction_sentiment"),
        CheckConstraint("negative_score >= 0 AND negative_score <= 1 AND neutral_score >= 0 AND neutral_score <= 1 AND positive_score >= 0 AND positive_score <= 1", name="ck_prediction_score_range"),
        CheckConstraint("negative_score + neutral_score + positive_score BETWEEN 0.999 AND 1.001", name="ck_prediction_score_sum"),
        Index("ix_predictions_post_id", "post_id"),
        Index("ix_predictions_model_sentiment", "model_id", "sentiment"),
    )
    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    post_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), nullable=False)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sentiment: Mapped[str] = mapped_column(String(16), nullable=False)
    negative_score: Mapped[float] = mapped_column(Float, nullable=False)
    neutral_score: Mapped[float] = mapped_column(Float, nullable=False)
    positive_score: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    artifact_version: Mapped[str] = mapped_column(String(80), nullable=False)
    post: Mapped[Post] = relationship(back_populates="predictions")
