"""Request and response models for explicit persistence and analytics."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from api.schemas import ModelId, Scores, Sentiment

Split = Literal["train", "validation", "test"]


class PersistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: ModelId = "distilbert"


class StoredPost(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    source_id: UUID
    source_record_key: str
    original_source_id: str | None
    dataset_split: Split | None
    original_timestamp: datetime | None
    ingested_at: datetime
    ground_truth_label: int | None


class PostList(BaseModel):
    items: list[StoredPost]
    limit: int
    offset: int


class StoredPrediction(BaseModel):
    id: UUID
    post_id: UUID
    model: ModelId
    sentiment: Sentiment
    class_index: int
    scores: Scores
    artifact_version: str
    predicted_at: datetime
    inference_duration_ms: float


class Overview(BaseModel):
    basis: Literal["prediction_events"]
    total_predictions: int
    total_analyzed_posts: int
    most_frequent_sentiment: Sentiment | None = Field(
        description="Most frequent predicted label; alphabetical order breaks ties, null for no predictions.")


class SentimentCount(BaseModel):
    sentiment: Sentiment
    count: int


class SentimentCounts(BaseModel):
    basis: Literal["prediction_events"]
    items: list[SentimentCount]


class SourceCount(BaseModel):
    source_id: UUID
    source_name: str
    dataset_version: str
    sentiment: Sentiment
    count: int


class ModelCount(BaseModel):
    model_id: str
    artifact_version: str
    sentiment: Sentiment
    count: int


class SplitCount(BaseModel):
    split: Split | None
    sentiment: Sentiment
    count: int


class SourcesBreakdown(BaseModel):
    basis: Literal["prediction_events"]
    items: list[SourceCount]
    limit: int
    offset: int


class ModelsBreakdown(BaseModel):
    basis: Literal["prediction_events"]
    items: list[ModelCount]
    limit: int
    offset: int


class SplitsBreakdown(BaseModel):
    basis: Literal["prediction_events"]
    items: list[SplitCount]
    limit: int
    offset: int
