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


class PostCount(BaseModel):
    total_stored_posts: int


class SourceInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    dataset_version: str


class SourceList(BaseModel):
    items: list[SourceInfo]
    limit: int
    offset: int


class ExploredPost(BaseModel):
    id: UUID
    source_id: UUID
    source_name: str
    dataset_split: Split | None
    text: str
    original_timestamp: datetime | None
    ingested_at: datetime
    model: ModelId | None
    sentiment: Sentiment | None
    predicted_at: datetime | None


class ExploreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str | None = Field(default=None, max_length=100)
    source_id: UUID | None = None
    split: Split | None = None
    model: ModelId | None = None
    sentiment: Sentiment | None = None
    limit: int = Field(default=20, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=1000000)


class PostExploreResponse(BaseModel):
    items: list[ExploredPost]
    total: int
    limit: int
    offset: int


class KeywordCount(BaseModel):
    token: str
    frequency: int


class KeywordsResponse(BaseModel):
    basis: Literal["distinct_posts"]
    kind: Literal["word", "hashtag"]
    items: list[KeywordCount]
