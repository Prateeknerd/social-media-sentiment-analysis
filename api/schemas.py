"""Typed request and response contracts."""
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

ModelId = Literal["distilbert", "logistic_regression"]
Sentiment = Literal["negative", "neutral", "positive"]
MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 32


def nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("text must not be empty or whitespace only")
    return value


Text = Annotated[str, Field(strict=True, min_length=1, max_length=MAX_TEXT_LENGTH), AfterValidator(nonblank)]


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictionRequest(InputModel):
    text: Text = Field(examples=["I absolutely love this product!"])
    model: ModelId = "distilbert"


class BatchRequest(InputModel):
    texts: Annotated[list[Text], Field(min_length=1, max_length=MAX_BATCH_SIZE)]
    model: ModelId = "distilbert"
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "texts": ["This is amazing!", "I hate this update.", "The product arrived yesterday."],
        "model": "distilbert"}]})


class Scores(BaseModel):
    negative: float = Field(ge=0, le=1)
    neutral: float = Field(ge=0, le=1)
    positive: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    sentiment: Sentiment
    class_index: int = Field(ge=0, le=2)
    model: ModelId
    scores: Scores

    @model_validator(mode="after")
    def check_prediction(self):
        if ("negative", "neutral", "positive")[self.class_index] != self.sentiment:
            raise ValueError("Sentiment and class index do not agree")
        if abs(sum(self.scores.model_dump().values()) - 1) > 0.001:
            raise ValueError("Class scores must sum to one")
        return self


class SinglePredictionResponse(Prediction):
    inference_duration_ms: float = Field(ge=0, description="Batch inference wall time, excluding model loading and request handling.")
    model_config = ConfigDict(json_schema_extra={"examples": [{"sentiment": "positive", "class_index": 2,
        "model": "distilbert", "scores": {"negative": 0.05, "neutral": 0.15, "positive": 0.8},
        "inference_duration_ms": 4.2}]})


class BatchPredictionResponse(BaseModel):
    model: ModelId
    predictions: list[Prediction]
    inference_duration_ms: float = Field(ge=0, description="Total time for the complete batch, excluding model loading and request handling.")

    @model_validator(mode="after")
    def check_models(self):
        if any(item.model != self.model for item in self.predictions):
            raise ValueError("Batch predictions must use the requested model")
        return self

    model_config = ConfigDict(json_schema_extra={"examples": [{"model": "distilbert", "predictions": [
        {"sentiment": "positive", "class_index": 2, "model": "distilbert",
         "scores": {"negative": 0.05, "neutral": 0.15, "positive": 0.8}}],
        "inference_duration_ms": 4.2}]})


class ModelStatus(BaseModel):
    id: ModelId
    type: str
    supported_classes: list[Sentiment]
    default: bool
    available: bool = Field(description="Required files and manifest exist; successful loading is not guaranteed.")
    loaded: bool
    state: Literal["missing", "unloaded", "loading", "ready", "error"]
    device: str | None = None


EXAMPLE_STATUSES = [
    {"id": "distilbert", "type": "DistilBERT sequence classifier",
     "supported_classes": ["negative", "neutral", "positive"], "default": True,
     "available": True, "loaded": False, "state": "unloaded", "device": None},
    {"id": "logistic_regression", "type": "TF-IDF + logistic regression",
     "supported_classes": ["negative", "neutral", "positive"], "default": False,
     "available": True, "loaded": False, "state": "unloaded", "device": None},
]


class ModelsResponse(BaseModel):
    models: list[ModelStatus]
    model_config = ConfigDict(json_schema_extra={"examples": [{"models": EXAMPLE_STATUSES}]})


class HealthResponse(BaseModel):
    status: Literal["ok"]
    default_model_ready: bool
    all_models_ready: bool
    models: list[ModelStatus]
    model_config = ConfigDict(json_schema_extra={"examples": [{"status": "ok", "default_model_ready": False,
        "all_models_ready": False, "models": EXAMPLE_STATUSES}]})


class ErrorResponse(BaseModel):
    detail: str
    model_config = ConfigDict(json_schema_extra={"examples": [{"detail": "Selected model is unavailable"}]})


class ClassEvaluation(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class EvaluationMetrics(BaseModel):
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[Sentiment, ClassEvaluation] | None = None
    confusion_matrix: list[list[int]] | None = None
    label_order: list[Sentiment] | None = None


class LatencyMeasurement(BaseModel):
    device: Literal["cpu", "cuda"]
    batch_size: int
    median_ms_per_post: float
    posts_per_second: float


class ModelComparison(BaseModel):
    model: ModelId
    test_metrics: EvaluationMetrics
    validation_metrics: EvaluationMetrics | None = None
    artifact_size_bytes: int
    validation_latency: list[LatencyMeasurement]


class ComparisonResponse(BaseModel):
    dataset: str
    dataset_revision: str
    test_rows: int
    validation_rows: int | None = None
    test_disclosure: str
    latency_conditions: str
    models: list[ModelComparison]
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "dataset": "TweetEval sentiment (original test split)", "dataset_revision": "b3a375baf0f409c77e6bc7aa35102b7b3534f8be",
        "test_rows": 12284, "test_disclosure": "Earlier data inspection; see the evaluation report.",
        "latency_conditions": "Validation-text benchmark; see full conditions.", "models": [{
            "model": "distilbert", "test_metrics": {"accuracy": 0.6945, "macro_f1": 0.6938,
                "weighted_f1": 0.6942}, "artifact_size_bytes": 268780750,
            "validation_latency": [{"device": "cpu", "batch_size": 1,
                "median_ms_per_post": 51.23, "posts_per_second": 19.52}]}, {
            "model": "logistic_regression", "test_metrics": {"accuracy": 0.6094, "macro_f1": 0.6039,
                "weighted_f1": 0.6102}, "artifact_size_bytes": 3430921,
            "validation_latency": [{"device": "cpu", "batch_size": 1,
                "median_ms_per_post": 0.591, "posts_per_second": 1692.74}]}]}]})
