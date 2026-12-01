"""Explicit post access, opt-in prediction persistence, and SQL analytics."""
from collections.abc import Callable
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.database_schemas import (
    ExploreRequest,
    KeywordsResponse,
    ModelsBreakdown,
    Overview,
    PersistRequest,
    PostCount,
    PostExploreResponse,
    PostList,
    SentimentCounts,
    SourceList,
    SourcesBreakdown,
    Split,
    SplitsBreakdown,
    StoredPrediction,
)
from api.logging_config import get_logger
from api.routes.predictions import run_prediction
from api.schemas import ErrorResponse, ModelId, Sentiment
from src.database import analytics, repository
from src.database.connection import DatabaseUnavailable

router = APIRouter(tags=["Database and analytics"])
logger = get_logger()
DB_ERROR = {503: {"model": ErrorResponse, "description": "Database is unavailable",
                  "content": {"application/json": {"example": {"detail": "Database is unavailable"}}}}}
NOT_FOUND = {404: {"model": ErrorResponse, "description": "Post does not exist",
                   "content": {"application/json": {"example": {"detail": "Post not found"}}}}}


def database_call(request: Request, operation: Callable[[Session], Any]) -> Any:
    try:
        db = request.app.state.database.get()
        with db.session() as session:
            return operation(session)
    except HTTPException:
        raise
    except (DatabaseUnavailable, SQLAlchemyError) as exc:
        logger.error("database_operation_failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc


def filters(model: ModelId | None = None, source_id: UUID | None = None,
            split: Split | None = None) -> dict:
    return {"model_id": model, "source_id": source_id, "split": split}


@router.get("/posts", response_model=PostList, responses=DB_ERROR,
    summary="List stored post metadata without returning post text")
def list_posts(request: Request, source_id: UUID | None = None, split: Split | None = None,
               limit: Annotated[int, Query(ge=1, le=100)] = 50,
               offset: Annotated[int, Query(ge=0, le=1000000)] = 0) -> dict:
    items = database_call(request, lambda session: repository.list_posts(session, source_id=source_id,
                                                                         split=split, limit=limit, offset=offset))
    return {"items": items, "limit": limit, "offset": offset}


@router.get("/posts/count", response_model=PostCount, responses=DB_ERROR,
            summary="Count all stored posts independently of prediction events")
def post_count(request: Request) -> dict:
    return {"total_stored_posts": database_call(request, repository.count_posts)}


@router.get("/sources", response_model=SourceList, responses=DB_ERROR,
            summary="List stored source metadata")
def list_sources(request: Request, limit: Annotated[int, Query(ge=1, le=100)] = 100,
                 offset: Annotated[int, Query(ge=0, le=1000000)] = 0) -> dict:
    items = database_call(request, lambda session: repository.list_sources(session, limit=limit, offset=offset))
    return {"items": items, "limit": limit, "offset": offset}


@router.post("/posts/search", response_model=PostExploreResponse, responses=DB_ERROR,
             summary="Search paginated stored posts and their latest matching prediction",
             description="Read-only search returns stored text; the search phrase is sent in the body to avoid URL logs.")
def explore_posts(payload: ExploreRequest, request: Request) -> dict:
    return database_call(request, lambda session: repository.explore_posts(session, search=payload.q,
        source_id=payload.source_id, split=payload.split, model_id=payload.model,
        sentiment=payload.sentiment, limit=payload.limit, offset=payload.offset))


@router.delete("/posts/{post_id}", status_code=204, responses={**DB_ERROR, **NOT_FOUND},
               summary="Delete a stored post and its predictions")
def delete_post(post_id: UUID, request: Request) -> Response:
    deleted = database_call(request, lambda session: repository.delete_post(session, post_id))
    if not deleted:
        raise HTTPException(status_code=404, detail="Post not found")
    return Response(status_code=204)


@router.delete("/predictions/{prediction_id}", status_code=204, responses={**DB_ERROR,
    404: {"model": ErrorResponse, "description": "Prediction does not exist",
          "content": {"application/json": {"example": {"detail": "Prediction not found"}}}}},
    summary="Delete a stored prediction without deleting its post")
def delete_prediction(prediction_id: UUID, request: Request) -> Response:
    deleted = database_call(request, lambda session: repository.delete_prediction(session, prediction_id))
    if not deleted:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return Response(status_code=204)


@router.post("/posts/{post_id}/predictions", response_model=StoredPrediction, status_code=201,
    responses={**NOT_FOUND,
        503: {"model": ErrorResponse, "description": "Database or model is unavailable"},
        500: {"model": ErrorResponse, "description": "Prediction or storage failed"}},
    summary="Explicitly predict and store a result for an existing post",
    description="The stored post is used as input. Scores are uncalibrated; this operation intentionally writes a prediction.")
def predict_and_store(post_id: UUID, payload: PersistRequest, request: Request) -> dict:
    def get_text(session: Session) -> str:
        post = repository.get_post(session, post_id)
        if post is None:
            raise HTTPException(status_code=404, detail="Post not found")
        return post.text

    text = database_call(request, get_text)
    predictions, elapsed = run_prediction(request, payload.model, [text])
    result = predictions[0]
    version = request.app.state.manager.artifact_version(payload.model)

    def save(session: Session):
        if repository.get_post(session, post_id) is None:
            raise HTTPException(status_code=404, detail="Post not found")
        return repository.store_prediction(session, post_id=post_id, model_id=payload.model,
            label=result["sentiment"], scores=result["scores"], artifact_version=version)

    try:
        saved = database_call(request, save)
    except ValueError as exc:
        logger.error("stored_prediction_validation_failed", extra={"model": payload.model, "error_type": type(exc).__name__})
        raise HTTPException(status_code=500, detail="Prediction could not be stored") from exc
    return {"id": saved.id, "post_id": saved.post_id, "model": saved.model_id, "sentiment": saved.sentiment,
            "class_index": result["class_index"], "scores": result["scores"], "artifact_version": saved.artifact_version,
            "predicted_at": saved.predicted_at, "inference_duration_ms": elapsed}


@router.get("/analytics/overview", response_model=Overview, responses=DB_ERROR,
    summary="Count distinct analyzed posts and prediction events")
def overview(request: Request, selected: Annotated[dict, Depends(filters)]) -> dict:
    return database_call(request, lambda session: analytics.overview(session, **selected))


@router.get("/analytics/sentiment", response_model=SentimentCounts, responses=DB_ERROR,
    summary="Count predicted sentiment labels")
def sentiment(request: Request, selected: Annotated[dict, Depends(filters)]) -> dict:
    items = database_call(request, lambda session: analytics.sentiment_counts(session, **selected))
    return {"basis": "prediction_events", "items": items}


def _breakdown(request: Request, dimension: str, selected: dict, limit: int, offset: int) -> dict:
    items = database_call(request, lambda session: analytics.breakdown(session, dimension,
                                                         **selected, limit=limit, offset=offset))
    return {"basis": "prediction_events", "items": items, "limit": limit, "offset": offset}


@router.get("/analytics/sources", response_model=SourcesBreakdown, responses=DB_ERROR,
            summary="Predicted sentiment by source")
def sources(request: Request, selected: Annotated[dict, Depends(filters)],
            limit: Annotated[int, Query(ge=1, le=100)] = 50,
            offset: Annotated[int, Query(ge=0, le=1000000)] = 0) -> dict:
    return _breakdown(request, "sources", selected, limit, offset)


@router.get("/analytics/models", response_model=ModelsBreakdown, responses=DB_ERROR,
            summary="Predicted sentiment by model and artifact version")
def models(request: Request, selected: Annotated[dict, Depends(filters)],
           limit: Annotated[int, Query(ge=1, le=100)] = 50,
           offset: Annotated[int, Query(ge=0, le=1000000)] = 0) -> dict:
    return _breakdown(request, "models", selected, limit, offset)


@router.get("/analytics/splits", response_model=SplitsBreakdown, responses=DB_ERROR,
            summary="Predicted sentiment by original dataset split")
def splits(request: Request, selected: Annotated[dict, Depends(filters)],
           limit: Annotated[int, Query(ge=1, le=100)] = 50,
           offset: Annotated[int, Query(ge=0, le=1000000)] = 0) -> dict:
    return _breakdown(request, "splits", selected, limit, offset)



@router.get("/analytics/keywords", response_model=KeywordsResponse, responses=DB_ERROR,
            summary="Count frequent words or hashtags in distinct stored posts",
            description="Descriptive token counts, not semantic topics. Filters use matching prediction events.")
def keywords(request: Request, selected: Annotated[dict, Depends(filters)],
             kind: Literal["word", "hashtag"] = "word", sentiment: Sentiment | None = None,
             limit: Annotated[int, Query(ge=1, le=50)] = 20) -> dict:
    items = database_call(request, lambda session: analytics.keywords(session, kind=kind,
        sentiment=sentiment, **selected, limit=limit))
    return {"basis": "distinct_posts", "kind": kind, "items": items}
