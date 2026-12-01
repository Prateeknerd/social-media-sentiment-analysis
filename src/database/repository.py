"""Transactional repository functions; callers control the transaction."""
import math
import re
import uuid
from collections.abc import Iterable
from typing import Any

from sqlalchemy import and_, delete, func, select, true
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from src.data.validation import LABEL_NAMES, validate_label, validate_text
from src.database.models import DataSource, Post, SentimentPrediction

DATASET = "cardiffnlp/tweet_eval:sentiment"
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
SOURCE_ID = uuid.uuid5(uuid.NAMESPACE_URL, f"{DATASET}:{REVISION}")


def ensure_tweeteval_source(session: Session) -> DataSource:
    statement = insert(DataSource).values(id=SOURCE_ID, name=DATASET, dataset_version=REVISION,
        source_metadata={"dataset_card": "https://huggingface.co/datasets/cardiffnlp/tweet_eval",
                         "license": "CC BY 3.0; platform terms apply"})
    session.execute(statement.on_conflict_do_nothing(index_elements=["name", "dataset_version"]))
    source = session.scalar(select(DataSource).where(DataSource.name == DATASET, DataSource.dataset_version == REVISION))
    if source is None or source.id != SOURCE_ID:
        raise ValueError("Source identity is inconsistent with the pinned dataset")
    return source


def prepare_tweeteval_row(index: int, split: str, text: object, label: object) -> dict[str, Any]:
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("row index must be a non-negative integer")
    if split not in ("train", "validation", "test"):
        raise ValueError("invalid dataset split")
    value = validate_text(text)
    if "\x00" in value:
        raise ValueError("text must not contain NUL characters")
    row_key = f"{split}:{index}"
    return {"id": uuid.uuid5(SOURCE_ID, row_key), "source_id": SOURCE_ID,
            "source_record_key": row_key, "original_source_id": None,
            "dataset_split": split, "text": value, "original_timestamp": None,
            "ground_truth_label": validate_label(label)}


def insert_posts(session: Session, rows: Iterable[dict[str, Any]]) -> int:
    """Insert a validated batch without duplicating an existing source row."""
    values = list(rows)
    if not values:
        return 0
    unique = {}
    for value in values:
        key = (value["source_id"], value["source_record_key"])
        if key in unique and unique[key] != value:
            raise ValueError("Conflicting records in the ingestion batch")
        unique[key] = value
    statement = insert(Post).values(values).on_conflict_do_nothing(
        index_elements=["source_id", "source_record_key"]).returning(Post.id)
    inserted = len(session.scalars(statement).all())
    for source_id in {key[0] for key in unique}:
        keys = [key[1] for key in unique if key[0] == source_id]
        existing = session.scalars(select(Post).where(Post.source_id == source_id,
                                                     Post.source_record_key.in_(keys))).all()
        for post in existing:
            expected = unique[(post.source_id, post.source_record_key)]
            fields = ("id", "text", "dataset_split", "ground_truth_label", "original_source_id", "original_timestamp")
            if any(getattr(post, field) != expected[field] for field in fields):
                raise ValueError("Stored row conflicts with the pinned source record")
    return inserted


def get_post(session: Session, post_id: uuid.UUID) -> Post | None:
    return session.get(Post, post_id)


def list_posts(session: Session, *, source_id: uuid.UUID | None = None, split: str | None = None,
               limit: int = 50, offset: int = 0) -> list[Post]:
    query = select(Post)
    if source_id is not None:
        query = query.where(Post.source_id == source_id)
    if split is not None:
        query = query.where(Post.dataset_split == split)
    return list(session.scalars(query.order_by(Post.ingested_at, Post.id).limit(limit).offset(offset)))


def delete_post(session: Session, post_id: uuid.UUID) -> bool:
    return bool(session.execute(delete(Post).where(Post.id == post_id)).rowcount)


def delete_prediction(session: Session, prediction_id: uuid.UUID) -> bool:
    return bool(session.execute(delete(SentimentPrediction).where(
        SentimentPrediction.id == prediction_id)).rowcount)


def store_prediction(session: Session, *, post_id: uuid.UUID, model_id: str, label: str,
                     scores: dict[str, float], artifact_version: str) -> SentimentPrediction:
    if model_id not in ("distilbert", "logistic_regression") or label not in LABEL_NAMES:
        raise ValueError("invalid model or sentiment")
    if set(scores) != set(LABEL_NAMES) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
        raise ValueError("invalid class scores")
    if abs(sum(scores.values()) - 1) > 0.001 or scores[label] != max(scores.values()):
        raise ValueError("scores must sum to one and agree with the prediction")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact_version):
        raise ValueError("invalid artifact version")
    prediction = SentimentPrediction(post_id=post_id, model_id=model_id, sentiment=label,
        negative_score=scores["negative"], neutral_score=scores["neutral"], positive_score=scores["positive"],
        artifact_version=artifact_version)
    session.add(prediction)
    session.flush()
    return prediction


def count_posts(session: Session) -> int:
    return int(session.scalar(select(func.count()).select_from(Post)))


def list_sources(session: Session, *, limit: int = 100, offset: int = 0) -> list[DataSource]:
    return list(session.scalars(select(DataSource).order_by(DataSource.name, DataSource.dataset_version, DataSource.id)
                                .limit(limit).offset(offset)))


def explore_posts(session: Session, *, search: str | None = None, source_id: uuid.UUID | None = None,
                  split: str | None = None, model_id: str | None = None, sentiment: str | None = None,
                  limit: int = 20, offset: int = 0) -> dict:
    """Page posts and their latest matching prediction without duplicating posts."""
    conditions = []
    if search:
        conditions.append(Post.text.icontains(search, autoescape=True))
    if source_id:
        conditions.append(Post.source_id == source_id)
    if split:
        conditions.append(Post.dataset_split == split)
    prediction_filters = []
    if model_id:
        prediction_filters.append(SentimentPrediction.model_id == model_id)
    if sentiment:
        prediction_filters.append(SentimentPrediction.sentiment == sentiment)
    if prediction_filters:
        conditions.append(Post.predictions.any(and_(*prediction_filters)))
    count = int(session.scalar(select(func.count()).select_from(Post).where(*conditions)))
    latest = (select(SentimentPrediction.model_id, SentimentPrediction.sentiment,
                     SentimentPrediction.predicted_at)
              .where(SentimentPrediction.post_id == Post.id, *prediction_filters)
              .order_by(SentimentPrediction.predicted_at.desc(), SentimentPrediction.id.desc())
              .limit(1).correlate(Post).lateral("latest_prediction"))
    query = (select(Post, DataSource.name, latest.c.model_id, latest.c.sentiment, latest.c.predicted_at)
             .join(DataSource, Post.source_id == DataSource.id).outerjoin(latest, true())
             .where(*conditions).order_by(Post.ingested_at.desc(), Post.id)
             .limit(limit).offset(offset))
    items = [{"id": post.id, "source_id": post.source_id, "source_name": source_name,
              "dataset_split": post.dataset_split, "text": post.text,
              "original_timestamp": post.original_timestamp, "ingested_at": post.ingested_at,
              "model": model, "sentiment": label, "predicted_at": predicted_at}
             for post, source_name, model, label, predicted_at in session.execute(query)]
    return {"items": items, "total": count, "limit": limit, "offset": offset}
