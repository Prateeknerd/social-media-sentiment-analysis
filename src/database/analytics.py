"""SQL aggregations of prediction events, with shared parameterized filters."""
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.database.models import DataSource, Post
from src.database.models import SentimentPrediction as Prediction


def _base(model_id: str | None, source_id: uuid.UUID | None, split: str | None):
    conditions = []
    if model_id is not None:
        conditions.append(Prediction.model_id == model_id)
    if source_id is not None:
        conditions.append(Post.source_id == source_id)
    if split is not None:
        conditions.append(Post.dataset_split == split)
    return conditions


def overview(session: Session, *, model_id=None, source_id=None, split=None) -> dict:
    # One statement gives totals and the mode a consistent PostgreSQL snapshot.
    base = (select(Prediction.post_id.label("post_id"), Prediction.sentiment.label("sentiment"))
            .join(Post, Prediction.post_id == Post.id)
            .where(*_base(model_id, source_id, split)).subquery())
    most_common = (select(base.c.sentiment).group_by(base.c.sentiment)
                   .order_by(func.count().desc(), base.c.sentiment).limit(1).correlate(None).scalar_subquery())
    total, posts, mode = session.execute(
        select(func.count(), func.count(func.distinct(base.c.post_id)), most_common).select_from(base)).one()
    return {"basis": "prediction_events", "total_predictions": total, "total_analyzed_posts": posts,
            "most_frequent_sentiment": mode}


def sentiment_counts(session: Session, *, model_id=None, source_id=None, split=None) -> list[dict]:
    rows = session.execute(select(Prediction.sentiment, func.count(Prediction.id).label("count"))
        .join(Post, Prediction.post_id == Post.id).where(*_base(model_id, source_id, split))
        .group_by(Prediction.sentiment).order_by(Prediction.sentiment)).all()
    return [{"sentiment": row[0], "count": row[1]} for row in rows]


def breakdown(session: Session, dimension: str, *, model_id=None, source_id=None, split=None,
              limit: int = 50, offset: int = 0) -> list[dict]:
    if dimension == "sources":
        columns = (DataSource.id, DataSource.name, DataSource.dataset_version)
    elif dimension == "models":
        columns = (Prediction.model_id, Prediction.artifact_version)
    elif dimension == "splits":
        columns = (Post.dataset_split,)
    else:
        raise ValueError("invalid breakdown dimension")
    query = (select(*columns, Prediction.sentiment, func.count(Prediction.id).label("count"))
        .join(Post, Prediction.post_id == Post.id).join(DataSource, Post.source_id == DataSource.id)
        .where(*_base(model_id, source_id, split)).group_by(*columns, Prediction.sentiment)
        .order_by(*columns, Prediction.sentiment).limit(limit).offset(offset))
    rows = session.execute(query).all()
    if dimension == "sources":
        return [{"source_id": row[0], "source_name": row[1], "dataset_version": row[2],
                 "sentiment": row[3], "count": row[4]} for row in rows]
    if dimension == "models":
        return [{"model_id": row[0], "artifact_version": row[1], "sentiment": row[2], "count": row[3]} for row in rows]
    return [{"split": row[0], "sentiment": row[1], "count": row[2]} for row in rows]
