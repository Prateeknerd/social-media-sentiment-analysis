"""SQL aggregations of prediction events, with shared parameterized filters."""
import uuid

from sqlalchemy import func, select, text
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


# A small transparent function-word list for descriptive counts, not model preprocessing.
STOPWORDS = ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it",
             "of", "on", "or", "the", "to", "was", "were", "with", "http", "https", "user"]


def keywords(session: Session, *, kind: str = "word", sentiment: str | None = None,
             model_id: str | None = None, source_id: uuid.UUID | None = None,
             split: str | None = None, limit: int = 20) -> list[dict]:
    """Count word or hashtag occurrences in distinct stored posts using PostgreSQL."""
    if kind not in ("word", "hashtag"):
        raise ValueError("invalid token kind")
    clauses = []
    params = {"pattern": r"(#[[:alnum:]_]+)" if kind == "hashtag" else r"([[:alpha:]][[:alnum:]_']*)",
              "strip": r"https?://[^[:space:]]+|www\.[^[:space:]]+|@[[:alnum:]_]+",
              "stopwords": STOPWORDS if kind == "word" else [], "limit": limit}
    if source_id is not None:
        clauses.append("p.source_id = :source_id")
        params["source_id"] = source_id
    if split is not None:
        clauses.append("p.dataset_split = :split")
        params["split"] = split
    pred_clauses = ["sp.post_id = p.id"]
    if model_id is not None:
        pred_clauses.append("sp.model_id = :model_id")
        params["model_id"] = model_id
    if sentiment is not None:
        pred_clauses.append("sp.sentiment = :sentiment")
        params["sentiment"] = sentiment
    if model_id is not None or sentiment is not None:
        clauses.append("EXISTS (SELECT 1 FROM sentiment_predictions sp WHERE " + " AND ".join(pred_clauses) + ")")
    where = " AND ".join(clauses) if clauses else "TRUE"
    query = text("""
        SELECT lower(tokens.value[1]) AS token, count(*) AS frequency
        FROM posts p
        CROSS JOIN LATERAL regexp_matches(regexp_replace(p.text, :strip, ' ', 'gi'), :pattern, 'g') AS tokens(value)
        WHERE """ + where + """
          AND length(tokens.value[1]) >= 2
          AND lower(tokens.value[1]) <> ALL(CAST(:stopwords AS text[]))
        GROUP BY lower(tokens.value[1])
        ORDER BY frequency DESC, token ASC
        LIMIT :limit
    """)
    return [{"token": row[0], "frequency": row[1]} for row in session.execute(query, params)]
