"""Real PostgreSQL tests. Only run against an explicitly confirmed local test database."""
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from api.config import Settings
from api.main import create_app
from api.model_manager import ModelUnavailable
from scripts.ingest_tweeteval import ingest
from src.database import analytics, repository
from src.database.connection import Database
from src.database.models import DataSource, Post, SentimentPrediction

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def test_database_url():
    url = os.environ.get("SENTIMENT_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set SENTIMENT_TEST_DATABASE_URL and SENTIMENT_TEST_DATABASE_CONFIRM for isolated PostgreSQL tests")
    parsed = make_url(url)
    if (parsed.drivername != "postgresql+psycopg" or parsed.database != "sentiment_test"
        or parsed.host not in ("127.0.0.1", "localhost", "::1")
        or os.environ.get("SENTIMENT_TEST_DATABASE_CONFIRM") != "sentiment_test"):
        pytest.fail("Refusing destructive test cleanup outside an explicitly confirmed local sentiment_test database")
    return url


@pytest.fixture
def db(test_database_url):
    database = Database(test_database_url)
    def clean():
        with database.session() as session:
            assert session.scalar(text("SELECT current_database()")) == "sentiment_test"
            assert session.scalar(text("SELECT version_num FROM alembic_version")) == "0001_initial"
            session.execute(text("TRUNCATE TABLE sentiment_predictions, posts, data_sources"))
    clean()
    yield database
    clean()
    database.dispose()


def row(i, split="train"):
    return repository.prepare_tweeteval_row(i, split, f"post {split} {i}", i % 3)


def version(char):
    return "sha256:" + char * 64


def store(session, post, model, sentiment, scores, char="a"):
    return repository.store_prediction(session, post_id=post.id, model_id=model, label=sentiment,
        scores=dict(zip(("negative", "neutral", "positive"), scores, strict=True)), artifact_version=version(char))


def test_migration_duplicate_insert_and_missing_original_metadata(db):
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        batch = [row(0), row(1), row(2, "validation")]
        assert repository.insert_posts(session, batch) == 3
        assert repository.insert_posts(session, batch) == 0
    with db.session() as session:
        posts = repository.list_posts(session)
        assert len(posts) == 3
        assert {p.dataset_split for p in posts} == {"train", "validation"}
        assert all(p.original_timestamp is None and p.original_source_id is None for p in posts)
        assert all(p.ingested_at is not None for p in posts)


def test_constraints_and_transaction_rollback(db):
    with pytest.raises(IntegrityError), db.session() as session:
        repository.ensure_tweeteval_source(session)
        session.add(Post(id=uuid.uuid4(), source_id=repository.SOURCE_ID, source_record_key="bad",
                         text="valid", dataset_split="train", ground_truth_label=9))
        session.flush()
    with db.session() as session:
        assert session.scalar(select(func.count()).select_from(DataSource)) == 0
        assert session.scalar(select(func.count()).select_from(Post)) == 0
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        repository.insert_posts(session, [row(1)])
    with pytest.raises(IntegrityError), db.session() as session:
        session.add(SentimentPrediction(post_id=row(1)["id"], model_id="distilbert", sentiment="positive",
            negative_score=0.1, neutral_score=0.1, positive_score=1.3, artifact_version=version("a")))
        session.flush()
    with db.session() as session:
        assert session.scalar(select(func.count()).select_from(SentimentPrediction)) == 0


def test_crud_and_sql_analytics_filters_and_cascade(db):
    other_id = uuid.uuid4()
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        repository.insert_posts(session, [row(0), row(1, "validation")])
        other = DataSource(id=other_id, name="example", dataset_version="1", source_metadata={})
        session.add(other)
        session.flush()
        post = Post(id=uuid.uuid4(), source_id=other_id, source_record_key="example:1", text="example",
                    original_timestamp=datetime(2020, 1, 1, tzinfo=UTC))
        session.add(post)
        session.flush()
        first = repository.get_post(session, row(0)["id"])
        second = repository.get_post(session, row(1, "validation")["id"])
        store(session, first, "distilbert", "positive", (0.1, 0.2, 0.7))
        store(session, first, "logistic_regression", "negative", (0.8, 0.1, 0.1), "b")
        store(session, second, "distilbert", "positive", (0.1, 0.1, 0.8))
        store(session, post, "distilbert", "neutral", (0.1, 0.8, 0.1))
        other_post_id = post.id
    with db.session() as session:
        total = analytics.overview(session)
        assert total == {"basis": "prediction_events", "total_predictions": 4,
                         "total_analyzed_posts": 3, "most_frequent_sentiment": "positive"}
        assert analytics.sentiment_counts(session) == [
            {"sentiment": "negative", "count": 1}, {"sentiment": "neutral", "count": 1},
            {"sentiment": "positive", "count": 2}]
        assert analytics.overview(session, model_id="distilbert")["total_predictions"] == 3
        assert analytics.overview(session, source_id=other_id)["total_predictions"] == 1
        assert analytics.overview(session, split="validation")["total_predictions"] == 1
        assert len(analytics.breakdown(session, "models")) == 3
        assert len(analytics.breakdown(session, "sources", limit=1)) == 1
        assert {r["split"] for r in analytics.breakdown(session, "splits")} == {"train", "validation", None}
        assert repository.get_post(session, other_post_id).original_timestamp == datetime(2020, 1, 1, tzinfo=UTC)
        assert repository.delete_post(session, row(0)["id"])
    with db.session() as session:
        assert analytics.overview(session)["total_predictions"] == 2
        assert analytics.overview(session)["total_analyzed_posts"] == 2
        assert not repository.delete_post(session, uuid.uuid4())


def test_small_real_ingestion_is_idempotent(db, test_database_url, monkeypatch):
    if not (ROOT / "data" / "raw" / f"tweet_eval_sentiment_{repository.REVISION}" / "train").is_dir():
        pytest.skip("Pinned TweetEval data is not present locally")
    monkeypatch.setenv("SENTIMENT_DATABASE_URL", test_database_url)
    first = ingest("train", 0, 3, 2)
    second = ingest("train", 0, 3, 2)
    assert first["inserted"] == 3 and second["inserted"] == 0 and second["already_present"] == 3
    with db.session() as session:
        assert session.scalar(select(func.count()).select_from(Post)) == 3


class FakeManager:
    def __init__(self):
        self.fail = False
        self.calls = []

    def predict(self, model, texts):
        self.calls.append((model, len(texts)))
        if self.fail:
            raise ModelUnavailable("internal model details")
        return ([{"sentiment": "positive", "class_index": 2, "model": model,
                  "scores": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}} for _ in texts], 2.0)

    def artifact_version(self, model):
        return version("a")


class FixedProvider:
    def __init__(self, db):
        self.db = db

    def get(self):
        return self.db

    def dispose(self):
        pass


def test_api_opt_in_persistence_analytics_and_deletion(db, tmp_path):
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        repository.insert_posts(session, [row(0)])
    manager = FakeManager()
    settings = Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu")
    with TestClient(create_app(settings, manager, FixedProvider(db))) as client:
        assert client.post("/predict", json={"text": "private request"}).status_code == 200
        assert client.post("/predict/batch", json={"texts": ["a", "b"]}).status_code == 200
        assert client.get("/analytics/overview").json()["total_predictions"] == 0
        listing = client.get("/posts?split=train&limit=2").json()
        assert len(listing["items"]) == 1 and "text" not in listing["items"][0]
        post_id = listing["items"][0]["id"]
        assert listing["items"][0]["original_timestamp"] is None
        assert client.post(f"/posts/{post_id}/predictions", json={"text": "unwanted"}).status_code == 422
        manager.fail = True
        assert client.post(f"/posts/{post_id}/predictions", json={}).status_code == 503
        assert client.get("/analytics/overview").json()["total_predictions"] == 0
        manager.fail = False
        stored = client.post(f"/posts/{post_id}/predictions", json={"model": "distilbert"})
        assert stored.status_code == 201, stored.text
        assert stored.json()["artifact_version"] == version("a")
        assert client.get("/analytics/overview?model=distilbert").json()["total_analyzed_posts"] == 1
        assert client.get("/analytics/sentiment?split=train").json()["items"] == [{"sentiment": "positive", "count": 1}]
        assert len(client.get("/analytics/sources").json()["items"]) == 1
        assert len(client.get("/analytics/models").json()["items"]) == 1
        assert len(client.get("/analytics/splits").json()["items"]) == 1
        assert client.get("/analytics/overview?model=logistic_regression").json()["total_predictions"] == 0
        prediction_id = stored.json()["id"]
        assert client.delete(f"/predictions/{prediction_id}").status_code == 204
        assert client.delete(f"/predictions/{prediction_id}").status_code == 404
        assert len(client.get("/posts").json()["items"]) == 1
        assert client.get("/analytics/overview").json()["total_predictions"] == 0
        assert client.post(f"/posts/{post_id}/predictions", json={}).status_code == 201
        assert client.delete(f"/posts/{post_id}").status_code == 204
        assert client.get("/analytics/overview").json()["total_predictions"] == 0
        assert client.delete(f"/posts/{post_id}").status_code == 404
        assert client.post(f"/posts/{post_id}/predictions", json={}).status_code == 404


def test_reingestion_conflict_rolls_back_without_changing_post(db):
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        repository.insert_posts(session, [row(0)])
    changed = {**row(0), "text": "different source content"}
    with pytest.raises(ValueError), db.session() as session:
        repository.insert_posts(session, [changed, row(1)])
    with db.session() as session:
        assert repository.get_post(session, row(0)["id"]).text == "post train 0"
        assert repository.get_post(session, row(1)["id"]) is None


def test_unreachable_postgres_does_not_break_plain_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTIMENT_DATABASE_URL", "postgresql+psycopg://unused:unused@127.0.0.1:1/sentiment_test")
    settings = Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu")
    with TestClient(create_app(settings, FakeManager())) as client:
        assert client.post("/predict", json={"text": "example"}).status_code == 200
        response = client.get("/analytics/overview")
        assert response.status_code == 503 and response.json() == {"detail": "Database is unavailable"}


def test_dashboard_search_filters_and_keyword_counts_use_distinct_posts(db, tmp_path):
    with db.session() as session:
        repository.ensure_tweeteval_source(session)
        records = [
            {**row(10), "text": "Bright #Joy smiles 100%"},
            {**row(11), "text": "Bright #Joy rain"},
            {**row(12), "text": "Bright #Sad sad"},
        ]
        repository.insert_posts(session, records)
        a = repository.get_post(session, records[0]["id"])
        c = repository.get_post(session, records[2]["id"])
        store(session, a, "distilbert", "positive", (0.1, 0.1, 0.8))
        store(session, a, "distilbert", "positive", (0.1, 0.1, 0.8))
        store(session, a, "logistic_regression", "negative", (0.8, 0.1, 0.1), "b")
        store(session, c, "distilbert", "negative", (0.8, 0.1, 0.1))
    settings = Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu")
    with TestClient(create_app(settings, FakeManager(), FixedProvider(db))) as client:
        assert client.get('/posts/count').json()['total_stored_posts'] == 3
        assert len(client.get('/sources').json()['items']) == 1
        search = client.post('/posts/search', json={'q': '100%', 'limit': 1}).json()
        assert search['total'] == 1 and search['items'][0]['id'] == str(records[0]['id'])
        filtered = client.post('/posts/search', json={'model': 'distilbert', 'sentiment': 'negative'}).json()
        assert filtered['total'] == 1 and filtered['items'][0]['id'] == str(records[2]['id'])
        counts = client.get('/analytics/keywords', params={'sentiment': 'positive'}).json()
        words = {item['token']: item['frequency'] for item in counts['items']}
        assert words['bright'] == 1
        hashtags = client.get('/analytics/keywords', params={'kind': 'hashtag'}).json()
        assert {item['token']: item['frequency'] for item in hashtags['items']} == {'#joy': 2, '#sad': 1}
        assert client.post('/posts/search', json={'limit': 51}).status_code == 422
