"""Fast unit tests for configuration, validation and database failure behavior."""
import uuid

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.config import Settings
from api.main import create_app
from src.database.connection import DatabaseUnavailable
from src.database.repository import SOURCE_ID, prepare_tweeteval_row, store_prediction
from src.database.settings import DatabaseSettings


class FakeManager:
    def predict(self, model, texts):
        return ([{"sentiment": "positive", "class_index": 2, "model": model,
                  "scores": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}} for _ in texts], 1.0)


class BrokenProvider:
    def get(self):
        raise DatabaseUnavailable("private secret or connection details")

    def dispose(self):
        pass


def test_database_settings_reject_non_postgres_and_hide_password():
    settings = DatabaseSettings(database_url="postgresql+psycopg://user:secret@127.0.0.1:5432/sentiment")
    assert "secret" not in repr(settings)
    with pytest.raises(ValidationError):
        DatabaseSettings(database_url="sqlite:///example.db")


def test_tweeteval_row_identifiers_are_stable_and_original_metadata_is_absent():
    row = prepare_tweeteval_row(42, "train", "Good 🙂", 2)
    assert row["id"] == uuid.uuid5(SOURCE_ID, "train:42")
    assert row == prepare_tweeteval_row(42, "train", "Good 🙂", 2)
    assert row["original_source_id"] is None and row["original_timestamp"] is None
    assert row["id"] != prepare_tweeteval_row(42, "test", "Good 🙂", 2)["id"]


@pytest.mark.parametrize("index,split,text,label", [
    (-1, "train", "ok", 0), (0, "wrong", "ok", 0), (0, "train", "  ", 0),
    (0, "train", "a\x00b", 0), (0, "train", "ok", 8), (0, "train", "ok", True),
])
def test_invalid_ingestion_records_fail_early(index, split, text, label):
    with pytest.raises((ValueError, TypeError)):
        prepare_tweeteval_row(index, split, text, label)


def test_invalid_prediction_rejected_before_database_write():
    with pytest.raises(ValueError):
        store_prediction(None, post_id=uuid.uuid4(), model_id="distilbert", label="positive",
                         scores={"negative": 0.1, "neutral": 0.1, "positive": 0.1},
                         artifact_version="sha256:" + "a" * 64)


def test_prediction_still_works_when_database_is_unavailable(tmp_path):
    settings = Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu")
    with TestClient(create_app(settings, FakeManager(), BrokenProvider())) as client:
        prediction = client.post("/predict", json={"text": "example"})
        assert prediction.status_code == 200
        response = client.get("/analytics/overview")
        assert response.status_code == 503
        assert response.json() == {"detail": "Database is unavailable"}
        assert "secret" not in response.text
        assert client.get("/analytics/sentiment?model=unknown").status_code == 422
        assert client.get("/posts?limit=101").status_code == 422
        assert client.get("/posts?source_id=invalid").status_code == 422


def test_unconfigured_database_does_not_block_inference(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTIMENT_DATABASE_URL", raising=False)
    settings = Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu")
    with TestClient(create_app(settings, FakeManager())) as client:
        assert client.post("/predict", json={"text": "example"}).status_code == 200
        assert client.get("/analytics/overview").status_code == 503


def test_invalid_artifact_version_rejected():
    with pytest.raises(ValueError):
        store_prediction(None, post_id=uuid.uuid4(), model_id="distilbert", label="positive",
                         scores={"negative": 0.1, "neutral": 0.1, "positive": 0.8},
                         artifact_version="sha256:" + "z" * 64)
