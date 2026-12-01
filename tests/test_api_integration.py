"""Integration checks with local frozen artifacts; skipped when weights are absent."""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from src.data.validation import LABEL_NAMES

ROOT = Path(__file__).resolve().parents[1]


def test_both_frozen_models_predict_on_cpu_without_fitting(monkeypatch):
    paths = [ROOT / "models" / "tfidf_logistic_regression.joblib",
             ROOT / "models" / "distilbert_sentiment" / "model.safetensors",
             ROOT / "reports" / "final_evaluation_manifest.json"]
    if not all(path.is_file() for path in paths):
        pytest.skip("Local frozen model artifacts are not present")
    from sklearn.pipeline import Pipeline
    from transformers import DistilBertForSequenceClassification

    def no_fit(*args, **kwargs):
        raise AssertionError("Model fitting is forbidden during API serving")

    original_train = DistilBertForSequenceClassification.train

    def eval_only(self, mode=True):
        if mode:
            raise AssertionError("Training mode is forbidden during API serving")
        return original_train(self, mode)

    monkeypatch.setattr(Pipeline, "fit", no_fit)
    monkeypatch.setattr(DistilBertForSequenceClassification, "train", eval_only)
    settings = Settings(model_dir=ROOT / "models", report_dir=ROOT / "reports", device="cpu")
    with TestClient(create_app(settings)) as client:
        initial = client.get("/health").json()
        assert not initial["default_model_ready"] and not initial["all_models_ready"]
        texts = ["I love this!", "This is terrible."]
        for model_id in ("distilbert", "logistic_regression"):
            result = client.post("/predict/batch", json={"texts": texts, "model": model_id})
            assert result.status_code == 200, result.text
            predictions = result.json()["predictions"]
            assert len(predictions) == len(texts)
            one = client.post("/predict", json={"text": texts[0], "model": model_id})
            assert one.status_code == 200
            assert one.json()["sentiment"] == predictions[0]["sentiment"]
            assert one.json()["scores"] == pytest.approx(predictions[0]["scores"], abs=1e-5)
            for item in predictions:
                assert item["model"] == model_id
                assert item["class_index"] == LABEL_NAMES.index(item["sentiment"])
                assert set(item["scores"]) == set(LABEL_NAMES)
                assert sum(item["scores"].values()) == pytest.approx(1.0, abs=1e-5)
        health = client.get("/health").json()
        assert health["default_model_ready"] and health["all_models_ready"]
        assert all(model["device"] == "cpu" and model["state"] == "ready" for model in health["models"])
