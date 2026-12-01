"""API contract and failure tests using lightweight models."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from api.config import Settings
from api.main import create_app
from api.model_manager import ModelManager, ModelUnavailable, PredictionFailed
from src.data.validation import LABEL_NAMES


class FakeManager:
    def __init__(self):
        self.calls = []
        self.fail = None

    def statuses(self):
        return [{"id": name, "type": name, "supported_classes": list(LABEL_NAMES),
                 "default": name == "distilbert", "available": True, "loaded": False,
                 "state": "unloaded", "device": None}
                for name in ("distilbert", "logistic_regression")]

    def predict(self, model, texts):
        self.calls.append((model, texts))
        if self.fail:
            raise self.fail
        predictions = []
        for text in texts:
            label = "negative" if "bad" in text else "positive" if "good" in text else "neutral"
            scores = {name: 0.8 if name == label else 0.1 for name in LABEL_NAMES}
            predictions.append({"sentiment": label, "class_index": LABEL_NAMES.index(label),
                                "model": model, "scores": scores})
        return predictions, 1.25


@pytest.fixture
def setup(tmp_path):
    model_dir, report_dir = tmp_path / "models", tmp_path / "reports"
    model_dir.mkdir()
    report_dir.mkdir()
    metrics = {"accuracy": 0.5, "macro_f1": 0.4, "weighted_f1": 0.45}
    test = {"dataset_revision": "revision", "test_rows": 3,
            "metrics": {"distilbert": metrics, "logistic_regression": metrics}}
    benchmark = {"conditions": "example benchmark conditions", "transformer_artifact_bytes": 100,
                 "logistic_artifact_bytes": 10, "cases": {"transformer_cpu_batch_1": {
                     "median_ms_per_post": 2.0, "posts_per_second": 500}}}
    for name, data in (("final_test_results.json", test), ("model_inference_benchmark.json", benchmark),
                       ("final_evaluation_manifest.json", {"dataset": {"revision": "revision"}})):
        (report_dir / name).write_text(json.dumps(data), encoding="utf-8")
    settings = Settings(model_dir=model_dir, report_dir=report_dir, device="cpu")
    fake = FakeManager()
    with TestClient(create_app(settings, fake)) as client:
        yield client, fake, settings


def test_health_and_model_listing_show_server_and_readiness(setup):
    client, _, _ = setup
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert not health.json()["default_model_ready"] and not health.json()["all_models_ready"]
    models = client.get("/models").json()["models"]
    assert [entry["id"] for entry in models] == ["distilbert", "logistic_regression"]
    assert models[0]["default"] and not models[0]["loaded"]


def test_single_prediction_defaults_to_distilbert_and_preserves_text(setup):
    client, fake, _ = setup
    response = client.post("/predict", json={"text": "  good 😍  "})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "distilbert" and body["sentiment"] == "positive"
    assert body["class_index"] == 2 and body["scores"]["positive"] == 0.8
    assert body["inference_duration_ms"] == 1.25
    assert fake.calls == [("distilbert", ["  good 😍  "])]


def test_batch_selection_order_and_single_batch_call(setup):
    client, fake, _ = setup
    texts = ["good", "bad", "plain"]
    response = client.post("/predict/batch", json={"texts": texts, "model": "logistic_regression"})
    assert response.status_code == 200
    body = response.json()
    assert [item["sentiment"] for item in body["predictions"]] == ["positive", "negative", "neutral"]
    assert [item["class_index"] for item in body["predictions"]] == [2, 0, 1]
    assert fake.calls == [("logistic_regression", texts)]
    assert body["inference_duration_ms"] == 1.25


@pytest.mark.parametrize("endpoint,payload", [
    ("/predict", {}), ("/predict", {"text": ""}), ("/predict", {"text": "  \t"}),
    ("/predict", {"text": 42}), ("/predict", {"text": "a" * 5001}),
    ("/predict", {"text": "ok", "model": "wrong"}), ("/predict", {"text": "ok", "other": 1}),
    ("/predict/batch", {"texts": []}), ("/predict/batch", {"texts": ["ok", " "]}),
    ("/predict/batch", {"texts": ["ok"] * 33}), ("/predict/batch", {"texts": "not a list"}),
])
def test_invalid_input_returns_422_without_calling_model(setup, endpoint, payload):
    client, fake, _ = setup
    assert client.post(endpoint, json=payload).status_code == 422
    assert not fake.calls


def test_model_failure_is_sanitized(setup):
    client, fake, _ = setup
    fake.fail = ModelUnavailable("internal sensitive detail")
    response = client.post("/predict", json={"text": "sensitive user input"})
    assert response.status_code == 503
    assert response.json() == {"detail": "Selected model is unavailable"}
    fake.fail = PredictionFailed("internal failure")
    response = client.post("/predict", json={"text": "sensitive user input"})
    assert response.status_code == 500 and response.json() == {"detail": "Prediction failed"}


def test_comparison_uses_saved_reports(setup):
    client, _, _ = setup
    response = client.get("/models/compare")
    assert response.status_code == 200
    body = response.json()
    assert body["test_rows"] == 3 and body["dataset_revision"] == "revision"
    assert body["models"][0]["test_metrics"]["macro_f1"] == 0.4
    assert body["models"][0]["validation_latency"][0]["device"] == "cpu"


def test_missing_comparison_report_returns_503(setup):
    client, _, settings = setup
    (settings.report_dir / "final_test_results.json").unlink()
    assert client.get("/models/compare").status_code == 503


def test_docs_and_openapi_available(setup):
    client, _, _ = setup
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/models", "/models/compare", "/predict", "/predict/batch"} <= set(schema["paths"])
    example = schema["paths"]["/predict"]["post"]["responses"]["500"]["content"]["application/json"]["example"]
    assert example == {"detail": "Prediction failed"}


def test_model_manager_missing_files_return_503_without_text(tmp_path, monkeypatch):
    settings = Settings(model_dir=tmp_path / "missing", report_dir=tmp_path, device="cpu")
    manager = ModelManager(settings)
    events = []
    monkeypatch.setattr("api.model_manager.logger.error", lambda event, **kwargs: events.append((event, kwargs)))
    with TestClient(create_app(settings, manager)) as client:
        response = client.post("/predict", json={"text": "private text"})
        assert response.status_code == 503
        assert "private text" not in response.text
        assert client.get("/health").json()["models"][0]["state"] == "missing"
    assert "private text" not in str(events)


def test_concurrent_load_occurs_once(tmp_path, monkeypatch):
    manager = ModelManager(Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu"))
    lock = threading.Lock()
    calls = []
    instance = object()

    def load(_):
        with lock:
            calls.append(1)
        return instance

    monkeypatch.setattr(manager, "_load", load)
    with ThreadPoolExecutor(max_workers=8) as pool:
        models = list(pool.map(manager.get, ["logistic_regression"] * 16))
    assert len(calls) == 1 and all(model is instance for model in models)


def test_corrupt_frozen_artifact_fails_without_deserializing(tmp_path):
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    model_dir.mkdir()
    report_dir.mkdir()
    (model_dir / "tfidf_logistic_regression.joblib").write_bytes(b"not a valid model")
    (model_dir / "tfidf_logistic_regression.metadata.json").write_text("{}", encoding="utf-8")
    (report_dir / "final_evaluation_manifest.json").write_text(json.dumps({"sha256": {
        "models/tfidf_logistic_regression.joblib": "0" * 64,
        "models/tfidf_logistic_regression.metadata.json": "0" * 64}}), encoding="utf-8")
    manager = ModelManager(Settings(model_dir=model_dir, report_dir=report_dir, device="cpu"))
    with TestClient(create_app(manager.settings, manager)) as client:
        response = client.post("/predict", json={"text": "hello", "model": "logistic_regression"})
        assert response.status_code == 503
        assert client.get("/models").json()["models"][1]["state"] == "error"


def test_api_logs_do_not_include_text_or_exception_messages(tmp_path, monkeypatch):
    manager = ModelManager(Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu"))
    monkeypatch.setattr(manager, "get", lambda _: object())
    events = []
    monkeypatch.setattr("api.model_manager.logger.info", lambda event, **kwargs: events.append((event, kwargs)))
    monkeypatch.setattr("api.model_manager.logger.error", lambda event, **kwargs: events.append((event, kwargs)))
    monkeypatch.setattr("api.model_manager.predict_batch", lambda *_: [{
        "sentiment": "neutral", "class_index": 1, "model": "logistic_regression",
        "scores": {"negative": 0.1, "neutral": 0.8, "positive": 0.1}}])
    manager.predict("logistic_regression", ["private user text"])

    def fail(*_):
        raise ValueError("private user text")

    monkeypatch.setattr("api.model_manager.predict_batch", fail)
    with pytest.raises(PredictionFailed):
        manager.predict("logistic_regression", ["private user text"])
    assert "private user text" not in str(events)


def test_comparison_includes_saved_class_metrics_and_confusion_matrices():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    report = root / 'reports' / 'final_test_results.json'
    if not report.is_file():
        pytest.skip('Frozen evaluation reports are not present')
    with TestClient(create_app(Settings(model_dir=root / 'models', report_dir=root / 'reports', device='cpu'))) as client:
        response = client.get('/models/compare')
        assert response.status_code == 200
        body = response.json()
        assert body['test_rows'] == 12284 and body['validation_rows'] == 2000
        for model in body['models']:
            assert set(model['test_metrics']['per_class']) == {'negative', 'neutral', 'positive'}
            assert len(model['test_metrics']['confusion_matrix']) == 3
            assert len(model['validation_metrics']['confusion_matrix']) == 3
