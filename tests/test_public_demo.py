"""Public mode disables persistence and bounds anonymous prediction traffic."""
import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from api.config import ROOT, Settings
from api.main import create_app
from api.model_manager import FROZEN_CODE, REQUIRED
from deployment import artifacts
from scripts.prepare_space import prepare_space


class FakeManager:
    def predict(self, model, texts):
        return ([{"model": model, "sentiment": "positive", "class_index": 2,
                  "scores": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}} for _ in texts], 1.0)

    def statuses(self):
        return []


@pytest.fixture
def public_client(monkeypatch, tmp_path):
    monkeypatch.setenv("SENTIMENT_PUBLIC_MODE", "1")
    app = create_app(Settings(model_dir=tmp_path, report_dir=tmp_path, device="cpu"), FakeManager())
    with TestClient(app) as client:
        yield client


def test_public_routes_exclude_all_database_management(public_client):
    paths = public_client.get('/openapi.json').json()['paths']
    assert not any(path.startswith(('/posts', '/predictions', '/analytics', '/sources')) for path in paths)
    assert public_client.get('/posts').status_code == 404
    assert public_client.delete('/posts/00000000-0000-0000-0000-000000000000').status_code == 404
    assert public_client.get('/analytics/overview').status_code == 404


def test_public_input_validation_and_size_limit(public_client):
    assert public_client.post('/predict', json={'text': ' ', 'model': 'distilbert'}).status_code == 422
    assert public_client.post('/predict', content=b'x' * 1_000_001).status_code == 413
    response = public_client.post('/predict', json={'text': 'Good!', 'model': 'distilbert'})
    assert response.status_code == 200 and response.json()['sentiment'] == 'positive'
    assert 'access-control-allow-origin' not in response.headers


def test_public_rate_limit_is_shared_and_does_not_block_health(public_client):
    for _ in range(30):
        assert public_client.post('/predict', json={'text': 'ok'}).status_code == 200
    response = public_client.post('/predict/batch', json={'texts': ['ok']})
    assert response.status_code == 429 and response.headers['retry-after'] == '60'
    assert public_client.get('/health').status_code == 200


def test_artifact_download_requires_immutable_revision(monkeypatch):
    monkeypatch.setenv('SENTIMENT_MODEL_REPO', 'example/model')
    monkeypatch.setenv('SENTIMENT_MODEL_REVISION', 'main')
    monkeypatch.setattr(artifacts, 'snapshot_download', lambda **kwargs: pytest.fail('must not download'))
    with pytest.raises(ValueError, match='immutable'):
        artifacts.resolve_models()


def test_artifact_download_checks_hashes_before_model_loading(monkeypatch, tmp_path):
    expected = {}
    for filenames in REQUIRED.values():
        for name in filenames:
            path = tmp_path / 'bundle' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'test')
            expected['models/' + name] = hashlib.sha256(b'test').hexdigest()
    for files in FROZEN_CODE.values():
        for name in files:
            expected[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    report_dir = tmp_path / 'reports'
    report_dir.mkdir()
    (report_dir / 'final_evaluation_manifest.json').write_text(json.dumps({'sha256': expected}))
    monkeypatch.setattr(artifacts, 'ROOT', tmp_path)
    monkeypatch.setenv('SENTIMENT_MODEL_REPO', 'example/model')
    monkeypatch.setenv('SENTIMENT_MODEL_REVISION', 'a' * 40)
    monkeypatch.setattr(artifacts, 'snapshot_download', lambda **kwargs: str(tmp_path / 'bundle'))
    assert artifacts.resolve_models() == (tmp_path / 'bundle').resolve()
    (tmp_path / 'bundle' / REQUIRED['logistic_regression'][0]).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        artifacts.resolve_models()


def test_space_bundle_has_configuration_without_models_or_data(tmp_path):
    output = tmp_path / 'space'
    prepare_space(output)
    assert (output / 'Dockerfile').is_file()
    assert 'sdk: docker' in (output / 'README.md').read_text(encoding='utf-8')
    assert not (output / 'models').exists() and not (output / 'data').exists()
    assert (output / 'reports' / 'final_evaluation_manifest.json').is_file()
