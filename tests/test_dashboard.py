"""Dashboard client, CSV, and analytics transformation tests."""
import httpx
import pandas as pd
import pytest

from api.database_schemas import SentimentCounts
from dashboard import charts
from dashboard.client import APIClient, APIError
from dashboard.data import batch_frame, distribution, parse_csv, safe_csv, validate_texts


def test_client_prediction_validates_model_and_response():
    def handler(request):
        assert request.url.path == "/predict" and request.method == "POST"
        return httpx.Response(200, json={"sentiment": "positive", "class_index": 2,
            "model": "distilbert", "scores": {"negative": 0.1, "neutral": 0.1, "positive": 0.8},
            "inference_duration_ms": 4.0})
    client = APIClient("http://localhost:8000", transport=httpx.MockTransport(handler))
    assert client.predict("great", "distilbert").sentiment == "positive"
    with pytest.raises(APIError, match="different model"):
        client.predict("great", "logistic_regression")
    client.close()


def test_client_rejects_invalid_payload_and_handles_errors():
    invalid = APIClient("http://localhost", transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"sentiment": "positive"})))
    with pytest.raises(APIError, match="unexpected response"):
        invalid.predict("x", "distilbert")
    unavailable = APIClient("http://localhost", transport=httpx.MockTransport(
        lambda _: httpx.Response(503, json={"detail": "Database is unavailable"})))
    with pytest.raises(APIError, match="PostgreSQL"):
        unavailable.overview()
    with pytest.raises(ValueError):
        APIClient("http://user:secret@localhost:8000")
    invalid.close()
    unavailable.close()


def test_client_connection_and_timeout_errors_are_user_facing():
    def offline(request):
        raise httpx.ConnectError("private internal detail", request=request)
    client = APIClient("http://localhost", transport=httpx.MockTransport(offline))
    with pytest.raises(APIError, match="Cannot reach FastAPI") as exc:
        client.health()
    assert "private internal detail" not in str(exc.value)
    client.close()


def test_csv_validation_preserves_strings_and_rejects_invalid_data():
    assert parse_csv(b'text,other\n"good, nice",x\nNA,y\n') == ["good, nice", "NA"]
    for invalid in (b'', b'wrong\nabc\n', b'text\n"   "\n', b'\xff'):
        with pytest.raises(ValueError):
            parse_csv(invalid)
    with pytest.raises(ValueError):
        parse_csv(b'text\n' + b'x' * 1000001)
    with pytest.raises(ValueError):
        validate_texts(["hello"] * 33)
    with pytest.raises(ValueError):
        validate_texts(["x" * 5001])


def test_export_prevents_spreadsheet_formula_execution():
    frame = pd.DataFrame({"text": ["=1+1", " +SUM(A1)", "normal", "@name"]})
    result = pd.read_csv(__import__('io').BytesIO(safe_csv(frame)), dtype=str)
    assert result['text'].tolist() == ["'=1+1", "' +SUM(A1)", "normal", "'@name"]


def test_distribution_uses_prediction_events_and_handles_empty():
    empty = SentimentCounts(basis="prediction_events", items=[])
    counts, percentages = distribution(empty.items)
    assert sum(counts.values()) == 0 and all(value == 0 for value in percentages.values())
    items = SentimentCounts(basis="prediction_events", items=[
        {"sentiment": "positive", "count": 2}, {"sentiment": "negative", "count": 1}])
    counts, percentages = distribution(items.items)
    assert counts['positive'] == 2 and percentages['positive'] == pytest.approx(200/3)
    assert charts.sentiment_chart(counts).data


def test_batch_frame_keeps_input_order():
    from api.schemas import BatchPredictionResponse
    response = BatchPredictionResponse.model_validate({"model": "distilbert", "inference_duration_ms": 3,
        "predictions": [{"model": "distilbert", "sentiment": "negative", "class_index": 0,
                         "scores": {"negative": 0.8, "neutral": 0.1, "positive": 0.1}},
                        {"model": "distilbert", "sentiment": "positive", "class_index": 2,
                         "scores": {"negative": 0.1, "neutral": 0.1, "positive": 0.8}}]})
    frame = batch_frame(["first", "second"], response)
    assert frame['text'].tolist() == ["first", "second"]
    assert frame['sentiment'].tolist() == ["negative", "positive"]
    with pytest.raises(ValueError):
        batch_frame(["only one"], response)
