"""A small typed HTTP client; never imports or invokes model code."""
from typing import TypeVar
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ValidationError

from api.database_schemas import (
    KeywordsResponse,
    ModelsBreakdown,
    Overview,
    PostCount,
    PostExploreResponse,
    SentimentCounts,
    SourceList,
    SourcesBreakdown,
    SplitsBreakdown,
)
from api.schemas import (
    BatchPredictionResponse,
    ComparisonResponse,
    HealthResponse,
    SinglePredictionResponse,
)

T = TypeVar("T", bound=BaseModel)


class APIError(Exception):
    """Safe, user-facing error from the API client."""


class APIClient:
    def __init__(self, base_url: str, *, transport: httpx.BaseTransport | None = None):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment):
            raise ValueError("API URL must be an HTTP(S) URL without credentials, query, or fragment")
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=httpx.Timeout(120, connect=5), transport=transport)

    def close(self) -> None:
        self._client.close()

    def request(self, method: str, path: str, schema: type[T], *, params: dict | None = None,
                payload: dict | None = None) -> T:
        try:
            response = self._client.request(method, path, params=params, json=payload)
        except httpx.TimeoutException as exc:
            raise APIError("The API request timed out. Try again or check the model and database.") from exc
        except httpx.RequestError as exc:
            raise APIError("Cannot reach FastAPI. Start the backend and check the configured API URL.") from exc
        if response.status_code >= 400:
            if response.status_code == 422:
                message = "The API rejected the input. Check the text, model, and batch limits."
            elif response.status_code == 429:
                message = "The demo is busy or its shared prediction limit was reached. Please try again later."
            elif response.status_code == 413:
                message = "The request is too large. Reduce the text or batch size."
            elif response.status_code == 503:
                try:
                    detail = response.json().get("detail")
                except (ValueError, AttributeError):
                    detail = None
                known = {"Database is unavailable": "PostgreSQL is unavailable or not configured.",
                         "Selected model is unavailable": "The selected model could not be loaded.",
                         "Saved comparison reports are unavailable": "The saved evaluation reports are unavailable."}
                message = known.get(detail, "The requested service is unavailable.")
            else:
                message = f"The API could not complete the request (HTTP {response.status_code})."
            raise APIError(message)
        try:
            return schema.model_validate(response.json())
        except (ValidationError, ValueError, TypeError) as exc:
            raise APIError("The API returned an unexpected response. Check the backend version.") from exc

    def health(self): return self.request("GET", "/health", HealthResponse)
    def post_count(self): return self.request("GET", "/posts/count", PostCount)
    def overview(self): return self.request("GET", "/analytics/overview", Overview)
    def sentiment(self): return self.request("GET", "/analytics/sentiment", SentimentCounts)
    def comparison(self): return self.request("GET", "/models/compare", ComparisonResponse)
    def predict(self, text: str, model: str):
        result = self.request("POST", "/predict", SinglePredictionResponse, payload={"text": text, "model": model})
        if result.model != model:
            raise APIError("The API returned a different model than requested.")
        return result
    def predict_batch(self, texts: list[str], model: str):
        result = self.request("POST", "/predict/batch", BatchPredictionResponse, payload={"texts": texts, "model": model})
        if result.model != model or len(result.predictions) != len(texts):
            raise APIError("The API returned an unexpected batch response.")
        return result
    def search(self, payload: dict): return self.request("POST", "/posts/search", PostExploreResponse, payload=payload)
    def keywords(self, params: dict): return self.request("GET", "/analytics/keywords", KeywordsResponse, params=params)

    def pages(self, path: str, schema: type[T], *, params: dict | None = None, max_pages: int = 10) -> tuple[list, bool]:
        items = []
        for page in range(max_pages):
            query = {**(params or {}), "limit": 100, "offset": page * 100}
            response = self.request("GET", path, schema, params=query)
            items.extend(response.items)
            if len(response.items) < 100:
                return items, False
        return items, True

    def sources(self): return self.pages("/sources", SourceList)
    def source_breakdown(self): return self.pages("/analytics/sources", SourcesBreakdown)
    def model_breakdown(self): return self.pages("/analytics/models", ModelsBreakdown)
    def split_breakdown(self): return self.pages("/analytics/splits", SplitsBreakdown)
