"""Lazy, thread-safe model loading and integrity checks."""
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from api.config import ROOT, Settings
from api.inference import predict_batch
from api.logging_config import get_logger
from src.data.validation import LABEL_NAMES

logger = get_logger()
MODEL_IDS = ("distilbert", "logistic_regression")
MODEL_TYPES = {"distilbert": "DistilBERT sequence classifier", "logistic_regression": "TF-IDF + logistic regression"}
REQUIRED = {
    "distilbert": ("distilbert_sentiment/config.json", "distilbert_sentiment/model.safetensors",
                   "distilbert_sentiment/tokenizer.json", "distilbert_sentiment/tokenizer_config.json",
                   "distilbert_sentiment/vocab.txt", "distilbert_sentiment/special_tokens_map.json"),
    "logistic_regression": ("tfidf_logistic_regression.joblib", "tfidf_logistic_regression.metadata.json"),
}
FROZEN_CODE = {
    "distilbert": ("src/data/validation.py", "src/models/transformer_predict.py"),
    "logistic_regression": ("src/data/validation.py", "src/data/preprocessing.py", "src/models/features.py"),
}


class ModelUnavailable(Exception):
    """A model could not be loaded or its frozen artifacts failed verification."""


class PredictionFailed(Exception):
    """A loaded model could not produce a prediction."""


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._models: dict[str, Any] = {}
        self._artifact_versions: dict[str, str] = {}
        self._states = {name: "unloaded" for name in MODEL_IDS}
        self._load_locks = {name: threading.Lock() for name in MODEL_IDS}
        self._predict_locks = {name: threading.Lock() for name in MODEL_IDS}

    def _files_exist(self, model_id: str) -> bool:
        return ((self.settings.report_dir / "final_evaluation_manifest.json").is_file() and
                all((self.settings.model_dir / name).is_file() for name in REQUIRED[model_id]))

    def statuses(self) -> list[dict]:
        result = []
        for model_id in MODEL_IDS:
            available = self._files_exist(model_id)
            loaded = model_id in self._models
            state = self._states[model_id] if available or loaded else "missing"
            device = (str(self._models[model_id].device) if loaded and model_id == "distilbert"
                      else "cpu" if loaded else None)
            result.append({"id": model_id, "type": MODEL_TYPES[model_id],
                "supported_classes": list(LABEL_NAMES), "default": model_id == "distilbert",
                "available": available, "loaded": loaded, "state": state, "device": device})
        return result

    def _verify(self, model_id: str) -> None:
        if not self._files_exist(model_id):
            raise FileNotFoundError("Model files or frozen manifest are missing")
        manifest = json.loads((self.settings.report_dir / "final_evaluation_manifest.json").read_text(encoding="utf-8"))
        expected = manifest["sha256"]
        for name in REQUIRED[model_id]:
            key = "models/" + name
            if file_hash(self.settings.model_dir / name) != expected[key]:
                raise ValueError("Frozen model artifact hash mismatch")
        for key in FROZEN_CODE[model_id]:
            if file_hash(ROOT / key) != expected[key]:
                raise ValueError("Frozen inference code hash mismatch")
        model_key = ("models/distilbert_sentiment/model.safetensors" if model_id == "distilbert"
                     else "models/tfidf_logistic_regression.joblib")
        self._artifact_versions[model_id] = "sha256:" + expected[model_key]

    def _load(self, model_id: str) -> Any:
        self._verify(model_id)
        if model_id == "logistic_regression":
            from src.models.predict import load_model

            model = load_model(self.settings.model_dir / "tfidf_logistic_regression.joblib")
            if model.named_steps["classifier"].classes_.tolist() != [0, 1, 2]:
                raise ValueError("Unexpected classifier label mapping")
            return model
        from src.models.transformer_predict import TransformerSentiment

        return TransformerSentiment(self.settings.model_dir / "distilbert_sentiment",
                                    device=None if self.settings.device == "auto" else self.settings.device)

    def get(self, model_id: str) -> Any:
        if model_id not in MODEL_IDS:
            raise ModelUnavailable("Unknown model")
        with self._load_locks[model_id]:
            if model_id in self._models:
                return self._models[model_id]
            self._states[model_id] = "loading"
            start = time.perf_counter()
            try:
                model = self._load(model_id)
            except Exception as exc:
                self._states[model_id] = "error"
                logger.error("model_load_failed", extra={"model": model_id,
                    "duration_ms": round((time.perf_counter() - start) * 1000, 3),
                    "error_type": type(exc).__name__})
                raise ModelUnavailable("Model is unavailable") from exc
            self._models[model_id] = model
            self._states[model_id] = "ready"
            device = str(model.device) if model_id == "distilbert" else "cpu"
            logger.info("model_loaded", extra={"model": model_id, "device": device,
                "duration_ms": round((time.perf_counter() - start) * 1000, 3)})
            return model

    def artifact_version(self, model_id: str) -> str:
        """Return the version verified when the cached model was loaded."""
        self.get(model_id)
        return self._artifact_versions[model_id]

    def predict(self, model_id: str, texts: list[str]) -> tuple[list[dict], float]:
        model = self.get(model_id)
        with self._predict_locks[model_id]:
            start = time.perf_counter()
            try:
                predictions = predict_batch(model_id, model, texts)
            except Exception as exc:
                logger.error("prediction_failed", extra={"model": model_id,
                    "batch_size": len(texts), "error_type": type(exc).__name__})
                raise PredictionFailed("Prediction failed") from exc
            elapsed = (time.perf_counter() - start) * 1000
        logger.info("prediction_completed", extra={"model": model_id,
            "batch_size": len(texts), "duration_ms": round(elapsed, 3)})
        return predictions, elapsed
