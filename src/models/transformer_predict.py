"""Raw-text inference for a fine-tuned Hugging Face sentiment model."""
from collections.abc import Sequence
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.validation import LABEL_NAMES, validate_text


class TransformerSentiment:
    """Load a local model once and return uncalibrated softmax scores."""

    def __init__(self, model_dir: str | Path, *, device: str | None = None, max_length: int | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.max_length = max_length if max_length is not None else getattr(
            self.model.config, "sentiment_max_length", 128
        )
        if self.max_length < 2:
            raise ValueError("max_length must be at least 2")
        expected = {str(i): label for i, label in enumerate(LABEL_NAMES)}
        actual = {str(i): str(label).lower() for i, label in self.model.config.id2label.items()}
        if actual != expected:
            raise ValueError(f"Unexpected model label mapping: {actual}")

    @torch.inference_mode()
    def predict_batch(self, texts: Sequence[str], *, batch_size: int = 8) -> list[dict]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise TypeError("texts must be a sequence of strings")
        if not texts:
            raise ValueError("texts must not be empty")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        cleaned = [validate_text(text) for text in texts]
        results = []
        for start in range(0, len(cleaned), batch_size):
            encoded = self.tokenizer(cleaned[start:start + batch_size], return_tensors="pt",
                padding=True, truncation=True, max_length=self.max_length)
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            scores = torch.softmax(self.model(**encoded).logits.float(), dim=-1).cpu().tolist()
            for values in scores:
                index = max(range(len(values)), key=values.__getitem__)
                results.append({"label": LABEL_NAMES[index],
                    "scores": dict(zip(LABEL_NAMES, values, strict=True))})
        return results

    def predict_one(self, text: str) -> dict:
        return self.predict_batch([text])[0]
