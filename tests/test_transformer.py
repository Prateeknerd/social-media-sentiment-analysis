"""Transformer inference tests use a tiny locally created model, not the benchmark data."""
import pytest
import torch
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
)

from src.data.validation import LABEL_NAMES
from src.models.transformer_predict import TransformerSentiment


@pytest.fixture(scope="module")
def tiny_model_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny_transformer")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "not", "user", "@", "!"]
    (path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = DistilBertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(path)
    config = DistilBertConfig(vocab_size=len(vocab), dim=32, hidden_dim=64,
        n_layers=1, n_heads=4, max_position_embeddings=128, num_labels=3,
        id2label=dict(enumerate(LABEL_NAMES)), label2id={name: i for i, name in enumerate(LABEL_NAMES)})
    DistilBertForSequenceClassification(config).save_pretrained(path)
    return path


@pytest.fixture
def model(tiny_model_dir):
    return TransformerSentiment(tiny_model_dir, device="cpu")


def test_cpu_model_load_and_single_inference(model):
    result = model.predict_one("good!")
    assert model.device.type == "cpu"
    assert result["label"] in LABEL_NAMES
    assert set(result["scores"]) == set(LABEL_NAMES)
    assert sum(result["scores"].values()) == pytest.approx(1.0)


def test_batch_matches_individual_predictions(model):
    texts = ["good", "not good", "bad!"]
    batch = model.predict_batch(texts, batch_size=2)
    assert len(batch) == 3
    for text, result in zip(texts, batch, strict=True):
        assert model.predict_one(text)["scores"] == pytest.approx(result["scores"], abs=1e-6)


def test_tokenizer_receives_raw_text_without_traditional_normalization(model):
    text = "@user not good!"
    tokens = model.tokenizer.tokenize(text)
    assert "@" in tokens and "user" in tokens and "not" in tokens
    assert model.predict_one(text)["label"] in LABEL_NAMES


@pytest.mark.parametrize("value,exception", [([], ValueError), ([" "], ValueError),
    ([None], TypeError), ("single", TypeError), (None, TypeError)])
def test_invalid_batch_inputs(model, value, exception):
    with pytest.raises(exception):
        model.predict_batch(value)


def test_auto_device_falls_back_to_cpu(tiny_model_dir, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    instance = TransformerSentiment(tiny_model_dir)
    assert instance.device.type == "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        TransformerSentiment(tiny_model_dir, device="cuda")


def test_invalid_batch_size(model):
    with pytest.raises(ValueError):
        model.predict_batch(["good"], batch_size=0)



def test_training_tokenization_matches_saved_tokenizer(tiny_model_dir):
    from datasets import Dataset
    from transformers import AutoTokenizer

    from scripts.train_transformer import tokenized_dataset

    tokenizer = AutoTokenizer.from_pretrained(tiny_model_dir, local_files_only=True)
    raw = Dataset.from_dict({"text": ["good bad good bad good bad", "not good"], "label": [1, 0]})
    encoded, truncated = tokenized_dataset(raw, tokenizer, max_length=5)
    expected = tokenizer(list(raw["text"]), truncation=True, max_length=5)
    assert list(encoded["input_ids"]) == expected["input_ids"]
    assert list(encoded["attention_mask"]) == expected["attention_mask"]
    assert list(encoded["labels"]) == [1, 0]
    assert truncated == 1


def test_trained_checkpoint_if_available():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "models" / "distilbert_sentiment"
    if not path.exists():
        pytest.skip("Locally trained checkpoint is not committed")
    instance = TransformerSentiment(path, device="cpu")
    result = instance.predict_batch(["I love this!", "This is not good."])
    assert len(result) == 2
    assert all(item["label"] in LABEL_NAMES and set(item["scores"]) == set(LABEL_NAMES) for item in result)
