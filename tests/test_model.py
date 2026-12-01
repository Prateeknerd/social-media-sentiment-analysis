from pathlib import Path

import joblib
import pytest

from scripts.train_baseline import make_pipeline
from src.data.preprocessing import preprocess_text
from src.models.features import normalize_batch, sentiment_tokenize
from src.models.predict import load_model, predict_labels


@pytest.fixture
def trained_model(tmp_path):
    config = {"ngram_range": (1, 2), "max_features": 100, "min_df": 1,
              "C": 1.0, "class_weight": None}
    model = make_pipeline(config)
    model.fit(["bad 😡", "hate this", "ordinary news", "plain report",
               "good 😍", "love it"], [0, 0, 1, 1, 2, 2])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    return load_model(path)


def test_tokenizer_retains_sentiment_features():
    tokens = sentiment_tokenize("#happy don't not 😡 !")
    assert tokens == ["#happy", "don't", "not", "😡", "!"]


def test_batch_normalization_matches_single_preprocessing():
    texts = ["  Not\tgood 😢 @user!  ", "Hi https://example.com."]
    assert normalize_batch(texts) == [preprocess_text(text) for text in texts]


def test_saved_model_loads_and_predicts_batch(trained_model):
    predictions = predict_labels(trained_model, ["bad 😡", "good 😍", "news"])
    assert len(predictions) == 3
    assert set(predictions) <= {"negative", "neutral", "positive"}
    assert list(trained_model.named_steps["classifier"].classes_) == [0, 1, 2]
    assert trained_model.named_steps["tfidf"].vocabulary_


@pytest.mark.parametrize("texts,exception", [([], ValueError), ([""], ValueError),
    (["  "], ValueError), ([None], TypeError), ("single string", TypeError), (None, TypeError)])
def test_prediction_rejects_invalid_inputs(trained_model, texts, exception):
    with pytest.raises(exception):
        predict_labels(trained_model, texts)


def test_pipeline_matches_its_explicit_steps(trained_model):
    texts = ["I don't like this 😡 @user", "A plain update"]
    pipeline_predictions = trained_model.predict(texts)
    prepared = normalize_batch(texts)
    vector = trained_model.named_steps["tfidf"].transform(prepared)
    manual_predictions = trained_model.named_steps["classifier"].predict(vector)
    assert list(pipeline_predictions) == list(manual_predictions)


def test_real_selected_model_loads_if_available():
    path = Path(__file__).resolve().parents[1] / "models" / "tfidf_logistic_regression.joblib"
    if not path.exists():
        pytest.skip("Locally trained artifact is not committed")
    model = load_model(path)
    assert len(predict_labels(model, ["This is great!", "This is terrible 😡"])) == 2
    assert list(model.named_steps["classifier"].classes_) == [0, 1, 2]
