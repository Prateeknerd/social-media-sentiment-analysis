import numpy as np
import pytest

from src.data.preprocessing import prepare_training_rows, preprocess_text
from src.data.validation import validate_label, validate_text


@pytest.mark.parametrize("value", [None, 3, [], b"text"])
def test_reject_non_string_text(value):
    with pytest.raises(TypeError):
        validate_text(value)


@pytest.mark.parametrize("value", ["", "  \t\n", "\u2003"])
def test_reject_empty_text(value):
    with pytest.raises(ValueError):
        preprocess_text(value)


def test_normalizes_whitespace_preserves_negation_and_emojis():
    assert preprocess_text("  NOT\tgood 😡\n#bad  ") == "NOT good 😡 #bad"
    assert preprocess_text("I don't hate it ❤️") == "I don't hate it ❤️"


def test_replaces_urls_without_removing_terminal_punctuation():
    assert preprocess_text("See HTTPS://example.com/a?b=2! and www.example.org.") == (
        "See URL ! and URL ."
    )
    assert preprocess_text("https://example.org") == "URL"


def test_replaces_mentions_but_preserves_email_address():
    assert preprocess_text("Hey @Jane_1: email a@example.com") == (
        "Hey USER : email a@example.com"
    )
    assert preprocess_text("@user @second") == "USER USER"


def test_no_change_to_unicode_and_sentiment_punctuation():
    assert preprocess_text("Café 😍!!!") == "Café 😍!!!"


@pytest.mark.parametrize("label", [0, 1, 2, np.int64(1)])
def test_accepts_integer_labels(label):
    assert validate_label(label) == int(label)


@pytest.mark.parametrize("label", [True, False, "1", 1.0, None])
def test_rejects_non_integer_labels(label):
    with pytest.raises(TypeError):
        validate_label(label)


@pytest.mark.parametrize("label", [-1, 3, 100])
def test_rejects_out_of_range_labels(label):
    with pytest.raises(ValueError):
        validate_label(label)


def test_training_policy_drops_all_conflicts_and_extra_exact_rows_without_mutation():
    rows = [
        {"text": "Happy 😃", "label": 2},
        {"text": "Happy 😃", "label": 2},
        {"text": "Ambiguous", "label": 1},
        {"text": "Ambiguous", "label": 0},
        {"text": "See @name", "label": 2},
    ]
    result = prepare_training_rows(rows)
    assert result == [
        {"source_index": 0, "text": "Happy 😃", "label": 2},
        {"source_index": 4, "text": "See USER", "label": 2},
    ]
    assert len(rows) == 5 and rows[-1]["text"] == "See @name"
    assert result[-1]["text"] == preprocess_text(rows[-1]["text"])


def test_empty_training_data_and_invalid_row():
    assert prepare_training_rows([]) == []
    with pytest.raises(ValueError):
        prepare_training_rows([{"text": " ", "label": 0}])
    with pytest.raises(ValueError):
        prepare_training_rows([{"text": "valid", "label": 4}])


def test_excluded_near_match_removes_all_exact_copies_and_validates_indices():
    rows = [
        {"text": "repeat", "label": 1},
        {"text": "repeat", "label": 1},
        {"text": "keep", "label": 2},
    ]
    assert prepare_training_rows(rows, excluded_indices=[1]) == [
        {"source_index": 2, "text": "keep", "label": 2}
    ]
    with pytest.raises(ValueError):
        prepare_training_rows(rows, excluded_indices=[3])
