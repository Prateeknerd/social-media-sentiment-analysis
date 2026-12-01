import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.models.bootstrap import _macro_f1_per_row, paired_bootstrap_macro_f1


def test_macro_f1_matches_sklearn_including_missing_class():
    truth = np.array([[0, 1, 1, 0], [0, 1, 2, 2]])
    pred = np.array([[0, 0, 1, 1], [0, 2, 1, 2]])
    actual = _macro_f1_per_row(truth, pred)
    expected = [f1_score(a, b, labels=[0, 1, 2], average="macro", zero_division=0)
                for a, b in zip(truth, pred, strict=True)]
    assert actual == pytest.approx(expected)


def test_paired_bootstrap_reproducible_and_zero_for_identical_models():
    truth = [0, 1, 2, 2, 1, 0]
    pred = [0, 0, 2, 1, 1, 0]
    a = paired_bootstrap_macro_f1(truth, pred, pred, samples=100, seed=12, batch_size=7)
    b = paired_bootstrap_macro_f1(truth, pred, pred, samples=100, seed=12, batch_size=7)
    assert a == b
    assert a['estimate'] == a['lower_95'] == a['upper_95'] == 0


def test_bootstrap_rejects_invalid_data():
    with pytest.raises(ValueError):
        paired_bootstrap_macro_f1([], [], [])
    with pytest.raises(ValueError):
        paired_bootstrap_macro_f1([0], [1], [5])
    with pytest.raises(ValueError):
        paired_bootstrap_macro_f1([0, 1], [1], [0, 1])
