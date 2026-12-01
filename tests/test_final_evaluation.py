"""Checks for the one-shot final evaluation protocol."""
import numpy as np
import pytest
from sklearn.metrics import f1_score

from scripts import final_evaluation
from src.models.bootstrap import paired_bootstrap_macro_f1


def test_evaluation_refuses_to_rerun_when_predictions_exist(tmp_path, monkeypatch):
    result = tmp_path / "results.json"
    predictions = tmp_path / "predictions.npz"
    predictions.touch()
    monkeypatch.setattr(final_evaluation, "RESULTS", result)
    monkeypatch.setattr(final_evaluation, "PREDICTIONS", predictions)
    with pytest.raises(FileExistsError, match="already exist"):
        final_evaluation.evaluate()


def test_bootstrap_matches_independent_paired_sklearn_resamples():
    truth = np.array([0, 0, 1, 1, 2, 2])
    first = np.array([0, 1, 1, 1, 2, 1])
    second = np.array([1, 0, 1, 2, 2, 1])
    samples, seed = 40, 19
    actual = paired_bootstrap_macro_f1(truth, first, second, samples=samples, seed=seed, batch_size=5)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(truth), size=(samples, len(truth)))
    diff = [f1_score(truth[idx], first[idx], labels=[0, 1, 2], average="macro", zero_division=0) -
            f1_score(truth[idx], second[idx], labels=[0, 1, 2], average="macro", zero_division=0)
            for idx in draws]
    assert (actual["lower_95"], actual["upper_95"]) == pytest.approx(np.percentile(diff, [2.5, 97.5]))
