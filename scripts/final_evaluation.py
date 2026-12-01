"""Freeze then evaluate two already-fitted classifiers exactly once on the test split.

Commands: python -m scripts.final_evaluation freeze | evaluate | verify
The freeze command does not open the test split. Evaluation does not train models.
"""
import argparse
import hashlib
import json
import os
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import numpy as np
import torch
from datasets import load_from_disk
from sklearn.utils.validation import check_is_fitted

from src.data.validation import LABEL_NAMES, validate_label, validate_text
from src.models.bootstrap import paired_bootstrap_macro_f1
from src.models.evaluate import evaluate_predictions
from src.models.transformer_predict import TransformerSentiment

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
MANIFEST = ROOT / "reports" / "final_evaluation_manifest.json"
RESULTS = ROOT / "reports" / "final_test_results.json"
PREDICTIONS = ROOT / "reports" / "final_test_predictions.npz"
LOGISTIC = ROOT / "models" / "tfidf_logistic_regression.joblib"
TRANSFORMER = ROOT / "models" / "distilbert_sentiment"
BOOTSTRAP_SEED = 42
BOOTSTRAP_SAMPLES = 2000
BATCH_SIZE = 16
EXPECTED_TEST_ROWS = 12284


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked_files() -> list[Path]:
    files = [LOGISTIC, ROOT / "models" / "tfidf_logistic_regression.metadata.json",
        ROOT / "src" / "data" / "preprocessing.py", ROOT / "src" / "data" / "validation.py",
        ROOT / "src" / "models" / "features.py", ROOT / "src" / "models" / "evaluate.py",
        ROOT / "src" / "models" / "transformer_predict.py", ROOT / "src" / "models" / "bootstrap.py",
        Path(__file__).resolve()]
    files.extend(path for path in TRANSFORMER.rglob("*") if path.is_file())
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix())


def environment() -> dict:
    names = ("numpy", "scipy", "scikit-learn", "joblib", "torch", "transformers", "tokenizers", "datasets", "safetensors", "mlflow-skinny")
    return {"python": platform.python_version(), **{name: version(name) for name in names}}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def freeze() -> None:
    if MANIFEST.exists() or RESULTS.exists() or PREDICTIONS.exists():
        raise FileExistsError("Final evaluation is already frozen or has been run; do not overwrite it.")
    logistic = joblib.load(LOGISTIC)
    check_is_fitted(logistic.named_steps["tfidf"])
    check_is_fitted(logistic.named_steps["classifier"])
    if list(logistic.named_steps["classifier"].classes_) != [0, 1, 2]:
        raise ValueError("Unexpected traditional model class mapping")
    metadata = json.loads((ROOT / "models" / "tfidf_logistic_regression.metadata.json").read_text(encoding="utf-8"))
    transformer_report = json.loads((ROOT / "reports" / "transformer_validation_results.json").read_text(encoding="utf-8"))
    config = json.loads((TRANSFORMER / "config.json").read_text(encoding="utf-8"))
    mapping = {str(i): label for i, label in enumerate(LABEL_NAMES)}
    if metadata["dataset_revision"] != REVISION or transformer_report["config"]["dataset_revision"] != REVISION:
        raise ValueError("Model metadata and source revision disagree")
    if metadata["label_mapping"] != mapping or config["id2label"] != mapping:
        raise ValueError("Model label mapping does not match the frozen protocol")
    tfidf = logistic.named_steps["tfidf"]
    classifier = logistic.named_steps["classifier"]
    actual = {"ngram_range": list(tfidf.ngram_range), "max_features": tfidf.max_features,
              "min_df": tfidf.min_df, "C": classifier.C, "class_weight": classifier.class_weight}
    for key, val in actual.items():
        if metadata["best_configuration"][key] != val:
            raise ValueError(f"Traditional model configuration mismatch: {key}")
    if config["sentiment_max_length"] != transformer_report["config"]["max_length"]:
        raise ValueError("Transformer sequence length differs from training report")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen protocol requires the verified CUDA device")
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "note": "Frozen before this final evaluation; test labels had been inspected in earlier EDA but not used for model selection.",
        "dataset": {"id": "cardiffnlp/tweet_eval", "configuration": "sentiment", "revision": REVISION,
                    "split": "test", "expected_rows": EXPECTED_TEST_ROWS,
                    "policy": "original order and labels; no exclusions or fitting"},
        "label_mapping": mapping,
        "traditional": {"configuration": metadata["best_configuration"], "training_run_id": metadata["best_run_id"],
                        "preprocessing": "saved FunctionTransformer normalize_batch and sentiment_tokenize with TF-IDF; lowercased in vectorizer"},
        "transformer": {"configuration": transformer_report["config"], "best_epoch": transformer_report["best_epoch"],
                        "training_run_id": transformer_report["run_id"],
                        "preprocessing": "saved uncased WordPiece tokenizer on raw text; dynamic padding, truncation at 128"},
        "evaluation": {"script": "scripts/final_evaluation.py", "device": "cuda", "transformer_batch_size": BATCH_SIZE,
                       "precision": "fp32 inference", "bootstrap_samples": BOOTSTRAP_SAMPLES,
                       "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_method": "paired non-stratified percentile"},
        "environment": environment(),
        "sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in tracked_files()},
    }
    write_json(MANIFEST, manifest)
    print(f"Frozen manifest written before final test access: {MANIFEST}")
    print(f"Evaluation script SHA-256: {manifest['sha256']['scripts/final_evaluation.py']}")


def check_manifest(manifest: dict) -> None:
    if manifest["dataset"]["revision"] != REVISION:
        raise ValueError("Dataset revision changed after freeze")
    for relative, expected in manifest["sha256"].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f"Frozen file changed: {relative}")
    if manifest["environment"] != environment():
        raise ValueError("Python or dependency versions changed after freeze")


def calculate(labels, logistic, transformer) -> dict:
    return {"logistic_regression": evaluate_predictions(labels, logistic),
            "distilbert": evaluate_predictions(labels, transformer),
            "paired_bootstrap_transformer_minus_logistic": paired_bootstrap_macro_f1(
                labels, transformer, logistic, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED),
            "paired_outcomes": {"both_correct": int(((logistic == labels) & (transformer == labels)).sum()),
                "both_wrong": int(((logistic != labels) & (transformer != labels)).sum()),
                "logistic_only_correct": int(((logistic == labels) & (transformer != labels)).sum()),
                "transformer_only_correct": int(((logistic != labels) & (transformer == labels)).sum())}}


def evaluate() -> None:
    if RESULTS.exists() or PREDICTIONS.exists():
        raise FileExistsError("Test predictions/results already exist; use verify, not evaluate again.")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    check_manifest(manifest)
    raw = ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / "test"
    test = load_from_disk(str(raw))
    if len(test) != EXPECTED_TEST_ROWS or test.features["label"].names != list(LABEL_NAMES):
        raise ValueError("Unexpected test length or label mapping")
    texts = [validate_text(row["text"]) for row in test]
    labels = np.array([validate_label(row["label"]) for row in test], dtype=np.int64)
    logistic_model = joblib.load(LOGISTIC)
    if list(logistic_model.named_steps["classifier"].classes_) != [0, 1, 2]:
        raise ValueError("Unexpected logistic classifier class ordering")
    logistic = np.asarray(logistic_model.predict(texts), dtype=np.int64)
    transformer_model = TransformerSentiment(TRANSFORMER, device="cuda")
    transformer = np.array([LABEL_NAMES.index(item["label"])
                            for item in transformer_model.predict_batch(texts, batch_size=BATCH_SIZE)], dtype=np.int64)
    if logistic.shape != labels.shape or transformer.shape != labels.shape:
        raise ValueError("Prediction count mismatch")
    if not np.isin(logistic, [0, 1, 2]).all() or not np.isin(transformer, [0, 1, 2]).all():
        raise ValueError("Model returned an invalid sentiment label")
    np.savez_compressed(PREDICTIONS, labels=labels, logistic=logistic, transformer=transformer,
                        indices=np.arange(len(labels), dtype=np.int64))
    metrics = calculate(labels, logistic, transformer)
    report = {"manifest_sha256": sha256(MANIFEST), "dataset_revision": REVISION,
              "test_rows": len(labels), "label_mapping": dict(enumerate(LABEL_NAMES)),
              "test_data_sha256": {p.name: sha256(p) for p in raw.iterdir() if p.is_file()},
              "predictions_sha256": sha256(PREDICTIONS), "metrics": metrics}
    write_json(RESULTS, report)
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    client = mlflow.tracking.MlflowClient()
    name = "final_sentiment_test_evaluation"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (client.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
                     if experiment is None else experiment.experiment_id)
    with mlflow.start_run(experiment_id=experiment_id, run_name="frozen_test_evaluation") as run:
        mlflow.log_params({"manifest_sha256": report["manifest_sha256"], "dataset_revision": REVISION,
                           "test_rows": len(labels), "bootstrap_seed": BOOTSTRAP_SEED,
                           "bootstrap_samples": BOOTSTRAP_SAMPLES, "device": "cuda"})
        for name in ("logistic_regression", "distilbert"):
            result = metrics[name]
            mlflow.log_metrics({f"{name}_{key}": result[key] for key in ("accuracy", "macro_f1", "weighted_f1")})
            for label, stats in result["per_class"].items():
                mlflow.log_metrics({f"{name}_{label}_{key}": float(stats[key]) for key in ("precision", "recall", "f1-score")})
        boot = metrics["paired_bootstrap_transformer_minus_logistic"]
        mlflow.log_metrics({"macro_f1_difference": boot["estimate"], "bootstrap_lower_95": boot["lower_95"],
                            "bootstrap_upper_95": boot["upper_95"]})
        for path in (MANIFEST, RESULTS, PREDICTIONS):
            mlflow.log_artifact(str(path))
        write_json(ROOT / "reports" / "final_evaluation_tracking.json",
                   {"experiment": name, "run_id": run.info.run_id})
        print(f"MLflow run: {run.info.run_id}")
    print(json.dumps({"test_rows": len(labels), "metrics": metrics}, indent=2))


def verify() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    check_manifest(manifest)
    if sha256(MANIFEST) != report["manifest_sha256"] or sha256(PREDICTIONS) != report["predictions_sha256"]:
        raise ValueError("Manifest or saved predictions have changed")
    raw = ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / "test"
    hashes = {p.name: sha256(p) for p in raw.iterdir() if p.is_file()}
    if hashes != report["test_data_sha256"]:
        raise ValueError("The test data files have changed")
    with np.load(PREDICTIONS, allow_pickle=False) as data:
        labels, logistic, transformer, indices = (data[key] for key in ("labels", "logistic", "transformer", "indices"))
        if len(labels) != EXPECTED_TEST_ROWS or not np.array_equal(indices, np.arange(EXPECTED_TEST_ROWS)):
            raise ValueError("Saved prediction indices or row count differ from the protocol")
        metrics = calculate(labels, logistic, transformer)
    if metrics != report["metrics"]:
        raise ValueError("Metrics or bootstrap interval did not reproduce")
    print("Verified frozen hashes and reproduced all test metrics and bootstrap interval from saved predictions.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "evaluate", "verify"))
    action = parser.parse_args().action
    {"freeze": freeze, "evaluate": evaluate, "verify": verify}[action]()


if __name__ == "__main__":
    main()
