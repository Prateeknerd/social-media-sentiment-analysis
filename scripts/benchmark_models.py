"""Compare end-to-end inference on identical validation texts, never the test set."""
import json
import os
import statistics
import time
from pathlib import Path

import mlflow
import torch
from datasets import load_from_disk
from threadpoolctl import threadpool_limits

from src.data.validation import LABEL_NAMES
from src.models.predict import load_model
from src.models.transformer_predict import TransformerSentiment

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"


def measure(fn, texts, batch_size: int, repeats: int = 3, synchronize=None) -> dict:
    fn(texts[:8], batch_size)
    if synchronize:
        synchronize()
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        for pos in range(0, len(texts), batch_size):
            fn(texts[pos:pos + batch_size], batch_size)
        if synchronize:
            synchronize()
        durations.append(time.perf_counter() - start)
    median = statistics.median(durations)
    return {"batch_size": batch_size, "posts": len(texts), "repeats": repeats,
            "run_seconds": durations, "median_seconds": median,
            "median_ms_per_post": median * 1000 / len(texts), "posts_per_second": len(texts) / median}


def main() -> None:
    validation = load_from_disk(str(ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / "validation"))
    texts = list(validation["text"][:128])
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        traditional = load_model(ROOT / "models" / "tfidf_logistic_regression.joblib")
        cases = {}
        def logistic_predict(batch, _):
            values = traditional.predict_proba(batch)
            return [{"label": LABEL_NAMES[int(row.argmax())],
                     "scores": dict(zip(LABEL_NAMES, row.tolist(), strict=True))} for row in values]

        for batch_size in (1, 16):
            cases[f"logistic_cpu_batch_{batch_size}"] = measure(
                logistic_predict, texts, batch_size)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            transformer = TransformerSentiment(ROOT / "models" / "distilbert_sentiment", device=device)
            for batch_size in (1, 16):
                cases[f"transformer_{device}_batch_{batch_size}"] = measure(
                    lambda batch, size, model=transformer: model.predict_batch(batch, batch_size=size),
                    texts, batch_size, synchronize=torch.cuda.synchronize if device == "cuda" else None)
            del transformer
            if device == "cuda":
                torch.cuda.empty_cache()
    model_path = ROOT / "models" / "distilbert_sentiment"
    report = {"conditions": "First 128 validation texts, 3 timed passes, warmup, end-to-end tokenization and prediction, one CPU thread; wall-clock median, GPU synchronized. Loading excluded.",
        "cases": cases,
        "logistic_artifact_bytes": (ROOT / "models" / "tfidf_logistic_regression.joblib").stat().st_size,
        "transformer_artifact_bytes": sum(path.stat().st_size for path in model_path.rglob('*') if path.is_file())}
    path = ROOT / "reports" / "model_inference_benchmark.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    run_report = json.loads((ROOT / "reports" / "transformer_validation_results.json").read_text(encoding="utf-8"))
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    with mlflow.start_run(run_id=run_report["run_id"]):
        mlflow.log_artifact(str(path))
        mlflow.log_metrics({key + "_ms_per_post": value["median_ms_per_post"] for key, value in cases.items()})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
