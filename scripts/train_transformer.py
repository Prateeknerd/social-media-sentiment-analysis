"""Fine-tune DistilBERT on train and select on validation; never load test."""
import argparse
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import transformers
from datasets import Dataset, load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.data.validation import LABEL_NAMES
from src.models.evaluate import evaluate_predictions

ROOT = Path(__file__).resolve().parents[1]
DATA_REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
CHECKPOINT = "distilbert/distilbert-base-uncased"
CHECKPOINT_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
SEED = 42


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits(smoke: bool) -> tuple[Dataset, Dataset]:
    raw = ROOT / "data" / "raw" / f"tweet_eval_sentiment_{DATA_REVISION}"
    derived = ROOT / "data" / "processed" / f"tweet_eval_tfidf_{DATA_REVISION}"
    train = load_from_disk(str(raw / "train"))
    indices = load_from_disk(str(derived / "train"))["source_index"]
    validation = load_from_disk(str(raw / "validation"))
    if smoke:
        indices = indices[:32]
        validation = validation.select(range(16))
    else:
        if len(indices) != 45563 or len(validation) != 2000:
            raise ValueError("Unexpected split size")
    selected_train = train.select(indices)
    return selected_train, validation


def tokenized_dataset(dataset: Dataset, tokenizer, max_length: int) -> tuple[Dataset, int]:
    raw = Dataset.from_dict({"text": dataset["text"], "labels": dataset["label"]})

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=False)

    encoded = raw.map(tokenize, batched=True, remove_columns=["text"], desc="Tokenizing")
    lengths = [len(ids) for ids in encoded["input_ids"]]
    truncated = sum(length > max_length for length in lengths)

    def truncate(batch):
        return {key: [sequence[:max_length - 1] + [sequence[-1]] if len(sequence) > max_length else sequence
                      for sequence in values]
                for key, values in batch.items() if key in ("input_ids", "attention_mask")}

    encoded = encoded.map(truncate, batched=True, desc="Truncating")
    return encoded, truncated


@torch.inference_mode()
def evaluate(model, loader, device) -> dict:
    model.eval()
    labels, predictions = [], []
    for batch in loader:
        labels.extend(batch.pop("labels").tolist())
        batch = {key: value.to(device) for key, value in batch.items()}
        predictions.extend(model(**batch).logits.argmax(dim=-1).cpu().tolist())
    return evaluate_predictions(labels, predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run only 32 train and 16 validation rows")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation) < 1 or args.max_length < 2:
        parser.error("epochs, batch-size, accumulation must be positive and max-length >= 2")
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    seed_everything(SEED)
    print(f"Device: {device}; GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'none'}", flush=True)
    train, validation = load_splits(args.smoke)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION)
    train_data, train_truncated = tokenized_dataset(train, tokenizer, args.max_length)
    val_data, val_truncated = tokenized_dataset(validation, tokenizer, args.max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collator, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, collate_fn=collator)
    id2label = {i: label for i, label in enumerate(LABEL_NAMES)}
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, revision=CHECKPOINT_REVISION, num_labels=3, id2label=id2label,
        label2id={label: i for i, label in id2label.items()}).to(device)
    model.config.sentiment_max_length = args.max_length
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    epochs = 1 if args.smoke else args.epochs
    total_steps = math.ceil(len(train_loader) / args.accumulation) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=math.floor(total_steps * 0.1),
                                               num_training_steps=total_steps)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output = ROOT / "models" / "distilbert_sentiment"
    if not args.smoke and output.exists():
        raise FileExistsError(f"Output exists: {output}. Move it before running a new experiment.")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    client = mlflow.tracking.MlflowClient()
    name = "traditional_sentiment_validation"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = client.create_experiment(name, artifact_location=(ROOT / "mlartifacts").as_uri())
    else:
        experiment_id = experiment.experiment_id
    config = {"checkpoint": CHECKPOINT, "checkpoint_revision": CHECKPOINT_REVISION,
              "dataset_revision": DATA_REVISION, "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "none",
              "torch_version": torch.__version__, "cuda_version": torch.version.cuda or "none",
              "python_version": platform.python_version(), "transformers_version": transformers.__version__,
              "train_rows": len(train), "validation_rows": len(validation),
              "batch_size": args.batch_size, "gradient_accumulation": args.accumulation,
              "max_length": args.max_length, "learning_rate": args.learning_rate,
              "epochs": epochs, "weight_decay": 0.01, "warmup_ratio": 0.1,
              "seed": SEED, "mixed_precision_fp16": use_amp, "smoke": args.smoke,
              "train_truncated": train_truncated, "validation_truncated": val_truncated}
    print(f"Rows: train={len(train)} validation={len(validation)}; truncated: {train_truncated}/{val_truncated}", flush=True)
    metrics_by_epoch = []
    best_f1, best_epoch, stale = -1.0, 0, 0
    fit_seconds = 0.0
    with mlflow.start_run(experiment_id=experiment_id, run_name="distilbert_smoke" if args.smoke else "distilbert_finetune") as run:
        mlflow.log_params(config)
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            start = time.perf_counter()
            total_loss = 0.0
            for step, batch in enumerate(train_loader):
                batch = {key: value.to(device) for key, value in batch.items()}
                # Correct the scale for the final, potentially incomplete accumulation group.
                group_start = (step // args.accumulation) * args.accumulation
                group_size = min(args.accumulation, len(train_loader) - group_start)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = model(**batch).loss
                total_loss += float(loss.detach().cpu())
                scaler.scale(loss / group_size).backward()
                if (step + 1) % args.accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (step + 1) % 500 == 0:
                    print(f"epoch {epoch+1}/{epochs}, batches {step+1}/{len(train_loader)}, elapsed {time.perf_counter()-start:.0f}s", flush=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            fit_seconds += elapsed
            eval_start = time.perf_counter()
            metrics = evaluate(model, val_loader, device)
            eval_seconds = time.perf_counter() - eval_start
            result = {"epoch": epoch+1, "fit_seconds": elapsed, "evaluation_seconds": eval_seconds,
                      "mean_batch_loss": total_loss / len(train_loader), "metrics": metrics}
            metrics_by_epoch.append(result)
            mlflow.log_metrics({"train_loss": result["mean_batch_loss"], "validation_macro_f1": metrics["macro_f1"],
                                "validation_accuracy": metrics["accuracy"], "validation_weighted_f1": metrics["weighted_f1"]}, step=epoch+1)
            for name, values in metrics["per_class"].items():
                mlflow.log_metrics({f"validation_{name}_{key}": float(values[key])
                                    for key in ("precision", "recall", "f1-score")}, step=epoch+1)
            print(f"epoch {epoch+1}: fit={elapsed:.1f}s validation macro-F1={metrics['macro_f1']:.4f}", flush=True)
            if metrics["macro_f1"] > best_f1:
                best_f1, best_epoch, stale = metrics["macro_f1"], epoch+1, 0
                if not args.smoke:
                    output.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(output, safe_serialization=True)
                    tokenizer.save_pretrained(output)
            else:
                stale += 1
                if stale >= 1:
                    print("Early stopping: no improvement in validation macro-F1.", flush=True)
                    break
        peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
        report = {"config": config, "best_epoch": best_epoch, "fit_seconds": fit_seconds,
                  "peak_allocated_gpu_bytes": peak, "epochs": metrics_by_epoch, "run_id": run.info.run_id}
        target = ROOT / "reports" / ("transformer_smoke.json" if args.smoke else "transformer_validation_results.json")
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        mlflow.log_metric("training_seconds", fit_seconds)
        mlflow.log_metric("best_epoch", best_epoch)
        mlflow.log_artifact(str(target))
        if not args.smoke:
            mlflow.log_artifacts(str(output), artifact_path="model")
        print(f"Report: {target}; run: {run.info.run_id}", flush=True)


if __name__ == "__main__":
    main()
