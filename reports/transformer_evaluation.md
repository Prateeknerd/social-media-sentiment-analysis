# Transformer sentiment classifier: validation evaluation

These are **validation results only**. The held-out test set was not loaded for training or evaluation. Source train/validation/test splits are unchanged. The earlier duplicate audit inspected test text for similarity, so this is not a fully blind test protocol.

## Checkpoint and data

We fine-tuned [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. Its model card describes an English uncased encoder distilled from BERT and pretrained on BookCorpus and English Wikipedia, with Apache 2.0 licensing. It is a base encoder, not a TweetEval sentiment-fine-tuned checkpoint; the three-class classification head was newly initialized for this experiment.

We used the same **45,563 derived training row indices** as logistic regression and all **2,000 original validation rows**, taking raw text from the pinned TweetEval source `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`. The transformer uses its own WordPiece tokenizer; no TF-IDF preprocessing was applied. Labels remain 0 negative, 1 neutral and 2 positive. None of the training or validation examples exceeded the 128-token limit, including special tokens. New longer inputs are truncated.

## Hardware and settings

- Windows, Python 3.13.2, 13th Gen Intel Core i5-13500HX (14 cores, 20 logical processors).
- NVIDIA RTX 4050 Laptop GPU, 6,141 MiB reported by `nvidia-smi`, driver 621.40; approximately 4,805 MiB was free at the initial check. PyTorch 2.11.0+cu128, CUDA build 12.8, Transformers 4.57.6. CUDA availability and a GPU tensor multiplication were verified before training.
- Two epochs, batch size 8, gradient accumulation 2 (effective batch 16 except a final partial group), FP16 mixed precision, dynamic padding, maximum length 128, AdamW learning rate 2e-5, weight decay 0.01, linear scheduling with 10% warmup, gradient clipping 1.0, seed 42. A short 32-train/16-validation smoke run passed first. The classification head is initialized after setting the seed.
- Training took **527.86 seconds** of summed epoch fit time (8.80 minutes), excluding loading, evaluation and artifact logging. The selected logistic pipeline took 7.18 seconds to fit on CPU under the same timing definition; this compares different hardware and training algorithms, not GPU versus CPU speed for the same model. Peak PyTorch GPU allocation was 1335.7 MiB. These timings are machine-specific.
- Early stopping monitors validation macro-F1 with patience one; epoch 2 was best and was retained. Only the best model and tokenizer are saved, not optimizer state for resuming training. CUDA kernels may not be bit-for-bit deterministic across machines.

## Validation performance

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.6710 | 0.6504 | 0.6751 |
| DistilBERT | 0.7390 | 0.7237 | 0.7393 |

The first and second transformer epochs reached macro-F1 0.7190 and 0.7237, respectively. Because the validation set was also used to select the epoch and the traditional candidate, these scores are model-selection results and may be optimistic estimates of unseen performance.

### DistilBERT per-class validation metrics

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.6444 | 0.6795 | 0.6615 | 312 |
| Neutral | 0.7211 | 0.7112 | 0.7161 | 869 |
| Positive | 0.7961 | 0.7912 | 0.7936 | 819 |

For comparison, the logistic model's negative precision/recall/F1 were 0.4727/0.6667/0.5532; neutral were 0.6927/0.6226/0.6558. The transformer improves negative precision and neutral recall in this validation comparison.

### DistilBERT confusion matrix

Rows are true labels; columns are predicted labels.

| True \ Predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | 212 | 89 | 11 |
| Neutral | 96 | 618 | 155 |
| Positive | 21 | 150 | 648 |

The transformer misclassified 522 of 2,000 validation posts. Both models were wrong on 362; the traditional model alone was wrong on 296, and the transformer alone on 160. These paired counts are descriptive, not a significance test.

## Inference and model size

Measured end-to-end on the **first 128 validation texts**, including tokenization or preprocessing, prediction, score calculation and Python result construction, with one CPU thread, a warmup, and three timed passes. The table reports the median total time divided by posts; batch-16 numbers are per-post throughput averages, not single-request latency. Model loading is excluded. The transformer runs in FP32 at inference, and GPU timings synchronize CUDA. Both models used identical inputs and produce labels and uncalibrated class scores.

| Model, device, batch size | Median ms/post | Posts/second |
| --- | ---: | ---: |
| Logistic, CPU, 1 | 0.591 | 1692.7 |
| Logistic, CPU, 16 | 0.079 | 12722.5 |
| DistilBERT, CPU, 1 | 51.230 | 19.5 |
| DistilBERT, CPU, 16 | 38.498 | 26.0 |
| DistilBERT, GPU, 1 | 4.288 | 233.2 |
| DistilBERT, GPU, 16 | 0.779 | 1283.9 |

The compressed logistic Joblib artifact is 3.27 MiB. The transformer model plus tokenizer files total 256.33 MiB. Formats differ, so this is an on-disk deployment footprint comparison, not a comparison of in-memory parameter bytes. Full timings are in `model_inference_benchmark.json`. No concurrent training was running during the measurement.

## Validation error analysis

The indexed errors are in `transformer_validation_errors.json`; no raw post text is stored there. The following are paraphrases of manually inspected examples, with zero-based validation indices and original gold labels:

- Row 96, gold positive/predicted neutral: praise for a performance uses “not over” to mean continued admiration. This idiom illustrates that negation does not always reverse sentiment.
- Row 185, gold negative/predicted neutral: the author says they cannot play and uses `lol`. Slang and amusement markers can coexist with frustration.
- Row 65, gold positive/predicted neutral: a post remembers a video release but does not state its excitement explicitly; context matters.
- Row 86, gold neutral/predicted positive: a quoted expression of liking may be ironic or context-dependent. Its intended tone and annotation are uncertain.
- Row 90, gold negative/predicted positive: a post mentions both traffic complaints and anticipation of a concert, illustrating mixed cues.

Of 329 posts matching a simple list of negation expressions, 109 were errors; 20 of 55 matching the small slang list were errors. Pattern matches overlap and do not prove why the model failed. There were no Unicode `So` characters in the earlier validation audit; that narrow proxy cannot measure emoji performance, and WordPiece can map unseen emoji to unknown tokens.

## Limitations and recommendation

The dataset is historical, English-only, and contains ambiguous labels, so validation results may not transfer to other platforms, languages or current events. Neither classifier resolves sarcasm or implicit context reliably. Scores are softmax outputs and have not been calibrated; do not describe them as calibrated confidence. A held-out test comparison remains necessary after development decisions are finalized.

For an accuracy-oriented prototype with sufficient compute, choose the fine-tuned transformer provisionally: it improves all three class F1 scores on validation. For a CPU-only or size-sensitive deployment, logistic regression is the practical alternative given its much smaller footprint and lower latency. Validate that tradeoff on the held-out test set before making a final production choice.

## Reproduction and usage

The exact installed package versions are recorded in `transformer_requirements_snapshot.txt`; this is a Windows/Python 3.13 snapshot, not a portable lockfile. Prepare the pinned raw data and derived training view as described in `preprocessing_policy.md`. On a compatible Windows NVIDIA system, from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r reports/transformer_requirements_snapshot.txt
python -m pip install -e ".[dev,transformer]"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:MLFLOW_ENABLE_TELEMETRY = "false"
python -m scripts.train_transformer --smoke --device cuda
python -m scripts.train_transformer --device cuda
python -m scripts.benchmark_models
python -m scripts.analyze_transformer_errors
python -m pytest -q
ruff check .
```

The training command refuses to overwrite an existing `models/distilbert_sentiment` directory; move it before a new run. Both training runs use the same local MLflow experiment as the traditional model. The full run logs parameters, epoch metrics, validation reports and the best model/tokenizer; the benchmark script attaches latency results. The local MLflow file store is in maintenance mode and is intended here for lightweight local work. Models and runs are ignored by Git.

```python
from src.models.transformer_predict import TransformerSentiment
model = TransformerSentiment("models/distilbert_sentiment", device="cpu")
print(model.predict_one("I like this."))
print(model.predict_batch(["Great news!", "This is not good."]))
```

Use `device="cuda"` when available, or omit it for automatic CUDA/CPU selection. Scores are uncalibrated.
