# Social Media Sentiment Analysis

An incremental portfolio project for classifying English social media posts as negative, neutral, or positive and exploring the results. The original dataset splits have been downloaded and audited. The traditional and transformer models have been trained and evaluated on validation and the original held-out test split; the FastAPI backend and optional PostgreSQL integration are available; the dashboard remains future work.

## Initial architecture

```text
Historical labeled posts -> validation and split audit -> preprocessing
  -> TF-IDF + logistic regression / fine-tuned transformer
  -> evaluation and experiment tracking -> versioned model artifacts
  -> FastAPI inference -> PostgreSQL -> Streamlit analytics
```

Training and inference are separate. The API will load an existing artifact, never train on a request. MLflow and transformer dependencies are available locally; PostgreSQL persistence and a database-only Compose configuration are available; the dashboard remains future work.

## Candidate dataset

[TweetEval sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval) contains English posts with labels 0 (negative), 1 (neutral), and 2 (positive), and published train, validation, and test splits. Its sentiment subset is identified in the dataset card as CC BY 3.0, subject to Twitter terms and API terms. Review the current terms before downloading or redistributing text. The card does not document collection and annotation details adequately, and the posts are historical and English-language: results may not generalize to other platforms, languages, or current discourse. This version provides text and labels, not timestamps; it cannot support real-world time trends. No temporal data has been selected yet.

Before modeling, inspect class counts, missing values, conflicting labels, exact and near duplicates, and overlap between splits. Preserve the official test split as the final holdout; document any leakage remediation and how it affects benchmark comparability. Fit learned preprocessing only on training data. Do not select a pretrained classifier trained on the test data for an allegedly independent comparison.

## Environment setup

Requires Python 3.11 or newer and Git. From this directory in PowerShell:

```powershell
py -3.13 -m venv .venv  # alternatively use an installed Python 3.11+ interpreter
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,transformer]"
python -m pip check
pytest
ruff check .
```

If script activation is restricted, use `.venv\Scripts\python.exe` directly. Install a suitable CUDA-enabled PyTorch build before the transformer extra if GPU support is required; see the transformer evaluation report. Dependency ranges are not a lockfile. The data and transformer checkpoint revisions are pinned, and experiment-specific package snapshots are available in `reports/`.

## Development roadmap

1. Initialize the repository and environment (completed).
2. Download and audit the dataset; create an exploration notebook and record actual findings (completed).
3. Implement validation, duplicate checks, preprocessing and an evaluation policy (completed).
4. Train a majority-class benchmark and TF-IDF/logistic regression and select using validation (completed). The test holdout was evaluated after both configurations were frozen.
5. Fine-tune a three-class DistilBERT model, track runs, and compare models on validation, including latency, size and error analysis (completed).
6. Add the FastAPI inference backend and optional PostgreSQL persistence with retention controls (completed).
7. Add the dashboard, keyword and topic analysis, and real timestamped data only when a suitable source is available.
8. Add CI, containers and deployment documentation; deploy if hosting resources are available.

## Current status and limitations

The pinned TweetEval sentiment data has been downloaded locally; validation and final test metrics are available but no dashboard screenshots exist, and no hosted service or GitHub remote has been configured. Confidence values will be described as model scores unless calibration is evaluated. Automated preprocessing and validation tests run with `python -m pytest`.


## Dataset exploration

See the [executed EDA notebook](notebooks/01_exploratory_analysis.ipynb), [findings](reports/findings.md), and aggregate tables and figures in `reports/`. The original data is stored under `data/raw/` and excluded from Git. To rerun from the project root with the environment activated:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_analysis.ipynb --ExecutePreprocessor.timeout=600
```

The notebook downloads the pinned revision if necessary, preserves the supplied splits, and overwrites its generated reports and figures. It performs no model training.

## Preprocessing and evaluation policy

See the [preprocessing and evaluation policy](reports/preprocessing_policy.md), the [duplicate audit](reports/duplicate_audit.json), and [candidate near-duplicate pairs](reports/near_duplicate_pairs.json). The original splits remain unchanged; the separate TF-IDF-oriented derived dataset is excluded from Git. To reproduce the audit and preparation, use the commands in the policy document. The later traditional-model phase fits its vectorizer only on the derived training rows.

## Traditional model

A majority-class baseline and five TF-IDF/logistic regression configurations were evaluated on the full validation split. See [validation results and reproduction instructions](reports/traditional_model_evaluation.md) and the [machine-readable metrics](reports/traditional_validation_results.json). The chosen complete pipeline is stored locally in `models/tfidf_logistic_regression.joblib` (ignored by Git), and training runs are tracked in the local MLflow store. The final held-out test results are documented separately below.

## Transformer model

DistilBERT was fine-tuned on the same derived training rows and compared against logistic regression on the full original validation split. See the [transformer evaluation and reproduction instructions](reports/transformer_evaluation.md), [validation results](reports/transformer_validation_results.json), and [inference benchmark](reports/model_inference_benchmark.json). The saved model and tokenizer are local, Git-ignored artifacts in `models/distilbert_sentiment/`. The final held-out test results are documented separately below.

## Final held-out evaluation

Both frozen models were evaluated once on the same 12,284 original test rows. See the [final evaluation report](reports/final_evaluation_report.md), [frozen manifest](reports/final_evaluation_manifest.json), and [machine-readable results](reports/final_test_results.json). Test text and labels were inspected in prior EDA and duplicate auditing but not used to select hyperparameters or checkpoints before the final evaluation, so the test was not fully blind. The results now inform the deployment recommendation. Recompute metrics from saved local predictions and verify frozen hashes with `python -m scripts.final_evaluation verify`.

## FastAPI backend

The backend serves both frozen local models. `api/main.py` defines the application, `api/routes/` defines the HTTP routes, and the model manager checks frozen artifact and inference-code hashes before lazily loading each model once per worker. Concurrent loads are synchronized, and inference for each model is serialized to limit resource contention. The server starts without loading either model; the first prediction for each model includes a loading delay. No training is performed by the API.

### Installation and startup

Install the project with its API, development and transformer extras. On Windows with an NVIDIA GPU, install a compatible CUDA-enabled PyTorch build first, as shown in [the transformer report](reports/transformer_evaluation.md). The trained models, tokenizer, `reports/final_evaluation_manifest.json`, `reports/final_test_results.json`, and `reports/model_inference_benchmark.json` must be present locally; model weights are excluded from Git. Load Joblib artifacts and their manifest only from trusted sources. From the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,transformer,api]"
$env:SENTIMENT_DEVICE = "auto"  # auto, cpu, or cuda
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://localhost:8000/docs) or [the OpenAPI schema](http://localhost:8000/openapi.json). Swagger UI uses its default externally hosted JavaScript and CSS assets and therefore needs network access to render. `SENTIMENT_DEVICE=auto` uses CUDA when PyTorch reports it available and otherwise uses CPU. `cpu` forces CPU; `cuda` requires CUDA and returns 503 when the model cannot load. Logistic regression always runs on CPU. Optional `SENTIMENT_MODEL_DIR` and `SENTIMENT_REPORT_DIR` environment variables override the default directories; `.env.example` documents them but is not loaded automatically.

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Server availability and separate default/all-model readiness |
| GET | `/models` | Identifiers, classes, default, file availability and load state |
| POST | `/predict` | Predict one text |
| POST | `/predict/batch` | Predict up to 32 texts in input order |
| GET | `/models/compare` | Read frozen test metrics and the previously measured validation latency and model sizes |

`available` means required files and the manifest exist; integrity and loadability are checked on first use. `default_model_ready` and `all_models_ready` mean the respective models have actually loaded. An unloaded model is expected immediately after startup. A failed load returns 503, logs a sanitized error type, and can be retried after the cause is fixed.

### Prediction examples

In PowerShell:

```powershell
$body = @{text = "I absolutely love this product!"; model = "distilbert"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType 'application/json' -Body $body

$batch = @{texts = @("This is amazing!", "I hate this update.", "The product arrived yesterday."); model = "logistic_regression"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict/batch -ContentType 'application/json' -Body $batch
```

`model` is optional and defaults to `distilbert`. One observed single-request response was:

```json
{
  "sentiment": "positive",
  "class_index": 2,
  "model": "distilbert",
  "scores": {"negative": 0.003707, "neutral": 0.004307, "positive": 0.991986},
  "inference_duration_ms": 152.529
}
```

The duration above was the first inference after model loading and is machine-dependent. For batch requests, `inference_duration_ms` is the total time for the entire batch, not a per-item duration. Timing includes preprocessing/tokenization, inference and score conversion, but excludes model loading, waiting for the per-model inference lock, HTTP handling and response serialization. DistilBERT scores are softmax outputs; logistic regression scores are `predict_proba` outputs. Calibration has not been evaluated, so neither should be presented as calibrated confidence. Label indices are negative 0, neutral 1 and positive 2.

Inputs must be nonblank strings of at most 5,000 characters, and batches contain 1–32 texts. Invalid input or model identifiers return 422; model load failures return 503; prediction failures return a sanitized 500. DistilBERT tokenizes raw input and truncates inputs longer than its 128-token limit, even if they are below the character limit. The TF-IDF pipeline uses its own saved preprocessing. JSON logs contain operational fields such as model, duration and error type, and do not include request text.

The API is a local development service: it has no authentication, rate limiting, or request-body size limit before JSON parsing. Optional database persistence is described below. Keep it bound to localhost unless appropriate protections are added. Large model artifacts are loaded separately in each worker. The local [API smoke results](reports/api_smoke_verification.json) are a small functional check, not a production load test.

## PostgreSQL persistence and analytics

Database access is optional and lazy. The existing `/predict` and `/predict/batch` endpoints never write posts or predictions. If PostgreSQL is not configured or is unavailable, ordinary inference still works; database and analytics endpoints return a sanitized 503. The database layer uses SQLAlchemy 2.x, Psycopg 3, Pydantic Settings, and Alembic.

### Schema and data policy

- `data_sources`: dataset name, version and source metadata; name and version are unique.
- `posts`: source, text, a deterministic source-row key, optional original platform ID, optional original post timestamp, ingestion timestamp, split and optional ground-truth label. TweetEval provides neither original platform IDs nor timestamps, so these fields remain null. `train:0`, for example, is an internal source-row key, **not** a platform post ID.
- `sentiment_predictions`: post, model, predicted label, three scores, prediction timestamp and the verified model-artifact SHA-256. Foreign keys, constraints and indexes enforce the relationships. Deleting a post cascades to its predictions.

Ingestion is explicit and bounded; it does not run at startup. Stored text may still contain sensitive information. We do not separately store author names or profiles. The dataset card identifies the sentiment subset as CC BY 3.0 and also requires compliance with platform terms; review those terms before sharing or retaining posts. No automatic retention period or deletion job is configured: records remain until explicitly deleted. Deletion from the live database may not remove copies in backups or write-ahead logs.

### Start PostgreSQL and migrate

No local PostgreSQL or Docker installation was found during development. The supplied Compose file starts only PostgreSQL and binds its port to localhost. After installing Docker, run from the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,transformer,api]"
$env:POSTGRES_PASSWORD = "<choose-a-local-password>"
docker compose up -d db
$encodedPassword = [System.Uri]::EscapeDataString($env:POSTGRES_PASSWORD)
$env:SENTIMENT_DATABASE_URL = "postgresql+psycopg://sentiment:${encodedPassword}@127.0.0.1:5432/sentiment"
python -m alembic upgrade head
python -m alembic current
```

Keep credentials in the environment, not the repository. The `.env.example` file contains placeholders only and is not loaded automatically by the Python application. The Compose volume persists data when the container stops. `alembic upgrade head` must be run against the intended database before using persistence; this project does not run migrations automatically. The migration was verified against an isolated PostgreSQL 17 instance, not against a pre-existing user database.

### Import a small sample

With the pinned TweetEval dataset already downloaded and the database configured:

```powershell
python -m scripts.ingest_tweeteval --split train --start 0 --limit 10 --batch-size 4
```

The default is 10 training rows; `--start`, `--limit` (1–10,000), `--batch-size` (1–1,000) and split make imports explicit. Source and post IDs are deterministic. Reimporting the same records does not add duplicates; if an existing source key has conflicting content or labels, the transaction rolls back. No whole-dataset import is automatic. The [sample verification](reports/database_sample_verification.json) records the isolated 10-row check.

### Explicit persistence and analytics

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/posts` | List stored post metadata, without returning text; filters and pagination available |
| DELETE | `/posts/{post_id}` | Delete a post and all its stored predictions |
| DELETE | `/predictions/{prediction_id}` | Delete one prediction while retaining its post |
| POST | `/posts/{post_id}/predictions` | Explicitly run a model on an existing stored post and save the result |
| GET | `/analytics/overview` | Count prediction events and distinct analyzed posts; show most frequent label |
| GET | `/analytics/sentiment` | Predicted-label distribution |
| GET | `/analytics/sources` | Predicted-label counts by source and dataset version |
| GET | `/analytics/models` | Predicted-label counts by model and artifact version |
| GET | `/analytics/splits` | Predicted-label counts by original dataset split |

All analytics use **prediction events**, not ground-truth labels. A post predicted twice contributes two events, while the overview's `total_analyzed_posts` counts distinct posts. Empty groups are omitted; if multiple labels tie for most frequent, alphabetical order breaks the tie. Analytics accept optional `model`, `source_id` and `split` filters; grouped endpoints and `/posts` support `limit` (1–100) and `offset` (0–1,000,000). Ingestion timestamps are never treated as original post timestamps or used for sentiment trends.

For example, after starting the API:

```powershell
$posts = Invoke-RestMethod 'http://localhost:8000/posts?split=train&limit=10'
$postId = $posts.items[0].id
$body = @{model = "distilbert"} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/posts/$postId/predictions" -ContentType 'application/json' -Body $body
Invoke-RestMethod 'http://localhost:8000/analytics/overview?model=distilbert'
Invoke-RestMethod 'http://localhost:8000/analytics/splits?split=train'
# Explicit deletion is permanent in the live database and cascades to predictions:
# Invoke-RestMethod -Method Delete -Uri "http://localhost:8000/posts/$postId"
```

Example read-only SQL queries:

```sql
SELECT sentiment, COUNT(*) AS prediction_count
FROM sentiment_predictions
GROUP BY sentiment
ORDER BY sentiment;

SELECT p.dataset_split, sp.model_id, sp.sentiment, COUNT(*) AS prediction_count
FROM sentiment_predictions AS sp
JOIN posts AS p ON p.id = sp.post_id
GROUP BY p.dataset_split, sp.model_id, sp.sentiment
ORDER BY p.dataset_split, sp.model_id, sp.sentiment;
```

### Database tests

Database integration tests **truncate their target tables**. They run only with an explicitly confirmed, local database named `sentiment_test`; never point them at development or production data. Create and migrate a separate database first. With the Compose service above:

```powershell
docker compose exec db createdb -U sentiment sentiment_test
$env:SENTIMENT_TEST_DATABASE_URL = "postgresql+psycopg://sentiment:${encodedPassword}@127.0.0.1:5432/sentiment_test"
$env:SENTIMENT_TEST_DATABASE_CONFIRM = "sentiment_test"
$env:SENTIMENT_DATABASE_URL = $env:SENTIMENT_TEST_DATABASE_URL
python -m alembic upgrade head
python -m pytest -q
ruff check .
```

Restore `SENTIMENT_DATABASE_URL` to the development database afterward. Without the two test variables, PostgreSQL-specific tests skip; unit tests and ordinary API inference tests still run. The API has no authentication or rate limiting, so keep it and the database bound to localhost until access controls are implemented.
