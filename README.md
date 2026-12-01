# Social Media Sentiment Analysis

[![CI](https://github.com/Prateeknerd/social-media-sentiment-analysis/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Prateeknerd/social-media-sentiment-analysis/actions/workflows/ci.yml)

An incremental portfolio project for classifying English social media posts as negative, neutral, or positive and exploring the results. The original dataset splits have been downloaded and audited. Both models have been evaluated on validation and the original held-out test split. FastAPI, optional PostgreSQL persistence, and a Streamlit dashboard are available locally.

## Architecture

```mermaid
flowchart LR
    data[TweetEval posts] --> prep[Audit and preprocessing]
    prep --> models[Frozen logistic regression and DistilBERT]
    models --> api[FastAPI inference]
    ui[Streamlit dashboard] --> api
    api -->|Explicit persistence| db[(PostgreSQL)]
    db -->|Analytics| api
```

Training and inference are separate. The API loads an existing artifact and never trains on a request. The dashboard calls the API and does not load models itself.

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
7. Add the dashboard and keyword-frequency analysis (completed). Real historical trends require a suitable timestamped source.
8. Add and verify local containers and GitHub Actions CI (completed). A public-demo configuration is prepared; cloud deployment is optional and has not been performed.

## Current status and limitations

The pinned TweetEval sentiment data and model weights are local, Git-ignored artifacts; a fresh clone needs the artifacts recreated or obtained from a trusted source. No hosted service is configured. Model scores are not calibrated confidence probabilities. Automated tests run with `python -m pytest`.


## Deployment status

The full FastAPI, PostgreSQL and Streamlit application is verified locally with Docker Compose. **There is no live demo URL:** no public cloud service or paid subscription was created. [Deployment preparation](reports/deployment_preparation.md) compares free and low-cost options and documents their limits. Streamlit Community Cloud is a possible free experiment, but the existing Compose architecture and security controls have not been verified on that platform.

For a future approved deployment, `deployment/Dockerfile` prepares a CPU-only, inference-only container: Streamlit listens on port 7860, FastAPI listens only on loopback, and all database routes are disabled. The dashboard explains that database pages are unavailable. Shared per-process prediction rate, concurrency and body-size limits supplement existing input validation; they do not replace platform-level abuse protection or a production security review. The public demonstration does not store submitted text in PostgreSQL. The local three-service setup and its optional persistence are unchanged.

```mermaid
flowchart LR
    visitor[Visitor] --> dashboard[Public Streamlit]
    dashboard -->|localhost only| api[Private FastAPI]
    api --> models[Verified frozen models]
    store[Private artifact store] -. immutable revision and hashes .-> models
```

The model artifacts are not in GitHub. To prepare reviewable bundles on your own machine, run the commands below from the activated project environment. The destination directories must be new and outside the repository; the model bundle contains only manifest-verified model and tokenizer files and must be treated as sensitive until you decide where to store it.

```powershell
python -m scripts.prepare_space models "$env:TEMP\sentiment-frozen-bundle"
python -m scripts.prepare_space space "$env:TEMP\sentiment-space-bundle"
```

The model manager verifies SHA-256 hashes before loading, and the optional Space startup can download only a pinned full commit from a private Hugging Face model repository using a read-only platform secret. No model or application bundle is uploaded by these commands. See the [deployment report](reports/deployment_preparation.md) for future upload steps, security tradeoffs and hosting comparisons. Do not publish a demo before choosing a suitable free platform and reviewing its access controls and resource limits.

To try the inference-only container **locally** with the existing trusted model files:

```powershell
docker build -f deployment/Dockerfile -t sentiment-public-demo .
$modelPath = (Resolve-Path .\models).Path
docker run --rm -p 127.0.0.1:7860:7860 --mount "type=bind,source=$modelPath,target=/app/models,readonly" sentiment-public-demo
```

Open `http://127.0.0.1:7860` and stop the foreground container with Ctrl+C. The container verifies both models before starting and loads them lazily on first use. It does not expose the internal API port on the host. The local Compose instructions below continue to support database storage separately.

## Continuous integration

The [CI workflow](.github/workflows/ci.yml) runs on pushes to `master`, pull requests targeting `master`, and manual dispatch. It has read-only repository permissions and cancels superseded runs for the same branch or pull request. CI checks changes automatically; it does **not** deploy the application or publish images. The badge above links to the hosted workflow and its current status; inspect an actual run before treating CI as passed.

The Python job uses an Ubuntu runner, Python 3.13, CPU-only PyTorch and pinned inference dependencies from `docker/requirements-*.txt`; other project and development dependencies use the ranges in `pyproject.toml`, so this is not a fully locked environment. The earlier local model work used Windows and CUDA, while CI uses Linux and CPU. Pip downloads are cached. The job runs `pip check`, Ruff, Alembic migrations, and the entire Pytest collection against an isolated PostgreSQL 17 service named `sentiment_test`; the test credentials are disposable CI-only values. Pytest checks include preprocessing and synthetic-model units, mocked API and dashboard tests, and real PostgreSQL constraints and analytics. Small synthetic test fixtures fit a toy logistic classifier and instantiate a random tiny transformer; CI does not retrain either frozen model or access the held-out test set.

The repository does not contain the frozen model weights or raw dataset. In a clean checkout, four tests are expected to skip: the real-artifact API integration, the real logistic artifact, the real transformer checkpoint, and real TweetEval ingestion. Pytest prints their reasons. `scripts/check_ci_report.py` rejects any unexpected skip and verifies that PostgreSQL tests actually passed. JUnit results are uploaded for seven days. A local Linux CPU clean-checkout rehearsal passed 101 tests, including seven PostgreSQL tests, and skipped those four; that is not a hosted GitHub Actions result. Tests using actual frozen artifacts remain local until an appropriate trusted artifact source is provided.

The separate Docker job validates Compose, builds both images, and starts an isolated PostgreSQL/API/dashboard stack without model weights. It checks migrations, health, saved comparison, empty database analytics, and dashboard-to-API networking, then removes that disposable CI stack. It cannot verify real inference or artifact hashes without the excluded models. It does not publish images. GitHub-hosted runners are fresh, so the Docker job does not depend on a persistent local image cache.

To reproduce the Python checks locally in a clean checkout with an **isolated** PostgreSQL database named `sentiment_test`, create and migrate that database first, then in PowerShell with the project virtual environment activated:

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu"
python -m pip install -r docker/requirements-api.txt -r docker/requirements-dashboard.txt -e ".[dev,transformer,api,dashboard]"
python -m pip check
python -m ruff check .
$env:SENTIMENT_TEST_DATABASE_URL = "postgresql+psycopg://<test-user>:<encoded-password>@127.0.0.1:5432/sentiment_test"
$env:SENTIMENT_TEST_DATABASE_CONFIRM = "sentiment_test"
$env:SENTIMENT_DATABASE_URL = $env:SENTIMENT_TEST_DATABASE_URL
python -m alembic upgrade head
python -m pytest -q -ra --junitxml=pytest-results.xml
python scripts/check_ci_report.py pytest-results.xml # only for a clean checkout without models or raw data
```

The database tests truncate test tables and intentionally refuse a database that is not explicitly named and confirmed as `sentiment_test` on localhost. Never point them at development or production data. See the PostgreSQL section for Docker setup and password encoding. For CI-like Docker checks, use the Compose commands below with an empty `models/` directory and a separate Compose project name. If CI fails, inspect the failing job, pytest skip reasons and uploaded XML; verify service readiness, migrations, dependencies and the configured database before retrying. Model-inference errors require the trusted frozen artifacts and cannot be diagnosed from the artifact-free Docker smoke test alone.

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

## Streamlit dashboard

The dashboard provides overview counts, individual and batch predictions, model comparison, a paginated post explorer, and word/hashtag frequencies. Counts distinguish prediction events from distinct posts. The comparison page reads saved validation and final test reports through the API; it does not repeat evaluation. Model size and latency charts show the recorded benchmark conditions.

![Dashboard overview](docs/screenshots/overview.jpg)

![Model comparison](docs/screenshots/model_comparison.jpg)

The following local public-mode screenshot uses a synthetic example. A [12-second screenshot walkthrough](docs/dashboard-walkthrough.gif) shows prediction, batch analysis and comparison; it is a sequence of captured screens, not a continuous recording.

![Sentiment prediction](docs/screenshots/prediction.jpg)

![Batch analysis](docs/screenshots/batch.jpg)

Start the API and dashboard in separate PowerShell terminals, from the project directory:

```powershell
# Terminal 1
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,transformer,api,dashboard]"
$env:SENTIMENT_DEVICE = "auto" # auto, cpu, or cuda
# Set SENTIMENT_DATABASE_URL and run the migrations first if analytics are needed.
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

```powershell
# Terminal 2
.\.venv\Scripts\Activate.ps1
$env:SENTIMENT_API_URL = "http://127.0.0.1:8000" # optional; this is the default
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Open [the local dashboard](http://127.0.0.1:8501). For PostgreSQL installation, database setup and migrations, follow the section below. Prediction and saved model comparison work without a database; database views show an unavailable message until it is configured. Model weights are excluded from Git: see the model reports above for reproduction instructions, and use only trusted artifacts. The first prediction can be slow while the API loads a model. Restart the API after changing its configuration.

Batch input supports one text per line or a UTF-8 CSV containing a `text` column, at most 1 MB, 32 nonblank texts per request, and 5,000 characters per text. Results can be downloaded as CSV; formula-like cells are escaped. Submitted texts are not automatically written to PostgreSQL, though they can remain in the local Streamlit session until cleared. The explorer explicitly returns stored text, so use the API and dashboard only in a trusted environment; neither provides authentication or rate limiting. Explorer filters are applied in PostgreSQL, and sentiment and model filters must match the same prediction event. Large source or grouped-result lists may be truncated, with a warning.

Keywords are literal token frequencies, not semantic topics: URLs and mentions are removed and a small common-word list is omitted. Word matching depends on PostgreSQL's locale and is not a comprehensive multilingual tokenizer. Hashtags and words are counted across matching distinct posts, including repeated occurrences within a post. TweetEval has no original timestamps, so no historical sentiment trend is inferred from ingestion time. Scores are uncalibrated, and DistilBERT truncates after 128 tokens. See [dashboard verification](reports/dashboard_verification.md) for the local checks.

If the dashboard cannot connect, check the API address, server process and firewall. If prediction fails, verify that the frozen model artifacts and manifest exist and that the selected device is available. If database views fail, check `SENTIMENT_DATABASE_URL`, PostgreSQL availability and migrations; the API must receive the variable in its own terminal.

## Local Docker Compose stack

The Compose file defines three services on the private Compose network: `dashboard` calls `http://api:8000`, and the API connects to PostgreSQL at `db:5432`. API, dashboard and PostgreSQL host ports bind to `127.0.0.1`, not all interfaces. PostgreSQL uses the existing `sentiment_postgres` named volume. API and dashboard processes run as non-root users, expose service health checks, and restart unless stopped. The API defaults to CPU, lazily loads models, and does not train at startup. Each health check confirms that the service responds; it does not prove model readiness or database migrations. Services intentionally do not wait for one another, so predictions and model comparison remain usable when PostgreSQL is down.

**Verification status:** Both application images were built and the three-service stack was exercised on Windows with Docker Desktop 4.101.0, Linux Engine 29.10.1 and Compose 5.8.1. Mounted CPU inference, migrations, dashboard connectivity and database persistence across restart and container recreation passed in an isolated verification project. See [the runtime verification report](reports/docker_runtime_verification.md) for the scope and results. Docker Desktop with Compose v2.24 or later and Linux containers is required. Windows users must allow Docker Desktop access to the drive containing the project or model directory, and model files must be readable by container user UID 10001. The API and dashboard have no authentication or rate limiting; this stack is for trusted local use, not public deployment.

### Frozen model artifacts

The build context excludes `models/`, data, credentials and local environments. The API mounts `./models` read-only by default. It needs `tfidf_logistic_regression.joblib`, `tfidf_logistic_regression.metadata.json`, and the complete `distilbert_sentiment/` directory including `model.safetensors`, configuration and tokenizer files. These artifacts are Git-ignored. A clone must obtain **the exact frozen artifacts from a trusted backup**; do not load untrusted Joblib files. The API verifies their hashes and the frozen inference code against the committed `reports/final_evaluation_manifest.json` before loading either model. Missing or altered files result in model-unavailable responses; the manifest must not be replaced to bypass verification.

The [traditional training report](reports/traditional_model_evaluation.md), [transformer training report](reports/transformer_evaluation.md), pinned dataset/checkpoint revisions and package snapshots describe how the models were produced. Retraining on another machine may not reproduce byte-identical artifacts, especially across devices and operating systems; a newly trained model that fails the frozen hashes is not the evaluated model. No model is downloaded or trained by container startup. Set `SENTIMENT_MODEL_PATH` to an existing directory if the artifacts are elsewhere; Compose v2.24+ will fail rather than silently create a missing mount source. The Linux image pins the versions used for the saved scikit-learn pipeline and selects CPU PyTorch; both frozen models loaded successfully in the tested Linux container.

### Start, migrate and stop

From PowerShell in the project directory, after installing and starting Docker Desktop, use an existing frozen `models/` directory. The default database and user are both `sentiment`. Use the same password in both variables; URL encoding matters for characters such as `@`, `:` and `/`. The example below keeps the password out of the command itself, but environment variables are still visible to local processes and Docker administrators:

```powershell
$securePassword = Read-Host 'Local PostgreSQL password' -AsSecureString
$env:POSTGRES_PASSWORD = [System.Net.NetworkCredential]::new('', $securePassword).Password
$encodedPassword = [System.Uri]::EscapeDataString($env:POSTGRES_PASSWORD)
$env:SENTIMENT_DATABASE_URL = "postgresql+psycopg://sentiment:${encodedPassword}@db:5432/sentiment"
# Optional, existing directory containing the trusted frozen artifacts:
# $env:SENTIMENT_MODEL_PATH = 'C:\path\to\models'
docker compose config --quiet
docker compose up -d --build
docker compose ps
# Once db is healthy, run the existing migrations explicitly:
docker compose exec api python -m alembic upgrade head
docker compose exec api python -m alembic current
```

Open [the dashboard](http://127.0.0.1:8501), [API health](http://127.0.0.1:8000/health), or [API documentation](http://127.0.0.1:8000/docs). Compose takes its values from the shell or a local `.env` file; `.env.example` shows placeholders and is not automatically loaded by the application. Never commit a real `.env`. Do not print `docker compose config` without `--quiet`, since the rendered configuration can contain credentials. The PostgreSQL initialization variables apply only when the volume is first created; changing them later does not update the existing database user or password.

Run `docker compose down` to stop the stack while **retaining** its named database volume. `docker compose down -v` deletes the volume and its stored data; use it only when that data is no longer needed. Database changes are never automatically removed or reset. The database-only host workflow below remains available via the localhost-bound PostgreSQL port.

### Runtime checks after Docker installation

Run `docker compose ps` and inspect `docker compose logs api dashboard db` for startup errors. Confirm `/health` and `/models/compare` respond, then send one sample request to `/predict` for each model and open the dashboard. A healthy API can still have missing models; check `/models` and perform predictions to verify the mount, dependencies and hashes. Confirm PostgreSQL is healthy, run the migration commands above, explicitly ingest or create a test record through the documented database workflow, and check the analytics endpoints. Restart only the database with `docker compose restart db` and confirm the test record remains. Finally stop PostgreSQL and confirm prediction and saved comparison still work, then restart it. These checks passed on the development machine; repeat them for each new environment and artifact set.

If a mount is missing or inaccessible, check `SENTIMENT_MODEL_PATH`, Windows drive sharing, file permissions and the frozen manifest. For database errors, confirm the URL uses host `db`, encoded credentials, a healthy database and applied migrations. If the dashboard cannot reach the API, inspect service logs and the internal API address. `docker compose config --quiet` checks the resolved Compose configuration without printing secrets, but it does not verify runtime behavior.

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

No global PostgreSQL or Docker installation was found during development. The Compose file includes PostgreSQL and binds its port to localhost; `docker compose up -d db` starts only that service. After installing Docker, run from the project root in PowerShell:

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
| GET | `/posts/count` | Count stored posts |
| GET | `/sources` | List registered data sources |
| POST | `/posts/search` | Search and filter stored post text with pagination |
| DELETE | `/posts/{post_id}` | Delete a post and all its stored predictions |
| DELETE | `/predictions/{prediction_id}` | Delete one prediction while retaining its post |
| POST | `/posts/{post_id}/predictions` | Explicitly run a model on an existing stored post and save the result |
| GET | `/analytics/overview` | Count prediction events and distinct analyzed posts; show most frequent label |
| GET | `/analytics/sentiment` | Predicted-label distribution |
| GET | `/analytics/sources` | Predicted-label counts by source and dataset version |
| GET | `/analytics/models` | Predicted-label counts by model and artifact version |
| GET | `/analytics/splits` | Predicted-label counts by original dataset split |
| GET | `/analytics/keywords` | Count words or hashtags across matching stored posts |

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
