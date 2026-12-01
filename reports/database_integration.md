# PostgreSQL integration verification

## Environment and migration

No installed PostgreSQL server, Docker executable, or listener on the standard local PostgreSQL port was found. For verification only, PostgreSQL 17.12 Windows binaries were downloaded from EDB, checked against EDB's SHA-256 checksum, and run as an isolated local instance in the workspace on port 55432. Separate `sentiment_test` and `sentiment_demo` databases were created; no existing user database was used. This was not a system-wide installation or a registered service.

Alembic revision `0001_initial` was applied to both isolated databases. `alembic current` reported that revision as head, and `alembic check` found no pending schema changes. A user-configured PostgreSQL database still needs `alembic upgrade head`; Docker Compose is provided as the suggested local setup but could not be run here because Docker was not installed.

## Implemented schema and flow

- `data_sources`: UUID, name, version and metadata, with unique name/version.
- `posts`: UUID, source foreign key, deterministic split/row key, text, optional original source identifier and timestamp, ingestion time, split and optional ground-truth label. Original identifier and timestamp are null for TweetEval.
- `sentiment_predictions`: UUID, post foreign key with cascading deletion, model identifier, predicted label, three bounded scores, prediction time and verified artifact SHA-256.

The existing prediction endpoints remain write-free. `POST /posts/{post_id}/predictions` explicitly analyzes an already stored post and saves a prediction. `DELETE /predictions/{prediction_id}` removes one prediction; `DELETE /posts/{post_id}` removes the post and cascades to predictions. There is no automatic retention period. The service is local-only and has no authentication or rate limiting.

SQL analytics count prediction events, not ground-truth labels. The overview also counts distinct analyzed posts; multiple predictions for the same post count as multiple events. Results can be filtered by model, source and split. Grouped results have bounded limit/offset pagination. The most frequent label uses alphabetical ordering to break ties. No trends are derived from ingestion timestamps.

## Sample verification

Ten pinned TweetEval training rows were explicitly imported into `sentiment_demo` in batches. The first import inserted 10; a second import examined the same 10 and inserted zero. Their original source IDs and timestamps were null. Two explicit predictions were then stored, one per frozen model. The overview reported two predictions across two distinct posts; a direct SQL grouping found one neutral DistilBERT prediction and one negative logistic-regression prediction. The [sample results](database_sample_verification.json) contain only identifiers, scores and aggregate data, not post text.

The existing `/predict` endpoint was exercised against the real model while the sample database was connected and did not change the database count. Live HTTP checks covered the posts and analytics endpoints. Database failures return 503 for database routes without preventing ordinary prediction.

## Tests and limitations

The dedicated PostgreSQL tests require an explicitly confirmed localhost database named `sentiment_test` before truncating their own tables. They cover migration presence, constraints, transaction rollback, duplicate and conflicting reingestion, CRUD and cascades, optional prediction persistence, filters, pagination and database outages. With that database configured, the complete suite passed: **96 tests**, plus Ruff and `pip check`. The existing Starlette test client emitted one deprecation warning.

Frozen model, tokenizer and inference-code hashes were verified against the prior evaluation manifest. No model was trained or evaluated on the held-out test split in this phase. The temporary verification PostgreSQL server is stopped after the checks; its small sample database and a temporary file containing only the disposable local test password remain in the workspace's intermediate `work/postgresql` directory. Automated deletion of the password file was blocked by policy. Neither is part of the project repository. The supplied Compose configuration and a user database have not been started or migrated here.

Stored text can contain sensitive information even without separate author metadata. No automatic purge, authentication, rate limiting, backup deletion or production deployment is implemented. Backups and write-ahead logs can retain deleted data. The TweetEval card lists CC BY 3.0 for sentiment and notes platform terms; review applicable restrictions before redistribution or retention.
