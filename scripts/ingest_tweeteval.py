"""Explicit, bounded ingestion from the pinned on-disk TweetEval dataset."""
import argparse
from pathlib import Path

from datasets import load_from_disk
from sqlalchemy.exc import SQLAlchemyError

from src.database.connection import Database
from src.database.repository import (
    REVISION,
    ensure_tweeteval_source,
    insert_posts,
    prepare_tweeteval_row,
)
from src.database.settings import DatabaseSettings

ROOT = Path(__file__).resolve().parents[1]


def ingest(split: str, start: int, limit: int, batch_size: int) -> dict:
    if split not in ("train", "validation", "test") or start < 0 or not 1 <= limit <= 10000 or not 1 <= batch_size <= 1000:
        raise ValueError("invalid split, start, limit or batch size")
    settings = DatabaseSettings()
    if settings.database_url is None:
        raise RuntimeError("Set SENTIMENT_DATABASE_URL before ingestion")
    path = ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / split
    dataset = load_from_disk(str(path))
    if start >= len(dataset):
        raise ValueError("start exceeds available rows")
    end = min(start + limit, len(dataset))
    db = Database(settings.database_url.get_secret_value())
    inserted = 0
    try:
        with db.session() as session:
            source = ensure_tweeteval_source(session)
            for offset in range(start, end, batch_size):
                stop = min(offset + batch_size, end)
                rows = [prepare_tweeteval_row(index, split, dataset[index]["text"], dataset[index]["label"])
                        for index in range(offset, stop)]
                inserted += insert_posts(session, rows)
            source_id = str(source.id)
    finally:
        db.dispose()
    return {"source_id": source_id, "dataset_revision": REVISION, "split": split,
            "start": start, "examined": end - start, "inserted": inserted,
            "already_present": end - start - inserted}


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()
    try:
        result = ingest(args.split, args.start, args.limit, args.batch_size)
    except (ValueError, TypeError, RuntimeError, OSError, SQLAlchemyError) as exc:
        import sys

        print(f"Ingestion failed ({type(exc).__name__}); check configuration and input.", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
