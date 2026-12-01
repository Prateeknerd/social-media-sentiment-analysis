"""Create a reproducible, separate processed dataset from the pinned raw splits."""
import hashlib
import json
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk

from src.data.preprocessing import prepare_training_rows, preprocess_text
from src.data.validation import validate_label

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"


def main() -> None:
    source = load_from_disk(str(ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}"))
    report = json.loads((ROOT / "reports" / "duplicate_audit.json").read_text(encoding="utf-8"))
    if report["revision"] != REVISION:
        raise ValueError("Duplicate audit revision does not match the dataset")
    pair_text = (ROOT / "reports" / "near_duplicate_pairs.json").read_text(encoding="utf-8")
    if hashlib.sha256(pair_text.encode("utf-8")).hexdigest() != report["near_duplicate_pairs_sha256"]:
        raise ValueError("Near-duplicate pair report does not match the audit")
    pairs = json.loads(pair_text)
    excluded = set()
    for pair in pairs:
        left, right = pair["left"], pair["right"]
        for train_side, other_side in ((left, right), (right, left)):
            if any(row["split"] in {"validation", "test"} for row in other_side):
                excluded.update(row["index"] for row in train_side if row["split"] == "train")
    training = prepare_training_rows(source["train"], excluded_indices=excluded)
    derived = {"train": Dataset.from_list(training)}
    for split in ("validation", "test"):
        derived[split] = Dataset.from_list([
            {"source_index": index, "text": preprocess_text(row["text"]),
             "label": validate_label(row["label"])}
            for index, row in enumerate(source[split])
        ])
        assert len(derived[split]) == len(source[split])
    destination = ROOT / "data" / "processed" / f"tweet_eval_tfidf_{REVISION}"
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; remove it before rerunning")
    DatasetDict(derived).save_to_disk(str(destination))
    print(f"Flagged training indices: {len(excluded)}")
    print(f"Derived sizes: { {split: len(data) for split, data in derived.items()} }")
    print(f"Saved to {destination}")


if __name__ == "__main__":
    main()
