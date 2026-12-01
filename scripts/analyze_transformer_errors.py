"""Analyze transformer validation errors and compare with the prior model."""
import json
import re
from pathlib import Path

from datasets import load_from_disk

from src.data.validation import LABEL_NAMES
from src.models.predict import load_model
from src.models.transformer_predict import TransformerSentiment

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"


def main() -> None:
    val = load_from_disk(str(ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / "validation"))
    model = TransformerSentiment(ROOT / "models" / "distilbert_sentiment")
    results = model.predict_batch(list(val["text"]), batch_size=16)
    baseline = load_model(ROOT / "models" / "tfidf_logistic_regression.joblib")
    baseline_predictions = baseline.predict(val["text"])
    errors = []
    patterns = {"negation": re.compile(r"\b(?:not|never|no|don't|isn't|can't|won't|didn't|ain't)\b", re.IGNORECASE),
                "informal_slang": re.compile(r"\b(?:lol|lmao|omg|wtf|ugh|idgaf)\b", re.IGNORECASE),
                "hashtag": re.compile(r"#\w+")}
    counts = {name: {"all": 0, "errors": 0} for name in patterns}
    both_wrong = transformer_only_wrong = traditional_only_wrong = both_correct = 0
    for index, (row, transformer, old_label) in enumerate(zip(val, results, baseline_predictions, strict=True)):
        true = LABEL_NAMES[int(row["label"])]
        new_wrong = transformer["label"] != true
        old_wrong = LABEL_NAMES[int(old_label)] != true
        both_wrong += int(new_wrong and old_wrong)
        transformer_only_wrong += int(new_wrong and not old_wrong)
        traditional_only_wrong += int(old_wrong and not new_wrong)
        both_correct += int(not new_wrong and not old_wrong)
        for name, pattern in patterns.items():
            hit = bool(pattern.search(row["text"]))
            counts[name]["all"] += int(hit)
            counts[name]["errors"] += int(hit and new_wrong)
        if new_wrong:
            errors.append({"source_index": index, "true": true, "transformer": transformer["label"],
                           "traditional": LABEL_NAMES[int(old_label)]})
    summary = {"validation_rows": len(val), "transformer_errors": len(errors),
        "both_wrong": both_wrong, "transformer_only_wrong": transformer_only_wrong,
        "traditional_only_wrong": traditional_only_wrong, "both_correct": both_correct,
        "pattern_counts": counts,
        "note": "Patterns overlap, do not prove error causes, and examples are validation-only.", "errors": errors}
    path = ROOT / "reports" / "transformer_validation_errors.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2))


if __name__ == "__main__":
    main()
