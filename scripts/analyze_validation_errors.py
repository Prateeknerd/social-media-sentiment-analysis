"""Summarize validation errors without exporting raw post text."""
import json
import re
import unicodedata
from pathlib import Path

from datasets import load_from_disk

from src.data.validation import LABEL_NAMES
from src.models.predict import load_model

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"


def main() -> None:
    validation = load_from_disk(str(ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}" / "validation"))
    model = load_model(ROOT / "models" / "tfidf_logistic_regression.joblib")
    predictions = model.predict(validation["text"])
    patterns = {
        "negation": re.compile(r"\b(?:not|never|no|don't|isn't|can't|won't|didn't|ain't)\b", re.IGNORECASE),
        "informal_slang": re.compile(r"\b(?:lol|lmao|omg|wtf|ugh|idgaf)\b", re.IGNORECASE),
        "hashtag": re.compile(r"#\w+"),
    }
    totals = {name: {"all": 0, "errors": 0} for name in (*patterns, "unicode_other_symbol")}
    errors = []
    for index, (row, pred) in enumerate(zip(validation, predictions, strict=True)):
        true, predicted = int(row["label"]), int(pred)
        wrong = true != predicted
        hits = {key: bool(pattern.search(row["text"])) for key, pattern in patterns.items()}
        hits["unicode_other_symbol"] = any(unicodedata.category(char) == "So" for char in row["text"])
        for key, hit in hits.items():
            totals[key]["all"] += int(hit)
            totals[key]["errors"] += int(hit and wrong)
        if wrong:
            errors.append({"source_index": index, "true": LABEL_NAMES[true], "predicted": LABEL_NAMES[predicted]})
    output = {"note": "Patterns overlap, are proxies, and do not establish causes of error; So is not a complete emoji detector.",
              "validation_rows": len(validation), "incorrect": len(errors), "pattern_counts": totals,
              "errors": errors}
    (ROOT / "reports" / "validation_errors.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({key: val for key, val in output.items() if key != "errors"}, indent=2))


if __name__ == "__main__":
    main()
