"""Audit exact duplicates and token-trigram Jaccard near duplicates.

Run from the repository root: python -m scripts.audit_duplicates
Only aggregate statistics and original split row indices are written; text is not.
"""
import hashlib
import json
import re
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

from datasets import load_from_disk

ROOT = Path(__file__).resolve().parents[1]
REVISION = "b3a375baf0f409c77e6bc7aa35102b7b3534f8be"
SPLITS = ("train", "validation", "test")
THRESHOLD = 0.8
TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def shingles(text: str) -> frozenset[tuple[str, ...]]:
    tokens = TOKEN.findall(normalized(text))
    return frozenset(zip(tokens, tokens[1:], tokens[2:]))


def main() -> None:
    dataset = load_from_disk(str(ROOT / "data" / "raw" / f"tweet_eval_sentiment_{REVISION}"))
    by_exact = defaultdict(list)
    by_normalized = defaultdict(list)
    for split in SPLITS:
        for index, row in enumerate(dataset[split]):
            item = (split, index, int(row["label"]))
            by_exact[row["text"]].append(item)
            by_normalized[normalized(row["text"])].append(item)

    repeated = [items for items in by_exact.values() if len(items) > 1]
    conflict = [items for items in repeated if len({item[2] for item in items}) > 1]
    exact_report = {
        "repeated_text_groups": len(repeated),
        "extra_rows": sum(len(items) - 1 for items in repeated),
        "same_label_repeated_groups": sum(len({item[2] for item in items}) == 1 for items in repeated),
        "conflicting_groups": len(conflict),
        "conflicting_rows": sum(len(items) for items in conflict),
        "conflicts": [{"rows": [{"split": s, "index": i, "label": label} for s, i, label in items]} for items in conflict],
    }

    # An inverted prefix index with globally ordered shingles finds all candidates
    # meeting Jaccard >= threshold for the chosen representation; verify each pair.
    docs = []
    skipped = Counter()
    for text, items in by_normalized.items():
        grams = shingles(text)
        if len(grams) < 3:
            skipped.update(item[0] for item in items)
            continue
        docs.append((grams, items))
    frequency = Counter(gram for grams, _ in docs for gram in grams)
    docs.sort(key=lambda doc: len(doc[0]))
    index = defaultdict(list)
    pairs = []
    comparisons = 0
    for doc_id, (grams, items) in enumerate(docs):
        ordered = sorted(grams, key=lambda gram: (frequency[gram], gram))
        prefix_length = len(grams) - ceil(THRESHOLD * len(grams)) + 1
        candidates = set()
        for gram in ordered[:prefix_length]:
            candidates.update(index[gram])
        for other_id in candidates:
            other_grams, other_items = docs[other_id]
            if len(other_grams) < ceil(THRESHOLD * len(grams)):
                continue
            comparisons += 1
            similarity = len(grams & other_grams) / len(grams | other_grams)
            if similarity >= THRESHOLD:
                pairs.append({"similarity": round(similarity, 6),
                    "left": [{"split": s, "index": i, "label": label} for s, i, label in other_items],
                    "right": [{"split": s, "index": i, "label": label} for s, i, label in items]})
        for gram in ordered[:prefix_length]:
            index[gram].append(doc_id)
    pairs.sort(key=lambda pair: (pair['left'][0]['split'], pair['left'][0]['index'], pair['right'][0]['split'], pair['right'][0]['index']))
    pair_categories = Counter()
    affected = defaultdict(set)
    for pair in pairs:
        for left in pair['left']:
            for right in pair['right']:
                a, b = left['split'], right['split']
                category = '-'.join(sorted((a, b), key=SPLITS.index))
                pair_categories[category] += 1
                affected[category].add((a, left['index']))
                affected[category].add((b, right['index']))
    pairs_json = json.dumps(pairs, indent=2)
    report = {"near_duplicate_pairs_sha256": hashlib.sha256(pairs_json.encode("utf-8")).hexdigest(),
        "revision": REVISION, "exact": exact_report,
        "near_duplicate_method": "casefold, whitespace normalization, word/symbol token trigrams; set Jaccard >= 0.8; at least 3 distinct trigrams; identical normalized text grouped",
        "near_duplicate_normalized_text_pairs": len(pairs),
        "row_pair_counts_by_split": dict(pair_categories),
        "affected_rows_by_split_pair": {key: len(value) for key, value in affected.items()},
        "skipped_rows_with_fewer_than_three_distinct_trigrams": dict(skipped),
        "candidate_comparisons": comparisons}
    target = ROOT / 'reports'
    target.mkdir(exist_ok=True)
    (target / 'duplicate_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (target / 'near_duplicate_pairs.json').write_text(pairs_json, encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
