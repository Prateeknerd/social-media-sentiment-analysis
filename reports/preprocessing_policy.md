# Preprocessing and evaluation policy

## Data and reproducibility

The source is the unchanged TweetEval sentiment revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`. The official split membership and source rows are never modified. The derived dataset includes a zero-based `source_index` within its original split. Its raw and processed copies are ignored by Git; reports contain indices and labels, not post text. Run the commands below from the repository root with the project environment activated, after running the EDA notebook to download the pinned data:

```powershell
python -m scripts.audit_duplicates
python -m scripts.prepare_dataset
python -m pytest -q
```

The preparation command refuses to overwrite an existing derived output. Remove the specific `data/processed/tweet_eval_tfidf_<revision>` directory before rebuilding. The audit report records a hash of the pair file and the preparation command checks it and the revision. Do not edit either report independently.

## Exact and near-duplicate investigation

All 25 repeated exact-text groups occur within training: 22 groups have consistent labels, and three have conflicting labels. The consistent groups contain 26 extra rows. Each conflicting group has two rows, for six ambiguous rows total; two groups conflict between neutral and positive and one between neutral and negative. Index and label details are in `duplicate_audit.json`. No post text is included there.

Near duplicates are assessed by case-folding and collapsing whitespace, splitting into word and non-whitespace symbol tokens, making sets of consecutive three-token shingles, and computing Jaccard similarity (intersection divided by union). Two distinct normalized texts are flagged at similarity >= 0.8, provided each has at least three distinct shingles. A rare-shingle prefix index narrows candidate comparisons and the exact similarity is then calculated. A separate brute-force cross-check over 795 normalized texts, including all flagged pairs, found the same 236 normalized-text pairs. This method is lexical: paraphrases, changed word orders, or shorter strings can be missed, and highly similar texts can have different meanings.

There are 218 original-row train/train pairs and 20 train/validation pairs (20 distinct training rows and 17 validation rows). Of those 20 cross-split pairs, 17 have the same label and three have different labels; matching text patterns do not establish which annotation is correct. There is one validation/validation pair and one test/test pair, and no train/test or validation/test pairs detected. Row-pair totals can differ from the 236 normalized-text pairs because a normalized text can represent more than one original row. Four training and 92 test rows were too short under this rule; they were not checked for near matches. Case/whitespace-normalized exact overlap between splits was separately checked in EDA and was zero. Pair indices and scores are saved in `near_duplicate_pairs.json` for review; they are candidates, not proof of duplication.

## Derived training data

1. Validate that each text is a nonblank string and each label is an integer 0, 1, or 2. Fail on invalid inputs instead of silently dropping them.
2. Identify exact-text groups using original text, before normalization. Exclude all six rows in conflicting groups; retain the first row of each same-label group and remove the 26 other copies. Do not guess a correct label.
3. Conservatively exclude the 20 training rows with near-match candidates in validation. The same rule would exclude training-side candidates involving test; none were found here. Exact copies of an excluded training text are excluded too. This can remove genuinely distinct posts, so it is an explicit tradeoff. Near duplicates within training are retained; no clustering or labels are inferred.
4. Apply the same deterministic `preprocess_text` function to each retained training row and every evaluation row. The resulting derived sizes are 45,563 train, 2,000 validation and 12,284 test. No official evaluation rows are excluded.

The processed evaluation text differs from the raw text by the documented normalization, but every row, label, order, and split membership is preserved. No transformer should consume these TF-IDF-preprocessed texts: it should use the raw text and the pretrained tokenizer, with the same source-index filtering policy for a fair comparison.

## Text transformations

- Collapse whitespace and trim ends for consistency.
- Replace `http://`, `https://`, and `www.` URL forms with `URL`; preserve trailing punctuation. The rule is intentionally simple and may not cover every URL spelling.
- Replace social mentions such as `@user` with `USER`; an email address is not treated as a mention. This limits reliance on individual handles.
- Keep letter case, contractions, negations, hashtags, punctuation, non-English characters, and emojis. Do not stem or remove stopwords. The tokenization step in the future vectorizer must deliberately retain useful emoji and punctuation; scikit-learn's default word token pattern would discard many of them.

These transformations do not fit a vocabulary or use label information. The same callable must be incorporated into the persisted TF-IDF pipeline or invoked identically before both fitting and inference. Do not preprocess twice accidentally. Transformer tokenization is a separate path.

## Evaluation policy

Use the untouched official validation and test membership. Tune using training and validation only; reserve test for final reporting and never fit TF-IDF or select hyperparameters using test data. Report macro-F1, class-level precision/recall/F1, accuracy, confusion matrices, and the exact split and exclusion policy. If an alternative exclusion-based sensitivity analysis is ever needed, report it **separately** alongside the complete official-set results, with explicit row counts and reasons. Both model families must use the same evaluation rows and labels. Because training rows are excluded using cross-split similarity, results are not directly identical to standard benchmark training; document that distinction. The test split remains an untouched evaluation set, but its text was inspected for similarity, so this is not a fully blind protocol.

This is a historical English-language dataset with no timestamps. Neither approximate matching nor normalization establishes authorship, semantic equivalence, annotation correctness, or generalization to other platforms.
