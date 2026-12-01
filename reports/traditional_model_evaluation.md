# Traditional sentiment classifier: validation results

These are **validation results only**, measured on all 2,000 official validation rows. No final test evaluation has been performed. The original dataset and splits are unchanged. Training used 45,563 derived training rows with the exclusions documented in [the preprocessing policy](preprocessing_policy.md). Test text was previously inspected for near duplicates, so this is not a fully blind test protocol.

## Model and selection

The baseline is `DummyClassifier(strategy="most_frequent")`. The candidate pipeline is:

1. The shared `preprocess_text` function, applied once to raw source text by a batch transformer inside the persisted pipeline.
2. TF-IDF with a custom tokenizer retaining hashtags, contractions, individual symbols and emoji; case is lowered at vectorization. Word unigrams and, where configured, bigrams are retained. Whitespace, URL, and mention normalization is shared with inference.
3. Multinomial logistic regression with `lbfgs`, maximum 500 iterations, and random seed 42.

TF-IDF and logistic regression are fit only on the derived training rows. The script selects the candidate with the highest validation macro-F1; ties are resolved by the order listed below. The fitted pipeline is saved as `models/tfidf_logistic_regression.joblib`, with label mapping and environment versions in its metadata JSON. The best candidate uses unigrams and bigrams, `max_features=100000`, `min_df=2`, `C=1.0`, and `class_weight="balanced"`; its training vocabulary has 100,000 features. Training the selected pipeline took **7.18 seconds** on this machine with BLAS thread counts set to one, excluding data loading, evaluation and artifact logging. Times vary across machines.

| Model | Accuracy | Macro-F1 | Weighted-F1 | Fit seconds |
| --- | ---: | ---: | ---: | ---: |
| Majority (neutral) | 0.4345 | 0.2019 | 0.2632 | 0.01 |
| Unigram, C=1 | 0.6845 | 0.6367 | 0.6784 | 2.52 |
| Bigram, C=1, unweighted | 0.6865 | 0.6385 | 0.6798 | 7.56 |
| **Bigram, C=1, balanced** | **0.6710** | **0.6504** | **0.6751** | **7.18** |
| Bigram, C=0.25 | 0.6530 | 0.5575 | 0.6300 | 4.88 |
| Compact bigram, C=2 | 0.6895 | 0.6501 | 0.6852 | 6.61 |

The selected model's lead over the compact candidate is about 0.00026 macro-F1 on this particular validation set; it should not be interpreted as a robust superiority claim. The full configurations and unrounded results are in `traditional_validation_results.json`.

## Per-class validation results

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.4727 | 0.6667 | 0.5532 | 312 |
| Neutral | 0.6927 | 0.6226 | 0.6558 | 869 |
| Positive | 0.7612 | 0.7241 | 0.7422 | 819 |

The majority baseline always predicts neutral: its neutral precision is 0.4345, recall 1.0000, and F1 0.6058; negative and positive precision, recall and F1 are all zero. It has accuracy 0.4345, macro-F1 0.2019 and weighted-F1 0.2632.

### Confusion matrix for the selected model

Rows are true labels; columns are predicted labels.

| True \ Predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | 208 | 79 | 25 |
| Neutral | 167 | 541 | 161 |
| Positive | 65 | 161 | 593 |

For example, 167 neutral posts were predicted negative and 161 were predicted positive. The model correctly identified 208 of 312 negative posts. The 658 total validation errors are indexed without post text in `validation_errors.json`.

The unweighted bigram model gives negative precision/recall 0.6538/0.3814; balanced weighting changes them to 0.4727/0.6667. It finds more negative posts, but generates more false negative-class predictions, and neutral recall falls from 0.7664 to 0.6226. Accuracy falls from 0.6865 to 0.6710. This is a concrete precision/recall tradeoff, not an unqualified improvement.

## Validation error analysis

Examples below are brief paraphrases of individually inspected errors, identified by zero-based validation row index. The gold label is an annotation, not necessarily an unquestionable interpretation. These few examples illustrate possibilities; they do not measure how often a pattern causes errors.

- **Negation/context, row 10:** a post explaining that admission is not free was labeled negative but predicted neutral. Its sentiment is partly implicit in the context and an emoticon.
- **Mixed language and slang, row 30:** a post about a public figure uses a negated slang expression and discusses media; it was labeled positive but predicted negative. Positive and negative cues can coexist in one post.
- **Possible irony/context, row 292:** a post expressing disappointment ends with a phrase of thanks. It was labeled neutral but predicted negative. The intended tone and annotation may be debatable; a short bag-of-words representation cannot reliably infer sarcasm.
- **Context-dependent, row 65:** a post about remembering a video release was labeled positive but predicted neutral; the excitement is not explicit in a simple sentiment word.
- **Slang/context, row 185:** a post saying the author cannot play ends with `lol`; it was labeled negative but predicted neutral. The slang token can occur in several emotional contexts.

Simple overlapping pattern counts give context, not causal explanations: of 329 validation posts containing a listed negation expression, 149 were misclassified; of 55 matching the small slang list, 22 were misclassified. The validation set contained no characters in Unicode category `So` in this check, so it cannot demonstrate emoji performance. This is only a rough emoji proxy; ASCII emoticons and other Unicode forms are not covered. The tokenizer can preserve emoji, but the model cannot learn a useful emoji weight for a token absent from training or removed by `min_df`.

## Limitations

The historical, English-only dataset and its train/validation class distributions limit generalization. Neutral labels can include ambiguous or mixed posts. The model uses local token counts rather than deep context, and does not reliably understand irony, negation scope, slang, or emoji. Some candidate selection decisions were made using this same validation set, so the reported best score is optimistic as an estimate of performance on unseen data. Predictive probabilities have not been calibrated. MLflow's local file store is in maintenance mode; the lightweight setup is appropriate for this local experiment but a supported database-backed store should be used for a durable shared service. Pickle/joblib files must only be loaded from trusted sources.

## Reproduction

Use Python 3.13 and the dataset and derived-data preparation commands in the preprocessing policy. `reports/training_requirements_snapshot.txt` records the exact installed packages from this run; it is a platform-specific snapshot, not a cross-platform lockfile. In PowerShell, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r reports/training_requirements_snapshot.txt
python -m pip install -e . --no-deps
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:MLFLOW_ENABLE_TELEMETRY = "false"
python -m scripts.train_baseline
python -m scripts.analyze_validation_errors
python -m pytest -q
ruff check src scripts tests
```

The training command creates additional local MLflow runs, and overwrites the selected model and validation result report. Local `mlruns/`, `mlartifacts/`, and model artifacts are ignored by Git. MLflow logs each fitted baseline/candidate artifact, configuration, fit time, validation metrics and confusion matrix JSON. Only load trusted joblib files. To use the selected model:

```python
from src.models.predict import load_model, predict_labels
model = load_model("models/tfidf_logistic_regression.joblib")
print(predict_labels(model, ["I love this!", "This is not good."]))
```
