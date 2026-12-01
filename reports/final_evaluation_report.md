# Final held-out test evaluation

The two model configurations, artifacts, preprocessing code, label mapping, data revision, software versions, and evaluation script were frozen in [`final_evaluation_manifest.json`](final_evaluation_manifest.json) before this final evaluation opened the test split. The evaluation used the same **12,284 original test rows**, in original order, for both models. No test rows were excluded, relabeled, or fitted on; no training, tuning or checkpoint selection occurred during evaluation.

The prior EDA did inspect the test split, including class counts, and the duplicate audit inspected test text and labels when looking for conflicting labels. Test labels were not used to select hyperparameters or checkpoints before this evaluation. The test is therefore **not fully blind**. In addition, using its results to inform a deployment recommendation means a future independently collected evaluation is advisable before claiming prospective performance.

## Frozen configurations and provenance

- **Dataset:** TweetEval sentiment revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`. Labels: 0 negative, 1 neutral, 2 positive. Test files and saved predictions are hashed in [`final_test_results.json`](final_test_results.json).
- **Logistic regression:** TF-IDF word unigrams/bigrams, maximum 100,000 features, minimum document frequency 2, `C=1.0`, balanced class weights. Its saved pipeline contains whitespace/URL/mention handling and the sentiment tokenizer. Training run ID: `1aa4ac3440bd457784007022ebe2f3c9`. Joblib SHA-256: `32c754c84a0ef9eaeddbb03c33b3d14cb6341838c265f8c6a7f344ba2927c905`.
- **DistilBERT:** `distilbert/distilbert-base-uncased`, checkpoint revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, best validation epoch 2; raw text, saved uncased WordPiece tokenizer, maximum length 128. Training used 2 epochs, batch size 8, accumulation 2, AdamW learning rate 2e-5, weight decay 0.01 and seed 42. Training run ID: `2e57e550420746c890e3f83a9d4f61b1`. Saved weights SHA-256: `8d516c4718a5c40b00aecc659c0358991fe90ac1b7adc9948c62627e4a1a6046`.
- **Evaluation script:** `scripts/final_evaluation.py`, SHA-256 `838b08e1ef2ffa951a5740b217a670c361b3bdae5629c373329484bbc078f86b`. The manifest also hashes the tokenizer, model configuration and all code used for preprocessing, inference, metrics and bootstrap. Environment versions and the CUDA inference configuration are recorded there.

## Validation and test comparison

| Model | Validation accuracy | Test accuracy | Change | Validation macro-F1 | Test macro-F1 | Change | Test weighted-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.6710 | 0.6094 | -0.0616 | 0.6504 | 0.6039 | -0.0465 | 0.6102 |
| DistilBERT | 0.7390 | 0.6945 | -0.0445 | 0.7237 | 0.6938 | -0.0300 | 0.6942 |

Both models declined on the held-out split: logistic macro-F1 fell by 4.65 percentage points and DistilBERT by 3.00 points. The transformer retained its advantage in this test comparison. These are observed differences between two fixed splits, not a statistical test of the size or cause of the validation-to-test change.

| Model | Negative F1, validation → test | Neutral F1, validation → test | Positive F1, validation → test |
| --- | --- | --- | --- |
| Logistic regression | 0.5532 → 0.6017 | 0.6558 → 0.6264 | 0.7422 → 0.5835 |
| DistilBERT | 0.6615 → 0.7141 | 0.7161 → 0.6860 | 0.7936 → 0.6813 |

Validation has 312 negative, 869 neutral and 819 positive posts (15.6%, 43.5%, 41.0%). Test has 3,972 negative, 5,937 neutral and 2,375 positive (32.3%, 48.3%, 19.3%). In particular, both models' positive-class precision and F1 are lower on test, where positive examples are less common. Class prevalence affects precision, but the changed mix alone does not establish the cause of the performance change; the splits can also differ in topics, language and other properties.

## Test per-class metrics

### Logistic regression

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.5728 | 0.6337 | 0.6017 | 3972 |
| Neutral | 0.6619 | 0.5946 | 0.6264 | 5937 |
| Positive | 0.5628 | 0.6059 | 0.5835 | 2375 |

### DistilBERT

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 0.6882 | 0.7419 | 0.7141 | 3972 |
| Neutral | 0.7161 | 0.6582 | 0.6860 | 5937 |
| Positive | 0.6585 | 0.7057 | 0.6813 | 2375 |

## Test confusion matrices

Rows are gold labels and columns are predictions, ordered negative, neutral, positive.

### Logistic regression

| Actual \ Predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | 2517 | 1151 | 304 |
| Neutral | 1593 | 3530 | 814 |
| Positive | 284 | 652 | 1439 |

### DistilBERT

| Actual \ Predicted | Negative | Neutral | Positive |
| --- | ---: | ---: | ---: |
| Negative | 2947 | 920 | 105 |
| Neutral | 1265 | 3908 | 764 |
| Positive | 70 | 629 | 1676 |

For example, among 5,937 neutral posts, logistic regression predicts negative 1593 times and DistilBERT 1265 times. The gold labels can themselves be ambiguous; the matrices quantify agreement with annotations, not objective sentiment truth.

## Paired statistical comparison

We drew 2,000 non-stratified bootstrap samples, each containing 12,284 test-row indices sampled **with replacement**. Each draw used the same indices for both sets of fixed predictions. For each draw we calculated three-class macro-F1 for both models and subtracted logistic from DistilBERT; the 2.5th and 97.5th percentiles form the interval. NumPy's generator was initialized with seed 42; absent-class F1 is zero. The observed difference is **0.0899**, with a paired percentile 95% interval **[0.0804, 0.0994]**. This interval excludes zero under this resampling procedure.

The interval describes uncertainty under row-level resampling of this particular test set. Posts may be correlated and the dataset is not necessarily a random sample of future social media, so it does not establish a universal or causal advantage. No model changes were made based on the test results.

## Paired error analysis

The paired outcomes are: both correct 6,153, both incorrect 2,420, only logistic correct 1,333, and only DistilBERT correct 2,378. Below are brief paraphrases of manually inspected posts, identified by zero-based test row; examples were chosen after seeing predictions to illustrate the categories, not as a representative sample or causal analysis.

- **Both correct, row 6:** an opening-day countdown with an emoji is labeled neutral and both predict neutral. A short post can be easy to classify when its annotation reflects a factual question, although its emotional tone may be interpreted differently.
- **Both incorrect, row 44:** a hesitant review saying a show is not too bad is labeled neutral; logistic predicts negative and DistilBERT positive. Negation and qualified praise make the intended sentiment debatable.
- **Only logistic correct, row 39:** a factual report about a politician losing electoral support is labeled neutral; logistic predicts neutral while DistilBERT predicts negative. Negative events can appear in a neutral report.
- **Only DistilBERT correct, row 27:** a factual fire update is labeled neutral; logistic predicts negative and DistilBERT neutral. Words associated with harmful events can appear without the author expressing negative sentiment.

These examples do not establish why either model made a prediction. Context, target sentiment, sarcasm, slang, emoji and inconsistent annotations remain difficult for both. Test posts are historical English Twitter content, so results may not generalize to other sources or time periods.

## Deployment recommendation

Use **DistilBERT as the provisional default** if a roughly 256.33 MiB model and its compute requirements are acceptable: it has higher test accuracy, macro-F1, and F1 for each class. Retain logistic regression as a CPU- and size-efficient alternative. On the earlier validation-text benchmark, single-post median end-to-end inference was 0.591 ms for logistic on CPU, 51.230 ms for DistilBERT on CPU, and 4.288 ms for DistilBERT on GPU; model loading was excluded. The logistic artifact is 3.27 MiB. See [`model_inference_benchmark.json`](model_inference_benchmark.json) for the 128-post, three-pass methodology and batch-16 results. Real service latency will differ.

Neither model's scores have been calibrated. No retraining or threshold changes followed test evaluation. Before production claims, use a fresh prospective labeled sample and evaluate calibration, drift, privacy and operational constraints.

## Reproducibility and MLflow

The evaluation command is deliberately one-shot and refuses to run again once the saved prediction or result file exists. The local Git-ignored `final_test_predictions.npz` contains only row indices, gold labels and the two predictions, no post text. The following command checks frozen model/code/environment hashes, test data file hashes, prediction integrity, row order, metrics and the seeded bootstrap interval, then recomputes metrics **from those saved predictions**; it does not run inference again:

```powershell
python -m scripts.final_evaluation verify
```

A separate local MLflow run `2819bc4c8a174596aa83e9ffa4f25703` in experiment `distilbert` records the final metrics, frozen manifest, results and saved predictions without overwriting training runs. The frozen environment and CUDA device are required for verification as implemented. The model and experiment artifacts remain local and Git-ignored. Consult the manifest and source for the exact evaluation protocol.
