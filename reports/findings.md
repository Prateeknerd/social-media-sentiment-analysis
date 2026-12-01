# TweetEval sentiment: EDA findings

Source: [TweetEval on Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_eval), configuration `sentiment`, revision `b3a375baf0f409c77e6bc7aa35102b7b3534f8be`. These results describe the original official splits; no rows were removed or moved. The executed notebook contains the complete methods and visualizations.

## Size and labels

| Split | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 7,093 | 20,673 | 17,849 | 45,615 |
| Validation | 312 | 869 | 819 | 2,000 |
| Test | 3,972 | 5,937 | 2,375 | 12,284 |

Training is about 15.6% negative, 45.3% neutral, and 39.1% positive. Test is about 32.3% negative, 48.3% neutral, and 19.3% positive. This shift in label proportions matters: aggregate accuracy can mask weak performance on a class, and validation performance may not predict test performance perfectly. Report per-class metrics and macro-F1. The proportions alone do not establish why the splits differ.

## Quality and leakage checks

No missing or blank text, missing labels, or invalid labels were found. In training, 25 distinct exact texts appear more than once, accounting for 29 extra rows. Validation and test have no within-split exact duplicate text. Three distinct exact texts have conflicting sentiment labels across the combined dataset. We did not expose raw examples in this report; investigate these carefully before choosing a training policy.

No exact text is shared across any pair of splits, and none is shared after case folding and collapsing whitespace. This is encouraging, but it does not exclude paraphrases, similar posts, or near duplicates under other transformations. A broader near-duplicate audit remains necessary before modeling. Any remediation should create a separately documented derived dataset and preserve the originals.

## Text and words

Median text length is 113 characters and 20 whitespace-separated tokens in training, versus 95 characters and 15 tokens in test. This is another observable difference between splits, not proof of its cause. The most frequent training tokens include `tomorrow` (7,257 occurrences), `may` (6,673), and `th` (5,892). These counts reflect the chosen simple tokenization and corpus content: for example, `th` can be a date suffix. They should not be interpreted as topics or unique-post counts. URLs, mentions, and a small documented function-word list were excluded for this descriptive chart; negation was retained.

## Limitations

The dataset is historical and English-only, and its platform, sources, and annotation choices limit generalization. Labeling may be subjective, and context, sarcasm, or a post's target can be missing. The dataset card gives limited details on collection and annotation. The two supplied fields do not include timestamps, so these data cannot support real temporal trends. The dataset card lists CC BY 3.0 for sentiment and platform-related terms; review applicable terms before redistribution. Word and length statistics depend on the methods stated in the notebook. No model has been trained or evaluated.
