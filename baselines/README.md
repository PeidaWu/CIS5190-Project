# Headline source classification baselines

Predict Fox News or NBC News from the headline part of an article URL. All three models see the same split and the same word normalization. Domains supply training labels. Sections, query strings, ID tokens containing digits, and explicit outlet names are removed from the input. Page titles are used only to reproduce the team's duplicate and article eligibility filters.

| Model | Input and classifier |
| --- | --- |
| Multinomial Naive Bayes | Unigram counts, add-one smoothing, empirical class priors. Unknown words have zero contribution to both scores. |
| BiLSTM | Learned 64-dimensional word embeddings and one bidirectional LSTM. The classifier uses the final state in each direction. |
| Transformer encoder | Learned word and position embeddings, two encoder layers, four attention heads, 128-dimensional feed-forward layers, and mean pooling over non-padding tokens. Trained from scratch. |

## Reproduce the main comparison

Use both original ZIP files. From the Git repository root:

```bash
python baselines/train.py --crawl-zip ../news_headline_crawlers.zip --template-zip "../Proj B Template-20261206T173842Z-1-001.zip" --team-split --epochs 3 --batch-size 256 --device cpu --out baselines/course_results
```

This run uses the team's crawled URLs and the 4,800 URLs inside the course template. It starts with the exploratory article split described below, then removes starter-overlap headlines from both holdouts and adds the starter rows to training after deduplication. The final split contains 77,181 training, 8,052 validation and 20,107 test headlines. The test set contains 10,080 Fox News and 10,027 NBC News articles.

The course evaluator strips each validation and test URL before prediction. The supplied course checkpoint is evaluated with its own preprocessing and frozen weights as a reference. The three new classifiers share the same training data. The evaluator also reloads and scores the exported winner in CPU batches of 32. Its measured inference time and accuracy are in `course_results/submission_check.csv`.

| Model | Validation accuracy | Held-out test accuracy |
| --- | ---: | ---: |
| Course baseline (provided checkpoint) | 61.53% | 62.20% |
| Multinomial Naive Bayes | 80.33% | 80.63% |
| BiLSTM | 84.84% | 85.98% |
| Transformer encoder | 84.41% | 85.19% |

Validation accuracy selected the BiLSTM at epoch 3. It classified 85.98% of the 20,107 held-out headlines correctly, 0.79 percentage points above the Transformer and 23.79 points above the supplied reference checkpoint. The course checkpoint has a different training history, so the latter gap reflects the full training and modeling setup. The exported BiLSTM reproduced its test accuracy with the instructor's CPU evaluator.

## Reproduce the crawler-only comparison

From the Git repository root, with the crawler ZIP in its parent directory:

```bash
python baselines/train.py --crawl-zip ../news_headline_crawlers.zip --team-split --epochs 3 --batch-size 256 --device cpu --out baselines/results
```

Requires Python with NumPy, pandas, scikit-learn, Matplotlib and PyTorch. To include the course starter URLs in training, append `--train-csv path/to/url_train.csv` and use a new output directory. With `--team-split`, the same original held-out articles remain in validation and test for that run. Starter headlines matching either holdout are excluded from training.

The crawler experiment uses the exploratory project's balanced cohort and its 20,486-article test partition. A stratified 10% of the original training partition is reserved for validation. This gives 73,747 training, 8,195 validation and 20,486 test articles. The split seed is 519026. A vocabulary of up to 20,000 words occurring at least twice is built on training texts only. Neural inputs are truncated to 64 words. Each neural model uses AdamW at 0.001 and is selected at the epoch with the highest validation accuracy. Ties go to the earliest epoch. The overall winner is also chosen on validation accuracy before scoring the internal test set.

## Use a different dataset or existing split

```bash
python baselines/train.py --train-csv train.csv --val-csv validation.csv --test-csv test.csv --out baselines/outputs
```

Each CSV needs a `url` column. Full outlet URLs supply their own labels. For already-stripped URLs, include a `source` or `label` column containing `foxnews` or `nbcnews`. Duplicates within a split are collapsed, conflicting labels on identical text are excluded, and overlap between supplied splits raises an error. When run without explicit splits or `--team-split`, the script makes a stratified 70/15/15 split.

## Outputs

- `metrics.csv` contains each model's validation accuracy, internal test accuracy, split sizes and selection flag. The course checkpoint's training count is left blank because it comes from the instructor.
- `validation_history.csv` and `validation_accuracy.png` give the learning curves. The horizontal line represents the single Naive Bayes fit.
- `submission/` contains the selected model's standalone `model.py`, `preprocess.py` and `model.pt`. The fitted vocabulary is embedded in the exported factory. No training CSV or network connection is needed at inference.

These results measure internal held-out accuracy. The leaderboard evaluates a separate hidden dataset.
