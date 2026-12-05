# Representation Sensitivity in News Source Classification

CIS 5190 | Exploratory analysis

We study whether classifiers trained on URL slugs can generalize to listing headlines of the same Fox News and NBC News articles. The experiments use logistic regression (LR) independently of the team's leaderboard model.

## Results

| Experiment | Finding |
| --- | --- |
| Paired EDA | Mean slug length: Fox 10.96 words, NBC 8.01; listing headlines: 13.35 and 12.68. Mean word-set Jaccard: 78.43% and 49.85%. |
| Length-only LR | 75.08% accuracy on slugs; 60.70% on listing headlines when trained on the corresponding representation. |
| Slug-trained TF-IDF LR | 84.82% on slugs vs. 59.60% on paired listing headlines; drop of 25.22 percentage points (95% CI: 24.64–25.78). |
| ROC AUC | 0.924 on slugs vs. 0.705 on listing headlines; paired drop 0.219 (95% CI: 0.213–0.225). |
| Length matching | On 7,158 length-matched test articles, TF-IDF accuracy averages 80.08%, compared with 84.80% on equally sized balanced random subsets; length-only accuracy is 50%. |
| Error and score analysis | NBC recall falls from 87.82% to 25.07%; its mean decision score changes by −2.342, including −2.209 from headline-only features. |

![Model diagnostics](figures/figure_2_model_diagnostics.png)

Additional figures: [paired EDA](figures/figure_1_paired_eda.pdf) and [feature contributions](figures/figure_3_feature_contributions.pdf).

## Data and methods

From 109,367 collected records, we retained 104,420 ordinary articles with listing-anchor titles, removed shared exact normalized text (104,261 remaining), and balanced the sources to obtain 102,428 paired articles. The article-level split (seed 519026) contains 81,942 training and 20,486 test articles; both representations stay together. The official 4,800-row training CSV is used only for an overlap audit. The course's hidden evaluation set is not used.

Four LR models use either standardized word and non-space character counts or word unigram/bigram TF-IDF, trained separately on slugs and listing headlines. All transformations are fitted on training data. See [analysis methods](docs/ANALYSIS_METHODS.txt) for preprocessing, matching, uncertainty and score decomposition.

## Reproduce the analysis

Tested on Windows (Python 3.12.14), Linux (3.13.5) and macOS ARM64 (3.12.3). No GPU is required. From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use the original authorized local archive to restore data and row-level reference records (see [input files](inputs/README.md)):

```bash
python restore_local_data.py /path/to/naiwa_exploratory_full_local.zip
python run.py verify
python run.py reproduce
```

`verify` checks saved results; `reproduce` retrains all four models and regenerates the core analysis. Both write to a separate `outputs/` directory without changing reference results. Run without `-O` because validation uses assertions.

For supplementary AUC intervals and the reordered-text screen:

```bash
python src/supplementary_audit.py --results reference_results --crawl-zip inputs/news_headline_crawlers.zip --out outputs/supplementary
```

To regenerate the three report figures from aggregate results alone (no local data required):

```bash
python src/make_release_figures.py --results reference_results --supplement supplementary --out outputs/figures
```

## Repository structure

| Path | Contents |
| --- | --- |
| `src/`, `tests/`, `run.py` | Analysis, plotting, validation and runner |
| `reference_results/`, `reference_v2/` | Aggregate results and regression references |
| `supplementary/`, `figures/` | Additional diagnostics and plots |
| `checks/` | Verification records and macOS dependency snapshot |
| `docs/` | Methods, environments and reproducibility notes |
| `LOCAL_DATA_MANIFEST.json` | Fingerprints of required local records |
| `FILE_MANIFEST.json` | Fingerprints of repository files |

Both macOS runner modes passed on December 5, 2026; six core tables matched the v2 references exactly. The earlier Linux comparison found small floating-point score differences without changing predicted labels or aggregate results. See [environment notes](docs/ENVIRONMENT.txt) and [reproducibility notes](docs/RELEASE_NOTES.md).

## Limitations

Listing headlines are not verified article-page H1 titles. No exact normalized text crosses the split, but 15 test articles match training text under an unordered-word screen; semantic duplicates and event-level overlap remain possible. Bootstrap intervals condition on fitted models and do not account for training variation or related stories. Length matching changes the sample composition. Score contributions describe the fitted LR model, not causal language effects or the final SVM's performance.

## Data access and AI assistance

Raw data and row-level records are kept outside version control. Access is through authorized team and course sources; redistribution requires permission.

Generative AI (ChatGPT) assisted with code development, result checks, documentation and report drafting/editing. The core analysis was rerun and its results verified locally on macOS by the student responsible for this component.
