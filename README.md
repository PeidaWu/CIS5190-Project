# Predicting News Sources from Headline URLs

CIS 5190 (Fall 2026), Project B. Team: Muheng Jiang, Peida Wu, Siyun Zhu. Input: the headline part of a Fox News
or NBC News article link (the slug). Output: the publisher.

## Results

Accuracy in percent, as in Table 1 of the report. Every model was trained on the large dataset plus course links.

| Model | Folder | Test | Unseen | Leaderboard |
|---|---|---|---|---|
| Fine-tuned DistilRoBERTa | `roberta/` | 94.22 | 87.33 | **95.325** |
| Weighted linear SVM | `svm/` | 92.40 | 83.33 | 94.625 |
| Character CNN + BiLSTM | `bilstm/` | 92.29 | 85.81 | 94.450 |
| BiLSTM | `baselines/` | 89.29 | 83.20 | 91.000 |
| Transformer encoder | `baselines/` | 88.76 | 82.64 | 90.725 |
| Multinomial Naive Bayes | `baselines/` | 77.52 | 76.58 | 78.738 |
| Course checkpoint | | | | 75.500 |

Test: the 934 course headlines we held out. Unseen: the 726 held-out course headlines that are not in the large
dataset. Leaderboard: the hidden course set of 8,000 links, which takes DistilRoBERTa 29.2 s, the character CNN +
BiLSTM 4.8 s and the SVM 0.65 s. The submitted SVM was refit on all course headlines, so its Test and Unseen
numbers describe it before that refit.

Exploratory analysis: a logistic regression trained on slugs reaches 84.82% on the slugs of 20,486 held-out
articles and 59.60% on the headlines shown for the same articles.

## Files

The data files and the trained weights (`model.pt`) are not in this repository. The data is on Hugging Face:
https://huggingface.co/datasets/ChrisWu311/cis5190-news-source. Download it into `data/` before running anything.

```
data/                     (on Hugging Face, not in this repository)
  url_train.csv           4,800 links provided by the course
  course.csv              the same links as 4,670 headlines, split into train / dev / test
  scraped_headlines.csv   the large dataset: 209,537 headlines (Fox 102,907, NBC 106,630);
                          its 109,290 rows with first = 1 are the small dataset
  panel_2026.csv          312 headlines from 2026, for evaluation only
  chrono_512.csv          512 headlines from 2026-11-26 to 12-02, for evaluation only

crawl/
  crawl_pages.py          crawls the listing pages of both sites: links with the headline shown for them
  crawl_links.py          collects link lists (XML sitemaps, RSS feeds, Top News), merges all crawl outputs
                          into data/scraped_headlines.csv, and splits the course links

svm/                      weighted linear SVM over hashed n-grams
bilstm/                   character CNN + BiLSTM, trained from scratch
roberta/                  DistilRoBERTa, fine-tuned
  train_*.py              training and packaging script of the model
  model.py                the model as the leaderboard loads it
  preprocess.py           link -> headline (the same file in the three folders)
  model.pt                trained weights (not in this repository; the training script writes them)

baselines/                multinomial Naive Bayes, BiLSTM over words, Transformer encoder
  train_baselines.py      trains, scores and packages the three baselines
  model.py                the three baselines in one class
  preprocess.py           link -> headline, the baselines' own version

exploratory/
  analysis.py             slug against listing headline of the same article: every number of report Section 3
```

## Run

```
python svm/train_svm.py --final
python bilstm/train_bilstm.py --epochs 20
python roberta/train_roberta.py --model distilroberta-base --labels section --full-ft --lr 4e-5 --epochs 10 --no-refit --quantize off
python baselines/train_baselines.py --data large
python exploratory/analysis.py
```

Each training script reads `data/` and writes a new `model.py`, `preprocess.py` and `model.pt` to an `out/` folder
inside its own folder. The commands of the two crawl scripts are listed at the top of each file.
`exploratory/analysis.py` reads the two CSVs that `crawl/crawl_pages.py` writes to `crawl/raw/`. Section 3 of the
report used our crawl of November 2026 (109,367 rows), which is not in this repository.

## Data credit

89,158 NBC links in `scraped_headlines.csv` (column `source` = `top_news`) come from a public list that we did not
crawl: Derek Willis and Gaurav Sood, Top News, https://github.com/notnews/top_news (CC BY 4.0).
