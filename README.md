# Fox News or NBC News? Classifying a headline by its publisher

CIS 5190 (Fall 2026), Project B. Input: the headline part of an article link. Output: Fox News or NBC News.

## Results

Accuracy on the course leaderboard (8,000 links). All our models were trained on `scraped_headlines.csv` plus course
links:

| Folder | Model | Leaderboard accuracy | Time for 8,000 links |
|---|---|---|---|
| `roberta/` | DistilRoBERTa, fine-tuned | **0.95325** | 29.2 s |
| `svm/` | hashed n-grams + linear SVM | 0.94625 | 0.65 s |
| `bilstm/` | character CNN + BiLSTM, trained from scratch | 0.9445 | 4.8 s |
| `baselines/` | BiLSTM over words | 0.91 | |
| `baselines/` | Transformer encoder | 0.90725 | |
| `baselines/` | multinomial Naive Bayes | 0.787375 | |
| course checkpoint | small neural network | 0.755 | |

## Files

The data files and the trained weights (`model.pt`) are not in this repository. The data is on Hugging Face:
https://huggingface.co/datasets/ChrisWu311/cis5190-news-source. Download it into `data/` before running anything.

```
data/                     (on Hugging Face, not in this repository)
  url_train.csv           4,800 links provided by the course
  course.csv              the same links as 4,670 headlines, split into train / dev / test
  scraped_headlines.csv   the dataset we collected: 209,537 headlines (Fox 102,907, NBC 106,630)
                          (the large dataset; its 109,290 rows with first = 1 are the small dataset)
  panel_2026.csv          312 headlines from 2026, for evaluation only
  chrono_512.csv          512 headlines from 2026-11-26 to 12-02, for evaluation only

crawl/
  crawl_pages.py          crawls the listing pages of both sites: links with the headline shown for them
  crawl_links.py          collects link lists (XML sitemaps, RSS feeds, Top News), merges all crawl outputs
                          into data/scraped_headlines.csv, and splits the course links

svm/                      hashed n-grams + linear SVM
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

exploratory/              exploratory analysis: URL slug against listing headline (has its own README)
```

## Run

```
python svm/train_svm.py --final
python bilstm/train_bilstm.py --epochs 20
python roberta/train_roberta.py --model distilroberta-base --labels section --full-ft --lr 4e-5 --epochs 10 --no-refit --quantize off
python baselines/train_baselines.py --data large
```

Each script reads `data/` and writes a new `model.py`, `preprocess.py` and `model.pt` to an `out/` folder inside its
own folder. The commands of the two crawl scripts are listed at the top of each file.

## Data credit

89,158 NBC links in `scraped_headlines.csv` (column `source` = `top_news`) come from a public list that we did not
crawl: Derek Willis and Gaurav Sood, Top News, https://github.com/notnews/top_news (CC BY 4.0).
