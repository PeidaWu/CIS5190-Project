"""Exploratory analysis (report Section 3): does a classifier trained on URL slugs recognize the headline that the
site shows for the same article?

Reads the two CSVs written by crawl/crawl_pages.py (one row per article link, with the headline shown for it on the
listing page) and prints every number of Section 3: the pair counts, Table 2 with its bootstrap interval, ROC AUC,
recall by publisher, the score decomposition, the length matching of Table 3, and the screen for reordered text.

    python exploratory/analysis.py                  # reads crawl/raw/, half a minute on a laptop CPU
    python exploratory/analysis.py --crawl FOLDER   # folder with fox_headlines.csv and nbc_headlines.csv

The numbers in the report come from our crawl of November 2026 (109,367 rows). A new crawl returns other rows.
Needs numpy, pandas and scikit-learn.
"""
import argparse
import html
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SEED = 519026
LABELS = ["foxnews", "nbcnews"]
TEXTS = ("slug", "title")  # the words of the link, and the headline shown on the listing page


def slug(url):
    """Last path segment of the link as words, without tokens that contain a digit."""
    parts = [p for p in urlparse(url).path.split("/") if p]
    if not parts:
        return ""
    words = unquote(html.unescape(parts[-1].rsplit(".", 1)[0].replace("-", " ").replace("_", " ")))
    return " ".join(w for w in words.split() if not any(c.isdigit() for c in w))


def clean(text):
    """The same normalization for both texts: lowercase words, no digits, no publisher names."""
    text = html.unescape(text).casefold().replace(chr(8217), "'").replace("'", "")  # chr(8217): the curly apostrophe
    text = " ".join(w for w in text.split() if not any(c.isdigit() for c in w))
    return " ".join(w for w in re.findall(r"[^\W_]+", text) if w not in {"fox", "foxnews", "nbc", "nbcnews"})


def lengths(texts):
    """Number of words and number of non-space characters."""
    return np.array([[len(t.split()), len(t.replace(" ", ""))] for t in texts])


def interval(values, y):
    """95% bootstrap interval of the mean: 3,000 resamples of the articles, within each publisher."""
    rng = np.random.default_rng(SEED)
    sims = np.zeros(3000)
    for label in LABELS:
        part = values[y == label]
        levels, counts = np.unique(part, return_counts=True)
        sims += rng.multinomial(len(part), counts / len(part), size=3000) @ levels / len(values)
    return np.quantile(sims, [.025, .975])


def main():
    p = argparse.ArgumentParser(description="Slug against listing headline (report Section 3).")
    p.add_argument("--crawl", type=Path, default=HERE.parent / "crawl" / "raw",
                   help="folder with fox_headlines.csv and nbc_headlines.csv")
    a = p.parse_args()

    # --- pairs: one slug and one listing headline per article ---
    raw = pd.concat([pd.read_csv(a.crawl / f"{name}_headlines.csv") for name in ("fox", "nbc")], ignore_index=True)
    d = raw[(raw.format == "article") & (raw.title_source == "listing_anchor")].copy()
    d["slug"] = d.url.map(slug).map(clean)
    d["title"] = d.page_title.map(clean)
    d = d[d.slug.ne("") & d.title.ne("")].copy()
    steps = [("crawl rows", len(raw)), ("ordinary articles with a listing headline", len(d))]
    # drop every article that shares a normalized text with another article
    texts = d[["slug", "title"]].stack().reset_index()
    texts.columns = ["article", "field", "text"]
    texts = texts[["article", "text"]].drop_duplicates()
    d = d.drop(index=texts.loc[texts.text.duplicated(keep=False), "article"].unique())
    steps.append(("after removing shared text", len(d)))
    n = d.groupby("source").size().min()
    d = pd.concat([d[d.source.eq(label)].sample(n=n, random_state=SEED) for label in LABELS])
    d = d.sort_values("url").reset_index(drop=True)
    halves = [train_test_split(d[d.source.eq(label)], test_size=.2, random_state=SEED) for label in LABELS]
    train, test = pd.concat([h[0] for h in halves]), pd.concat([h[1] for h in halves])
    y = test.source.to_numpy()
    assert not (set(train.slug) | set(train.title)) & (set(test.slug) | set(test.title))
    steps += [("balanced pairs", len(d)), ("training pairs", len(train)), ("test pairs", len(test))]
    print("Pairs")
    for name, count in steps:
        print(f"  {name}: {count:,}")
    course = HERE.parent / "data" / "url_train.csv"
    if course.exists():  # the course links are used for this count only
        print(f"  course links that are also crawl rows: {pd.read_csv(course).url.isin(raw.url).sum():,}")

    print("\nTraining articles: mean words in the slug / in the listing headline, mean word-set Jaccard")
    for label, g in train.groupby("source"):
        jaccard = [len(set(s.split()) & set(t.split())) / len(set(s.split()) | set(t.split()))
                   for s, t in zip(g.slug, g.title)]
        print(f"  {label}: {lengths(g.slug)[:, 0].mean():.2f} / {lengths(g.title)[:, 0].mean():.2f}, "
              f"{np.mean(jaccard):.3f}")

    # --- Table 2: four logistic regressions, each scored on both texts of every test article ---
    correct, score, fitted = {}, {}, {}
    print("\nTable 2: test accuracy (features, training text: on slugs, on listing headlines)")
    for kind in ("length", "tfidf"):
        for fit_on in TEXTS:
            if kind == "length":
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500))
                features = lengths
            else:
                model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                                      token_pattern=r"(?u)\b\w+\b"),
                                      LogisticRegression(C=1, max_iter=500))
                features = lambda texts: texts
            model.fit(features(train[fit_on]), train.source)
            for test_on in TEXTS:
                x = features(test[test_on])
                correct[kind, fit_on, test_on] = (model.predict(x) == y).astype(int)
                score[kind, fit_on, test_on] = model.decision_function(x)  # positive: NBC
            fitted[kind, fit_on] = model
            print(f"  {kind:6} {fit_on:5}: " + ", ".join(f"{correct[kind, fit_on, t].mean():.2%}" for t in TEXTS))

    # --- the slug-trained TF-IDF model on the listing headlines ---
    drop = correct["tfidf", "slug", "slug"] - correct["tfidf", "slug", "title"]
    low, high = interval(drop, y)
    print("\nSlug-trained TF-IDF, from slugs to listing headlines")
    print(f"  accuracy drop: {drop.mean():.2%} (95% interval {low:.2%} to {high:.2%})")
    print("  ROC AUC: " + " -> ".join(f"{roc_auc_score(y == 'nbcnews', score['tfidf', 'slug', t]):.3f}" for t in TEXTS))
    for label in LABELS:
        print(f"  {label} recall: "
              + " -> ".join(f"{correct['tfidf', 'slug', t][y == label].mean():.2%}" for t in TEXTS))
    # which terms move the NBC score between the two texts of an article
    vectorizer, classifier = (step for _, step in fitted["tfidf", "slug"].steps)
    xs, xt = vectorizer.transform(test.slug), vectorizer.transform(test.title)
    in_slug, in_title = xs.copy(), xt.copy()
    in_slug.data[:] = 1
    in_title.data[:] = 1
    ws, wt = xs.multiply(classifier.coef_[0]).tocsr(), xt.multiply(classifier.coef_[0]).tocsr()
    total = lambda matrix: np.asarray(matrix.sum(axis=1)).ravel()
    parts = {"terms only in the listing headline": total(wt) - total(wt.multiply(in_slug)),
             "terms removed from the slug": total(ws.multiply(in_title)) - total(ws),
             "terms in both": total(wt.multiply(in_slug)) - total(ws.multiply(in_title))}
    nbc = y == "nbcnews"
    before, after = score["tfidf", "slug", "slug"][nbc], score["tfidf", "slug", "title"][nbc]
    print(f"  mean NBC score of NBC articles: {before.mean():+.3f} -> {after.mean():+.3f} "
          f"(shift {(after - before).mean():+.3f})")
    for name, values in parts.items():
        print(f"    {name}: {values[nbc].mean():+.3f}")

    # --- Table 3: equal numbers of Fox and NBC test articles within each slug length, 100 draws, against
    # publisher-balanced random subsets of the same size. The report uses the last rule. ---
    size = lengths(test.slug)
    frame = pd.DataFrame({"words": size[:, 0], "char_bin": size[:, 1] // 10, "chars": size[:, 1], "label": y,
                          "pos": np.arange(len(y))})
    rng = np.random.default_rng(SEED + 1)
    pools = [np.flatnonzero(y == label) for label in LABELS]
    print("\nTable 3: slug accuracy of the slug-trained models (random balanced subsets, length-matched subsets)")
    for rule, columns in (("same word count", ["words"]), ("same word count and character bin", ["words", "char_bin"]),
                          ("same word and character count", ["words", "chars"])):
        strata = []
        for _, g in frame.groupby(columns):
            fox, other = (g.loc[g.label.eq(label), "pos"].to_numpy() for label in LABELS)
            if min(len(fox), len(other)):
                strata.append((fox, other, min(len(fox), len(other))))
        n = sum(k for _, _, k in strata)
        draws = {kind: [] for kind in ("length", "tfidf")}
        for _ in range(100):
            matched = np.concatenate([rng.choice(side, k, replace=False) for fox, other, k in strata
                                      for side in (fox, other)])
            random = np.concatenate([rng.choice(pool, n, replace=False) for pool in pools])
            for kind, rows in draws.items():
                rows.append((correct[kind, "slug", "slug"][random].mean(), correct[kind, "slug", "slug"][matched].mean()))
        print(f"  {rule}: {2 * n:,} articles per draw")
        for kind, rows in draws.items():
            print(f"    {kind:6}: " + ", ".join(f"{v:.2%}" for v in np.mean(rows, axis=0)))

    # --- texts that cross the split with their words in another order ---
    key = lambda text: tuple(sorted(text.split()))
    seen = set(train.slug.map(key)) | set(train.title.map(key))
    hits = test.slug.map(key).isin(seen) | test.title.map(key).isin(seen)
    print(f"\nTest articles with a text that matches a training text up to word order: {hits.sum()}")


if __name__ == "__main__":
    main()
