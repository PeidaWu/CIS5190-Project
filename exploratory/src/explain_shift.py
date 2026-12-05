"""Post-hoc ranking and exact linear-score diagnostics for the fixed slug probe.

Reconstructs the original training split and refits the same probe to recover its
weights. Scores must match the saved v3 predictions before diagnostics are saved.
This script does not tune a threshold, select a new model, or alter the split.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from run_analysis import clean, slug

# An explicit descriptive group, fixed before computing coefficient summaries.
# It is not a comprehensive linguistic taxonomy or an intervention.
FUNCTION_WORDS = frozenset('a an the of to in with and for by on at from as'.split())


def contribution_parts(xs, xt, weights):
    """Partition score change by feature presence, including TF-IDF reweighting.

    Added: present only in title. Removed: present only in slug.
    Shared: present in both, but TF/IDF-normalized weights can change.
    """
    bs, bt = xs.copy(), xt.copy()
    bs.data[:] = 1
    bt.data[:] = 1
    cs = xs.multiply(weights).tocsr()
    ct = xt.multiply(weights).tocsr()
    common_s = cs.multiply(bt)
    common_t = ct.multiply(bs)
    return {
        'headline_only': np.asarray((ct-common_t).sum(axis=1)).ravel(),
        'slug_only_removed': -np.asarray((cs-common_s).sum(axis=1)).ravel(),
        'shared_reweighted': np.asarray((common_t-common_s).sum(axis=1)).ravel(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crawl-zip', type=Path, default=Path('inputs/news_headline_crawlers.zip'))
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    out = a.results
    predictions = pd.read_csv(out/'paired_predictions.csv')
    labels = predictions.source.eq('nbcnews').to_numpy()
    ranking = []
    for tr in ['slug', 'title']:
        for te in ['slug', 'title']:
            col = f'tfidf_{tr}_to_{te}_score_nbc'
            score = predictions[col].to_numpy()
            ranking.append(dict(train=tr, test=te, n=len(score),
                                auc=roc_auc_score(labels, score),
                                fox_mean_score=score[~labels].mean(),
                                nbc_mean_score=score[labels].mean(),
                                fox_predicted_fraction=(score <= 0).mean()))
    pd.DataFrame(ranking).to_csv(out/'ranking_metrics.csv', index=False)
    with zipfile.ZipFile(a.crawl_zip) as z:
        raw = pd.concat([pd.read_csv(z.open(n)) for n in ['fox_headlines.csv', 'nbc_headlines.csv']], ignore_index=True)
    raw['article_sha256'] = raw.url.map(lambda u: hashlib.sha256(u.encode()).hexdigest())
    manifest = pd.read_csv(out/'split_manifest.csv')
    train = manifest[manifest.split.eq('train')].merge(raw, on=['article_sha256', 'source'], validate='one_to_one')
    train['slug'] = train.url.map(slug).map(clean)
    assert not set(train.article_sha256) & set(predictions.article_sha256)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                         token_pattern=r'(?u)\b\w+\b'),
                          LogisticRegression(C=1, max_iter=500))
    model.fit(train.slug, train.source)
    vectorizer, lr = model.steps[0][1], model.steps[1][1]
    assert lr.classes_.tolist() == ['foxnews', 'nbcnews']
    xs, xt = vectorizer.transform(predictions.slug), vectorizer.transform(predictions.title)
    weights = lr.coef_[0]
    actual_s, actual_t = lr.decision_function(xs), lr.decision_function(xt)
    ref_s = predictions.tfidf_slug_to_slug_score_nbc.to_numpy()
    ref_t = predictions.tfidf_slug_to_title_score_nbc.to_numpy()
    assert np.allclose(actual_s, ref_s, rtol=0, atol=1e-8)
    assert np.allclose(actual_t, ref_t, rtol=0, atol=1e-8)
    parts = contribution_parts(xs, xt, weights)
    change = actual_t-actual_s
    residual = sum(parts.values())-change
    assert np.max(np.abs(residual)) < 1e-10
    names = vectorizer.get_feature_names_out()
    function = np.array([set(term.split()).issubset(FUNCTION_WORDS) for term in names])
    rows = []
    per_article = predictions[['article_sha256', 'source']].copy()
    per_article['slug_score_nbc'] = actual_s
    per_article['headline_score_nbc'] = actual_t
    per_article['score_change'] = change
    for name, vals in parts.items():
        per_article[name] = vals
    per_article.to_csv(out/'score_decomposition.csv', index=False)
    summaries = []
    for source in ['foxnews', 'nbcnews']:
        mask = predictions.source.eq(source).to_numpy()
        mean_s = np.asarray(xs[mask].mean(axis=0)).ravel()
        mean_t = np.asarray(xt[mask].mean(axis=0)).ravel()
        term_change = weights * (mean_t-mean_s)
        assert np.isclose(term_change.sum(), change[mask].mean(), atol=1e-10)
        df = pd.DataFrame({'source': source, 'term': names, 'weight_toward_nbc': weights,
                           'mean_slug_tfidf': mean_s, 'mean_headline_tfidf': mean_t,
                           'mean_score_change': term_change, 'function_group': function})
        rows.append(df)
        summary = dict(source=source, n=int(mask.sum()), slug_mean_score=actual_s[mask].mean(),
                       headline_mean_score=actual_t[mask].mean(), mean_change=change[mask].mean(),
                       function_group_change=term_change[function].sum(),
                       other_features_change=term_change[~function].sum(),
                       shifted_toward_fox_fraction=(change[mask] < 0).mean())
        summary.update({k: v[mask].mean() for k, v in parts.items()})
        summaries.append(summary)
    all_terms = pd.concat(rows, ignore_index=True)
    all_terms.to_csv(out/'feature_contributions.csv.gz', index=False, compression='gzip')
    top = []
    for source, g in all_terms.groupby('source', sort=False):
        top.append(g.nsmallest(12, 'mean_score_change').assign(direction='toward_fox'))
        top.append(g.nlargest(12, 'mean_score_change').assign(direction='toward_nbc'))
    pd.concat(top).to_csv(out/'top_feature_contributions.csv', index=False)
    pd.DataFrame(summaries).to_csv(out/'score_shift_summary.csv', index=False)
    # Exact full-feature decomposition for the already disclosed hash-selected cases.
    selected = pd.read_csv(out/'error_case_examples.csv')
    index = pd.Series(np.arange(len(predictions)), index=predictions.article_sha256)
    case_rows, case_sums = [], []
    for _, case in selected.iterrows():
        i = int(index[case.article_sha256])
        delta = (xt[i]-xs[i]).multiply(weights).tocsr()
        assert np.isclose(delta.sum(), change[i], atol=1e-10)
        case_sums.append(dict(article_sha256=case.article_sha256, score_change=float(change[i]),
                              contribution_sum=float(delta.sum()), nonzero_terms=int(np.count_nonzero(delta.data))))
        for j, v in zip(delta.indices, delta.data):
            if v:
                case_rows.append(dict(article_sha256=case.article_sha256, source=case.source,
                                      transition=case.transition, term=names[j], score_change=float(v)))
    pd.DataFrame(case_rows).to_csv(out/'case_feature_contributions.csv', index=False)
    pd.DataFrame(case_sums).to_csv(out/'case_feature_sums.csv', index=False)
    info = {'status': 'PASS', 'diagnostic_type': 'post_hoc_fixed_probe',
            'n_train': len(train), 'n_test': len(predictions), 'n_features': len(names),
            'max_score_reproduction_error': float(max(np.max(np.abs(actual_s-ref_s)), np.max(np.abs(actual_t-ref_t)))),
            'max_decomposition_residual': float(np.max(np.abs(residual))),
            'function_word_group': sorted(FUNCTION_WORDS),
            'scope': 'Exact additive accounting for this fitted LR model. No causal attribution, threshold tuning, new holdout, or final-SVM claim.'}
    (out/'explanation_check.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(pd.DataFrame(ranking).to_string(index=False), flush=True)
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)
    print(pd.concat(top).query("direction == 'toward_fox'")[['source','term','mean_score_change']].to_string(index=False), flush=True)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    main()
