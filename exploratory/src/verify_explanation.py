"""Independently recompute ranking metrics and audit the additive accounting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    r = p.parse_args().results
    predictions = pd.read_csv(r/'paired_predictions.csv')
    aucs = pd.read_csv(r/'ranking_metrics.csv')
    positive = predictions.source.eq('nbcnews').to_numpy()
    n1, n0 = positive.sum(), (~positive).sum()
    for _, a in aucs.iterrows():
        scores = predictions[f'tfidf_{a.train}_to_{a.test}_score_nbc'].to_numpy()
        ranks = rankdata(scores, method='average')
        auc = (ranks[positive].sum() - n1*(n1+1)/2)/(n1*n0)
        assert np.isclose(auc, a.auc, rtol=0, atol=1e-12)
    decomp = pd.read_csv(r/'score_decomposition.csv')
    assert predictions.article_sha256.tolist() == decomp.article_sha256.tolist()
    change = predictions.tfidf_slug_to_title_score_nbc-predictions.tfidf_slug_to_slug_score_nbc
    assert np.allclose(decomp.score_change, change, rtol=0, atol=1e-8)
    parts = ['headline_only', 'slug_only_removed', 'shared_reweighted']
    assert np.allclose(decomp[parts].sum(axis=1), decomp.score_change, rtol=0, atol=1e-10)
    terms = pd.read_csv(r/'feature_contributions.csv.gz')
    assert np.allclose(terms.mean_score_change,
                       terms.weight_toward_nbc*(terms.mean_headline_tfidf-terms.mean_slug_tfidf),
                       rtol=0, atol=1e-12)
    summary = pd.read_csv(r/'score_shift_summary.csv')
    for _, row in summary.iterrows():
        q = decomp[decomp.source.eq(row.source)]
        t = terms[terms.source.eq(row.source)]
        assert len(q) == row.n
        assert np.isclose(q.score_change.mean(), row.mean_change, atol=1e-10)
        assert np.isclose(t.mean_score_change.sum(), row.mean_change, atol=1e-10)
        assert np.isclose(t[t.function_group].mean_score_change.sum(), row.function_group_change, atol=1e-10)
        for name in parts:
            assert np.isclose(q[name].mean(), row[name], atol=1e-10)
    examples = pd.read_csv(r/'case_feature_contributions.csv')
    selected = pd.read_csv(r/'error_case_examples.csv')
    assert set(examples.article_sha256).issubset(set(selected.article_sha256))
    sums = examples.groupby('article_sha256').score_change.sum().reindex(selected.article_sha256, fill_value=0)
    expected = decomp.set_index('article_sha256').loc[sums.index, 'score_change']
    assert len(sums) == 24
    assert np.allclose(sums, expected, rtol=0, atol=1e-10)
    case_sums = pd.read_csv(r/'case_feature_sums.csv').set_index('article_sha256').loc[sums.index]
    assert np.allclose(case_sums.contribution_sum, sums, rtol=0, atol=1e-10)
    assert np.allclose(case_sums.score_change, expected, rtol=0, atol=1e-10)
    result = {'status':'PASS', 'auc_computed_independently_from_ranks':True,
              'article_score_accounting':True, 'feature_score_accounting':True,
              'all_24_case_decompositions':True,
              'scope':'Numerical consistency checks, not evidence of causal linguistic effects.'}
    (r/'explanation_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
