"""Check saved predictions against all reported metrics and the preserved v2 run."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--reference', type=Path, default=Path('original_v2/results'))
    a = p.parse_args()
    r = a.results
    predictions = pd.read_csv(r / 'paired_predictions.csv')
    manifest = pd.read_csv(r / 'split_manifest.csv')
    test = manifest[manifest.split.eq('test')]
    assert set(test.article_sha256) == set(predictions.article_sha256)
    assert predictions.article_sha256.is_unique
    linked = test.merge(predictions, on=['article_sha256', 'source'], validate='one_to_one')
    assert len(linked) == len(test) == 20486
    accuracy = pd.read_csv(r / 'accuracy.csv')
    for _, row in accuracy.iterrows():
        col = f'{row.model}_{row.train}_to_{row.test}'
        correct = predictions[col].eq(predictions.source)
        assert np.isclose(correct.mean(), row.accuracy)
        for source, colname in [('foxnews', 'fox_accuracy'), ('nbcnews', 'nbc_accuracy')]:
            assert np.isclose(correct[predictions.source.eq(source)].mean(), row[colname])
        score = predictions[col + '_score_nbc']
        assert predictions[col].equals(pd.Series(np.where(score > 0, 'nbcnews', 'foxnews')))
    drops = pd.read_csv(r / 'paired_drops.csv')
    for _, row in drops.iterrows():
        other = 'title' if row.train == 'slug' else 'slug'
        within = predictions[f'{row.model}_{row.train}_to_{row.train}'].eq(predictions.source).astype(int)
        cross = predictions[f'{row.model}_{row.train}_to_{other}'].eq(predictions.source).astype(int)
        assert np.isclose((within-cross).mean(), row.within_minus_cross)
    confusion = pd.read_csv(r / 'confusion_counts.csv')
    for _, row in confusion.iterrows():
        q = predictions[predictions.source.eq(row.source)]
        actual = q[f'tfidf_{row.train}_to_{row.test}'].eq(row.prediction)
        assert actual.sum() == row['count'] and np.isclose(actual.mean(), row.fraction)
    bias = pd.read_csv(r / 'prediction_bias.csv')
    for _, row in bias.iterrows():
        v = predictions[f'tfidf_{row.train}_to_{row.test}'].eq('foxnews')
        assert v.sum() == row.predicted_fox and np.isclose(v.mean(), row.predicted_fox_fraction)
    transitions = pd.read_csv(r / 'error_transitions.csv')
    examples = pd.read_csv(r / 'error_case_examples.csv')
    for _, row in transitions.iterrows():
        q = predictions[predictions.source.eq(row.source)]
        x = q.tfidf_slug_to_slug.eq(q.source)
        y = q.tfidf_slug_to_title.eq(q.source)
        flags = {'both_correct': x & y, 'slug_correct_title_wrong': x & ~y,
                 'slug_wrong_title_correct': ~x & y, 'both_wrong': ~x & ~y}
        selected = q[flags[row.transition]]
        assert len(selected) == row.n and np.isclose(len(selected)/len(q), row.fraction)
        expected = selected.sort_values('article_sha256').head(3).article_sha256.tolist()
        got = examples[(examples.source == row.source) & (examples.transition == row.transition)].article_sha256.tolist()
        assert got == expected
    comparisons = {}
    for name in ['accuracy.csv', 'paired_drops.csv', 'eda.csv', 'matching.csv', 'matching_repeats.csv', 'split_manifest.csv']:
        left = pd.read_csv(a.reference/name)
        right = pd.read_csv(r/name)
        pd.testing.assert_frame_equal(left, right, check_exact=True)
        comparisons[name] = 'exact_dataframe_match'
    audit = json.loads((r / 'audit.json').read_text())
    original = json.loads((a.reference / 'audit.json').read_text())
    for key in original:
        if key not in ['python', 'sklearn', 'numpy', 'pandas', 'matplotlib', 'input_sha256']:
            assert audit[key] == original[key], key
    assert audit['input_sha256']['news_headline_crawlers.zip'] == original['input_sha256']['news_headline_crawlers.zip']
    result = {'status': 'PASS', 'prediction_rows': len(predictions), 'examples': len(examples),
              'all_eight_accuracy_rows_recomputed': True, 'all_four_paired_drops_recomputed': True,
              'confusion_and_bias_recomputed': True, 'case_selection_verified': True,
              'v2_comparisons': comparisons,
              'note': 'CSV values and split membership match v2; plots and input packaging intentionally changed.'}
    (r / 'validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
