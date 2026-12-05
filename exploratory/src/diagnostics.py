"""Post-hoc diagnostics from frozen predictions; these do not fit a model."""
from pathlib import Path
import numpy as np
import pandas as pd

LABELS = ['foxnews', 'nbcnews']


def write_diagnostics(predictions, out):
    out = Path(out)
    rows, bias, examples = [], [], []
    for train in ('slug', 'title'):
        for test in ('slug', 'title'):
            col = f'tfidf_{train}_to_{test}'
            bias.append(dict(train=train, test=test, n=len(predictions),
                             predicted_fox=int(predictions[col].eq('foxnews').sum()),
                             predicted_fox_fraction=float(predictions[col].eq('foxnews').mean())))
            for source in LABELS:
                g = predictions[predictions.source.eq(source)]
                for pred in LABELS:
                    rows.append(dict(train=train, test=test, source=source, prediction=pred,
                                     count=int(g[col].eq(pred).sum()), fraction=float(g[col].eq(pred).mean())))
    pd.DataFrame(rows).to_csv(out / 'confusion_counts.csv', index=False)
    pd.DataFrame(bias).to_csv(out / 'prediction_bias.csv', index=False)

    transitions = []
    for source in LABELS:
        g = predictions[predictions.source.eq(source)].copy()
        a = g.tfidf_slug_to_slug.eq(source)
        b = g.tfidf_slug_to_title.eq(source)
        g['transition'] = np.select([a & b, a & ~b, ~a & b],
                                   ['both_correct', 'slug_correct_title_wrong', 'slug_wrong_title_correct'],
                                   default='both_wrong')
        for label in ['both_correct', 'slug_correct_title_wrong', 'slug_wrong_title_correct', 'both_wrong']:
            q = g[g.transition.eq(label)]
            transitions.append(dict(source=source, transition=label, n=len(q), fraction=len(q)/len(g)))
            # Fixed, non-editorial selection: first three by URL SHA-256 in each stratum.
            # This provides both failure and success controls, not representative estimates.
            examples.append(q.sort_values('article_sha256').head(3))
    pd.DataFrame(transitions).to_csv(out / 'error_transitions.csv', index=False)
    cols = ['article_sha256', 'source', 'transition', 'url', 'slug', 'title',
            'slug_words', 'title_words', 'tfidf_slug_to_slug', 'tfidf_slug_to_title',
            'tfidf_slug_to_slug_score_nbc', 'tfidf_slug_to_title_score_nbc']
    cases = pd.concat(examples)[cols]
    cases.to_csv(out / 'error_case_examples.csv', index=False)
    report = out.parent / 'report'
    report.mkdir(exist_ok=True)
    notes = ['Paired error diagnostics for the slug-trained TF-IDF model', '',
             'Outcome groups compare predictions for the same held-out article. No new model is trained.',
             'Examples are the first three URL SHA-256 values in each source/outcome group. They illustrate observed changes; they do not estimate causal token effects or represent the complete test set.',
             'Inputs below are normalized model inputs, not original article-page H1 titles.',
             'NBC decision scores are margins: positive predicts NBC; negative predicts Fox. They are not probabilities.',
             '', 'Complete outcome counts']
    for row in transitions:
        notes.append(f"{row['source']} | {row['transition']} | {row['n']} | {100*row['fraction']:.2f}% of that source")
    for _, row in cases.iterrows():
        notes.extend(['', f'{row.source} / {row.transition}',
                      f'Article SHA-256: {row.article_sha256}', f'URL: {row.url}',
                      f'Slug ({row.slug_words} words): {row.slug}',
                      f'Headline ({row.title_words} words): {row.title}',
                      f'Predictions: {row.tfidf_slug_to_slug} -> {row.tfidf_slug_to_title}',
                      f'NBC margin: {row.tfidf_slug_to_slug_score_nbc:.4f} -> {row.tfidf_slug_to_title_score_nbc:.4f}'])
    (report / 'case_notes.txt').write_text('\n'.join(notes)+'\n', encoding='utf-8')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    a = p.parse_args()
    write_diagnostics(pd.read_csv(a.results / 'paired_predictions.csv'), a.results)
