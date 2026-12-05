"""Post-hoc uncertainty and reordered-text screen using frozen predictions and the original split."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from run_analysis import ci, clean, slug


def auc_plan(scores):
    # Group tied scores once; then weighted rank AUC can be computed without sorting each draw.
    _, groups = np.unique(scores, return_inverse=True)
    return groups, int(groups.max()) + 1


def weighted_auc(plan, y, w):
    groups, size = plan
    positive = np.bincount(groups, weights=w*y, minlength=size)
    negative = np.bincount(groups, weights=w*(~y), minlength=size)
    return float(positive @ (np.cumsum(negative) - .5*negative) / (positive.sum()*negative.sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, required=True)
    p.add_argument('--crawl-zip', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(a.results/'paired_predictions.csv')
    labels = pred.source.to_numpy(); y = labels == 'nbcnews'
    assert y.sum() == (~y).sum() == 10243
    # Independently regenerate the existing accuracy and paired-drop intervals.
    for row in pd.read_csv(a.results/'accuracy.csv').itertuples():
        v = pred[f'{row.model}_{row.train}_to_{row.test}'].eq(pred.source).to_numpy().astype(int)
        np.testing.assert_allclose(ci(v, labels), [row.ci_low, row.ci_high], rtol=0, atol=1e-12)
    for row in pd.read_csv(a.results/'paired_drops.csv').itertuples():
        cross = 'title' if row.train == 'slug' else 'slug'
        v = pred[f'{row.model}_{row.train}_to_{row.train}'].eq(pred.source).astype(int)-pred[f'{row.model}_{row.train}_to_{cross}'].eq(pred.source).astype(int)
        np.testing.assert_allclose(ci(v.to_numpy(), labels), [row.ci_low, row.ci_high], rtol=0, atol=1e-12)
    keys = [('slug','slug'), ('slug','title'), ('title','slug'), ('title','title')]
    scores = [pred[f'tfidf_{tr}_to_{te}_score_nbc'].to_numpy() for tr,te in keys]
    plans = [auc_plan(s) for s in scores]
    aucs = np.array([roc_auc_score(y,s) for s in scores]); ones=np.ones(len(y))
    np.testing.assert_allclose([weighted_auc(g,y,ones) for g in plans], aucs, rtol=0, atol=1e-12)
    # Same sampled articles for all four conditions, stratified by source.
    rng = np.random.default_rng(519027); reps = 3000
    pools = [np.flatnonzero(y), np.flatnonzero(~y)]; sims=np.empty((reps,4))
    for i in range(reps):
        w = np.bincount(np.concatenate([rng.choice(idx, len(idx), replace=True) for idx in pools]), minlength=len(y))
        sims[i] = [weighted_auc(g,y,w) for g in plans]
    rows=[]
    for j,(tr,te) in enumerate(keys):
        lo,hi=np.quantile(sims[:,j],[.025,.975]); rows.append(dict(metric='auc',train=tr,test=te,estimate=aucs[j],ci_low=lo,ci_high=hi,bootstrap_reps=reps))
    for tr,j,k in [('slug',0,1),('title',3,2)]:
        lo,hi=np.quantile(sims[:,j]-sims[:,k],[.025,.975]); rows.append(dict(metric='within_minus_cross_auc',train=tr,test='paired_difference',estimate=aucs[j]-aucs[k],ci_low=lo,ci_high=hi,bootstrap_reps=reps))
    pd.DataFrame(rows).to_csv(a.out/'auc_bootstrap.csv',index=False)
    # Conservative extra screen: identical unordered word multisets or sets across splits.
    with zipfile.ZipFile(a.crawl_zip) as z:
        raw=pd.concat([pd.read_csv(z.open(n)) for n in ('fox_headlines.csv','nbc_headlines.csv')],ignore_index=True)
    raw['article_sha256']=raw.url.map(lambda u:hashlib.sha256(u.encode()).hexdigest())
    d=pd.read_csv(a.results/'split_manifest.csv').merge(raw,on=['article_sha256','source'],validate='one_to_one')
    assert len(d)==102428
    d['slug']=d.url.map(slug).map(clean); d['title']=d.page_title.map(clean)
    tr=d[d.split.eq('train')]; te=d[d.split.eq('test')]
    screen=[]
    for mode,key in [('unordered_word_multiset',lambda s:tuple(sorted(s.split()))),('unordered_unique_words',lambda s:tuple(sorted(set(s.split()))))]:
        train_keys=set(tr.slug.map(key))|set(tr.title.map(key))
        hit=te.slug.map(key).isin(train_keys)|te.title.map(key).isin(train_keys)
        screen.append(dict(screen=mode,test_articles=len(te),matching_test_articles=int(hit.sum()),fraction=float(hit.mean())))
    pd.DataFrame(screen).to_csv(a.out/'reordered_text_screen.csv',index=False)
    note={'status':'PASS','accuracy_intervals_recomputed':8,'paired_accuracy_drop_intervals_recomputed':4,'auc_bootstrap_reps':reps,'auc_seed':519027,'scope':'Post-hoc frozen-model diagnostics; no fitting or new holdout. Intervals omit training variability and story dependence. Reordered-text screen is not a general near-duplicate or event-level audit.'}
    (a.out/'supplementary_check.json').write_text(json.dumps(note,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(screen).to_string(index=False)); print(json.dumps(note,indent=2))

if __name__=='__main__': main()
