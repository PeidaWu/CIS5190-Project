"""Paired offline exploration. Inputs are local; the official CSV is audit-only."""
import argparse, html, re, zipfile, json, hashlib, sys
from pathlib import Path
from urllib.parse import urlparse, unquote
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SEED=519026
LABELS=['foxnews','nbcnews']
def slug(u):
    # Official baseline slug extraction, with no domain fallback.
    parts=[p for p in urlparse(u).path.split('/') if p]
    if not parts:return ''
    s=unquote(html.unescape(parts[-1].rsplit('.',1)[0].replace('-',' ').replace('_',' ')))
    return ' '.join(w for w in s.split() if not any(c.isdigit() for c in w))
def clean(s):
    # Identical normalization, no digits or explicit outlet names.
    s=html.unescape(s).casefold().replace('’',"'").replace("'",'')
    s=' '.join(w for w in s.split() if not any(c.isdigit() for c in w))
    return ' '.join(w for w in re.findall(r'[^\W_]+',s) if w not in {'fox','foxnews','nbc','nbcnews'})
def counts(d):return d.source.value_counts().astype(int).to_dict()
def lengths(x):return np.array([[len(t.split()),len(t.replace(' ',''))] for t in x])
def ci(v,y):
    # Stratified article bootstrap; paired changes use paired correctness differences.
    rng=np.random.default_rng(SEED);sims=np.zeros(3000)
    for label in LABELS:
        z=v[y==label];u,n=np.unique(z,return_counts=True)
        sims+=rng.multinomial(len(z),n/len(z),size=3000)@u/len(v)
    return np.quantile(sims,[.025,.975])
def save(fig,path):fig.tight_layout();fig.savefig(path,dpi=220,bbox_inches='tight');plt.close(fig)
def read_starter(csv_path=None, zip_path=None):
    """Load one official audit CSV, accepting the delivered folder layout or a ZIP."""
    if (csv_path is None) == (zip_path is None):
        raise ValueError('Provide exactly one starter CSV or ZIP')
    if csv_path is not None:
        official = pd.read_csv(csv_path)
    else:
        with zipfile.ZipFile(zip_path) as z:
            candidates = [n for n in z.namelist() if Path(n).name == 'url_train.csv' and not n.startswith('__MACOSX')]
            if len(candidates) != 1:
                raise ValueError('Starter ZIP must contain exactly one url_train.csv outside __MACOSX')
            official = pd.read_csv(z.open(candidates[0]))
    if 'url' not in official.columns:
        raise ValueError('Starter CSV must contain a url column')
    return official
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--crawl-zip', type=Path, required=True)
    starter = p.add_mutually_exclusive_group(required=True)
    starter.add_argument('--starter-csv', type=Path)
    starter.add_argument('--starter-zip', type=Path)
    p.add_argument('--out', type=Path, default=Path('results'))
    a = p.parse_args()
    o = a.out
    o.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.crawl_zip) as z:raw=pd.concat([pd.read_csv(z.open(f)) for f in ('fox_headlines.csv','nbc_headlines.csv')],ignore_index=True)
    official = read_starter(a.starter_csv, a.starter_zip)
    raw['official_slug']=raw.url.map(slug)
    audit={'raw':counts(raw),'missing':raw.isna().sum().astype(int).to_dict(),'duplicate_urls':int(raw.url.duplicated().sum()),'official_train_n':len(official),'official_exact_url_overlap_rows':int(official.url.isin(raw.url).sum()),'official_slug_overlap_rows':int(official.url.map(slug).str.casefold().isin(raw.official_slug.str.casefold()).sum()),'provided_slug_matches_official':int((raw.slug_text.str.casefold()==raw.official_slug.str.casefold()).sum())}
    d=raw[(raw.format=='article')&(raw.title_source=='listing_anchor')].copy();audit['ordinary_articles']=counts(d)
    d['slug']=d.official_slug.map(clean);d['title']=d.page_title.map(clean);d=d[d.slug.ne('')&d.title.ne('')].copy();audit['nonempty']=counts(d)
    # Exclude all articles sharing any exact normalized string with another article.
    long=d[['slug','title']].stack().reset_index();long.columns=['article','field','text'];u=long[['article','text']].drop_duplicates();d=d.drop(index=u.loc[u.text.duplicated(keep=False),'article'].unique());audit['deduplicated']=counts(d)
    m=d.groupby('source').size().min();d=pd.concat([d[d.source.eq(l)].sample(n=m,random_state=SEED) for l in LABELS]).sort_values('url').reset_index(drop=True)
    # Exact equal class counts in train and test, split at article level.
    parts=[train_test_split(d[d.source.eq(l)],test_size=.2,random_state=SEED) for l in LABELS];train=pd.concat([x[0] for x in parts]);test=pd.concat([x[1] for x in parts]);y=test.source.to_numpy()
    overlap=(set(train.slug)|set(train.title))&(set(test.slug)|set(test.title));assert not overlap and not set(train.url)&set(test.url)
    audit.update({'train':counts(train),'test':counts(test),'exact_train_test_text_overlap':len(overlap),'seed':SEED,'python':sys.version.split()[0],'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.crawl_zip, a.starter_csv or a.starter_zip)}})
    (o/'audit.json').write_text(json.dumps(audit,indent=2));pd.concat([train.assign(split='train'),test.assign(split='test')]).assign(article_sha256=lambda x:x.url.map(lambda u:hashlib.sha256(u.encode()).hexdigest()))[['article_sha256','source','split']].to_csv(o/'split_manifest.csv',index=False)
    # Experiment 1: paired EDA, on training articles only.
    rows=[]
    for label,g in train.groupby('source'):
        sl,ti=lengths(g.slug),lengths(g.title);j=[len(set(s.split())&set(t.split()))/len(set(s.split())|set(t.split())) for s,t in zip(g.slug,g.title)]
        rows.append(dict(source=label,n=len(g),slug_words=sl[:,0].mean(),title_words=ti[:,0].mean(),slug_chars=sl[:,1].mean(),title_chars=ti[:,1].mean(),title_minus_slug=(ti[:,0]-sl[:,0]).mean(),word_jaccard=np.mean(j),exact_equal=(g.slug==g.title).mean()))
    eda=pd.DataFrame(rows);eda.to_csv(o/'eda.csv',index=False)
    # Experiments 2 and 3: fixed model settings, training-only fit.
    results=[];correct={}
    predictions = test[['url', 'source', 'slug', 'title']].copy().reset_index(drop=True)
    predictions['article_sha256'] = predictions.url.map(lambda u: hashlib.sha256(u.encode()).hexdigest())
    for field in ('slug', 'title'):
        f = lengths(predictions[field])
        predictions[field + '_words'] = f[:, 0]
        predictions[field + '_chars'] = f[:, 1]
    for kind in ['length','tfidf']:
        for tr in ['slug','title']:
            if kind=='length':model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500));x=lengths(train[tr])
            else:model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b'),LogisticRegression(C=1,max_iter=500));x=train[tr]
            model.fit(x,train.source)
            for te in ['slug','title']:
                pred=model.predict(lengths(test[te]) if kind=='length' else test[te]);v=(pred==y).astype(int);correct[kind,tr,te]=v;lo,hi=ci(v,y);results.append(dict(model=kind,train=tr,test=te,n=len(y),accuracy=v.mean(),ci_low=lo,ci_high=hi,fox_accuracy=v[y=='foxnews'].mean(),nbc_accuracy=v[y=='nbcnews'].mean()))
                predictions[f'{kind}_{tr}_to_{te}'] = pred
                predictions[f'{kind}_{tr}_to_{te}_score_nbc'] = model.decision_function(lengths(test[te]) if kind == 'length' else test[te])
            print('fit',kind,tr,flush=True)
    metrics=pd.DataFrame(results);metrics.to_csv(o/'accuracy.csv',index=False)
    diffs=[]
    for kind in ['length','tfidf']:
        for tr,other in [('slug','title'),('title','slug')]:
            v=correct[kind,tr,tr]-correct[kind,tr,other];lo,hi=ci(v,y);diffs.append(dict(model=kind,train=tr,within_minus_cross=v.mean(),ci_low=lo,ci_high=hi))
    diffs=pd.DataFrame(diffs);diffs.to_csv(o/'paired_drops.csv',index=False)
    # Experiment 4: repeated length matching, equal-size random controls, no refit.
    f=lengths(test.slug);s=pd.DataFrame({'word':f[:,0],'charbin':f[:,1]//10,'char':f[:,1],'label':y,'pos':np.arange(len(y))});rng=np.random.default_rng(SEED+1);rows=[];reps=[]
    for mode,cols in [('word',['word']),('word_and_charbin',['word','charbin']),('exact_word_and_char',['word','char'])]:
        groups=[]
        for _,g in s.groupby(cols):
            i=g.loc[g.label.eq(LABELS[0]),'pos'].to_numpy();j=g.loc[g.label.eq(LABELS[1]),'pos'].to_numpy();k=min(len(i),len(j))
            if k:groups.append((i,j,k))
        n=sum(k for _,_,k in groups);pools=[np.flatnonzero(y==l) for l in LABELS]
        for rep in range(100):
            matched=np.concatenate([rng.choice(p,k,replace=False) for i,j,k in groups for p in (i,j)]);random=np.concatenate([rng.choice(p,n,replace=False) for p in pools])
            for kind in ['length','tfidf']:
                v=correct[kind,'slug','slug'];reps.append(dict(match=mode,rep=rep,model=kind,matched=v[matched].mean(),random=v[random].mean()))
        for kind in ['length','tfidf']:
            r=pd.DataFrame([x for x in reps if x['match']==mode and x['model']==kind]);delta=r.random-r.matched;rows.append(dict(match=mode,model=kind,n=2*n,coverage=2*n/len(y),full=correct[kind,'slug','slug'].mean(),matched=r.matched.mean(),random=r.random.mean(),random_minus_matched=delta.mean(),selection_q025=delta.quantile(.025),selection_q975=delta.quantile(.975)))
    match=pd.DataFrame(rows);assert abs(match.loc[(match.match=='exact_word_and_char')&(match.model=='length'),'matched'].iloc[0]-.5)<1e-12
    match.to_csv(o/'matching.csv',index=False);pd.DataFrame(reps).to_csv(o/'matching_repeats.csv',index=False)
    # Diagnostics use frozen predictions only; no extra fit or test-set tuning.
    predictions.to_csv(o / 'paired_predictions.csv', index=False)
    hist = []
    for field in ('slug', 'title'):
        for label in LABELS:
            vals = lengths(train.loc[train.source.eq(label), field])[:, 0]
            values, nums = np.unique(vals, return_counts=True)
            hist.extend(dict(representation=field, source=label, words=int(v), count=int(n), fraction=float(n / len(vals))) for v, n in zip(values, nums))
    pd.DataFrame(hist).to_csv(o / 'length_distributions.csv', index=False)
    from diagnostics import write_diagnostics
    from make_figures import make_figures
    write_diagnostics(predictions, o)
    make_figures(o)
    print(json.dumps(audit,indent=2));print(eda.to_string(index=False));print(metrics.to_string(index=False));print(diffs.to_string(index=False));print(match.to_string(index=False))
if __name__=='__main__':main()
