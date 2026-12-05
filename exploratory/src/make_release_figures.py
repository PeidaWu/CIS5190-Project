"""Generate report graphics from aggregate result tables (no training or raw text)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from make_figures import BLUE, ORANGE, GREEN, style, save

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results',type=Path,required=True); p.add_argument('--supplement',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    eda=pd.read_csv(a.results/'eda.csv').set_index('source').loc[['foxnews','nbcnews']]
    acc=pd.read_csv(a.results/'accuracy.csv'); auc=pd.read_csv(a.supplement/'auc_bootstrap.csv'); match=pd.read_csv(a.results/'matching.csv'); terms=pd.read_csv(a.results/'top_feature_contributions.csv')
    plt.rcParams.update({'font.size':10,'axes.titlesize':11,'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.55),layout='constrained'); x=np.arange(2)
    for i,(src,col) in enumerate([('foxnews',BLUE),('nbcnews',ORANGE)]):
        vals=eda.loc[src,['slug_words','title_words']].to_numpy(dtype=float); bars=axs[0].bar(x+(i-.5)*.34,vals,width=.32,label=['Fox','NBC'][i],color=col); axs[0].bar_label(bars,fmt='%.2f',padding=2,fontsize=9)
    axs[0].set(xticks=x,xticklabels=['URL slug','Listing headline'],ylabel='Mean word count',ylim=(0,16)); axs[0].legend(frameon=False,loc='upper left',ncol=2,fontsize=9); style(axs[0]); axs[0].set_title('A  Length by representation',loc='left',fontweight='bold')
    bars=axs[1].bar(x,eda.word_jaccard*100,color=[BLUE,ORANGE],width=.5); axs[1].bar_label(bars,fmt='%.1f%%',padding=3,fontsize=10); axs[1].set(xticks=x,xticklabels=['Fox','NBC'],ylabel='Mean word-set Jaccard (%)',ylim=(0,100)); style(axs[1]); axs[1].set_title('B  Paired word overlap',loc='left',fontweight='bold'); save(fig,a.out/'figure_1_paired_eda')
    fig,axs=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained'); ax=axs.ravel(); x=np.arange(2)
    q=acc[(acc.model=='tfidf')&(acc.train=='slug')].set_index('test').loc[['slug','title']]
    bars=ax[0].bar(x,q.accuracy*100,color=[BLUE,GREEN],width=.5,yerr=np.vstack([q.accuracy-q.ci_low,q.ci_high-q.accuracy])*100,capsize=4); ax[0].bar_label(bars,labels=[f'{v:.2%}' for v in q.accuracy],padding=6,fontsize=9); ax[0].set(xticks=x,xticklabels=['Slug','Headline'],ylabel='Accuracy (%)',ylim=(0,105)); ax[0].set_title('A  Slug-trained accuracy',loc='left',fontweight='bold'); style(ax[0])
    q2=auc[(auc.metric=='auc')&(auc.train=='slug')].set_index('test').loc[['slug','title']]; bars=ax[1].bar(x,q2.estimate,color=[BLUE,GREEN],width=.5,yerr=np.vstack([q2.estimate-q2.ci_low,q2.ci_high-q2.estimate]),capsize=4); ax[1].bar_label(bars,fmt='%.3f',padding=6,fontsize=9); ax[1].axhline(.5,color='#777777',ls=':',lw=1); ax[1].set(xticks=x,xticklabels=['Slug','Headline'],ylabel='ROC AUC',ylim=(0,1.1)); ax[1].set_title('B  Slug-trained ranking',loc='left',fontweight='bold'); style(ax[1])
    for i,(col,label,color) in enumerate([('fox_accuracy','Fox',BLUE),('nbc_accuracy','NBC',ORANGE)]):
        bars=ax[2].bar(x+(i-.5)*.36,q[col]*100,width=.34,label=label,color=color); ax[2].bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
    ax[2].set(xticks=x,xticklabels=['Slug','Headline'],ylabel='Recall (%)',ylim=(0,115)); ax[2].legend(frameon=False,ncol=2,fontsize=8,loc='upper center'); ax[2].set_title('C  Recall by source',loc='left',fontweight='bold'); style(ax[2])
    q3=match[match.match.eq('exact_word_and_char')].set_index('model').loc[['tfidf','length']]
    for i,(col,label,color) in enumerate([('random','Random',BLUE),('matched','Matched',GREEN)]):
        bars=ax[3].bar(x+(i-.5)*.36,q3[col]*100,width=.34,label=label,color=color); ax[3].bar_label(bars,fmt='%.1f',padding=2,fontsize=9)
    ax[3].set(xticks=x,xticklabels=['TF-IDF','Length only'],ylabel='Accuracy (%)',ylim=(0,115)); ax[3].legend(frameon=False,ncol=2,fontsize=8,loc='upper center'); ax[3].axhline(50,color='#777777',ls=':',lw=1); ax[3].set_title('D  Exact length control',loc='left',fontweight='bold'); style(ax[3]); save(fig,a.out/'figure_2_model_diagnostics')
    t=terms[(terms.source=='nbcnews')&(terms.direction=='toward_fox')].nsmallest(6,'mean_score_change').sort_values('mean_score_change',ascending=False)
    fig,ax=plt.subplots(figsize=(7.2,2.6),layout='constrained'); bars=ax.barh(t.term,t.mean_score_change,color=BLUE,height=.65); ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9); ax.set(xlabel='Mean change in NBC decision score',xlim=(float(t.mean_score_change.min())*1.25,.005)); ax.axvline(0,color='#777777',lw=.7); ax.set_title('NBC slug-to-headline transfer: most negative mean feature contributions',loc='left',fontweight='bold'); style(ax); save(fig,a.out/'figure_3_feature_contributions')
if __name__=='__main__': main()
