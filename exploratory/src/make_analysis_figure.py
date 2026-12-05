"""Generate the v4 report figure from verified result tables only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from make_figures import BLUE, GREEN, transfer, matched, style, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    out = p.parse_args().results
    accuracy = pd.read_csv(out/'accuracy.csv')
    matching = pd.read_csv(out/'matching.csv')
    ranking = pd.read_csv(out/'ranking_metrics.csv')
    terms = pd.read_csv(out/'top_feature_contributions.csv')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,
                         'axes.titlesize':11,'pdf.fonttype':42,'ps.fonttype':42})
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.7), layout='constrained')
    axs = grid.ravel()
    transfer(axs[0],accuracy)
    q = ranking[ranking.train.eq('slug')].set_index('test').loc[['slug','title']]
    bars = axs[1].bar([0,1],q.auc,width=.5,color=[BLUE,GREEN])
    axs[1].bar_label(bars,fmt='%.3f',padding=4,fontsize=10)
    axs[1].set(xticks=[0,1],xticklabels=['Slug','Headline'],ylabel='ROC AUC',ylim=(0,1.05))
    axs[1].axhline(.5,color='#777777',ls=':',lw=1)
    style(axs[1])
    matched(axs[2],matching)
    t=terms[(terms.source=='nbcnews')&(terms.direction=='toward_fox')].nsmallest(6,'mean_score_change').sort_values('mean_score_change',ascending=False)
    bars=axs[3].barh(np.arange(len(t)),t.mean_score_change,color=BLUE,height=.65)
    axs[3].set(yticks=np.arange(len(t)),yticklabels=[f'"{s}"' for s in t.term],xlabel='Mean NBC score contribution')
    axs[3].bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    axs[3].set_xlim(float(t.mean_score_change.min())*1.32,.005)
    axs[3].axvline(0,color='#777777',lw=.8)
    style(axs[3])
    for ax,title,pad in zip(axs,['A  Paired transfer accuracy','B  Slug-trained ranking','C  Exact length control','D  NBC headline score shift'],[12,12,30,12]):
        ax.set_title(title,loc='left',fontweight='bold',pad=pad)
    save(fig,out/'fig6_analysis_overview')


if __name__ == '__main__':
    main()
