"""Regenerate every report figure from saved aggregate CSVs, without training."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN = '#31668B', '#C27B32', '#48816A'


def style(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=9)


def save(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def transfer(ax, accuracy):
    m = accuracy[accuracy.model.eq('tfidf')].pivot(index='train', columns='test', values='accuracy').loc[['slug', 'title'], ['slug', 'title']].to_numpy()
    ax.imshow(m, vmin=.5, vmax=1, cmap='Blues', aspect='auto')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i,j]:.2%}', ha='center', va='center', fontsize=12,
                    color='white' if m[i,j] > .76 else '#17344D')
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Slug', 'Headline'],
           yticklabels=['Slug', 'Headline'], xlabel='Test representation', ylabel='Train representation')
    ax.tick_params(length=0)


def by_source(ax, accuracy):
    g = accuracy[(accuracy.model == 'tfidf') & (accuracy.train == 'slug')].set_index('test').loc[['slug', 'title']]
    x = np.arange(2)
    for offset, col, label, color in [(-.18, 'fox_accuracy', 'Fox', BLUE), (.18, 'nbc_accuracy', 'NBC', ORANGE)]:
        bars = ax.bar(x+offset, g[col]*100, width=.34, color=color, label=label)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=['Slug', 'Headline'], ylabel='Recall (%)', ylim=(0, 110))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=8)
    style(ax)


def matched(ax, matching):
    g = matching[matching.match.eq('exact_word_and_char')].set_index('model').loc[['tfidf', 'length']]
    x = np.arange(2)
    for offset, col, label, color in [(-.18, 'random', 'Random', BLUE), (.18, 'matched', 'Matched', GREEN)]:
        bars = ax.bar(x+offset, g[col]*100, width=.34, color=color, label=label)
        ax.bar_label(bars, fmt='%.1f', padding=3, fontsize=9)
    ax.axhline(50, ls=':', color='#777777', lw=1)
    ax.set(xticks=x, xticklabels=['TF-IDF', 'Length only'], ylabel='Accuracy (%)', ylim=(0, 110))
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=8)
    style(ax)


def make_figures(out):
    out = Path(out)
    accuracy = pd.read_csv(out / 'accuracy.csv')
    matching = pd.read_csv(out / 'matching.csv')
    hist = pd.read_csv(out / 'length_distributions.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.labelsize': 10, 'axes.titlesize': 11,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True, layout='constrained')
    for ax, field, label in zip(axs, ['slug', 'title'], ['URL slug', 'Listing headline']):
        for source, name, color in [('foxnews', 'Fox', BLUE), ('nbcnews', 'NBC', ORANGE)]:
            q = hist[(hist.source == source) & (hist.representation == field)].set_index('words')
            vals = q.fraction.reindex(range(31), fill_value=0).to_numpy()
            ax.stairs(vals, np.arange(-.5, 31.5), color=color, label=name, linewidth=1.8)
        ax.set(title=label, xlabel='Word count', xlim=(0, 30))
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    axs[0].set_ylabel('Fraction of training articles')
    save(fig, out / 'fig1_lengths')
    fig, ax = plt.subplots(figsize=(4, 3), layout='constrained')
    transfer(ax, accuracy)
    save(fig, out / 'fig2_cross_representation')
    fig, ax = plt.subplots(figsize=(4.6, 3), layout='constrained')
    matched(ax, matching)
    save(fig, out / 'fig3_matching')
    fig, ax = plt.subplots(figsize=(4.6, 3), layout='constrained')
    by_source(ax, accuracy)
    save(fig, out / 'fig4_cross_by_source')
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 5.7), layout='constrained')
    axs = grid.ravel()
    for source, name, color in [('foxnews', 'Fox', BLUE), ('nbcnews', 'NBC', ORANGE)]:
        q = hist[(hist.source == source) & (hist.representation == 'slug')].set_index('words')
        vals = q.fraction.reindex(range(31), fill_value=0).to_numpy()
        axs[0].stairs(vals, np.arange(-.5, 31.5), color=color, label=name, linewidth=1.8)
    axs[0].set(xlabel='Slug word count', ylabel='Fraction of training articles', xlim=(0, 30))
    axs[0].legend(frameon=False, fontsize=8)
    style(axs[0])
    transfer(axs[1], accuracy)
    by_source(axs[2], accuracy)
    matched(axs[3], matching)
    for ax, title in zip(axs, ['A  Source-specific lengths', 'B  Transfer accuracy', 'C  Slug-trained model', 'D  Exact length matching']):
        ax.set_title(title, loc='left', fontweight='bold', pad=30 if ax in axs[2:] else 12)
    save(fig, out / 'fig5_report_overview')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    make_figures(p.parse_args().results)
