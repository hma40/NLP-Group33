"""Generate report-ready PNG/SVG figures and tables from verified saved predictions."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .experiment import ROOT
    from .complete_experiments import read_gold, out_dir, LEGACY
    from .statistical_analysis import align_predictions
except ImportError:
    from experiment import ROOT
    from complete_experiments import read_gold, out_dir, LEGACY
    from statistical_analysis import align_predictions

OUT = ROOT / 'results/final_project'
FIG = OUT / 'figures'
LABELS = {'majority': 'Majority', 'tfidf': 'TF-IDF', 'features-sentiment-only': '+ Sentiment',
          'features-sentiment-contrast': '+ Sentiment/contrast', 'features-all': '+ All features',
          'twitter-roberta': 'Twitter RoBERTa'}
COLORS = ['#777777', '#31688e', '#35b779', '#8e63a8']


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(FIG / f'{name}.svg', bbox_inches='tight')
    plt.close(fig)


def markdown_table(frame, path):
    lines = ['| ' + ' | '.join(frame.columns) + ' |', '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines += ['| ' + ' | '.join(str(v).replace('|', '/') for v in row) + ' |' for row in frame.itertuples(index=False, name=None)]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    summary = pd.read_csv(OUT / 'main_comparison.csv')
    main_models = ['majority', 'tfidf', 'features-all', 'twitter-roberta']
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(4)
    for j, split in enumerate(['dev', 'test']):
        data = summary.loc[summary.split.eq(split)].set_index('model').loc[main_models]
        ax.bar(x + (j - .5) * .36, data.f1_positive, .36, yerr=data.f1_positive_seed_std,
               capsize=4, color=['#31688e', '#35b779'][j], label=split.capitalize())
    ax.set(xticks=x, xticklabels=[LABELS[n] for n in main_models], ylim=(0, 1), ylabel='Positive-class F1',
           title='SemEval 2018: primary model comparison')
    ax.legend(loc='upper left')
    ax.grid(axis='y', alpha=.2)
    save(fig, 'main_performance')
    main_test = summary.loc[summary.split.eq('test')].set_index('model').loc[main_models]
    display = pd.DataFrame({'Model': [LABELS[n] for n in main_models],
                            **{label: [f'{v:.4f}' for v in main_test[column]] for label, column in
                               [('Accuracy', 'accuracy'), ('Precision', 'precision'), ('Recall', 'recall'),
                                ('Positive F1', 'f1_positive'), ('Macro-F1', 'macro_f1')]}})
    display.loc[3, 'Positive F1'] += f' ± {main_test.loc["twitter-roberta", "f1_positive_seed_std"]:.4f}'
    markdown_table(display, OUT / 'main_test_table.md')

    variants = ['tfidf', 'features-sentiment-only', 'features-sentiment-contrast', 'features-all']
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, split in enumerate(['dev', 'test']):
        data = summary.loc[summary.split.eq(split)].set_index('model').loc[variants]
        ax.bar(x + (j - .5) * .36, data.f1_positive, .36, color=['#31688e', '#35b779'][j], label=split.capitalize())
    ax.set(xticks=x, xticklabels=[LABELS[n] for n in variants], ylim=(0, 1), ylabel='Positive-class F1',
           title='Controlled ablations: same TF-IDF and logistic-regression settings')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    save(fig, 'ablation')
    ci = pd.read_csv(OUT / 'paired_bootstrap.csv')
    data = ci.loc[ci.dataset.eq('semeval2018') & ci.split.eq('test')]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.errorbar(data.delta_f1, np.arange(len(data)), xerr=np.vstack([data.delta_f1-data.ci_low, data.ci_high-data.delta_f1]),
                fmt='o', capsize=5, color='#31688e')
    ax.axvline(0, linestyle='--', color='gray')
    ax.set(yticks=np.arange(len(data)), yticklabels=[LABELS[n] for n in data.candidate],
           xlabel='Test F1 difference versus TF-IDF (95% paired cluster-bootstrap CI)', title='Feature improvements are not established on held-out test')
    save(fig, 'feature_uncertainty')

    gold = read_gold('semeval2018', 'test')
    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    run_id = json.loads((OUT / 'protocol.json').read_text())['run_id']
    from sklearn.metrics import confusion_matrix
    for ax, name in zip(axes.flat, main_models):
        path = LEGACY / 'predictions_test_seed42.csv' if name == 'twitter-roberta' else out_dir('semeval2018', name, run_id) / 'predictions_test.csv'
        pred = align_predictions(gold, pd.read_csv(path))
        cm = confusion_matrix(gold.label, pred.pred, labels=[0, 1])
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=784)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > 392 else 'black', fontsize=13)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=['Non-ironic', 'Ironic'], yticklabels=['Non-ironic', 'Ironic'],
               xlabel='Predicted', ylabel='Gold', title=LABELS[name] + (' (seed 42)' if name == 'twitter-roberta' else ''))
    save(fig, 'confusion_matrices_test')

    subtype = pd.read_csv(OUT / 'subtype_dev.csv')
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, name in enumerate(['tfidf', 'features-all', 'twitter-roberta']):
        data = subtype.loc[subtype.model.eq(name)].sort_values('irony_type')
        ax.bar(np.arange(3) + (j - 1) * .24, data.recall, .24, label=LABELS[name], color=COLORS[j+1])
    ax.set(xticks=np.arange(3), xticklabels=['Polarity contrast (n=265)', 'Situational (n=74)', 'Other verbal irony (n=43)'],
           ylim=(0, 1), ylabel='Recall on positive examples', title='Development subtypes; fixed seed 42 for RoBERTa')
    ax.legend(loc='lower left')
    save(fig, 'subtype_recall_dev')

    secondary = pd.read_csv(OUT / 'secondary_comparison.csv')
    data = secondary.loc[secondary.split.eq('test')]
    datasets = list(data.dataset.unique())
    fig, ax = plt.subplots(figsize=(11, 5))
    for j, name in enumerate(['majority', 'tfidf', 'features-all']):
        values = data.loc[data.model.eq(name)].set_index('dataset').loc[datasets, 'f1_positive']
        ax.bar(np.arange(len(datasets)) + (j - 1) * .25, values, .25, label=LABELS[name], color=COLORS[j])
    ax.set(xticks=np.arange(len(datasets)), xticklabels=['iSarcasmEval', 'FigLang\nTwitter', 'FigLang\nReddit', 'SARC\nsample', 'nikesh66\nexploratory', 'Humor', 'Idiomaticity'],
           ylim=(0, 1.06), ylabel='Dataset-specific positive-class F1', title='Separate within-dataset test experiments (not transfer evaluation)')
    ax.legend(loc='upper left', ncol=3)
    save(fig, 'secondary_performance')
    display = data.pivot(index='dataset', columns='model', values='f1_positive').reindex(datasets)
    display = display.map(lambda x: f'{x:.4f}').reset_index()
    markdown_table(display, OUT / 'secondary_test_table.md')

    context = pd.read_csv(OUT / 'context_comparison.csv')
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, dataset in zip(axes, ['figlang2020/twitter', 'figlang2020/reddit']):
        for j, mode in enumerate(['tfidf', 'tfidf-context']):
            values = context.loc[context.dataset.eq(dataset) & context.model.eq(mode)].set_index('split').loc[['dev', 'test'], 'f1_positive']
            ax.bar(np.arange(2) + (j - .5)*.36, values, .36, label=['Target only', 'Context + target'][j], color=COLORS[j+1])
        ax.set(xticks=np.arange(2), xticklabels=['Development', 'Test'], ylim=(0, 1), title=dataset)
        ax.legend(loc='lower left')
    axes[0].set_ylabel('Positive-class F1')
    save(fig, 'context_comparison')

    dataset_rows = []
    for dataset in pd.read_csv(ROOT / 'results/dataset_statistics/comparison.csv').dataset:
        for split in ['train', 'dev', 'test']:
            frame = read_gold(dataset, split)
            dataset_rows.append({'dataset': dataset, 'split': split, 'count': len(frame), 'positive': int(frame.label.sum()),
                                 'negative': int(len(frame)-frame.label.sum()), 'positive_percent': 100*frame.label.mean()})
    ds = pd.DataFrame(dataset_rows)
    ds['split_percent'] = ds['count'] / ds.groupby('dataset')['count'].transform('sum') * 100
    ds.to_csv(OUT / 'dataset_splits.csv', index=False)
    agg = ds.groupby('dataset', sort=False)[['positive', 'negative']].sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    agg.div(agg.sum(axis=1), axis=0).mul(100).plot.barh(stacked=True, color=['#35b779', '#31688e'], ax=ax)
    ax.set(xlim=(0, 100), xlabel='Percent of prepared labeled examples', ylabel='',
           title='Class balance; positive label meaning differs by task')
    ax.legend(['Positive (task-specific)', 'Negative'], loc='lower right')
    save(fig, 'class_balance')
    print('Generated eight report figures as 300-dpi PNG and editable SVG, plus report tables.')


if __name__ == '__main__':
    main()
