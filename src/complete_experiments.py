"""Complete prespecified CPU experiments; reuse and verify historical RoBERTa predictions.

Stages: dev -> primary-test -> secondary -> context -> tables (or all).
No test labels are used to choose hyperparameters or feature variants.
"""
import argparse
import contextlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import baseline
    from .dataset_catalog import DATASETS, TASKS
    from .evaluate import metrics
    from .experiment import ROOT, file_hash, split_hashes, implementation_hashes, reserve, provenance
    from .statistical_analysis import align_predictions, paired_bootstrap
except ImportError:
    import baseline
    from dataset_catalog import DATASETS, TASKS
    from evaluate import metrics
    from experiment import ROOT, file_hash, split_hashes, implementation_hashes, reserve, provenance
    from statistical_analysis import align_predictions, paired_bootstrap

RECIPES = [('majority', 1, 'all'), ('tfidf', 2, 'all'),
           ('features-sentiment-only', 3, 'sentiment-only'),
           ('features-sentiment-contrast', 3, 'sentiment-contrast'), ('features-all', 3, 'all')]
CORE_FILES = ('src/baseline.py', 'src/features.py', 'src/evaluate.py', 'src/experiment.py')
LEGACY = ROOT / 'results/bert/semeval2018/twitter-roberta-base'


def read_gold(dataset, split):
    return pd.read_csv(ROOT / 'Data/Processed' / dataset / f'{split}.csv', keep_default_na=False)


def out_dir(dataset, name, run_id, context=False):
    return ROOT / 'results/baselines' / dataset / name / (run_id + ('-context' if context else ''))


def run_recipe(dataset, recipe, split, run_id, context=False):
    name, number, ablation = recipe
    out = out_dir(dataset, name, run_id, context)
    done = out / f'metrics_{split}.json'
    if done.exists():
        config = json.loads((out / 'config.json').read_text())
        if (config['implementation_sha256'] != implementation_hashes(*CORE_FILES)
                or config['data_sha256'] != split_hashes(ROOT / 'Data/Processed' / dataset)):
            raise ValueError(f'Completed run does not match current implementation/data: {out}')
        result = json.loads(done.read_text())
        frame = pd.read_csv(out / f'predictions_{split}.csv', keep_default_na=False)
        gold = read_gold(dataset, split)
        align_predictions(gold, frame)
        for key in ['precision', 'recall', 'f1_positive', 'macro_f1', 'accuracy']:
            if not np.isclose(result[key], metrics(frame.label, frame.pred)[key], atol=1e-12):
                raise ValueError(f'Saved metric mismatch: {out}')
        print(f'Verified existing {dataset}/{name}/{split}', flush=True)
        return result
    args = ['--dataset', dataset, '--split', split, '--ablation', ablation, '--seed', '42',
            '--C', '1', '--min-df', '2', '--run-id', run_id + ('-context' if context else '')]
    if context:
        args += ['--input-mode', 'context']
    with contextlib.redirect_stdout(io.StringIO()):
        result = baseline.main(number, args)
    print(f'{dataset}/{name}/{"context/" if context else ""}{split}: F1={result["f1_positive"]:.4f}', flush=True)
    return result


def protocol(out, run_id):
    path = out / 'protocol.json'
    spec = {'run_id': run_id, 'primary_dataset': 'semeval2018',
            'primary_contrast': 'features-all minus tfidf positive-class F1 on the held-out test',
            'recipes': RECIPES, 'C': 1.0, 'min_df': 2, 'class_weight': 'balanced', 'seed': 42,
            'selection': 'Prespecified existing settings and four feature groups; no post-test feature/hyperparameter selection.',
            'historical_test_access': 'RoBERTa test scores already committed and discussed before this completion task. Preserve them; do not use them for new feature selection.',
            'roberta_seeds': [42, 43, 44], 'qualitative_reference_seed': 42,
            'data_sha256': split_hashes(ROOT / 'Data/Processed/semeval2018'),
            'implementation_sha256': implementation_hashes(*CORE_FILES)}
    spec = json.loads(json.dumps(spec))
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != value for k, value in spec.items()):
            raise ValueError('Protocol changed. Preserve this experiment and use a new --run-id/output directory.')
    else:
        reserve(path, {**spec, 'created_utc': datetime.now(timezone.utc).isoformat(), 'environment': provenance()})


def verify_roberta(out):
    summary = json.loads((LEGACY / 'summary.json').read_text())
    checked = []
    for split in ['dev', 'test']:
        gold = read_gold('semeval2018', split)
        records = []
        for seed in [42, 43, 44]:
            frame = pd.read_csv(LEGACY / f'predictions_{split}_seed{seed}.csv', keep_default_na=False)
            aligned = align_predictions(gold, frame)
            if not np.array_equal(aligned.pred, (aligned.prob_positive >= .5).astype(int)):
                raise ValueError('RoBERTa threshold mismatch')
            scores = metrics(aligned.label, aligned.pred)
            for key in ['precision', 'recall', 'f1_positive', 'macro_f1', 'accuracy']:
                if not np.isclose(scores[key], summary['seeds'][str(seed)][split][key], atol=1e-12):
                    raise ValueError('Historical RoBERTa summary mismatch')
            records.append(scores)
            checked.append({'split': split, 'seed': seed, 'count': len(frame), **scores})
        for key in ['precision', 'recall', 'f1_positive', 'macro_f1', 'accuracy']:
            values = [r[key] for r in records]
            if not np.isclose(np.mean(values), summary[split + '_mean_std'][key]['mean'], atol=1e-12):
                raise ValueError('Historical mean mismatch')
            if not np.isclose(np.std(values, ddof=1), summary[split + '_mean_std'][key]['std'], atol=1e-12):
                raise ValueError('Historical standard deviation mismatch')
    pd.DataFrame(checked).to_csv(out / 'roberta_verified.csv', index=False)
    (out / 'roberta_verification.json').write_text(json.dumps({
        'status': 'Saved predictions/labels/metrics verified; training was not rerun.',
        'limitations': 'Legacy run has no training-data-text/model-revision fingerprint and local weights are absent. Matching IDs/labels do not independently establish exact historical training text or absence of all prior test access.',
        'files_sha256': {p.name: file_hash(p) for p in LEGACY.iterdir() if p.is_file()}}, indent=2))


def tables(out, run_id):
    rows, predictions = [], []
    for dataset in DATASETS:
        for name, _, _ in RECIPES:
            for context in [False, True] if dataset.startswith('figlang2020/') and name == 'tfidf' else [False]:
                directory = out_dir(dataset, name, run_id, context)
                for split in ['dev', 'test']:
                    path = directory / f'predictions_{split}.csv'
                    if not path.exists():
                        continue
                    gold = read_gold(dataset, split)
                    frame = align_predictions(gold, pd.read_csv(path, keep_default_na=False))
                    model = name + ('-context' if context else '')
                    row = {'dataset': dataset, 'task': TASKS[dataset][0], 'positive_label': TASKS[dataset][1],
                           'model': model, 'split': split, 'seed': 42, 'count': len(frame), **metrics(frame.label, frame.pred)}
                    rows.append(row)
                    predictions.append(frame.assign(dataset=dataset, task=TASKS[dataset][0], split=split, model=model, seed=42))
    verify_roberta(out)
    rb = pd.read_csv(out / 'roberta_verified.csv')
    for split in ['dev', 'test']:
        gold = read_gold('semeval2018', split)
        for seed in [42, 43, 44]:
            frame = align_predictions(gold, pd.read_csv(LEGACY / f'predictions_{split}_seed{seed}.csv'))
            rows.append({'dataset': 'semeval2018', 'task': 'irony_detection', 'positive_label': 'ironic',
                         'model': 'twitter-roberta', 'split': split, 'seed': seed, 'count': len(frame), **metrics(frame.label, frame.pred)})
            predictions.append(frame.assign(dataset='semeval2018', task='irony_detection', split=split, model='twitter-roberta', seed=seed))
    raw = pd.DataFrame(rows)
    raw.to_csv(out / 'all_metrics.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / 'all_predictions.csv', index=False)
    primary = raw.loc[raw.dataset.eq('semeval2018')].copy()
    primary.to_csv(out / 'primary_per_run.csv', index=False)
    aggregation = []
    for (model, split), group in primary.groupby(['model', 'split'], sort=False):
        record = {'model': model, 'split': split, 'count': int(group['count'].iloc[0]), 'runs': len(group)}
        for key in ['accuracy', 'precision', 'recall', 'f1_positive', 'macro_f1']:
            record[key] = group[key].mean()
            record[key + '_seed_std'] = group[key].std(ddof=1) if len(group) > 1 else 0.0
        aggregation.append(record)
    pd.DataFrame(aggregation).to_csv(out / 'main_comparison.csv', index=False)
    primary.loc[primary.model.ne('majority') & primary.model.ne('twitter-roberta')].to_csv(out / 'ablation.csv', index=False)
    raw.loc[raw.dataset.ne('semeval2018') & ~raw.model.str.endswith('-context')].to_csv(out / 'secondary_comparison.csv', index=False)
    raw.loc[raw.dataset.str.startswith('figlang2020/') & raw.model.str.startswith('tfidf')].to_csv(out / 'context_comparison.csv', index=False)
    contrasts = []
    for dataset in ['semeval2018', 'figlang2020/twitter', 'figlang2020/reddit']:
        for split in ['dev', 'test']:
            reference_path = out_dir(dataset, 'tfidf', run_id) / f'predictions_{split}.csv'
            if not reference_path.exists():
                continue
            gold = read_gold(dataset, split)
            reference = pd.read_csv(reference_path)
            candidates = [(n, out_dir(dataset, n, run_id) / f'predictions_{split}.csv') for n, _, _ in RECIPES[2:]] if dataset == 'semeval2018' else [
                ('tfidf-context', out_dir(dataset, 'tfidf', run_id, True) / f'predictions_{split}.csv')]
            for name, path in candidates:
                if path.exists():
                    contrast = paired_bootstrap(gold, reference, pd.read_csv(path))
                    contrasts.append({'dataset': dataset, 'split': split, 'reference': 'tfidf', 'candidate': name,
                                      'role': 'primary prespecified contrast' if dataset == 'semeval2018' and name == 'features-all' and split == 'test' else 'exploratory', **contrast})
    pd.DataFrame(contrasts).to_csv(out / 'paired_bootstrap.csv', index=False)
    subtype_rows = []
    gold = read_gold('semeval2018', 'dev')
    for name in ['tfidf', 'features-all', 'twitter-roberta']:
        path = LEGACY / 'predictions_dev_seed42.csv' if name == 'twitter-roberta' else out_dir('semeval2018', name, run_id) / 'predictions_dev.csv'
        if not path.exists():
            continue
        frame = align_predictions(gold, pd.read_csv(path))
        for subtype in [1, 2, 3]:
            mask = gold.irony_type.astype(str).eq(str(subtype)).to_numpy()
            subtype_rows.append({'model': name, 'seed': 42, 'irony_type': subtype, 'count': int(mask.sum()),
                                 'recall': float(frame.loc[mask, 'pred'].mean())})
    pd.DataFrame(subtype_rows).to_csv(out / 'subtype_dev.csv', index=False)
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['dev', 'primary-test', 'secondary', 'context', 'tables', 'all'], default='dev')
    parser.add_argument('--run-id', default='final-project-v1')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/final_project')
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    protocol(out, args.run_id)
    if args.stage in ['dev', 'all']:
        for recipe in RECIPES:
            run_recipe('semeval2018', recipe, 'dev', args.run_id)
    if args.stage in ['primary-test', 'all']:
        for name, _, _ in RECIPES:
            if not (out_dir('semeval2018', name, args.run_id) / 'metrics_dev.json').exists():
                raise ValueError('Complete every prespecified primary development run before test release.')
        if not (out / 'test_release.json').exists():
            reserve(out / 'test_release.json', {'protocol_sha256': file_hash(out / 'protocol.json'),
                'released_utc': datetime.now(timezone.utc).isoformat(),
                'decision': 'Freeze all five classical recipes and their existing C=1 settings; no tuning from test results.'})
        for recipe in RECIPES:
            run_recipe('semeval2018', recipe, 'test', args.run_id)
    if args.stage in ['secondary', 'all']:
        if not (out / 'test_release.json').exists():
            raise ValueError('Complete the primary study before secondary runs.')
        for dataset in DATASETS[1:]:
            for recipe in [RECIPES[0], RECIPES[1], RECIPES[-1]]:
                run_recipe(dataset, recipe, 'dev', args.run_id)
                run_recipe(dataset, recipe, 'test', args.run_id)
    if args.stage in ['context', 'all']:
        for dataset in ['figlang2020/twitter', 'figlang2020/reddit']:
            for context in [False, True]:
                for split in ['dev', 'test']:
                    run_recipe(dataset, RECIPES[1], split, args.run_id, context)
    if args.stage in ['tables', 'all']:
        tables(out, args.run_id)


if __name__ == '__main__':
    main()
