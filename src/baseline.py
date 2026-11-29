"""Models 1–3: unchanged default classifiers with frozen configs and saved evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

try:
    from .dataset_catalog import DATASETS, TASKS
    from .evaluate import metrics, prediction_frame
    from .experiment import (ROOT, file_hash, split_hashes, provenance, implementation_hashes, reserve, input_texts)
    from .features import extract_style_features, extract_sentiment_features, extract_clause_contrast_features
except ImportError:
    from dataset_catalog import DATASETS, TASKS
    from evaluate import metrics, prediction_frame
    from experiment import (ROOT, file_hash, split_hashes, provenance, implementation_hashes, reserve, input_texts)
    from features import extract_style_features, extract_sentiment_features, extract_clause_contrast_features


def build_model(number, c=1.0, min_df=2, ablation='all', seed=42):
    if number == 1:
        return DummyClassifier(strategy='most_frequent', random_state=seed)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df)
    if number == 2:
        features = tfidf
    else:
        branches = [('tfidf', tfidf)]
        if ablation == 'all':
            branches.append(('style', make_pipeline(FunctionTransformer(extract_style_features), StandardScaler())))
        branches.append(('sentiment', make_pipeline(FunctionTransformer(extract_sentiment_features), StandardScaler())))
        if ablation in ['all', 'sentiment', 'sentiment-contrast']:
            branches.append(('clause_contrast', make_pipeline(FunctionTransformer(extract_clause_contrast_features), StandardScaler())))
        features = FeatureUnion(branches)
    return make_pipeline(features, LogisticRegression(C=c, max_iter=1000, class_weight='balanced', random_state=seed))


def parse_args(number, argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=int, choices=[1, 2, 3], default=number or 2)
    parser.add_argument('--dataset', choices=DATASETS, default='semeval2018')
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--ablation', choices=['all', 'sentiment', 'sentiment-only', 'sentiment-contrast'], default='all',
                        help='sentiment is the legacy alias for sentiment-contrast; sentiment-only uses five VADER features')
    parser.add_argument('--input-mode', choices=['text', 'mwe', 'context'], help='Defaults to mwe for idioms, text otherwise')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--C', type=float, default=1.0)
    parser.add_argument('--min-df', type=int, default=2)
    parser.add_argument('--run-id', default='default', help='Use a new run ID for a new dev configuration')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'Data/Processed')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results/baselines')
    args = parser.parse_args(argv)
    if args.C <= 0 or args.min_df <= 0 or not 0 <= args.seed < 2**32:
        parser.error('C and min-df must be positive')
    if not args.run_id or args.run_id in {'.', '..'} or not all(c.isalnum() or c in '._-' for c in args.run_id):
        parser.error('run-id must be a single safe directory name')
    args.input_mode = args.input_mode or ('mwe' if args.dataset == 'semeval2022_idioms' else 'text')
    return args


def main(number=None, argv=None):
    args = parse_args(number, argv)
    name = {1: 'majority', 2: 'tfidf', 3: f'features-{args.ablation}'}[args.model]
    out = args.results_dir / args.dataset / name / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir / args.dataset
    config = {'model': args.model, 'dataset': args.dataset, 'task': TASKS[args.dataset],
              'C': args.C, 'min_df': args.min_df, 'ablation': args.ablation,
              'seed': args.seed,
              'input_mode': args.input_mode, 'data_sha256': split_hashes(data_dir),
              'implementation_sha256': implementation_hashes('src/baseline.py', 'src/features.py',
                                                              'src/evaluate.py', 'src/experiment.py'),
              'provenance': provenance()}
    # JSON round-trip makes tuples comparable with a reloaded config.
    config = json.loads(json.dumps(config))
    config_path = out / 'config.json'
    if args.split == 'test' and not (out / 'metrics_dev.json').exists():
        raise SystemExit('Run and review dev first; test requires the frozen dev configuration.')
    if config_path.exists():
        old = json.loads(config_path.read_text())
        # Committing unchanged code after dev should not invalidate a frozen run.
        current = json.loads(json.dumps(config))
        for value in [old, current]:
            value['provenance'].pop('git_commit', None)
        if old != current:
            raise SystemExit('Configuration, environment or data changed. Use a new --run-id and evaluate dev first.')
    elif args.split == 'dev':
        reserve(config_path, config)
    else:
        raise SystemExit('Missing frozen dev config.')
    reserve(out / f'{args.split}_started.json', {'split': args.split})
    train = pd.read_csv(data_dir / 'train.csv', keep_default_na=False)
    frame = pd.read_csv(data_dir / f'{args.split}.csv', keep_default_na=False)
    model = build_model(args.model, args.C, args.min_df, args.ablation, args.seed)
    model.fit(input_texts(train, args.input_mode), train.label)
    texts = input_texts(frame, args.input_mode)
    predictions = model.predict(texts)
    probabilities = model.predict_proba(texts)
    positive = list(model.classes_).index(1) if 1 in model.classes_ else None
    positive_prob = probabilities[:, positive] if positive is not None else np.zeros(len(frame))
    prediction_frame(frame, predictions, positive_prob).to_csv(out / f'predictions_{args.split}.csv', index=False)
    result = {'dataset': args.dataset, 'model': name, 'split': args.split, 'train_count': len(train),
              'count': len(frame), 'evaluation_data_sha256': file_hash(data_dir / f'{args.split}.csv'),
              **metrics(frame.label, predictions)}
    (out / f'metrics_{args.split}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
