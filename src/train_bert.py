"""Fine-tune a RoBERTa classifier for binary irony/sarcasm detection.

Three modes, run in order:

    --search     grid search on dev, then freeze selected_config.json
    --final      retrain the frozen config with several seeds (dev only)
    --eval-test  score each final checkpoint on test once

Only the `text` column is used as model input. The default modes never read test.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from huggingface_hub import HfApi
from transformers import logging as hf_logging
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

try:
    from .experiment import (file_hash, split_hashes, directory_hash, model_slug, provenance,
                             implementation_hashes, ensure_search_allowed, ensure_final_allowed,
                             reserve, validate_frozen, input_texts)
except ImportError:
    from experiment import (file_hash, split_hashes, directory_hash, model_slug, provenance,
                            implementation_hashes, ensure_search_allowed, ensure_final_allowed,
                            reserve, validate_frozen, input_texts)

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = 'cardiffnlp/twitter-roberta-base'
MAX_LENGTH = 128
WARMUP_FRACTION = 0.1
WEIGHT_DECAY = 0.01
SEARCH_SEED = 42


# ---------------------------------------------------------------- data

def normalize(texts):
    """Cardiff Twitter convention, applied per whitespace token: '@name' -> '@user', 'http...' -> 'http'.

    Everything else (emoji, punctuation, case) is kept. Returns new texts and per-row counts.
    """
    counts = {'mention_rows': 0, 'url_rows': 0}
    out = []
    for text in texts:
        tokens = text.split(' ')
        mention = [t.startswith('@') and len(t) > 1 for t in tokens]
        url = [t.startswith('http') for t in tokens]
        counts['mention_rows'] += any(m and t != '@user' for m, t in zip(mention, tokens))
        counts['url_rows'] += any(u and t != 'http' for u, t in zip(url, tokens))
        tokens = ['@user' if m else 'http' if u else t for t, m, u in zip(tokens, mention, url)]
        out.append(' '.join(tokens))
    return out, counts


def load_split(data_dir, split, limit=None):
    frame = pd.read_csv(data_dir / f'{split}.csv', keep_default_na=False)
    if limit:
        frame = frame.head(limit)
    frame['label'] = frame['label'].astype(int)
    return frame


class Encoded(torch.utils.data.Dataset):
    """Tokenized `text` and `label`. No other column reaches the model."""

    def __init__(self, frame, tokenizer, name, max_length=MAX_LENGTH, input_mode='text'):
        texts, counts = normalize(input_texts(frame, input_mode))
        full_lengths = [len(ids) for ids in tokenizer(texts)['input_ids']]
        truncated = sum(n > max_length for n in full_lengths)
        print(f'[{name}] rows={len(texts)} mentions_replaced={counts["mention_rows"]} '
              f'urls_replaced={counts["url_rows"]} truncated={truncated} '
              f'max_tokens={max(full_lengths)}', flush=True)
        self.stats = {**counts, 'truncated': truncated, 'rows': len(texts)}
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length)
        self.labels = frame['label'].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.encodings.items()}
        item['labels'] = self.labels[i]
        return item


# ---------------------------------------------------------------- training

def pick_device(requested=None):
    if requested:
        device = torch.device(requested)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}', flush=True)
    return device


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics(labels, preds):
    return {'precision': precision_score(labels, preds, zero_division=0),
            'recall': recall_score(labels, preds, zero_division=0),
            'f1_positive': f1_score(labels, preds, zero_division=0),
            'macro_f1': f1_score(labels, preds, average='macro', zero_division=0),
            'accuracy': accuracy_score(labels, preds)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != 'labels'}
        logits = model(**batch).logits.float()
        probs.append(torch.softmax(logits, dim=-1)[:, 1].cpu())
    prob = torch.cat(probs).numpy()
    return (prob >= 0.5).astype(int), prob


def better(a, b):
    """Selection rule: positive-class F1, ties broken by macro F1."""
    return b is None or (a['f1_positive'], a['macro_f1']) > (b['f1_positive'], b['macro_f1'])


def train_run(args, tokenizer, train_set, dev_set, lr, batch_size, seed, device, save_dir=None):
    """Train for up to args.epochs; return per-epoch log, best-epoch dev predictions and timing.

    If save_dir is given, the best epoch's weights are saved there (overwritten on improvement).
    """
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, revision=args.revision).to(device)
    collate = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, collate_fn=collate,
                              generator=torch.Generator().manual_seed(seed))
    dev_loader = DataLoader(dev_set, batch_size=64, collate_fn=collate)

    no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight')
    groups = [{'params': [p for n, p in model.named_parameters() if not n.endswith(no_decay)],
               'weight_decay': args.weight_decay},
              {'params': [p for n, p in model.named_parameters() if n.endswith(no_decay)],
               'weight_decay': 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_fraction * total_steps), total_steps)
    use_amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    log, best, start = [], None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast('cuda', dtype=torch.float16, enabled=use_amp):
                loss = model(**batch).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.item())
        preds, prob = predict(model, dev_loader, device)
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)), **metrics(dev_set.labels, preds)}
        log.append(row)
        print(f'  lr={lr} bs={batch_size} seed={seed} epoch={epoch} loss={row["train_loss"]:.4f} '
              f'dev_f1_pos={row["f1_positive"]:.4f} dev_macro_f1={row["macro_f1"]:.4f}', flush=True)
        if better(row, best):
            best = {**row, 'preds': preds, 'prob': prob}
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
    n_params = sum(p.numel() for p in model.parameters())
    return log, best, time.time() - start, n_params


# ---------------------------------------------------------------- modes

def run_search(args, paths, tokenizer, train_set, dev_set, device):
    ensure_search_allowed(paths, args.force)
    rows, start = [], time.time()
    for lr, batch_size in product(args.lrs, args.batch_sizes):
        log, _, _, _ = train_run(args, tokenizer, train_set, dev_set, lr, batch_size, SEARCH_SEED, device)
        rows += [{'lr': lr, 'batch_size': batch_size, **row} for row in log]
    search = pd.DataFrame(rows)
    search.to_csv(paths['out'] / 'search.csv', index=False)
    ranked = search.sort_values(['f1_positive', 'macro_f1'], ascending=False, kind='stable')
    top = ranked.iloc[0]
    config = {'schema_version': 2, 'dataset': args.dataset, 'model': args.model,
              'model_revision': args.revision, 'model_source_sha256': args.model_source_sha256,
              'input_mode': args.input_mode,
              'data_sha256': split_hashes(args.data_dir / args.dataset),
              'implementation_sha256': training_code_hashes(), 'provenance': provenance(),
              'learning_rate': float(top.lr), 'batch_size': int(top.batch_size),
              'max_epochs': args.epochs, 'best_search_epoch': int(top.epoch),
              'epoch_selection': 'best dev epoch per run (f1_positive, then macro_f1)',
              'warmup_fraction': args.warmup_fraction, 'weight_decay': args.weight_decay,
              'max_length': args.max_length, 'search_seed': SEARCH_SEED,
              'search_dev_f1_positive': float(top.f1_positive), 'search_dev_macro_f1': float(top.macro_f1),
              'limit': args.limit, 'search_seconds': round(time.time() - start, 1),
              'frozen_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    paths['config'].write_text(json.dumps(config, indent=2))
    print(f'Selected lr={config["learning_rate"]} batch_size={config["batch_size"]} '
          f'(epoch {config["best_search_epoch"]}, dev F1 {config["search_dev_f1_positive"]:.4f}). '
          f'Frozen in {paths["config"]}', flush=True)


def load_config(paths):
    if not paths['config'].exists():
        raise SystemExit(f'{paths["config"]} not found. Run --search first; the config must be '
                         'frozen before final training or test evaluation.')
    text = paths['config'].read_text()
    return json.loads(text), text


def hardware(device):
    if device.type == 'cuda':
        return torch.cuda.get_device_name(device)
    if platform.system() == 'Darwin':
        try:
            return subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def write_predictions(path, frame, preds, prob):
    pd.DataFrame({'id': frame['id'], 'label': frame['label'], 'pred': preds,
                  'prob_positive': prob}).to_csv(path, index=False)


def subtype_recall(frame, preds, seed):
    """Recall on ironic rows split by irony_type (analysis only, never a model input)."""
    types = frame['irony_type'].astype(str)
    rows = []
    for subtype in ['1', '2', '3']:
        mask = (types == subtype).to_numpy()
        if mask.any():
            rows.append({'seed': seed, 'irony_type': int(subtype), 'n': int(mask.sum()),
                         'recall': float(preds[mask].mean())})
    return rows


def mean_std(per_seed, split):
    keys = ['precision', 'recall', 'f1_positive', 'macro_f1', 'accuracy']
    runs = [r[split] for r in per_seed.values() if split in r]
    if not runs:
        return {}
    return {k: {'mean': float(np.mean([r[k] for r in runs])),
                'std': float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
            for k in keys}


def run_final(args, paths, tokenizer, train_set, dev_set, dev_frame, device):
    ensure_final_allowed(paths)
    config, config_text = load_config(paths)
    validate_frozen(config, args, args.data_dir / args.dataset, training_code_hashes())
    apply_config(args, config)
    reserve(paths['out'] / 'final_started.json', {'config_sha256': hashlib.sha256(config_text.encode()).hexdigest(),
                                                'seeds': args.seeds})
    summary = {'model': args.model, 'dataset': args.dataset, 'device': str(device),
               'hardware': hardware(device), 'torch': torch.__version__,
               'selected_config': config, 'provenance': provenance(),
               'std': 'sample standard deviation (ddof=1) across seeds',
               'data': {'train': train_set.stats, 'dev': dev_set.stats}, 'seeds': {}}
    subtypes = []
    for seed in args.seeds:
        save_dir = paths['checkpoints'] / f'seed{seed}'
        log, best, seconds, n_params = train_run(args, tokenizer, train_set, dev_set, config['learning_rate'],
                                                 config['batch_size'], seed, device, save_dir)
        pd.DataFrame(log).to_csv(paths['out'] / f'train_log_seed{seed}.csv', index=False)
        write_predictions(paths['out'] / f'predictions_dev_seed{seed}.csv', dev_frame, best['preds'], best['prob'])
        subtypes += subtype_recall(dev_frame, best['preds'], seed)
        summary['parameters'] = n_params
        summary['seeds'][str(seed)] = {
            'train_seconds': round(seconds, 1), 'best_epoch': best['epoch'],
            'checkpoint': str(save_dir.relative_to(ROOT)) if save_dir.is_relative_to(ROOT) else str(save_dir),
            'checkpoint_sha256': directory_hash(save_dir),
            'dev_confusion_matrix': confusion_matrix(dev_frame.label, best['preds'], labels=[0, 1]).tolist(),
            'dev': {k: float(best[k]) for k in ['precision', 'recall', 'f1_positive', 'macro_f1', 'accuracy']}}
    # Ties the checkpoints to the exact frozen config so --eval-test can verify it.
    summary['config_sha256'] = hashlib.sha256(config_text.encode()).hexdigest()
    summary['dev_mean_std'] = mean_std(summary['seeds'], 'dev')
    (paths['out'] / 'summary.json').write_text(json.dumps(summary, indent=2))
    if subtypes:
        pd.DataFrame(subtypes).to_csv(paths['out'] / 'subtype_recall_dev.csv', index=False)
    else:
        print('No irony_type subtypes in this dataset; subtype_recall_dev.csv not written.', flush=True)
    f1 = summary['dev_mean_std']['f1_positive']
    print(f'Dev F1 positive over seeds {args.seeds}: {f1["mean"]:.4f} ± {f1["std"]:.4f}', flush=True)


def run_eval_test(args, paths, data_dir, device):
    """Score each seed's saved best checkpoint on test exactly once. No tuning happens here."""
    config, config_text = load_config(paths)
    summary_path = paths['out'] / 'summary.json'
    if not summary_path.exists():
        raise SystemExit(f'{summary_path} not found. Run --final before --eval-test.')
    summary = json.loads(summary_path.read_text())
    if summary.get('config_sha256') != hashlib.sha256(config_text.encode()).hexdigest():
        raise SystemExit('selected_config.json changed after --final; refusing to evaluate on test.')
    # Check every seed before touching test, so a refusal never leaves a partial evaluation.
    for seed in args.seeds:
        if str(seed) not in summary['seeds'] or not (paths['checkpoints'] / f'seed{seed}').exists():
            raise SystemExit(f'No final checkpoint for seed {seed}. Run --final --seeds {seed} first.')
        if ((paths['out'] / f'predictions_test_seed{seed}.csv').exists()
                or (paths['out'] / f'evaluation_seed{seed}.json').exists()
                or 'test' in summary['seeds'][str(seed)]):
            raise SystemExit(f'Seed {seed} was already evaluated on test; each model is scored once.')

    validate_frozen(config, args, data_dir, training_code_hashes())
    apply_config(args, config)
    for seed in args.seeds:
        expected = summary['seeds'][str(seed)].get('checkpoint_sha256')
        if not expected or directory_hash(paths['checkpoints'] / f'seed{seed}') != expected:
            raise SystemExit(f'Checkpoint for seed {seed} differs from the final training record.')
    # Reserve before reading test, so a crash cannot silently permit another evaluation.
    for seed in args.seeds:
        reserve(paths['out'] / f'evaluation_seed{seed}.json', {'seed': seed, 'status': 'started'})

    test_frame = load_split(data_dir, 'test')
    summary['test_data_sha256'] = file_hash(data_dir / 'test.csv')
    summary['test_provenance'] = provenance()
    log_path = paths['out'] / 'test_eval_log.csv'
    for seed in args.seeds:
        checkpoint = paths['checkpoints'] / f'seed{seed}'
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
        test_set = Encoded(test_frame, tokenizer, f'test seed{seed}', args.max_length, args.input_mode)
        loader = DataLoader(test_set, batch_size=64, collate_fn=DataCollatorWithPadding(tokenizer))
        timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
        preds, prob = predict(model, loader, device)
        write_predictions(paths['out'] / f'predictions_test_seed{seed}.csv', test_frame, preds, prob)
        scores = {k: float(v) for k, v in metrics(test_set.labels, preds).items()}
        summary['seeds'][str(seed)]['test'] = scores
        summary['seeds'][str(seed)]['test_confusion_matrix'] = confusion_matrix(test_frame.label, preds, labels=[0, 1]).tolist()
        summary['seeds'][str(seed)]['test_evaluated_at'] = timestamp
        summary['test_mean_std'] = mean_std(summary['seeds'], 'test')
        summary_path.write_text(json.dumps(summary, indent=2))
        (paths['out'] / f'evaluation_seed{seed}.json').write_text(json.dumps(
            {'seed': seed, 'status': 'complete', 'test_sha256': summary['test_data_sha256']}, indent=2))
        pd.DataFrame([{'seed': seed, 'timestamp_utc': timestamp, **scores}]).to_csv(
            log_path, mode='a', header=not log_path.exists(), index=False)
        print(f'[{timestamp}] seed {seed} test F1 positive={scores["f1_positive"]:.4f} '
              f'macro F1={scores["macro_f1"]:.4f}', flush=True)
    summary['test_mean_std'] = mean_std(summary['seeds'], 'test')
    summary_path.write_text(json.dumps(summary, indent=2))


# ---------------------------------------------------------------- CLI

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--search', action='store_true', help='grid search on dev and freeze the config')
    mode.add_argument('--final', action='store_true', help='retrain the frozen config with --seeds')
    mode.add_argument('--eval-test', action='store_true', help='evaluate final checkpoints on test once')
    p.add_argument('--dataset', default='semeval2018')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--revision', help='pretrained model commit; search resolves a remote branch to its exact commit')
    p.add_argument('--run-id', help='new experiment name; existing final runs are never overwritten')
    p.add_argument('--input-mode', choices=['text', 'mwe'], help='Defaults to mwe for idioms, text otherwise')
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--lrs', type=float, nargs='+', default=[1e-5, 2e-5, 3e-5])
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[16, 32])
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--max-length', type=int, default=MAX_LENGTH)
    p.add_argument('--warmup-fraction', type=float, default=WARMUP_FRACTION)
    p.add_argument('--weight-decay', type=float, default=WEIGHT_DECAY)
    p.add_argument('--limit', type=int, help='use only the first N train and dev rows (debugging)')
    p.add_argument('--device', help='override device selection, e.g. cpu')
    p.add_argument('--force', action='store_true', help='allow overwriting a frozen config')
    p.add_argument('--data-dir', type=Path, default=ROOT / 'Data' / 'Processed')
    p.add_argument('--results-dir', type=Path, default=ROOT / 'results' / 'bert')
    p.add_argument('--checkpoint-dir', type=Path, default=ROOT / 'checkpoints' / 'bert')
    args = p.parse_args(argv)
    args.input_mode = args.input_mode or ('mwe' if args.dataset == 'semeval2022_idioms' else 'text')
    if len(args.seeds) != len(set(args.seeds)):
        p.error('--seeds must be unique')
    if args.limit is not None and args.limit <= 0 or args.epochs <= 0 or args.max_length <= 0:
        p.error('limit, epochs and max-length must be positive')
    if not 0 <= args.warmup_fraction <= 1 or args.weight_decay < 0:
        p.error('invalid warmup fraction or weight decay')
    if any(lr <= 0 for lr in args.lrs) or any(size <= 0 for size in args.batch_sizes):
        p.error('learning rates and batch sizes must be positive')
    if args.run_id and (not all(c.isalnum() or c in '._-' for c in args.run_id) or args.run_id in {'.', '..'}):
        p.error('--run-id must be a single name containing letters, numbers, dots, underscores or hyphens')
    return args


def output_paths(args):
    name = model_slug(args.model)
    if args.run_id:
        name += '--' + args.run_id
    if args.limit:
        name += f'-limit{args.limit}'  # keep debug runs away from real results
    out = args.results_dir / args.dataset / name
    # Existing published runs remain visible and read-only; do not migrate or rewrite them.
    legacy_name = args.model.rstrip('/').split('/')[-1] + (f'-limit{args.limit}' if args.limit else '')
    legacy = args.results_dir / args.dataset / legacy_name
    if not args.run_id and not out.exists() and (legacy / 'selected_config.json').exists():
        old = json.loads((legacy / 'selected_config.json').read_text())
        if old.get('model') == args.model:
            name, out = legacy_name, legacy
    out.mkdir(parents=True, exist_ok=True)
    return {'out': out, 'config': out / 'selected_config.json',
            'checkpoints': args.checkpoint_dir / args.dataset / name}


def training_code_hashes():
    return implementation_hashes('src/train_bert.py', 'src/experiment.py')


def apply_config(args, config):
    args.epochs = config['max_epochs']
    args.max_length = config['max_length']
    args.warmup_fraction = config['warmup_fraction']
    args.weight_decay = config['weight_decay']
    args.revision = config['model_revision']
    args.input_mode = config['input_mode']


def resolve_model_source(args):
    if Path(args.model).is_dir():
        args.model_source_sha256 = directory_hash(Path(args.model))
        return
    # AutoConfig's private _commit_hash is absent in some supported Transformers versions.
    # Resolve using the Hub's public metadata API, then pin tokenizer and weights to that SHA.
    args.model_source_sha256 = None
    args.revision = HfApi().model_info(args.model, revision=args.revision).sha
    if (not args.revision or len(args.revision) != 40
            or any(c not in '0123456789abcdefABCDEF' for c in args.revision)):
        raise SystemExit('Cannot resolve an immutable pretrained model revision; specify --revision COMMIT.')


def main(argv=None):
    args = parse_args(argv)
    paths = output_paths(args)
    data_dir = args.data_dir / args.dataset
    if args.search:
        ensure_search_allowed(paths, args.force)
        resolve_model_source(args)
    elif args.final:
        ensure_final_allowed(paths)
        config, _ = load_config(paths)
        validate_frozen(config, args, data_dir, training_code_hashes())
        apply_config(args, config)
    device = pick_device(args.device)
    if args.eval_test:
        return run_eval_test(args, paths, data_dir, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    dev_frame = load_split(data_dir, 'dev', args.limit)
    train_set = Encoded(load_split(data_dir, 'train', args.limit), tokenizer, 'train', args.max_length, args.input_mode)
    dev_set = Encoded(dev_frame, tokenizer, 'dev', args.max_length, args.input_mode)
    if args.search:
        run_search(args, paths, tokenizer, train_set, dev_set, device)
    else:
        run_final(args, paths, tokenizer, train_set, dev_set, dev_frame, device)


if __name__ == '__main__':
    main()
