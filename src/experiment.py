"""Small, torch-free helpers for immutable, auditable experiments."""
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def input_texts(frame, mode='text'):
    if mode == 'text':
        return frame.text.astype(str).tolist()
    if mode == 'context':
        if 'context' not in frame:
            raise ValueError('Context mode requires a context column.')
        result = []
        for row in frame.itertuples():
            context = json.loads(row.context)
            if not isinstance(context, list) or any(not isinstance(text, str) for text in context):
                raise ValueError('Context must be a JSON list of strings.')
            result.append('[CONTEXT] ' + ' [TURN] '.join(context) + ' [TARGET] ' + str(row.text))
        return result
    if mode != 'mwe' or 'mwe' not in frame or frame.mwe.astype(str).str.strip().eq('').any():
        raise ValueError('MWE input mode requires a nonempty mwe field for every example.')
    return ('[MWE] ' + frame.mwe.astype(str) + ' [TEXT] ' + frame.text.astype(str)).tolist()


def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def split_hashes(data_dir):
    # Never read test data during search or training.
    return {split: file_hash(Path(data_dir) / f'{split}.csv') for split in ['train', 'dev']}


def directory_hash(path):
    files = {p.relative_to(path).as_posix(): file_hash(p)
             for p in sorted(Path(path).rglob('*')) if p.is_file()}
    if not files:
        raise SystemExit(f'Empty checkpoint/source directory: {path}')
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def model_slug(model):
    readable = re.sub(r'[^A-Za-z0-9._-]+', '--', model).strip('-')[-90:]
    return readable + '-' + hashlib.sha256(model.encode()).hexdigest()[:10]


def provenance():
    packages = {}
    for name in ['numpy', 'pandas', 'scikit-learn', 'torch', 'transformers', 'vaderSentiment']:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return {'python': platform.python_version(), 'packages': packages,
            'git_commit': git.stdout.strip() if git.returncode == 0 else None}


def implementation_hashes(*names):
    return {name: file_hash(ROOT / name) for name in names}


def evaluated(out):
    out = Path(out)
    if list(out.glob('predictions_test_seed*.csv')) or list(out.glob('evaluation_seed*.json')):
        return True
    if (out / 'test_eval_log.csv').exists():
        return True
    if (out / 'summary.json').exists():
        summary = json.loads((out / 'summary.json').read_text())
        return any('test' in record or 'test_evaluated_at' in record
                   for record in summary.get('seeds', {}).values())
    return False


def ensure_search_allowed(paths, force=False):
    if evaluated(paths['out']) or (paths['out'] / 'final_started.json').exists() or (paths['out'] / 'summary.json').exists():
        raise SystemExit('This run has final/evaluated artifacts. Use a new --run-id; --force cannot overwrite them.')
    if paths['config'].exists() and not force:
        raise SystemExit('selected_config.json already exists. --force only replaces a search-only run.')


def ensure_final_allowed(paths):
    out = paths['out']
    if (evaluated(out) or (out / 'final_started.json').exists() or (out / 'summary.json').exists()
            or list(out.glob('train_log_seed*.csv')) or list(out.glob('predictions_dev_seed*.csv'))
            or (paths['checkpoints'].exists() and any(paths['checkpoints'].iterdir()))):
        raise SystemExit('Final training already started or produced artifacts. Use a new --run-id; existing runs are immutable.')


def reserve(path, value):
    """Exclusive creation also blocks accidental concurrent/repeated writes and crash retries."""
    try:
        with Path(path).open('x', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2)
    except FileExistsError:
        raise SystemExit(f'Run stage already reserved: {path}. Use a new --run-id.') from None


def validate_frozen(config, args, data_dir, code_hashes):
    if config.get('schema_version') != 2:
        raise SystemExit('Legacy config has no verified data/model binding. Preserve it and start a new --run-id.')
    for name in ['model', 'dataset', 'limit', 'input_mode']:
        if config.get(name) != getattr(args, name):
            raise SystemExit(f'Frozen {name} does not match this invocation.')
    if getattr(args, 'revision', None) is not None and args.revision != config['model_revision']:
        raise SystemExit('Requested revision differs from the frozen model revision.')
    if config['data_sha256'] != split_hashes(data_dir):
        raise SystemExit('Training/development data changed after search. Use a new --run-id.')
    if config['implementation_sha256'] != code_hashes:
        raise SystemExit('Training implementation changed after search. Use a new --run-id.')
    if config.get('model_source_sha256') and directory_hash(Path(args.model)) != config['model_source_sha256']:
        raise SystemExit('Local pretrained model/tokenizer changed after search.')
