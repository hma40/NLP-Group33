"""Check unified metric/prediction evidence and ensure private data stay ignored."""
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from .evaluate import metrics, prediction_frame
    from .experiment import ROOT, file_hash
    from .statistical_analysis import align_predictions
except ImportError:
    from evaluate import metrics, prediction_frame
    from experiment import ROOT, file_hash
    from statistical_analysis import align_predictions


def main():
    out = ROOT / 'results/final_project'
    summary = pd.read_csv(out / 'all_metrics.csv')
    predictions = pd.read_csv(out / 'all_predictions.csv', keep_default_na=False)
    keys = ['dataset', 'task', 'split', 'model', 'seed']
    assert not summary.duplicated(keys).any()
    grouped = predictions.groupby(keys, sort=False)
    assert len(grouped) == len(summary) == 62
    checked = []
    for row in summary.to_dict('records'):
        frame = grouped.get_group(tuple(row[k] for k in keys))
        gold_path = ROOT / 'Data/Processed' / row['dataset'] / (row['split'] + '.csv')
        gold = pd.read_csv(gold_path, keep_default_na=False)
        aligned = align_predictions(gold, frame)
        prediction_frame(aligned, aligned.pred.to_numpy(), aligned.prob_positive.to_numpy())
        assert len(frame) == row['count']
        for key, value in metrics(aligned.label, aligned.pred).items():
            expected = json.loads(row[key]) if isinstance(value, list) else row[key]
            assert np.allclose(value, expected, rtol=0, atol=1e-12), (row, key)
        checked.append({k: row[k] for k in keys})
    assert not {'text', 'original_text', 'context', 'rephrase'}.intersection(predictions.columns)
    legacy = 'results/bert/semeval2018/twitter-roberta-base/'
    historical = subprocess.check_output(['git', 'ls-files', legacy], cwd=ROOT, text=True).splitlines()
    for path in historical:
        original = subprocess.check_output(['git', 'show', 'HEAD:' + path], cwd=ROOT)
        current = (ROOT / path).read_bytes()
        assert original.replace(b'\r\n', b'\n') == current.replace(b'\r\n', b'\n'), path
    shareable = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT, text=True).splitlines()
    prohibited = [p for p in shareable if
        ((p.startswith('Data/Raw/') or p.startswith('Data/Processed/')) and not p.endswith('.gitkeep'))
        or p.endswith(('.pt', '.pth', '.safetensors'))
        or (p.startswith('results/error_analysis/') and '_private.' in p)]
    assert not prohibited, prohibited
    for private in (ROOT / 'results/error_analysis').glob('*_private.csv'):
        subprocess.run(['git', 'check-ignore', '--quiet', str(private.relative_to(ROOT))], cwd=ROOT, check=True)
    report = {
        'checked_utc': datetime.now(timezone.utc).isoformat(), 'status': 'passed',
        'evaluations_verified': len(checked), 'classical_evaluations': 56, 'historical_transformer_evaluations': 6,
        'prediction_rows_verified': len(predictions),
        'checks': ['Unique evaluation keys', 'Exact gold IDs and labels', 'Valid binary predictions and finite probabilities',
                   'All five scalar metrics and confusion matrices recomputed', 'Unified predictions contain no corpus text',
                   'Historical Git artifacts unchanged modulo checkout line endings', 'Private corpora/forms/weights excluded from Git candidates'],
        'historical_artifacts_preserved': len(historical),
        'evidence_sha256': {p.name: file_hash(p) for p in [out/'all_metrics.csv', out/'all_predictions.csv',
            out/'protocol.json', out/'test_release.json', out/'reproduction_check.json']},
        'scope_limits': ['No fresh environment install', 'No remote CI run', 'No historical Transformer retraining',
                         'No independent human annotations or agreement result', 'Academic deliverables remain local and excluded']}
    (out / 'artifact_validation.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
